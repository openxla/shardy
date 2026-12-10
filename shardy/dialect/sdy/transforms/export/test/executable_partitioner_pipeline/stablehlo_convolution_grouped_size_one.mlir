// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_x2 = <["x"=2]>

// Batch group count is 2 with per-group output batch size 1 sharded on "x".
// InsertExplicitReshards must replicate the standalone size-1 output batch dim.
func.func @parallel_conv_batch_group_size_one(
    %arg0: tensor<2x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}, {}]>},
    %arg1: tensor<1x1x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}, {}]>})
    -> (tensor<1x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}, {}]>}) {
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 2 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}, {}, {}, {}]>]>
    } : (tensor<2x1x1x2xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32>
  %1 = sdy.reshard %0 <@mesh_x2, [{}, {}, {}, {}]> : tensor<1x1x1x2xf32>
  return %1 : tensor<1x1x1x2xf32>
}

func.func @sequential_conv_batch_group_size_one(
    %arg0: tensor<2x1x1x2xf32>, %arg1: tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 2 : i64,
      feature_group_count = 1 : i64
    } : (tensor<2x1x1x2xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32>
  return %0 : tensor<1x1x1x2xf32>
}

// Feature group count is 2 with per-group kernel input feature size 1 sharded
// on "x". InsertExplicitReshards must replicate the standalone size-1 kernel
// input feature dim so lowering succeeds and matches sequential output.
func.func @parallel_conv_feature_group_size_one(
    %arg0: tensor<1x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}, {}]>},
    %arg1: tensor<1x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}, {}]>})
    -> (tensor<1x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}, {}]>}) {
  %0 = sdy.reshard %arg1 <@mesh_x2, [{}, {}, {"x"}, {}]> : tensor<1x1x1x2xf32>
  %1 = stablehlo.convolution(%arg0, %0)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 2 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {}, {}, {}]>]>
    } : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> tensor<1x1x1x2xf32>
  return %1 : tensor<1x1x1x2xf32>
}

func.func @sequential_conv_feature_group_size_one(
    %arg0: tensor<1x1x1x2xf32>, %arg1: tensor<1x1x1x2xf32>) -> tensor<1x1x1x2xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 2 : i64
    } : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> tensor<1x1x1x2xf32>
  return %0 : tensor<1x1x1x2xf32>
}

//--- part2.mlir

func.func @main() {
  %lhs_b = stablehlo.constant dense<[[[[1.0, 2.0]]], [[[3.0, 4.0]]]]> : tensor<2x1x1x2xf32>
  %rhs_b = stablehlo.constant dense<[[[[5.0, 6.0], [7.0, 8.0]]]]> : tensor<1x1x2x2xf32>
  %seq_b = func.call @sequential_conv_batch_group_size_one(%lhs_b, %rhs_b) : (tensor<2x1x1x2xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32>
  %res_b:2 = "interpreter.run_parallel"(%lhs_b, %rhs_b, %lhs_b, %rhs_b) {
    programs = [[@parallel_conv_batch_group_size_one, @parallel_conv_batch_group_size_one]]
  } : (tensor<2x1x1x2xf32>, tensor<1x1x2x2xf32>, tensor<2x1x1x2xf32>, tensor<1x1x2x2xf32>) -> (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>)
  "check.expect_eq"(%res_b#0, %seq_b) : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> ()
  "check.expect_eq"(%res_b#1, %seq_b) : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> ()

  %lhs_f = stablehlo.constant dense<[[[[2.0, 3.0]]]]> : tensor<1x1x1x2xf32>
  %rhs_f = stablehlo.constant dense<[[[[4.0, 5.0]]]]> : tensor<1x1x1x2xf32>
  %seq_f = func.call @sequential_conv_feature_group_size_one(%lhs_f, %rhs_f) : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> tensor<1x1x1x2xf32>
  %res_f:2 = "interpreter.run_parallel"(%lhs_f, %rhs_f, %lhs_f, %rhs_f) {
    programs = [[@parallel_conv_feature_group_size_one, @parallel_conv_feature_group_size_one]]
  } : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>)
  "check.expect_eq"(%res_f#0, %seq_f) : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> ()
  "check.expect_eq"(%res_f#1, %seq_f) : (tensor<1x1x1x2xf32>, tensor<1x1x1x2xf32>) -> ()

  return
}
