// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_a2_b2 = <["a"=2, "b"=2]>

// Window size 3 exceeds output window count 2 on spatial dimension 0 (stride 3),
// making the size 3 spatial reduction factor non minor most on LHS and
// indivisible by mesh axis "a"=2.
func.func @parallel_conv_non_minor_most_indivisible(
  %arg0: tensor<1x6x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a2_b2, [{}, {}, {}]>},
  %arg1: tensor<3x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh_a2_b2, [{}, {}, {}]>})
  -> (tensor<1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_a2_b2, [{}, {}, {}]>}) {
  %0 = sdy.reshard %arg1 <@mesh_a2_b2, [{"a"}, {}, {"b"}]> : tensor<3x1x4xf32>
  %1 = stablehlo.convolution(%arg0, %0)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 0]]}
    {batch_group_count = 1 : i64,
     feature_group_count = 1 : i64}
    : (tensor<1x6x1xf32>, tensor<3x1x4xf32>) -> tensor<1x2x4xf32>
  return %1 : tensor<1x2x4xf32>
}

// Positive control: window size 4 exceeds output window count 2 (stride 4),
// making the size 4 spatial reduction factor non minor most on LHS and
// evenly divisible by mesh axis "a"=2.
func.func @parallel_conv_non_minor_most_divisible(
  %arg0: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a2_b2, [{}, {}, {}]>},
  %arg1: tensor<4x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh_a2_b2, [{}, {}, {}]>})
  -> (tensor<1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_a2_b2, [{}, {}, {}]>}) {
  %0 = sdy.reshard %arg1 <@mesh_a2_b2, [{"a"}, {}, {"b"}]> : tensor<4x1x4xf32>
  %1 = stablehlo.convolution(%arg0, %0)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [4], pad = [[0, 0]]}
    {batch_group_count = 1 : i64,
     feature_group_count = 1 : i64}
    : (tensor<1x8x1xf32>, tensor<4x1x4xf32>) -> tensor<1x2x4xf32>
  return %1 : tensor<1x2x4xf32>
}

func.func @sequential_conv_non_minor_most_indivisible(%arg0: tensor<1x6x1xf32>, %arg1: tensor<3x1x4xf32>) -> tensor<1x2x4xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x6x1xf32>, tensor<3x1x4xf32>) -> tensor<1x2x4xf32>
  return %0 : tensor<1x2x4xf32>
}

func.func @sequential_conv_non_minor_most_divisible(%arg0: tensor<1x8x1xf32>, %arg1: tensor<4x1x4xf32>) -> tensor<1x2x4xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [4], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x8x1xf32>, tensor<4x1x4xf32>) -> tensor<1x2x4xf32>
  return %0 : tensor<1x2x4xf32>
}

//--- part2.mlir

func.func @main() {
  %lhs_iota = stablehlo.iota dim = 0 : tensor<6xf32>
  %c1_6 = stablehlo.constant dense<1.0> : tensor<6xf32>
  %lhs_plus = stablehlo.add %lhs_iota, %c1_6 : tensor<6xf32>
  %lhs = stablehlo.reshape %lhs_plus : (tensor<6xf32>) -> tensor<1x6x1xf32>

  %rhs_iota = stablehlo.iota dim = 0 : tensor<12xf32>
  %c1_12 = stablehlo.constant dense<1.0> : tensor<12xf32>
  %rhs_plus = stablehlo.add %rhs_iota, %c1_12 : tensor<12xf32>
  %rhs = stablehlo.reshape %rhs_plus : (tensor<12xf32>) -> tensor<3x1x4xf32>

  %seq = func.call @sequential_conv_non_minor_most_indivisible(%lhs, %rhs)
    : (tensor<1x6x1xf32>, tensor<3x1x4xf32>) -> tensor<1x2x4xf32>

  %res:4 = "interpreter.run_parallel"(
    %lhs, %rhs, %lhs, %rhs, %lhs, %rhs, %lhs, %rhs
  ) {
    programs = [[@parallel_conv_non_minor_most_indivisible,
                 @parallel_conv_non_minor_most_indivisible,
                 @parallel_conv_non_minor_most_indivisible,
                 @parallel_conv_non_minor_most_indivisible]]
  } : (
    tensor<1x6x1xf32>, tensor<3x1x4xf32>, tensor<1x6x1xf32>, tensor<3x1x4xf32>,
    tensor<1x6x1xf32>, tensor<3x1x4xf32>, tensor<1x6x1xf32>, tensor<3x1x4xf32>
  ) -> (
    tensor<1x2x4xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>
  )
  "check.expect_eq"(%res#0, %seq) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()
  "check.expect_eq"(%res#1, %seq) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()
  "check.expect_eq"(%res#2, %seq) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()
  "check.expect_eq"(%res#3, %seq) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()

  %lhs4_iota = stablehlo.iota dim = 0 : tensor<8xf32>
  %c1_8 = stablehlo.constant dense<1.0> : tensor<8xf32>
  %lhs4_plus = stablehlo.add %lhs4_iota, %c1_8 : tensor<8xf32>
  %lhs4 = stablehlo.reshape %lhs4_plus : (tensor<8xf32>) -> tensor<1x8x1xf32>

  %rhs4_iota = stablehlo.iota dim = 0 : tensor<16xf32>
  %c1_16 = stablehlo.constant dense<1.0> : tensor<16xf32>
  %rhs4_plus = stablehlo.add %rhs4_iota, %c1_16 : tensor<16xf32>
  %rhs4 = stablehlo.reshape %rhs4_plus : (tensor<16xf32>) -> tensor<4x1x4xf32>

  %seq4 = func.call @sequential_conv_non_minor_most_divisible(%lhs4, %rhs4)
    : (tensor<1x8x1xf32>, tensor<4x1x4xf32>) -> tensor<1x2x4xf32>

  %res4:4 = "interpreter.run_parallel"(
    %lhs4, %rhs4, %lhs4, %rhs4, %lhs4, %rhs4, %lhs4, %rhs4
  ) {
    programs = [[@parallel_conv_non_minor_most_divisible,
                 @parallel_conv_non_minor_most_divisible,
                 @parallel_conv_non_minor_most_divisible,
                 @parallel_conv_non_minor_most_divisible]]
  } : (
    tensor<1x8x1xf32>, tensor<4x1x4xf32>, tensor<1x8x1xf32>, tensor<4x1x4xf32>,
    tensor<1x8x1xf32>, tensor<4x1x4xf32>, tensor<1x8x1xf32>, tensor<4x1x4xf32>
  ) -> (
    tensor<1x2x4xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>, tensor<1x2x4xf32>
  )
  "check.expect_eq"(%res4#0, %seq4) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()
  "check.expect_eq"(%res4#1, %seq4) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()
  "check.expect_eq"(%res4#2, %seq4) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()
  "check.expect_eq"(%res4#3, %seq4) : (tensor<1x2x4xf32>, tensor<1x2x4xf32>) -> ()

  return
}
