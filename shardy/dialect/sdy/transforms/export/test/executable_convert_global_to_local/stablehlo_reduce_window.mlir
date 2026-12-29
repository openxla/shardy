// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>

func.func @parallel_reduce_window(%arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    window_dimensions = array<i64: 1, 2>,
    window_strides = array<i64: 1, 2>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>}
  : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// Uniform leading all-padding collapse with base_dilations = [3] and
// sInDilated = 4 >= stride = 2 emits padHigh = -sInDilated (-4) directly on
// the local reduce_window.
func.func @parallel_reduce_window_uniform_leading_all_padding_base_dil(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>}) {
  %cst = stablehlo.constant dense<42> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 3>,
    padding = dense<[[10, -12]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Uniform trailing all-padding collapse with base_dilations = [3] emits
// padLow = -sInDilated (-4) directly on the local reduce_window.
func.func @parallel_reduce_window_uniform_trailing_all_padding_base_dil(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>}) {
  %cst = stablehlo.constant dense<42> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 3>,
    padding = dense<[[-10, 8]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

//--- part2.mlir

func.func @main() {
  %input = stablehlo.constant dense<[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]> : tensor<2x4xf32>

  %seq = func.call @sequential_reduce_window(%input) : (tensor<2x4xf32>) -> tensor<2x2xf32>

  %shard0 = "stablehlo.slice"(%input) {
    start_indices = array<i64: 0, 0>,
    limit_indices = array<i64: 1, 4>,
    strides = array<i64: 1, 1>
  } : (tensor<2x4xf32>) -> tensor<1x4xf32>
  %shard1 = "stablehlo.slice"(%input) {
    start_indices = array<i64: 1, 0>,
    limit_indices = array<i64: 2, 4>,
    strides = array<i64: 1, 1>
  } : (tensor<2x4xf32>) -> tensor<1x4xf32>

  %pars:2 = "interpreter.run_parallel"(%shard0, %shard1) {
    programs = [[@parallel_reduce_window, @parallel_reduce_window]]
  } : (tensor<1x4xf32>, tensor<1x4xf32>) -> (tensor<1x2xf32>, tensor<1x2xf32>)

  %par = "stablehlo.concatenate"(%pars#0, %pars#1) {
    dimension = 0 : i64
  } : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<2x2xf32>

  check.expect_eq %seq, %par : tensor<2x2xf32>

  %in1d = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %in1d_s0 = "stablehlo.slice"(%in1d) {
    start_indices = array<i64: 0>,
    limit_indices = array<i64: 2>,
    strides = array<i64: 1>
  } : (tensor<4xi32>) -> tensor<2xi32>
  %in1d_s1 = "stablehlo.slice"(%in1d) {
    start_indices = array<i64: 2>,
    limit_indices = array<i64: 4>,
    strides = array<i64: 1>
  } : (tensor<4xi32>) -> tensor<2xi32>

  %seq_lead = func.call @sequential_reduce_window_uniform_leading_all_padding_base_dil(%in1d)
      : (tensor<4xi32>) -> tensor<4xi32>
  %pars_lead:2 = "interpreter.run_parallel"(%in1d_s0, %in1d_s1) {
    programs = [[@parallel_reduce_window_uniform_leading_all_padding_base_dil,
                 @parallel_reduce_window_uniform_leading_all_padding_base_dil]]
  } : (tensor<2xi32>, tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  %par_lead = "stablehlo.concatenate"(%pars_lead#0, %pars_lead#1) {
    dimension = 0 : i64
  } : (tensor<2xi32>, tensor<2xi32>) -> tensor<4xi32>
  check.expect_eq %seq_lead, %par_lead : tensor<4xi32>

  %seq_trail = func.call @sequential_reduce_window_uniform_trailing_all_padding_base_dil(%in1d)
      : (tensor<4xi32>) -> tensor<4xi32>
  %pars_trail:2 = "interpreter.run_parallel"(%in1d_s0, %in1d_s1) {
    programs = [[@parallel_reduce_window_uniform_trailing_all_padding_base_dil,
                 @parallel_reduce_window_uniform_trailing_all_padding_base_dil]]
  } : (tensor<2xi32>, tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>)
  %par_trail = "stablehlo.concatenate"(%pars_trail#0, %pars_trail#1) {
    dimension = 0 : i64
  } : (tensor<2xi32>, tensor<2xi32>) -> tensor<4xi32>
  check.expect_eq %seq_trail, %par_trail : tensor<4xi32>

  return
}
