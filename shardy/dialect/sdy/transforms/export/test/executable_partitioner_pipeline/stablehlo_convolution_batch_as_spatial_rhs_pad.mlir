// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_x2 = <["x"=2]>

// Batch-as-spatial convolution where rhs = log(padded_rhs) puts -inf into the
// padded lane (log(0.0) = -inf). Without zero-masking padded rhs lanes, every
// output window multiplies 0.0 * (-inf) = NaN.
func.func @parallel_conv_batch_as_spatial(
    %lhs_in: tensor<2x3x7xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}]>},
    %rhs_in: tensor<3x5x7xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}]>})
    -> (tensor<2x5x7xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}, {}]>}) {
  %lhs = sdy.reshard %lhs_in <@mesh_x2, [{}, {}, {"x"}]> : tensor<2x3x7xf32>
  %rhs_sh = sdy.reshard %rhs_in <@mesh_x2, [{}, {}, {"x"}]> : tensor<3x5x7xf32>
  %rhs = stablehlo.log %rhs_sh {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {}, {"x"}]>]>} : tensor<3x5x7xf32>
  %0 = stablehlo.convolution(%lhs, %rhs)
    dim_numbers = [b, f, 0]x[i, o, 0]->[b, f, 0],
    window = {stride = [6], pad = [[0, 0]], lhs_dilate = [7], rhs_dilate = [1]}
    {batch_group_count = 1 : i64, feature_group_count = 1 : i64,
     sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {}, {"x"}]>]>}
    : (tensor<2x3x7xf32>, tensor<3x5x7xf32>) -> tensor<2x5x7xf32>
  %out = sdy.reshard %0 <@mesh_x2, [{}, {}, {}]> : tensor<2x5x7xf32>
  return %out : tensor<2x5x7xf32>
}

func.func @sequential_conv_batch_as_spatial(
    %lhs: tensor<2x3x7xf32>, %rhs_in: tensor<3x5x7xf32>) -> tensor<2x5x7xf32> {
  %rhs = stablehlo.log %rhs_in : tensor<3x5x7xf32>
  %0 = stablehlo.convolution(%lhs, %rhs)
    dim_numbers = [b, f, 0]x[i, o, 0]->[b, f, 0],
    window = {stride = [6], pad = [[0, 0]], lhs_dilate = [7], rhs_dilate = [1]}
    {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
    : (tensor<2x3x7xf32>, tensor<3x5x7xf32>) -> tensor<2x5x7xf32>
  return %0 : tensor<2x5x7xf32>
}

//--- part2.mlir

func.func @main() {
  %iota_42 = stablehlo.iota dim = 0 : tensor<42xf32>
  %one_42 = stablehlo.constant dense<1.000000e+00> : tensor<42xf32>
  %seq_42 = stablehlo.add %iota_42, %one_42 : tensor<42xf32>
  %lhs = stablehlo.reshape %seq_42 : (tensor<42xf32>) -> tensor<2x3x7xf32>

  %iota_105 = stablehlo.iota dim = 0 : tensor<105xf32>
  %one_105 = stablehlo.constant dense<1.000000e+00> : tensor<105xf32>
  %seq_105 = stablehlo.add %iota_105, %one_105 : tensor<105xf32>
  %rhs = stablehlo.reshape %seq_105 : (tensor<105xf32>) -> tensor<3x5x7xf32>

  %expected = func.call @sequential_conv_batch_as_spatial(%lhs, %rhs) : (tensor<2x3x7xf32>, tensor<3x5x7xf32>) -> tensor<2x5x7xf32>
  %out:2 = "interpreter.run_parallel"(%lhs, %rhs, %lhs, %rhs) {
    programs = [[@parallel_conv_batch_as_spatial, @parallel_conv_batch_as_spatial]]
  } : (tensor<2x3x7xf32>, tensor<3x5x7xf32>, tensor<2x3x7xf32>, tensor<3x5x7xf32>) -> (tensor<2x5x7xf32>, tensor<2x5x7xf32>)
  check.expect_almost_eq %out#0, %expected : tensor<2x5x7xf32>
  check.expect_almost_eq %out#1, %expected : tensor<2x5x7xf32>
  return
}
