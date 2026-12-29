// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>

// Uniform leading all-padding collapse with lhs_dilate = [3] and
// sInDilated = 4 >= stride = 2 emits padHigh = -sInDilated (-4) directly on
// the local convolution.
func.func @parallel_conv_uniform_leading_all_padding_base_dil(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}, {}]>},
    %arg1: tensor<2x1x1xf32>)
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}, {}]>}) {
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [2], pad = [[10, -12]], lhs_dilate = [3]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}, {}]>]>
    } : (tensor<1x4x1xf32>, tensor<2x1x1xf32>) -> tensor<1x4x1xf32>
  return %0 : tensor<1x4x1xf32>
}

// Uniform trailing all-padding collapse with lhs_dilate = [3] emits
// padLow = -sInDilated (-4) directly on the local convolution.
func.func @parallel_conv_uniform_trailing_all_padding_base_dil(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}, {}]>},
    %arg1: tensor<2x1x1xf32>)
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}, {}]>}) {
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [2], pad = [[-10, 8]], lhs_dilate = [3]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}, {}]>]>
    } : (tensor<1x4x1xf32>, tensor<2x1x1xf32>) -> tensor<1x4x1xf32>
  return %0 : tensor<1x4x1xf32>
}

//--- part2.mlir

func.func @main() {
  %lhs = stablehlo.constant dense<[[[1.0], [2.0], [3.0], [4.0]]]> : tensor<1x4x1xf32>
  %rhs = stablehlo.constant dense<[[[2.0]], [[3.0]]]> : tensor<2x1x1xf32>

  %l0 = "stablehlo.slice"(%lhs) {
    start_indices = array<i64: 0, 0, 0>,
    limit_indices = array<i64: 1, 2, 1>,
    strides = array<i64: 1, 1, 1>
  } : (tensor<1x4x1xf32>) -> tensor<1x2x1xf32>
  %l1 = "stablehlo.slice"(%lhs) {
    start_indices = array<i64: 0, 2, 0>,
    limit_indices = array<i64: 1, 4, 1>,
    strides = array<i64: 1, 1, 1>
  } : (tensor<1x4x1xf32>) -> tensor<1x2x1xf32>

  %seq_lead = func.call @sequential_conv_uniform_leading_all_padding_base_dil(%lhs, %rhs)
      : (tensor<1x4x1xf32>, tensor<2x1x1xf32>) -> tensor<1x4x1xf32>
  %res_lead:2 = "interpreter.run_parallel"(%l0, %rhs, %l1, %rhs) {
    programs = [[@parallel_conv_uniform_leading_all_padding_base_dil,
                 @parallel_conv_uniform_leading_all_padding_base_dil]]
  } : (tensor<1x2x1xf32>, tensor<2x1x1xf32>, tensor<1x2x1xf32>, tensor<2x1x1xf32>)
      -> (tensor<1x2x1xf32>, tensor<1x2x1xf32>)
  %par_lead = "stablehlo.concatenate"(%res_lead#0, %res_lead#1) {
    dimension = 1 : i64
  } : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> tensor<1x4x1xf32>
  check.expect_eq %seq_lead, %par_lead : tensor<1x4x1xf32>

  %seq_trail = func.call @sequential_conv_uniform_trailing_all_padding_base_dil(%lhs, %rhs)
      : (tensor<1x4x1xf32>, tensor<2x1x1xf32>) -> tensor<1x4x1xf32>
  %res_trail:2 = "interpreter.run_parallel"(%l0, %rhs, %l1, %rhs) {
    programs = [[@parallel_conv_uniform_trailing_all_padding_base_dil,
                 @parallel_conv_uniform_trailing_all_padding_base_dil]]
  } : (tensor<1x2x1xf32>, tensor<2x1x1xf32>, tensor<1x2x1xf32>, tensor<2x1x1xf32>)
      -> (tensor<1x2x1xf32>, tensor<1x2x1xf32>)
  %par_trail = "stablehlo.concatenate"(%res_trail#0, %res_trail#1) {
    dimension = 1 : i64
  } : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> tensor<1x4x1xf32>
  check.expect_eq %seq_trail, %par_trail : tensor<1x4x1xf32>

  return
}
