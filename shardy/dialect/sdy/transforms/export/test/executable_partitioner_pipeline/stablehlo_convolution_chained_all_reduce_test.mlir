// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>

func.func @parallel_conv_padded_chained_all_reduce(%arg0: tensor<1x1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}, %arg1: tensor<1x1x4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<1x1x4x4xf32>
  %1 = sdy.reshard %arg1 <@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<1x1x4x6xf32>
  %2 = stablehlo.convolution(%0, %1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>) -> tensor<1x1x1x1xf32>
  return %2 : tensor<1x1x1x1xf32>
}

func.func @parallel_grouped_conv_chained_all_reduce(%arg0: tensor<1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}, %arg1: tensor<2x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {"z", "y"}, {"x"}]> : tensor<1x4x4xf32>
  %1 = sdy.reshard %arg1 <@mesh, [{"z"}, {"y"}, {"x"}]> : tensor<2x2x4xf32>
  %2 = stablehlo.convolution(%0, %1) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"z"}, {}]>]>} : (tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> tensor<1x2x1xf32>
  %3 = sdy.reshard %2 <@mesh, [{}, {}, {}]> : tensor<1x2x1xf32>
  return %3 : tensor<1x2x1xf32>
}

func.func @parallel_grouped_conv_branched_all_reduce(%arg0: tensor<1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}, %arg1: tensor<2x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}, tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {"z", "y"}, {"x"}]> : tensor<1x4x4xf32>
  %1 = sdy.reshard %arg1 <@mesh, [{"z"}, {"y"}, {"x"}]> : tensor<2x2x4xf32>
  %2 = stablehlo.convolution(%0, %1) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"z"}, {}], unreduced={"y"}>]>} : (tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> tensor<1x2x1xf32>
  %3 = stablehlo.negate %2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"z"}, {}]>]>} : tensor<1x2x1xf32>
  return %2, %3 : tensor<1x2x1xf32>, tensor<1x2x1xf32>
}

func.func @sequential_conv_padded_chained_all_reduce(%arg0: tensor<1x1x4x4xf32>, %arg1: tensor<1x1x4x6xf32>) -> tensor<1x1x1x1xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>) -> tensor<1x1x1x1xf32>
  return %0 : tensor<1x1x1x1xf32>
}

func.func @sequential_grouped_conv_chained_all_reduce(%arg0: tensor<1x4x4xf32>, %arg1: tensor<2x2x4xf32>) -> tensor<1x2x1xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64} : (tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> tensor<1x2x1xf32>
  return %0 : tensor<1x2x1xf32>
}

func.func @sequential_grouped_conv_branched_all_reduce(%arg0: tensor<1x4x4xf32>, %arg1: tensor<2x2x4xf32>) -> (tensor<1x2x1xf32>, tensor<1x2x1xf32>) {
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64} : (tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> tensor<1x2x1xf32>
  %1 = stablehlo.negate %0 : tensor<1x2x1xf32>
  return %0, %1 : tensor<1x2x1xf32>, tensor<1x2x1xf32>
}

//--- part2.mlir

func.func @main() {
  %iota16 = stablehlo.iota dim = 0 : tensor<16xf32>
  %c1_16 = stablehlo.constant dense<1.0> : tensor<16xf32>
  %in16 = stablehlo.add %iota16, %c1_16 : tensor<16xf32>
  %lhs1 = stablehlo.reshape %in16 : (tensor<16xf32>) -> tensor<1x1x4x4xf32>
  %rhs1 = stablehlo.constant dense<1.0> : tensor<1x1x4x6xf32>
  %seq1 = func.call @sequential_conv_padded_chained_all_reduce(%lhs1, %rhs1) : (tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>) -> tensor<1x1x1x1xf32>
  %res1:8 = "interpreter.run_parallel"(%lhs1, %rhs1, %lhs1, %rhs1, %lhs1, %rhs1, %lhs1, %rhs1, %lhs1, %rhs1, %lhs1, %rhs1, %lhs1, %rhs1, %lhs1, %rhs1) {programs = [[@parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce, @parallel_conv_padded_chained_all_reduce]]} : (tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>, tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>) -> (tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>)
  "check.expect_eq"(%res1#0, %seq1) : (tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>) -> ()
  "check.expect_eq"(%res1#7, %seq1) : (tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>) -> ()

  %lhs2 = stablehlo.reshape %in16 : (tensor<16xf32>) -> tensor<1x4x4xf32>
  %rhs2 = stablehlo.reshape %in16 : (tensor<16xf32>) -> tensor<2x2x4xf32>
  %seq2 = func.call @sequential_grouped_conv_chained_all_reduce(%lhs2, %rhs2) : (tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> tensor<1x2x1xf32>
  %res2:8 = "interpreter.run_parallel"(%lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2) {programs = [[@parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce, @parallel_grouped_conv_chained_all_reduce]]} : (tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> (tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>)
  "check.expect_eq"(%res2#0, %seq2) : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> ()
  "check.expect_eq"(%res2#7, %seq2) : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> ()

  %seq3:2 = func.call @sequential_grouped_conv_branched_all_reduce(%lhs2, %rhs2) : (tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> (tensor<1x2x1xf32>, tensor<1x2x1xf32>)
  %res3:16 = "interpreter.run_parallel"(%lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2, %lhs2, %rhs2) {programs = [[@parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce, @parallel_grouped_conv_branched_all_reduce]]} : (tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>, tensor<1x4x4xf32>, tensor<2x2x4xf32>) -> (tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>, tensor<1x2x1xf32>)
  "check.expect_eq"(%res3#0, %seq3#0) : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> ()
  "check.expect_eq"(%res3#1, %seq3#1) : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> ()
  "check.expect_eq"(%res3#14, %seq3#0) : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> ()
  "check.expect_eq"(%res3#15, %seq3#1) : (tensor<1x2x1xf32>, tensor<1x2x1xf32>) -> ()
  return
}
