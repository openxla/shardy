// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=false rng-bit-generator-unsafe=false" | FileCheck %s
// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=true rng-bit-generator-unsafe=true" | FileCheck %s

sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
sdy.mesh @mesh_group = <["g"=2, "x"=2, "y"=2, "z"=2]>
sdy.mesh @mesh_group_4d = <["g"=2, "w"=2, "x"=2, "y"=2, "z"=2]>

// CHECK-LABEL: func @conv_chained_all_reduce_remove_first_step
func.func @conv_chained_all_reduce_remove_first_step(%arg0: tensor<1x1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {"y"}]>}, %arg1: tensor<1x1x4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {"y"}]>}) -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}, {"x"}, {}]> : tensor<1x1x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh, [{}, {}, {"x"}, {}]> : tensor<1x1x4x6xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"x"}>]>
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x"} %[[CONV]] out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x1x1xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"x", "y"}>]>} : (tensor<1x1x4x4xf32>, tensor<1x1x4x6xf32>) -> tensor<1x1x1x1xf32>
  %1 = sdy.all_reduce {"y"} %0 out_sharding=<@mesh, [{}, {}, {}, {}], unreduced={"x"}> : tensor<1x1x1x1xf32>
  %2 = sdy.all_reduce {"x"} %1 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x1x1xf32>
  return %2 : tensor<1x1x1x1xf32>
}

// CHECK-LABEL: func @conv_chained_all_reduce_remove_second_step
func.func @conv_chained_all_reduce_remove_second_step(%arg0: tensor<1x1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {"y"}]>}, %arg1: tensor<1x1x6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {"y"}]>}) -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}, {}, {"y"}]> : tensor<1x1x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh, [{}, {}, {}, {"y"}]> : tensor<1x1x6x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"y"}>]>
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"y"} %[[CONV]] out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x1x1xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[1, 1], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"x", "y"}>]>} : (tensor<1x1x4x4xf32>, tensor<1x1x6x4xf32>) -> tensor<1x1x1x1xf32>
  %1 = sdy.all_reduce {"y"} %0 out_sharding=<@mesh, [{}, {}, {}, {}], unreduced={"x"}> : tensor<1x1x1x1xf32>
  %2 = sdy.all_reduce {"x"} %1 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x1x1xf32>
  return %2 : tensor<1x1x1x1xf32>
}

// CHECK-LABEL: func @conv_chained_all_reduce_remove_all_steps
func.func @conv_chained_all_reduce_remove_all_steps(%arg0: tensor<1x1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {"y"}]>}, %arg1: tensor<1x1x6x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {"y"}]>}) -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}, {}, {}]> : tensor<1x1x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh, [{}, {}, {}, {}]> : tensor<1x1x6x6xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"x", "y"}>]>} : (tensor<1x1x4x4xf32>, tensor<1x1x6x6xf32>) -> tensor<1x1x1x1xf32>
  %1 = sdy.all_reduce {"y"} %0 out_sharding=<@mesh, [{}, {}, {}, {}], unreduced={"x"}> : tensor<1x1x1x1xf32>
  %2 = sdy.all_reduce {"x"} %1 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x1x1xf32>
  return %2 : tensor<1x1x1x1xf32>
}

// CHECK-LABEL: func @conv_grouped_chained_all_reduce_with_result_reshard
func.func @conv_grouped_chained_all_reduce_with_result_reshard(%arg0: tensor<1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group, [{}, {"g", "y"}, {"x"}]>}, %arg1: tensor<4x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group, [{"g", "z"}, {"y"}, {"x"}]>}) -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_group, [{}, {"g", "z"}, {}]>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh_group, [{}, {"g"}, {"x"}]> : tensor<1x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh_group, [{"g"}, {}, {"x"}]> : tensor<4x2x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_group, [{}, {"g"}, {}], unreduced={"x"}>]>
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x"} %[[CONV]] out_sharding=<@mesh_group, [{}, {"g"}, {}]> : tensor<1x4x1xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[AR]] <@mesh_group, [{}, {"g", "z"}, {}]> : tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<1x4x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_group, [{}, {"g", "z"}, {}], unreduced={"x", "y"}>]>} : (tensor<1x4x4xf32>, tensor<4x2x4xf32>) -> tensor<1x4x1xf32>
  %1 = sdy.all_reduce {"y"} %0 out_sharding=<@mesh_group, [{}, {"g", "z"}, {}], unreduced={"x"}> : tensor<1x4x1xf32>
  %2 = sdy.all_reduce {"x"} %1 out_sharding=<@mesh_group, [{}, {"g", "z"}, {}]> : tensor<1x4x1xf32>
  return %2 : tensor<1x4x1xf32>
}

// CHECK-LABEL: func @conv_grouped_result_reshard_preserves_remaining_unreduced
func.func @conv_grouped_result_reshard_preserves_remaining_unreduced(%arg0: tensor<1x4x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "y"}, {"x"}, {"w"}]>}, %arg1: tensor<4x2x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{"g", "z"}, {"y"}, {"x"}, {"w"}]>}) -> (tensor<1x4x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w"}>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh_group_4d, [{}, {"g"}, {"x"}, {"w"}]> : tensor<1x4x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh_group_4d, [{"g"}, {}, {"x"}, {"w"}]> : tensor<4x2x4x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g"}, {}, {}], unreduced={"w", "x"}>]>
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x"} %[[CONV]] out_sharding=<@mesh_group_4d, [{}, {"g"}, {}, {}], unreduced={"w"}> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[AR]] <@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w"}> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<1x4x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w", "x", "y"}>]>} : (tensor<1x4x4x4xf32>, tensor<4x2x4x4xf32>) -> tensor<1x4x1x1xf32>
  %1 = sdy.all_reduce {"y"} %0 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w", "x"}> : tensor<1x4x1x1xf32>
  %2 = sdy.all_reduce {"x"} %1 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w"}> : tensor<1x4x1x1xf32>
  return %2 : tensor<1x4x1x1xf32>
}

// CHECK-LABEL: func @conv_branched_all_reduce_chain_with_result_reshard
func.func @conv_branched_all_reduce_chain_with_result_reshard(%arg0: tensor<1x4x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "y"}, {"x"}, {"w"}]>}, %arg1: tensor<4x2x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{"g", "z"}, {"y"}, {"x"}, {"w"}]>}) -> (tensor<1x4x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "z"}, {}, {}]>}, tensor<1x4x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w"}>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh_group_4d, [{}, {"g"}, {"x"}, {"w"}]> : tensor<1x4x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh_group_4d, [{"g"}, {}, {"x"}, {"w"}]> : tensor<4x2x4x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g"}, {}, {}], unreduced={"w", "x"}>]>
  // CHECK-NEXT: %[[AR1:.*]] = sdy.all_reduce {"x"} %[[CONV]] out_sharding=<@mesh_group_4d, [{}, {"g"}, {}, {}], unreduced={"w"}> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[AR1]] <@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w"}> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: %[[AR2:.*]] = sdy.all_reduce {"w"} %[[AR1]] out_sharding=<@mesh_group_4d, [{}, {"g"}, {}, {}]> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[AR2]] <@mesh_group_4d, [{}, {"g", "z"}, {}, {}]> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: return %[[RESHARD2]], %[[RESHARD1]] : tensor<1x4x1x1xf32>, tensor<1x4x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w", "x", "y"}>]>} : (tensor<1x4x4x4xf32>, tensor<4x2x4x4xf32>) -> tensor<1x4x1x1xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w", "y"}> : tensor<1x4x1x1xf32>
  %2 = sdy.all_reduce {"w", "y"} %1 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}]> : tensor<1x4x1x1xf32>
  %3 = sdy.all_reduce {"y"} %1 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w"}> : tensor<1x4x1x1xf32>
  return %2, %3 : tensor<1x4x1x1xf32>, tensor<1x4x1x1xf32>
}

// CHECK-LABEL: func @conv_grouped_chained_all_reduce_two_remaining_steps_with_result_reshard
func.func @conv_grouped_chained_all_reduce_two_remaining_steps_with_result_reshard(%arg0: tensor<1x4x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "y"}, {"x"}, {"w"}]>}, %arg1: tensor<4x2x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{"g", "z"}, {"y"}, {"x"}, {"w"}]>}) -> (tensor<1x4x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "z"}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh_group_4d, [{}, {"g"}, {"x"}, {"w"}]> : tensor<1x4x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh_group_4d, [{"g"}, {}, {"x"}, {"w"}]> : tensor<4x2x4x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g"}, {}, {}], unreduced={"w", "x"}>]>
  // CHECK-NEXT: %[[AR1:.*]] = sdy.all_reduce {"w"} %[[CONV]] out_sharding=<@mesh_group_4d, [{}, {"g"}, {}, {}], unreduced={"x"}> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: %[[AR2:.*]] = sdy.all_reduce {"x"} %[[AR1]] out_sharding=<@mesh_group_4d, [{}, {"g"}, {}, {}]> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[AR2]] <@mesh_group_4d, [{}, {"g", "z"}, {}, {}]> : tensor<1x4x1x1xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<1x4x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"w", "x", "y"}>]>} : (tensor<1x4x4x4xf32>, tensor<4x2x4x4xf32>) -> tensor<1x4x1x1xf32>
  %1 = sdy.all_reduce {"w"} %0 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"x", "y"}> : tensor<1x4x1x1xf32>
  %2 = sdy.all_reduce {"y"} %1 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}], unreduced={"x"}> : tensor<1x4x1x1xf32>
  %3 = sdy.all_reduce {"x"} %2 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}, {}]> : tensor<1x4x1x1xf32>
  return %3 : tensor<1x4x1x1xf32>
}

// CHECK-LABEL: func @conv_mismatched_unreduced_max_remove_all_reduce
func.func @conv_mismatched_unreduced_max_remove_all_reduce(%arg0: tensor<1x1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {}], unreduced=max{"y"}>}, %arg1: tensor<1x1x6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}, {}]>}) -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}], unreduced=max{"y"}>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}, {}, {}], unreduced=max{"y"}> : tensor<1x1x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh, [{}, {}, {}, {}]> : tensor<1x1x6x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced=max{"y"}>]>
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[1, 1], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced=max{"y"}>]>} : (tensor<1x1x4x4xf32>, tensor<1x1x6x4xf32>) -> tensor<1x1x1x1xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh, [{}, {}, {}, {}], unreduced=max{"y"}> : tensor<1x1x1x1xf32>
  return %1 : tensor<1x1x1x1xf32>
}

// CHECK-LABEL: func @conv_grouped_mismatched_unreduced_max_partial_remove_with_result_reshard
func.func @conv_grouped_mismatched_unreduced_max_partial_remove_with_result_reshard(%arg0: tensor<1x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "y"}, {"x"}], unreduced=max{"w"}>}, %arg1: tensor<4x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{"g", "z"}, {"y"}, {"x"}]>}) -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_group_4d, [{}, {"g", "z"}, {}], unreduced=max{"w"}>}) {
  // CHECK-NEXT: %[[LHS:.*]] = sdy.reshard %arg0 <@mesh_group_4d, [{}, {"g"}, {"x"}], unreduced=max{"w"}> : tensor<1x4x4xf32>
  // CHECK-NEXT: %[[RHS:.*]] = sdy.reshard %arg1 <@mesh_group_4d, [{"g"}, {}, {"x"}]> : tensor<4x2x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS]], %[[RHS]])
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g"}, {}], unreduced=max{"w"}>]>
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x"} %[[CONV]] out_sharding=<@mesh_group_4d, [{}, {"g"}, {}], unreduced=max{"w"}> : tensor<1x4x1xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[AR]] <@mesh_group_4d, [{}, {"g", "z"}, {}], unreduced=max{"w"}> : tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<1x4x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_group_4d, [{}, {"g", "z"}, {}], unreduced=max{"w"}>]>} : (tensor<1x4x4xf32>, tensor<4x2x4xf32>) -> tensor<1x4x1xf32>
  %1 = sdy.all_reduce {"x", "y"} %0 out_sharding=<@mesh_group_4d, [{}, {"g", "z"}, {}], unreduced=max{"w"}> : tensor<1x4x1xf32>
  return %1 : tensor<1x4x1xf32>
}
