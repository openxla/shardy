// RUN: sdy_opt %s -sdy-convert-global-to-local -split-input-file -verify-diagnostics | FileCheck %s --check-prefixes=CHECK,PARTITION
// RUN: sdy_opt %s -sdy-convert-global-to-local="replica-count=8 partition-count=1" -split-input-file -verify-diagnostics | FileCheck %s --check-prefixes=CHECK,REPLICA

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>
sdy.mesh @mesh_2_2_2_2 = <["w"=2, "x"=2, "y"=2, "z"=2]>

// CHECK-LABEL: func @collective_permute_in_manual_computation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>})
func.func @collective_permute_in_manual_computation(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>}) {
  // CHECK: %[[RES:.*]] = "stablehlo.collective_permute"(%[[ARG0]]) <{
  // PARTITION-SAME:   channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
  // REPLICA-NOT:      channel_handle
  // CHECK-SAME{LITERAL}:   source_target_pairs = dense<[[0, 0], [1, 4], [2, 2], [3, 6], [4, 1], [5, 5], [6, 3], [7, 7]]> : tensor<8x2xi64>
  // CHECK-SAME: }> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg1: tensor<4x2xf32>) {
    %1 = sdy.collective_permute %arg1 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func @collective_permute_in_called_func_under_manual_sub_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(2)2}, {"y":(1)2}]>})
func.func @collective_permute_in_called_func_under_manual_sub_axis(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(2)2}, {"y":(1)2}]>}) {
  // CHECK: %[[CALL:.*]] = call @manual_sub_axis_callee(%[[ARG0]])
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_4, [{"x"}, {"y":(1)2}]>]
      out_shardings=[<@mesh_2_4, [{"y":(2)2}, {"y":(1)2}]>]
      manual_axes={"y":(1)2} (%arg1: tensor<4x2xf32>) {
    %1 = func.call @manual_sub_axis_callee(%arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{"y":(2)2}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func private @manual_sub_axis_callee
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(2)2}, {}]>})
func.func private @manual_sub_axis_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(2)2}, {}]>}) {
  // CHECK: %[[RES:.*]] = "stablehlo.collective_permute"(%[[ARG0]]) <{
  // PARTITION-SAME:   channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
  // REPLICA-NOT:      channel_handle
  // CHECK-SAME{LITERAL}:   source_target_pairs = dense<[[0, 0], [1, 4], [2, 2], [3, 6], [4, 1], [5, 5], [6, 3], [7, 7]]> : tensor<8x2xi64>
  // CHECK-SAME: }> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_4, [{"y":(2)2}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @collective_permute_in_nested_manual_computation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>})
func.func @collective_permute_in_nested_manual_computation(
  %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>})
  -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>}) {
  // CHECK: %[[RES:.*]] = "stablehlo.collective_permute"(%[[ARG0]]) <{
  // PARTITION-SAME:   channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>,
  // REPLICA-NOT:      channel_handle
  // CHECK-SAME{LITERAL}:   source_target_pairs = dense<[[0, 0], [1, 8], [2, 2], [3, 10], [4, 4], [5, 12], [6, 6], [7, 14], [8, 1], [9, 9], [10, 3], [11, 11], [12, 5], [13, 13], [14, 7], [15, 15]]> : tensor<16x2xi64>
  // CHECK-SAME: }> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>]
      out_shardings=[<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>]
      manual_axes={"x"} (%arg1: tensor<4x4xf32>) {
    %1 = sdy.manual_computation(%arg1)
        in_shardings=[<@mesh_2_2_2_2, [{"w"}, {"y"}]>]
        out_shardings=[<@mesh_2_2_2_2, [{"z"}, {"y"}]>]
        manual_axes={"y"} (%arg2: tensor<4x2xf32>) {
      %2 = sdy.collective_permute %arg2 out_sharding=<@mesh_2_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
      sdy.return %2 : tensor<4x2xf32>
    } : (tensor<4x4xf32>) -> tensor<4x4xf32>
    sdy.return %1 : tensor<4x4xf32>
  } : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func @collective_permute_in_multi_level_call
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>})
func.func @collective_permute_in_multi_level_call(
  %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>})
  -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>}) {
  // CHECK: %[[CALL:.*]] = call @multi_level_mid_callee(%[[ARG0]])
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>]
      out_shardings=[<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>]
      manual_axes={"x"} (%arg1: tensor<4x4xf32>) {
    %1 = func.call @multi_level_mid_callee(%arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2_2, [{"z"}, {"y"}]>]>} : (tensor<4x4xf32>) -> tensor<4x4xf32>
    sdy.return %1 : tensor<4x4xf32>
  } : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func @collective_permute_matching_multi_caller
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>})
func.func @collective_permute_matching_multi_caller(
  %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>})
  -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>}) {
  // CHECK: %[[CALL:.*]] = call @multi_level_leaf_callee(%[[ARG0]])
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2_2, [{"w"}, {"x", "y"}]>]
      out_shardings=[<@mesh_2_2_2_2, [{"z"}, {"x", "y"}]>]
      manual_axes={"y", "x"} (%arg1: tensor<4x2xf32>) {
    %1 = func.call @multi_level_leaf_callee(%arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func private @multi_level_mid_callee
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"y"}]>})
func.func private @multi_level_mid_callee(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {"y"}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {"y"}]>}) {
  // CHECK: %[[CALL:.*]] = call @multi_level_leaf_callee(%[[ARG0]])
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2_2, [{"w"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg1: tensor<4x2xf32>) {
    %1 = func.call @multi_level_leaf_callee(%arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func private @multi_level_leaf_callee
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {}]>})
func.func private @multi_level_leaf_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"w"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"z"}, {}]>}) {
  // CHECK: %[[RES:.*]] = "stablehlo.collective_permute"(%[[ARG0]]) <{
  // PARTITION-SAME:   channel_handle = #stablehlo.channel_handle<handle = 4, type = 1>,
  // REPLICA-NOT:      channel_handle
  // CHECK-SAME{LITERAL}:   source_target_pairs = dense<[[0, 0], [1, 8], [2, 2], [3, 10], [4, 4], [5, 12], [6, 6], [7, 14], [8, 1], [9, 9], [10, 3], [11, 11], [12, 5], [13, 13], [14, 7], [15, 15]]> : tensor<16x2xi64>
  // CHECK-SAME: }> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @shared_helper_without_collective_permute
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>},
// CHECK-SAME:  %[[ARG2:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"z"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
// CHECK-SAME:     tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>},
// CHECK-SAME:     tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"z"}]>})
func.func @shared_helper_without_collective_permute(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>},
  %arg2: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"z"}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"z"}]>}) {
  // CHECK: %[[C0:.*]] = call @pure_mid_helper(%[[ARG0]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @pure_mid_helper(%[[ARG1]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[C2:.*]] = call @pure_mid_helper(%[[ARG2]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[C0]], %[[C1]], %[[C2]] : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>
  %0 = func.call @pure_mid_helper(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %1 = sdy.manual_computation(%arg1)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      manual_axes={"y"} (%arg3: tensor<4x2xf32>) {
    %3 = func.call @pure_mid_helper(%arg3) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %3 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %2 = sdy.manual_computation(%arg2)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"z"}]>]
      out_shardings=[<@mesh_2_2_2, [{"x"}, {"z"}]>]
      manual_axes={"z"} (%arg4: tensor<4x2xf32>) {
    %4 = func.call @pure_mid_helper(%arg4) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %4 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %1, %2 : tensor<4x2xf32>, tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func private @pure_mid_helper
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
func.func private @pure_mid_helper(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>}) {
  // CHECK: %[[CALL:.*]] = call @pure_leaf_helper(%[[ARG0]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = func.call @pure_leaf_helper(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func private @pure_leaf_helper
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
func.func private @pure_leaf_helper(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>}) {
  // CHECK: %[[RES:.*]] = stablehlo.add %[[ARG0]], %[[ARG0]] {{.*}} : tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @collective_permute_in_mutual_recursion
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>})
func.func @collective_permute_in_mutual_recursion(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>}) {
  // CHECK: %[[CALL:.*]] = call @mutual_rec_a(%[[ARG0]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg1: tensor<4x2xf32>) {
    %1 = func.call @mutual_rec_a(%arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// Declared before @mutual_rec_a to cover cycle reachability regardless of module order.
// CHECK-LABEL: func private @mutual_rec_b
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>})
func.func private @mutual_rec_b(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  // CHECK: %[[CP:.*]] = "stablehlo.collective_permute"(%[[ARG0]]) <{
  // PARTITION-SAME:   channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>,
  // REPLICA-NOT:      channel_handle
  // CHECK-SAME{LITERAL}:   source_target_pairs = dense<[[0, 0], [1, 4], [2, 2], [3, 6], [4, 1], [5, 5], [6, 3], [7, 7]]> : tensor<8x2xi64>
  // CHECK-SAME: }> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[CALL:.*]] = call @mutual_rec_a(%[[ARG0]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.add %[[CP]], %[[CALL]] {{.*}} : tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  %1 = func.call @mutual_rec_a(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : tensor<4x2xf32>
  return %2 : tensor<4x2xf32>
}

// CHECK-LABEL: func private @mutual_rec_a
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>})
func.func private @mutual_rec_a(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  // CHECK: %[[CALL:.*]] = call @mutual_rec_b(%[[ARG0]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[CALL]] : tensor<2x2xf32>
  %0 = func.call @mutual_rec_b(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @collective_permute_in_manual_computation_with_unreduced_axes
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"x"}, {"w"}], unreduced={"z"}>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"y"}, {"w"}], unreduced={"x"}>})
func.func @collective_permute_in_manual_computation_with_unreduced_axes(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"x"}, {"w"}], unreduced={"z"}>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2_2, [{"y"}, {"w"}], unreduced={"x"}>}) {
  // CHECK: %[[RES:.*]] = "stablehlo.collective_permute"(%[[ARG0]]) <{
  // PARTITION-SAME:   channel_handle = #stablehlo.channel_handle<handle = 6, type = 1>,
  // REPLICA-NOT:      channel_handle
  // CHECK-SAME{LITERAL}:   source_target_pairs = dense<[[0, 0], [1, 4], [2, 1], [3, 5], [4, 2], [5, 6], [6, 3], [7, 7], [8, 8], [9, 12], [10, 9], [11, 13], [12, 10], [13, 14], [14, 11], [15, 15]]> : tensor<16x2xi64>
  // CHECK-SAME: }> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2_2, [{"x"}, {"w"}], unreduced={"z"}>]
      out_shardings=[<@mesh_2_2_2_2, [{"y"}, {"w"}], unreduced={"x"}>]
      manual_axes={"w"} (%arg1: tensor<4x2xf32>) {
    %1 = sdy.collective_permute %arg1 out_sharding=<@mesh_2_2_2_2, [{"y"}, {}], unreduced={"x"}> : tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

// CHECK-LABEL: func @pure_helper_only_module
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
// CHECK-SAME:     tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
func.func @pure_helper_only_module(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>}) {
  // CHECK: %[[C0:.*]] = call @pure_only_callee(%[[ARG0]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @pure_only_callee(%[[ARG1]]) {{.*}} : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // CHECK-NEXT: return %[[C0]], %[[C1]] : tensor<2x2xf32>, tensor<2x2xf32>
  %0 = func.call @pure_only_callee(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %1 = sdy.manual_computation(%arg1)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      manual_axes={"y"} (%arg2: tensor<4x2xf32>) {
    %2 = func.call @pure_only_callee(%arg2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %2 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %1 : tensor<4x2xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func private @pure_only_callee
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
func.func private @pure_only_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>}) {
  // CHECK: %[[RES:.*]] = stablehlo.add %[[ARG0]], %[[ARG0]] {{.*}} : tensor<2x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2xf32>
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @conflicting_manual_and_empty_callers(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>}) {
  %0 = func.call @conflicting_callee(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %1 = sdy.manual_computation(%arg1)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg2: tensor<4x2xf32>) {
    // expected-error @+1 {{'func.call' op calls @conflicting_callee with conflicting enclosing manual axes}}
    %2 = func.call @conflicting_callee(%arg2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %2 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %1 : tensor<4x2xf32>, tensor<4x4xf32>
}

func.func private @conflicting_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @conflicting_distinct_manual_callers(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>},
  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"z"}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"y"}, {"z"}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg2: tensor<4x2xf32>) {
    %1 = func.call @conflicting_callee(%arg2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %2 = sdy.manual_computation(%arg1)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"z"}]>]
      out_shardings=[<@mesh_2_2_2, [{"y"}, {"z"}]>]
      manual_axes={"z"} (%arg3: tensor<4x2xf32>) {
    // expected-error @+1 {{'func.call' op calls @conflicting_callee with conflicting enclosing manual axes}}
    %3 = func.call @conflicting_callee(%arg3) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"y"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %3 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %2 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func private @conflicting_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @conflicting_transitive_mid_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>},
  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>}) {
  %0 = func.call @transitive_mid_callee(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %1 = sdy.manual_computation(%arg1)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg2: tensor<4x2xf32>) {
    // expected-error @+1 {{'func.call' op calls @transitive_mid_callee with conflicting enclosing manual axes}}
    %2 = func.call @transitive_mid_callee(%arg2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %2 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %1 : tensor<4x2xf32>, tensor<4x4xf32>
}

func.func private @transitive_mid_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = func.call @transitive_leaf_callee(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func private @transitive_leaf_callee(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @conflicting_transitive_leaf_via_mids(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>},
  %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"z"}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"y"}, {"z"}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg2: tensor<4x2xf32>) {
    %1 = func.call @transitive_mid_y(%arg2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %2 = sdy.manual_computation(%arg1)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"z"}]>]
      out_shardings=[<@mesh_2_2_2, [{"y"}, {"z"}]>]
      manual_axes={"z"} (%arg3: tensor<4x2xf32>) {
    %3 = func.call @transitive_mid_z(%arg3) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"y"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %3 : tensor<4x2xf32>
  } : (tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0, %2 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func private @transitive_mid_y(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = func.call @transitive_shared_leaf(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func private @transitive_mid_z(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"y"}, {}]>}) {
  // expected-error @+1 {{'func.call' op calls @transitive_shared_leaf with conflicting enclosing manual axes}}
  %0 = func.call @transitive_shared_leaf(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"y"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func private @transitive_shared_leaf(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @conflicting_mutual_recursion(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = func.call @rec_conflict_a(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func private @rec_conflict_b(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xf32>
  // expected-error @+1 {{'func.call' op calls @rec_conflict_a with conflicting enclosing manual axes}}
  %1 = func.call @rec_conflict_a(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %2 = stablehlo.add %0, %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : tensor<4x2xf32>
  return %2 : tensor<4x2xf32>
}

func.func private @rec_conflict_a(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {}]>]
      manual_axes={"y"} (%arg1: tensor<4x2xf32>) {
    %1 = func.call @rec_conflict_b(%arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"z"}, {}]>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %1 : tensor<4x2xf32>
  } : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_4_2 = <["x"=2, "y"=4, "z"=2]>

func.func @unknown_manual_sub_axis() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"missing":(1)2} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4_2, [{"x"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{enclosing manual axis "missing" is not in output mesh}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_2_4_2, [{"z"}, {}]> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_2_4_2 = <["x"=2, "y"=4, "z"=2]>

func.func @manual_sub_axis_zero_pre_size() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(0)2} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4_2, [{"x"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{invalid enclosing manual sub-axis "y":(0)2 for output mesh}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_2_4_2, [{"z"}, {}]> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_2_4_2 = <["x"=2, "y"=4, "z"=2]>

func.func @manual_sub_axis_overflow_pre_size() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(4611686018427387904)4} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4_2, [{"x"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{invalid enclosing manual sub-axis "y":(4611686018427387904)4 for output mesh}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_2_4_2, [{"z"}, {}]> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_2_4_2 = <["x"=2, "y"=4, "z"=2]>

func.func @manual_sub_axis_not_dividing() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(2)4} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4_2, [{"x"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{invalid enclosing manual sub-axis "y":(2)4 for output mesh}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_2_4_2, [{"z"}, {}]> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_2_4_2 = <["x"=2, "y"=4, "z"=2]>

func.func @manual_sub_axis_full_size() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(1)4} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4_2, [{"x"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{invalid enclosing manual sub-axis "y":(1)4 for output mesh}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_2_4_2, [{"z"}, {}]> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_6_2 = <["y"=6, "z"=2]>

func.func @manual_sub_axis_non_coexisting() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(3)2} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_2, [{"y":(1)2}, {}]>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{enclosing manual axis "y":(3)2 cannot coexist with sharding or manual axes}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_6_2, [{"z"}, {}]> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_6_2 = <["y"=6, "z"=2]>

func.func @manual_sub_axis_non_coexisting_via_call() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(1)3} () {
    func.call @non_coexisting_callee() : () -> ()
    sdy.return
  } : () -> ()
  return
}

func.func private @non_coexisting_callee() {
  %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_2, [{"y":(1)2}, {}]>]>} dense<0.0> : tensor<4x4xf32>
  // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
  // expected-error @+1 {{enclosing manual axis "y":(1)3 cannot coexist with sharding or manual axes}}
  %0 = sdy.collective_permute %c out_sharding=<@mesh_6_2, [{"z"}, {}]> : tensor<4x4xf32>
  return
}

// -----

sdy.mesh @mesh_6_2 = <["y"=6, "z"=2]>

func.func @manual_sub_axis_non_coexisting_with_unreduced() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(3)2} () {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_2, [{}, {}], unreduced={"y":(1)2}>]>} dense<0.0> : tensor<4x4xf32>
    // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
    // expected-error @+1 {{enclosing manual axis "y":(3)2 cannot coexist with sharding or manual axes}}
    %0 = sdy.collective_permute %c out_sharding=<@mesh_6_2, [{}, {}], unreduced={"z"}> : tensor<4x4xf32>
    sdy.return
  } : () -> ()
  return
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @manual_full_axis_overlaps_callee_in_sharding() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y"} () {
    func.call @overlap_in_sharding_callee() : () -> ()
    sdy.return
  } : () -> ()
  return
}

func.func private @overlap_in_sharding_callee() {
  %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"y"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
  // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
  // expected-error @+1 {{enclosing manual axis "y" overlaps sharding axis}}
  %0 = sdy.collective_permute %c out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x4xf32>
  return
}

// -----

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

func.func @manual_full_axis_overlaps_callee_out_sharding() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y"} () {
    func.call @overlap_out_sharding_callee() : () -> ()
    sdy.return
  } : () -> ()
  return
}

func.func private @overlap_out_sharding_callee() {
  %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2_2, [{"x"}, {}]>]>} dense<0.0> : tensor<4x4xf32>
  // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
  // expected-error @+1 {{enclosing manual axis "y" overlaps sharding axis}}
  %0 = sdy.collective_permute %c out_sharding=<@mesh_2_2_2, [{"y"}, {}]> : tensor<4x4xf32>
  return
}

// -----

sdy.mesh @mesh_8_2 = <["y"=8, "z"=2]>

func.func @manual_sub_axis_overlaps_divisible_callee_sharding() {
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"y":(1)4} () {
    func.call @overlap_sub_axis_callee() : () -> ()
    sdy.return
  } : () -> ()
  return
}

func.func private @overlap_sub_axis_callee() {
  %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_8_2, [{"y":(1)2}, {}]>]>} dense<0.0> : tensor<4x4xf32>
  // expected-error @+2 {{failed to legalize operation 'sdy.collective_permute'}}
  // expected-error @+1 {{enclosing manual axis "y":(1)4 overlaps sharding axis}}
  %0 = sdy.collective_permute %c out_sharding=<@mesh_8_2, [{"z"}, {}]> : tensor<4x4xf32>
  return
}
