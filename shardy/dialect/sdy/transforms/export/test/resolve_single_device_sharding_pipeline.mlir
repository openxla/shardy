// RUN: sdy_opt -split-input-file %s -sdy-sharding-constraint-to-reshard -sdy-insert-explicit-reshards='enable-full-version=true' -sdy-reshard-to-collectives -sdy-pad-for-divisibility -sdy-resolve-single-device-sharding='partition-count=2' -sdy-convert-global-to-local='partition-count=2' | FileCheck %s

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

// CHECK-LABEL: func @e2e_while_tiled_to_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @e2e_while_tiled_to_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[INIT_AG:.*]] = "stablehlo.all_gather"(%[[ARG0]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[WHILE:.*]] = stablehlo.while(%[[ITER:.*]] = %[[INIT_AG]]) : tensor<8x16xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<true> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Step(%[[ITER]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[Z]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR:.*]] = "stablehlo.all_reduce"(%[[IF]]) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT:   ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:     %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT:   }) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[AR]] : tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[OUT_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[OUT_OFFS:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[OUT_OFF1:.*]] = stablehlo.dynamic_slice %[[OUT_OFFS]], %[[OUT_PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OUT_OFF:.*]] = stablehlo.reshape %[[OUT_OFF1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OUT_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[WHILE]], %[[OUT_OFF]], %[[OUT_ZERO]], sizes = [4, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[OUT_SLICE]] : tensor<4x16xf32>
  %0 = stablehlo.while(%iter = %arg0) : tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>}
  cond {
    %c = stablehlo.constant dense<true> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %1 = stablehlo.custom_call @Step(%iter) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    stablehlo.return %1 : tensor<8x16xf32>
  }
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_if_tiled_and_cross_single_device
// CHECK-SAME: (%[[PRED:.*]]: tensor<i1>,
// CHECK-SAME:  %[[ARG0:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @e2e_if_tiled_and_cross_single_device(
    %pred: tensor<i1>,
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[FALSE_AG:.*]] = "stablehlo.all_gather"(%[[ARG0]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[IF:.*]] = "stablehlo.if"(%[[PRED]]) ({
  // CHECK-NEXT:   %[[TRUE_AG:.*]] = "stablehlo.all_gather"(%[[ARG0]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 4, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[GUARD:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @TrueOp(%[[TRUE_AG]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[Z]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR:.*]] = "stablehlo.all_reduce"(%[[GUARD]]) <{channel_handle = #stablehlo.channel_handle<handle = 5, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT:   ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:     %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT:   }) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[AR]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return %[[FALSE_AG]] : tensor<8x16xf32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[BARRIER:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} %[[IF]] : tensor<8x16xf32>
  // CHECK-NEXT: %[[OUT_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[OUT_OFFS:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[OUT_OFF1:.*]] = stablehlo.dynamic_slice %[[OUT_OFFS]], %[[OUT_PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OUT_OFF:.*]] = stablehlo.reshape %[[OUT_OFF1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OUT_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[BARRIER]], %[[OUT_OFF]], %[[OUT_ZERO]], sizes = [4, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[OUT_SLICE]] : tensor<4x16xf32>
  %0 = "stablehlo.if"(%pred) ({
    %1 = stablehlo.custom_call @TrueOp(%arg0) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    stablehlo.return %1 : tensor<8x16xf32>
  }, {
    stablehlo.return %arg0 : tensor<8x16xf32>
  }) {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>} : (tensor<i1>) -> tensor<8x16xf32>
  %2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } %0 : tensor<8x16xf32>
  return %2 : tensor<8x16xf32>
}

// CHECK-LABEL: func private @e2e_tiled_callee
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func private @e2e_tiled_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[NEG:.*]] = stablehlo.negate %[[ARG0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x16xf32>
  // CHECK-NEXT: return %[[NEG]] : tensor<4x16xf32>
  %0 = stablehlo.negate %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>
  } : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_call_and_return_tiled_and_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @e2e_call_and_return_tiled_and_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[IN_AG:.*]] = "stablehlo.all_gather"(%[[ARG0]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 6, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[BARRIER:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} %[[IN_AG]] : tensor<8x16xf32>
  // CHECK-NEXT: %[[CALL_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[CALL_OFFS:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[CALL_OFF1:.*]] = stablehlo.dynamic_slice %[[CALL_OFFS]], %[[CALL_PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[CALL_OFF:.*]] = stablehlo.reshape %[[CALL_OFF1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[CALL_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[CALL_SLICE:.*]] = stablehlo.dynamic_slice %[[BARRIER]], %[[CALL_OFF]], %[[CALL_ZERO]], sizes = [4, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[CALL:.*]] = call @e2e_tiled_callee(%[[CALL_SLICE]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<4x16xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[OUT_AG:.*]] = "stablehlo.all_gather"(%[[CALL]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 7, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[RET_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[RET_OFFS:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[RET_OFF1:.*]] = stablehlo.dynamic_slice %[[RET_OFFS]], %[[RET_PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RET_OFF:.*]] = stablehlo.reshape %[[RET_OFF1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RET_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RET_SLICE:.*]] = stablehlo.dynamic_slice %[[OUT_AG]], %[[RET_OFF]], %[[RET_ZERO]], sizes = [4, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[RET_SLICE]] : tensor<4x16xf32>
  %0 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } %arg0 : tensor<8x16xf32>
  %1 = func.call @e2e_tiled_callee(%0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %1 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_unannotated_arg_to_single_device_op
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32>) -> tensor<8x16xf32> {
func.func @e2e_unannotated_arg_to_single_device_op(%arg0: tensor<8x16xf32>) -> tensor<8x16xf32> {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:   %[[NEG:.*]] = stablehlo.negate %[[ARG0]] : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[NEG]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[Z]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[IF]]) <{channel_handle = #stablehlo.channel_handle<handle = 8, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<8x16xf32>
  %0 = stablehlo.negate %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_unannotated_arg_to_single_device_to_unreduced
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32>)
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) {
func.func @e2e_unannotated_arg_to_single_device_to_unreduced(
    %arg0: tensor<8x16xf32>)
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[MASK:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[MASK]], %[[Z]], %[[ARG0]] : tensor<i1>, tensor<8x16xf32>
  // CHECK-NEXT: return %[[SEL]] : tensor<8x16xf32>
  %0 = sdy.sharding_constraint %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_unannotated_arg_to_single_device_barrier
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32>)
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @e2e_unannotated_arg_to_single_device_barrier(
    %arg0: tensor<8x16xf32>)
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[BARRIER:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} %[[ARG0]] : tensor<8x16xf32>
  // CHECK-NEXT: return %[[BARRIER]] : tensor<8x16xf32>
  %0 = sdy.sharding_constraint %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %1 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } %0 : tensor<8x16xf32>
  return %1 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_while_indivisible_tiled_and_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<5x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @e2e_while_indivisible_tiled_and_single_device(
    %arg0: tensor<6x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<5x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[INIT_AG:.*]] = "stablehlo.all_gather"(%[[ARG1]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 9, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[IN_SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:3, 0:16] : (tensor<3x16xf32>) -> tensor<3x16xf32>
  // CHECK-NEXT: %[[WHILE:.*]]:2 = stablehlo.while(%[[ITER0:.*]] = %[[IN_SLICE]], %[[ITER1:.*]] = %[[INIT_AG]]) : tensor<3x16xf32>, tensor<8x16xf32>
  // CHECK-SAME: attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<true> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[ABS:.*]] = stablehlo.abs %[[ITER0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<3x16xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Step(%[[ITER1]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[Z]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR:.*]] = "stablehlo.all_reduce"(%[[IF]]) <{channel_handle = #stablehlo.channel_handle<handle = 10, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT:   ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:     %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT:   }) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ABS]], %[[AR]] : tensor<3x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[OUT0_AG:.*]] = "stablehlo.all_gather"(%[[WHILE]]#0) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 11, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<3x16xf32>) -> tensor<6x16xf32>
  // CHECK-NEXT: %[[OUT0_SLICE:.*]] = stablehlo.slice %[[OUT0_AG]] [0:5, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x16xf32>) -> tensor<5x16xf32>
  // CHECK-NEXT: %[[OUT1_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[OUT1_OFFS:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[OUT1_OFF1:.*]] = stablehlo.dynamic_slice %[[OUT1_OFFS]], %[[OUT1_PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OUT1_OFF:.*]] = stablehlo.reshape %[[OUT1_OFF1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OUT1_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[OUT1_SLICE:.*]] = stablehlo.dynamic_slice %[[WHILE]]#1, %[[OUT1_OFF]], %[[OUT1_ZERO]], sizes = [4, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[OUT0_SLICE]], %[[OUT1_SLICE]] : tensor<5x16xf32>, tensor<4x16xf32>
  %sliced = stablehlo.slice %arg0 [0:5, 0:16] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>
  } : (tensor<6x16xf32>) -> tensor<5x16xf32>
  %0:2 = stablehlo.while(%iter0 = %sliced, %iter1 = %arg1) : tensor<5x16xf32>, tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>, #sdy.sharding<@single_dev_0, []>]>}
  cond {
    %c = stablehlo.constant dense<true> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %next0 = stablehlo.abs %iter0 {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>
    } : tensor<5x16xf32>
    %next1 = stablehlo.custom_call @Step(%iter1) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    stablehlo.return %next0, %next1 : tensor<5x16xf32>, tensor<8x16xf32>
  }
  return %0#0, %0#1 : tensor<5x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_case_mixed_single_device_and_tiled
// CHECK-SAME: (%[[IDX:.*]]: tensor<i32>,
// CHECK-SAME:  %[[ARG0:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
// CHECK-SAME:     tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @e2e_case_mixed_single_device_and_tiled(
    %idx: tensor<i32>,
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[B1_AG:.*]] = "stablehlo.all_gather"(%[[ARG0]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 12, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[CASE:.*]]:2 = "stablehlo.case"(%[[IDX]]) ({
  // CHECK-NEXT:   %[[B0_AG:.*]] = "stablehlo.all_gather"(%[[ARG0]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 13, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C1:.*]] = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK-NEXT:   %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C1]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[GUARD:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Branch0(%[[B0_AG]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[Z]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR:.*]] = "stablehlo.all_reduce"(%[[GUARD]]) <{channel_handle = #stablehlo.channel_handle<handle = 14, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT:   ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:     %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT:   }) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[ABS:.*]] = stablehlo.abs %[[ARG0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[AR]], %[[ABS]] : tensor<8x16xf32>, tensor<4x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[NEG:.*]] = stablehlo.negate %[[ARG0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[B1_AG]], %[[NEG]] : tensor<8x16xf32>, tensor<4x16xf32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{"x"}, {}]>]>} : (tensor<i32>) -> (tensor<8x16xf32>, tensor<4x16xf32>)
  // CHECK-NEXT: %[[OUT_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[OUT_OFFS:.*]] = stablehlo.constant dense<[0, 4]> : tensor<2xi32>
  // CHECK-NEXT: %[[OUT_OFF1:.*]] = stablehlo.dynamic_slice %[[OUT_OFFS]], %[[OUT_PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OUT_OFF:.*]] = stablehlo.reshape %[[OUT_OFF1]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OUT_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[CASE]]#0, %[[OUT_OFF]], %[[OUT_ZERO]], sizes = [4, 16] : (tensor<8x16xf32>, tensor<i32>, tensor<i32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[OUT_SLICE]], %[[CASE]]#1 : tensor<4x16xf32>, tensor<4x16xf32>
  %0:2 = "stablehlo.case"(%idx) ({
    %1 = stablehlo.custom_call @Branch0(%arg0) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %a0 = stablehlo.abs %arg0 {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>
    } : tensor<8x16xf32>
    stablehlo.return %1, %a0 : tensor<8x16xf32>, tensor<8x16xf32>
  }, {
    %n1 = stablehlo.negate %arg0 {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>
    } : tensor<8x16xf32>
    stablehlo.return %arg0, %n1 : tensor<8x16xf32>, tensor<8x16xf32>
  }) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>, #sdy.sharding<@mesh, [{"x"}, {}]>]>
  } : (tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  return %0#0, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_while_single_device_in_cond
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @e2e_while_single_device_in_cond(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[WHILE:.*]] = stablehlo.while(%[[ITER:.*]] = %[[ARG0]]) : tensor<4x16xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND_AG:.*]] = "stablehlo.all_gather"(%[[ITER]]) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 15, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> : (tensor<4x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:     %[[COND_RES:.*]] = stablehlo.custom_call @CheckCond(%[[COND_AG]]) : (tensor<8x16xf32>) -> tensor<i1>
  // CHECK-NEXT:     stablehlo.return %[[COND_RES]] : tensor<i1>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[FALSE:.*]] = stablehlo.constant dense<false> : tensor<i1>
  // CHECK-NEXT:     stablehlo.return %[[FALSE]] : tensor<i1>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<i1>
  // CHECK-NEXT:   %[[AR:.*]] = "stablehlo.all_reduce"(%[[IF]]) <{channel_handle = #stablehlo.channel_handle<handle = 16, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT:   ^bb0(%[[A:.*]]: tensor<i1>, %[[B:.*]]: tensor<i1>):
  // CHECK-NEXT:     %[[OR:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<i1>
  // CHECK-NEXT:     stablehlo.return %[[OR]] : tensor<i1>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[AR]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[NEG:.*]] = stablehlo.negate %[[ITER]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[NEG]] : tensor<4x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: return %[[WHILE]] : tensor<4x16xf32>
  %0 = stablehlo.while(%iter = %arg0) : tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>}
  cond {
    %c = stablehlo.custom_call @CheckCond(%iter) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %neg = stablehlo.negate %iter {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>
    } : tensor<8x16xf32>
    stablehlo.return %neg : tensor<8x16xf32>
  }
  return %0 : tensor<8x16xf32>
}

func.func private @e2e_void_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  return
}

func.func private @e2e_token_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %tok: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  return %arg0, %tok : tensor<8x16xf32>, !stablehlo.token
}

// CHECK-LABEL: func @e2e_token_and_zero_result_call_boundary
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[TOK:.*]]: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @e2e_token_and_zero_result_call_boundary(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %tok: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: call @e2e_void_callee(%[[ARG0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : (tensor<8x16xf32>) -> ()
  // CHECK-NEXT: %[[BAR:.*]]:2 = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, []>]>} %[[ARG0]], %[[TOK]] : tensor<8x16xf32>, !stablehlo.token
  // CHECK-NEXT: %[[CALL:.*]]:2 = call @e2e_token_callee(%[[BAR]]#0, %[[BAR]]#1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, []>]>} : (tensor<8x16xf32>, !stablehlo.token) -> (tensor<8x16xf32>, !stablehlo.token)
  // CHECK-NEXT: return %[[CALL]]#0, %[[CALL]]#1 : tensor<8x16xf32>, !stablehlo.token
  func.call @e2e_void_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>) -> ()
  %bar:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>]>
  } %arg0, %tok : tensor<8x16xf32>, !stablehlo.token
  %call:2 = func.call @e2e_token_callee(%bar#0, %bar#1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}]>, #sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>, !stablehlo.token) -> (tensor<8x16xf32>, !stablehlo.token)
  return %call#0, %call#1 : tensor<8x16xf32>, !stablehlo.token
}

// CHECK-LABEL: func @e2e_manual_computation_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @e2e_manual_computation_single_device(
    %arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:   %[[MC:.*]] = stablehlo.custom_call @McOp(%[[ARG0]]) : (tensor<f32>) -> tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[MC]] : tensor<f32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[Z]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<f32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[IF]]) <{channel_handle = #stablehlo.channel_handle<handle = 17, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<f32>) -> tensor<f32>
  // CHECK-NEXT: return %[[AR]] : tensor<f32>
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@single_dev_0, []>]
      out_shardings=[<@single_dev_0, []>]
      manual_axes={} (%arg1: tensor<f32>) {
    %1 = stablehlo.custom_call @McOp(%arg1) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<f32>) -> tensor<f32>
    sdy.return %1 : tensor<f32>
  } : (tensor<f32>) -> tensor<f32>
  return %0 : tensor<f32>
}

// -----

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

func.func private @e2e_unannotated_callee(
    %arg0: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %0 = stablehlo.custom_call @SideEffect(%arg0) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @e2e_unannotated_single_device_call_and_token_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[TOK:.*]]: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @e2e_unannotated_single_device_call_and_token_reshard(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %tok: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:   %[[CALL:.*]] = func.call @e2e_unannotated_callee(%[[ARG0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[CALL]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[Z]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[IF]]) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "x">]>, use_global_device_ids}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[SUM:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[SUM]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[SEND:.*]] = "stablehlo.send"(%[[AR]], %[[TOK]]) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>, is_host_transfer = true}> {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>]>} : (tensor<8x16xf32>, !stablehlo.token) -> !stablehlo.token
  // CHECK-NEXT: return %[[AR]], %[[SEND]] : tensor<8x16xf32>, !stablehlo.token
  %call = func.call @e2e_unannotated_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %send = "stablehlo.send"(%call, %tok) <{
    channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
    is_host_transfer = true
  }> {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>, !stablehlo.token) -> !stablehlo.token
  %tok_sd1 = sdy.sharding_constraint %send <@single_dev_1, []> : !stablehlo.token
  return %call, %tok_sd1 : tensor<8x16xf32>, !stablehlo.token
}
