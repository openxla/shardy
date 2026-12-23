// RUN: sdy_opt %s -split-input-file -sdy-add-data-flow-edges -sdy-flatten-call-graph -symbol-dce -sdy-add-func-data-flow-edges -sdy-propagate-sharding-to-func-data-flow-edges -sdy-apply-sharding-constraints="debug-sharding-origins=true debug-propagation-edge-sharding=true" -sdy-user-priority-propagate="debug-sharding-origins=true debug-propagation-edge-sharding=true" -sdy-sink-func-data-flow-edges -sdy-propagate-to-func-results -sdy-sink-data-flow-edges="sink-debug-sharding-origins=true sink-debug-propagation-edge-sharding=true" -sdy-close-shardings -sdy-unflatten-call-graph -symbol-dce 2>&1 | FileCheck %s

sdy.mesh @mesh = <["a"=2, "b"=2]>

// End-to-end check covering `PropagateShardingToFuncDataFlowEdgesPass`,
// `seedFuncDataFlowEdgeOrigins`, `ApplyShardingConstraintsPass`,
// `UserPriorityPropagationPass`, and post-close `UnflattenCallGraphPass` with
// both `debug-sharding-origins` and `debug-propagation-edge-sharding` enabled.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func @main(
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.propagation_edges = {{.*}}, sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>, sdy.sharding_origins = {a = "input: 0"}},
// CHECK-SAME:        tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>, sdy.sharding_origins = {b = "constraint_0"}}) {
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0:2 = call @callee(%arg0, %arg1) : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>)
  return %0#0, %0#1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func private @callee(
func.func private @callee(%arg0: tensor<8x8xf32>, %arg1: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[SUB:.*]] = stablehlo.subtract %arg0, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0"}]}
  // CHECK-NEXT: %[[SC:.*]] = sdy.sharding_constraint %arg0 <@mesh, [{}, {"b"}]>
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %[[SC]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]}
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<8x8xf32>
  %1 = sdy.sharding_constraint %arg0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  %2 = stablehlo.abs %1 : tensor<8x8xf32>
  return %0, %2 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=4, "b"=2]>

// End-to-end check for an outlined `func.call` inside a `sdy.manual_computation`
// whose sub-axis `manual_axes` splits a full axis in `in_shardings`: residual
// sub-axis `"a":(2)2` preserves its `mc_0_input: 0` origin through
// `PropagateShardingToFuncDataFlowEdgesPass` and propagation with no warnings.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> tensor<8x8xf32> {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{"a"}, {"b"}]>]
      out_shardings=[<@mesh, [{"a":(1)2, ?}, {?}]>]
      manual_axes={"a":(1)2} (%local: tensor<4x8xf32>) {
    %c = func.call @callee_subaxis(%local) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    sdy.return %c : tensor<4x8xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @callee_subaxis(
func.func private @callee_subaxis(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a":(2)2}, {"b"}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{"a:(2)2" = "mc_0_input: 0", b = "mc_0_input: 0"}]}
  %0 = stablehlo.abs %arg0 : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
