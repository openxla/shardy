// RUN: sdy_opt %s -split-input-file -sdy-add-data-flow-edges -sdy-apply-sharding-constraints=debug-sharding-origins=true -sdy-aggressive-propagate=debug-sharding-origins=true -sdy-sink-data-flow-edges="sink-debug-sharding-origins=true" -sdy-sink-func-data-flow-edges 2>&1 | FileCheck %s

sdy.mesh @mesh = <["a"=2, "b"=2]>

// Explicitly annotated callee argument preserves its origin past its
// pre-sharded `sdy.func_data_flow_edge` wrapper, even when the caller passes a
// value with a disjoint sharding axis.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> tensor<8x8xf32> {
  %0 = call @annotated_callee(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @annotated_callee
func.func private @annotated_callee(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0"}]}
  %e = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  %0 = stablehlo.abs %e : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Pre-sharded `sdy.func_data_flow_edge` ops across chained calls
// (`@main -> @mid -> @leaf`) and constraint-backed producer to consumer
// (`@producer -> @main -> @consumer`) preserve sharding origins.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main(
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>, sdy.sharding_origins = {a = "input: 0"}},
// CHECK-SAME:        tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>, sdy.sharding_origins = {b = "constraint_0"}}) {
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
    %arg1: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = call @mid(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e0 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  %1 = call @producer(%arg1) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e1 = sdy.func_data_flow_edge %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  %2 = call @consumer(%e1) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e2 = sdy.func_data_flow_edge %2 : tensor<8x8xf32>
  return %e0, %e2 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @mid
func.func private @mid(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %e0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  %0 = call @leaf(%e0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %e1 : tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @leaf
func.func private @leaf(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0"}]}
  %e0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  %0 = stablehlo.abs %e0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @producer
func.func private @producer(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %e0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %0 = sdy.sharding_constraint %e0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @consumer
func.func private @consumer(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[NEG:.*]] = stablehlo.negate %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]}
  %e0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  %0 = stablehlo.negate %e0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Pre-sharded `sdy.func_data_flow_edge` fed to both an unconstrained op and a
// `sdy.sharding_constraint` / `sdy.manual_computation` retains its caller
// origin rather than being misattributed to the constraint or manual comp.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %0:3 = call @callee_mixed_uses(%arg0, %arg1) : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>)
  %e0 = sdy.func_data_flow_edge %0#0 : tensor<8x8xf32>
  %e1 = sdy.func_data_flow_edge %0#1 : tensor<8x8xf32>
  %e2 = sdy.func_data_flow_edge %0#2 : tensor<8x8xf32>
  return %e0, %e1, %e2 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @callee_mixed_uses
func.func private @callee_mixed_uses(
    %arg0: tensor<8x8xf32>, %arg1: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[SUB:.*]] = stablehlo.subtract %arg0, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0"}]}
  %e0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  %e1 = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  %sub = stablehlo.subtract %e0, %e1 : tensor<8x8xf32>
  %c = sdy.sharding_constraint %e0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  %abs = stablehlo.abs %c : tensor<8x8xf32>
  %mc = sdy.manual_computation(%e0)
      in_shardings=[<@mesh, [{}, {"b"}]>]
      out_shardings=[<@mesh, [{}, {"b"}]>]
      manual_axes={"b"} (%local: tensor<8x4xf32>) {
    sdy.return %local : tensor<8x4xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %sub, %abs, %mc : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=4, "b"=2]>

// Sub-axis residual sharding from a `ManualComputationOp` with sub-axis
// `manual_axes` resolves against the full-axis `in_shardings` origin, while a
// distinct axis annotated on the callee argument keeps its own `input: 0`
// origin (verifying `findAxisOriginSharding` checks axis containment rather
// than returning an unrelated map entry).
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> tensor<8x8xf32> {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{"a"}, {}]>]
      out_shardings=[<@mesh, [{"a":(1)2, ?}, {?}]>]
      manual_axes={"a":(1)2} (%local: tensor<4x8xf32>) {
    %c = func.call @callee_subaxis(%local) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %e = sdy.func_data_flow_edge %c : tensor<4x8xf32>
    sdy.return %e : tensor<4x8xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @callee_subaxis
func.func private @callee_subaxis(
    %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b"}]>})
    -> tensor<4x8xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a":(2)2, ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{"a:(2)2" = "mc_0_input: 0", b = "input: 0"}]}
  %e = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a":(2)2}, {"b"}]>]>} : tensor<4x8xf32>
  %0 = stablehlo.abs %e : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2]>

// Nested `SymbolTable` ops with colliding bare function names do not confuse
// `seedFuncDataFlowEdgeOrigins` or cause out-of-bounds operand accesses even
// when top-level functions also contain pre-sharded `sdy.func_data_flow_edge`
// ops.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main
func.func @main(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> tensor<8xf32> {
  call @foo() {ref = @nested::@foo} : () -> ()
  %0 = call @callee_live(%arg0) : (tensor<8xf32>) -> tensor<8xf32>
  %e = sdy.func_data_flow_edge %0 : tensor<8xf32>
  return %e : tensor<8xf32>
}

func.func private @foo() {
  return
}

// CHECK-LABEL: func.func private @callee_live
func.func private @callee_live(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0"}]}
  %e = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : tensor<8xf32>
  %0 = stablehlo.abs %e : tensor<8xf32>
  return %0 : tensor<8xf32>
}

// CHECK-LABEL: module @nested
module @nested {
  sdy.mesh @mesh = <["a"=2]>
  // CHECK-LABEL: func.func private @foo(%arg0:
  func.func private @foo(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Pass-through callee returning a pre-sharded `sdy.func_data_flow_edge`
// propagates its origin across `func.return` into a pre-sharded call-result
// edge via the worklist (exercising `shardedEdgeValues.contains(src)` in the
// `CallOp` branch).
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main(
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>, sdy.sharding_origins = {a = "input: 0"}}) {
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[CALL:.*]] = call @passthrough(%arg0)
  // CHECK-NEXT: %[[ABS:.*]] = stablehlo.abs %[[CALL]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0"}]}
  %0 = call @passthrough(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e = sdy.func_data_flow_edge %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  %1 = stablehlo.abs %e : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func.func private @passthrough
func.func private @passthrough(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %e = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %e : tensor<8x8xf32>
}
