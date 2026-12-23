// RUN: sdy_opt %s -split-input-file -sdy-propagate-sharding-to-func-data-flow-edges | FileCheck %s

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Copies closed, replicated, partially open, and prioritized shardings verbatim
// from a unique caller onto unsharded callee argument edges.
// CHECK-LABEL: func private @callee
func.func private @callee(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<8x8xf32>,
    %arg2: tensor<8x8xf32>,
    %arg3: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E2:.*]] = sdy.func_data_flow_edge %arg2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {?}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E3:.*]] = sdy.func_data_flow_edge %arg3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}p1, {}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %3 = sdy.func_data_flow_edge %arg3 : tensor<8x8xf32>
  %4 = stablehlo.add %0, %1 : tensor<8x8xf32>
  %5 = stablehlo.add %2, %3 : tensor<8x8xf32>
  %6 = stablehlo.add %4, %5 : tensor<8x8xf32>
  return %6 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg2: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {?}]>},
    %arg3: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}p1, {}]>})
    -> tensor<8x8xf32> {
  %0 = call @callee(%arg0, %arg1, %arg2, %arg3) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>
sdy.mesh @maximal_mesh = <[], device_ids=[0]>

// Skips fully open placeholders, single-device shardings, and rank-0
// multi-result placeholders, while still propagating valid sibling arguments.
// CHECK-LABEL: func private @callee
func.func private @callee(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<8x8xf32>,
    %arg2: tensor<8x8xf32>,
    %arg3: tensor<f32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  // CHECK-NEXT: %[[E2:.*]] = sdy.func_data_flow_edge %arg2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E3:.*]] = sdy.func_data_flow_edge %arg3 : tensor<f32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %3 = sdy.func_data_flow_edge %arg3 : tensor<f32>
  %4 = stablehlo.add %0, %1 : tensor<8x8xf32>
  %5 = stablehlo.add %4, %2 : tensor<8x8xf32>
  return %5 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@maximal_mesh, []>})
    -> tensor<8x8xf32> {
  %0:2 = stablehlo.custom_call @multi_out(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, []>]>} : (tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<f32>)
  %1 = call @callee(%arg0, %arg1, %0#0, %0#1) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %1 : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Does not overwrite existing non-placeholder shardings on callee args, call
// results, or the edges themselves.
// CHECK-LABEL: func private @callee
func.func private @callee(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %arg1: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  %2 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %3 = stablehlo.negate %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  return %2, %3 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[CALL:.*]]:2 = call @callee(%arg0, %arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>, <@mesh, [{?}, {?}]>]>}
  // CHECK-NEXT: %[[R0:.*]] = sdy.func_data_flow_edge %[[CALL]]#0 : tensor<8x8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.func_data_flow_edge %[[CALL]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  %0:2 = call @callee(%arg0, %arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>, <@mesh, [{?}, {?}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>)
  %1 = sdy.func_data_flow_edge %0#0 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %0#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  return %1, %2 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skips uncalled functions and functions with any non-CallOp symbol user.
// CHECK-LABEL: func private @dead
func.func private @dead(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @indirect
func.func private @indirect(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  %fn = func.constant @indirect : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %0 = call @indirect(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  %2 = call_indirect %fn(%1) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skips functions referenced by a `func.call` to a different callee via a
// discardable attribute (which may have fewer operands than `funcOp`).
// CHECK-LABEL: func private @other
func.func private @other() -> tensor<8x8xf32> {
  %0 = stablehlo.constant dense<0.0> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @attr_ref_callee
func.func private @attr_ref_callee(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  %0 = call @other() {ref = @attr_ref_callee} : () -> tensor<8x8xf32>
  %1 = call @attr_ref_callee(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %1 : tensor<8x8xf32>
  %3 = stablehlo.add %0, %2 : tensor<8x8xf32>
  return %3 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skips non-entry block arguments of an `arg_attrs`-bearing multi-block
// function (both in-bounds and out-of-bounds indices relative to
// `funcOp.getNumArguments()`), while still propagating onto entry block
// arguments.
// CHECK-LABEL: func private @multi_block
func.func private @multi_block(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK: ^bb1(%[[B0:.*]]: tensor<8xf32>, %[[B1:.*]]: tensor<8x8xf32>):
  // CHECK-NEXT: %[[EB0:.*]] = sdy.func_data_flow_edge %[[B0]] : tensor<8xf32>
  // CHECK-NEXT: %[[EB1:.*]] = sdy.func_data_flow_edge %[[B1]] : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
^bb1(%b0: tensor<8xf32>, %b1: tensor<8x8xf32>):
  %1 = sdy.func_data_flow_edge %b0 : tensor<8xf32>
  %2 = sdy.func_data_flow_edge %b1 : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[CALL:.*]] = call @multi_block(%arg0)
  // CHECK-NEXT: %[[RES:.*]] = sdy.func_data_flow_edge %[[CALL]] : tensor<8x8xf32>
  %0 = call @multi_block(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Call inside a non-entry block passing non-entry block arguments of an
// `arg_attrs`-bearing caller must neither alias `%arg0`'s sharding onto `%b0`
// nor read OOB on `%b1`.
// CHECK-LABEL: func private @callee_from_bb1
func.func private @callee_from_bb1(
    %arg0: tensor<8xf32>,
    %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  return %arg0 : tensor<8x8xf32>
^bb1(%b0: tensor<8xf32>, %b1: tensor<8x8xf32>):
  %0 = call @callee_from_bb1(%b0, %b1) : (tensor<8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Multi-caller: copies when all call sites agree on the argument sharding;
// skips when callers disagree or any caller passes an unsharded operand.
// CHECK-LABEL: func private @shared
func.func private @shared(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<8x8xf32>,
    %arg2: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  // CHECK-NEXT: %[[E2:.*]] = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %3 = stablehlo.add %0, %1 : tensor<8x8xf32>
  %4 = stablehlo.add %3, %2 : tensor<8x8xf32>
  return %4 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
    %arg2: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = call @shared(%arg0, %arg0, %arg0) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  %2 = call @shared(%arg0, %arg1, %arg2) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %3 = sdy.func_data_flow_edge %2 : tensor<8x8xf32>
  %4 = stablehlo.add %1, %3 : tensor<8x8xf32>
  return %4 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Copies from callee `func.return` operand onto unsharded call result edge
// (including when the callee declares only an explicit fully open placeholder
// result sharding), but skips when the callee already declares a
// non-placeholder func result sharding attribute.
// CHECK-LABEL: func private @callee
func.func private @callee(%arg0: tensor<8x8xf32>)
    -> (tensor<8x8xf32>,
        tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
        tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}]>}) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %2 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  return %1, %2, %2 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(%arg0: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[CALL:.*]]:3 = call @callee(%arg0)
  // CHECK-NEXT: %[[R0:.*]] = sdy.func_data_flow_edge %[[CALL]]#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.func_data_flow_edge %[[CALL]]#1 : tensor<8x8xf32>
  // CHECK-NEXT: %[[R2:.*]] = sdy.func_data_flow_edge %[[CALL]]#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  %0:3 = call @callee(%arg0) : (tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>)
  %1 = sdy.func_data_flow_edge %0#0 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %0#1 : tensor<8x8xf32>
  %3 = sdy.func_data_flow_edge %0#2 : tensor<8x8xf32>
  return %1, %2, %3 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skips call-result propagation when the callee is an external declaration.
func.func private @external(tensor<8x8xf32>) -> tensor<8x8xf32>

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[CALL:.*]] = call @external(%arg0)
  // CHECK-NEXT: %[[RES:.*]] = sdy.func_data_flow_edge %[[CALL]] : tensor<8x8xf32>
  %0 = call @external(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Fixed-point propagation across chained calls (@main -> @mid -> @leaf and
// back via returns) and producer-to-consumer (@producer -> @main -> @consumer).
// CHECK-LABEL: func private @leaf
func.func private @leaf(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @mid
func.func private @mid(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ARG_E:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[CALL:.*]] = call @leaf(%[[ARG_E]])
  // CHECK-NEXT: %[[RES_E:.*]] = sdy.func_data_flow_edge %[[CALL]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = call @leaf(%0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %1 : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @producer
func.func private @producer(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @consumer
func.func private @consumer(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[MID:.*]] = call @mid(%arg0)
  // CHECK-NEXT: %[[MID_E:.*]] = sdy.func_data_flow_edge %[[MID]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[PROD:.*]] = call @producer(%arg1)
  // CHECK-NEXT: %[[PROD_E:.*]] = sdy.func_data_flow_edge %[[PROD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[CONS:.*]] = call @consumer(%[[PROD_E]])
  // CHECK-NEXT: %[[CONS_E:.*]] = sdy.func_data_flow_edge %[[CONS]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  %0 = call @mid(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  %2 = call @producer(%arg1) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %3 = sdy.func_data_flow_edge %2 : tensor<8x8xf32>
  %4 = call @consumer(%3) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %5 = sdy.func_data_flow_edge %4 : tensor<8x8xf32>
  return %1, %5 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Worklist multi-caller resolution: `@shared` receives two call sites whose
// operands are themselves unsharded `func_data_flow_edge` results resolved
// during propagation (arg0 agrees -> copied, arg1 disagrees -> skipped).
// CHECK-LABEL: func private @prod_x
func.func private @prod_x(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @prod_y
func.func private @prod_y(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @shared_delayed
func.func private @shared_delayed(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %2 = stablehlo.add %0, %1 : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %p0 = call @prod_x(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e0 = sdy.func_data_flow_edge %p0 : tensor<8x8xf32>
  %p1 = call @prod_x(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e1 = sdy.func_data_flow_edge %p1 : tensor<8x8xf32>
  %p2 = call @prod_y(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e2 = sdy.func_data_flow_edge %p2 : tensor<8x8xf32>
  %c0 = call @shared_delayed(%e0, %e0) : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec0 = sdy.func_data_flow_edge %c0 : tensor<8x8xf32>
  %c1 = call @shared_delayed(%e1, %e2) : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec1 = sdy.func_data_flow_edge %c1 : tensor<8x8xf32>
  %sum = stablehlo.add %ec0, %ec1 : tensor<8x8xf32>
  return %sum : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Self-recursive cycle terminates cleanly without propagating.
// CHECK-LABEL: func private @recursive
func.func private @recursive(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  // CHECK-NEXT: %[[CALL:.*]] = call @recursive(%[[E]])
  // CHECK-NEXT: %[[RES:.*]] = sdy.func_data_flow_edge %[[CALL]] : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = call @recursive(%0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %1 : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[CALL:.*]] = call @recursive(%arg0)
  // CHECK-NEXT: %[[RES:.*]] = sdy.func_data_flow_edge %[[CALL]] : tensor<8x8xf32>
  %0 = call @recursive(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Overwrites explicit fully open placeholders on `sdy.func_data_flow_edge`
// itself as well as rank-0 `<@mesh, []>` placeholders copied from multi-result
// `func.call` ops onto single-result `sdy.func_data_flow_edge` ops, while
// preserving an explicit distinct sharding on a rank-0 edge.
// CHECK-LABEL: func private @callee_edge_placeholders
func.func private @callee_edge_placeholders(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<f32>) {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>} : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<f32>
  %2 = stablehlo.abs %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"x"}>]>} : tensor<f32>
  return %0, %2, %2 : tensor<8x8xf32>, tensor<f32>, tensor<f32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<f32>) {
  // CHECK-NEXT: %[[CALL:.*]]:3 = call @callee_edge_placeholders(%arg0, %arg1)
  // CHECK-NEXT: %[[R0:.*]] = sdy.func_data_flow_edge %[[CALL]]#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.func_data_flow_edge %[[CALL]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"x"}>]>} : tensor<f32>
  // CHECK-NEXT: %[[R2:.*]] = sdy.func_data_flow_edge %[[CALL]]#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"y"}>]>} : tensor<f32>
  %0:3 = call @callee_edge_placeholders(%arg0, %arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, []>, <@mesh, []>]>} : (tensor<8x8xf32>, tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<f32>)
  %1 = sdy.func_data_flow_edge %0#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %0#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : tensor<f32>
  %3 = sdy.func_data_flow_edge %0#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"y"}>]>} : tensor<f32>
  return %1, %2, %3 : tensor<8x8xf32>, tensor<f32>, tensor<f32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Independent non-placeholder triggers without short-circuit masking:
// priority-only open dim, open dims with replicated axis, and a rank-0 block
// argument sharding propagate, while shardings with unreduced axes are skipped.
// CHECK-LABEL: func private @callee_non_placeholder_triggers
func.func private @callee_non_placeholder_triggers(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<8x8xf32>,
    %arg2: tensor<8x8xf32>,
    %arg3: tensor<f32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}p1, {?}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {?}], replicated={"y"}>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E2:.*]] = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  // CHECK-NEXT: %[[E3:.*]] = sdy.func_data_flow_edge %arg3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : tensor<f32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %3 = sdy.func_data_flow_edge %arg3 : tensor<f32>
  %4 = stablehlo.add %0, %1 : tensor<8x8xf32>
  %5 = stablehlo.add %4, %2 : tensor<8x8xf32>
  return %5 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}p1, {?}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}], replicated={"y"}>},
    %arg2: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}], unreduced={"y"}>},
    %arg3: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> tensor<8x8xf32> {
  %0 = call @callee_non_placeholder_triggers(%arg0, %arg1, %arg2, %arg3) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>
sdy.mesh @maximal_mesh = <[], device_ids=[0]>

// Return-side filtering: skips fully open placeholder and single-device
// shardings on `func.return` operands.
// CHECK-LABEL: func private @callee_filtered_returns
func.func private @callee_filtered_returns(%arg0: tensor<8x8xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {?}]>]>} : tensor<8x8xf32>
  %2 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@maximal_mesh, []>]>} : tensor<8x8xf32>
  return %1, %2 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[CALL:.*]]:2 = call @callee_filtered_returns(%arg0)
  // CHECK-NEXT: %[[R0:.*]] = sdy.func_data_flow_edge %[[CALL]]#0 : tensor<8x8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.func_data_flow_edge %[[CALL]]#1 : tensor<8x8xf32>
  %0:2 = call @callee_filtered_returns(%arg0) : (tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>)
  %1 = sdy.func_data_flow_edge %0#0 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %0#1 : tensor<8x8xf32>
  return %1, %2 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Multiple call sites passing the exact same delayed `unshardedEdgeValue` to
// the same callee argument (exercises duplicate entries in `pendingSources` /
// `argDependents`).
// CHECK-LABEL: func private @prod_x
func.func private @prod_x(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @shared_same_delayed_operand
func.func private @shared_same_delayed_operand(
    %arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %p0 = call @prod_x(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %e0 = sdy.func_data_flow_edge %p0 : tensor<8x8xf32>
  %c0 = call @shared_same_delayed_operand(%e0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec0 = sdy.func_data_flow_edge %c0 : tensor<8x8xf32>
  %c1 = call @shared_same_delayed_operand(%e0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec1 = sdy.func_data_flow_edge %c1 : tensor<8x8xf32>
  %sum = stablehlo.add %ec0, %ec1 : tensor<8x8xf32>
  return %sum : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>
sdy.mesh @maximal_mesh = <[], device_ids=[0]>

// Preserves explicit single-device shardings `<@maximal_mesh, []>` on
// multi-result `func.call` edges (both rank-0 and higher-rank tensors, since
// single-device shardings always have rank 0).
// CHECK-LABEL: func private @callee_single_device_multi_result
func.func private @callee_single_device_multi_result(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<8x8xf32>) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<f32>
  %2 = stablehlo.abs %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"x"}>]>} : tensor<f32>
  %3 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  return %0, %2, %3 : tensor<8x8xf32>, tensor<f32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[CALL:.*]]:3 = call @callee_single_device_multi_result(%arg0, %arg1)
  // CHECK-NEXT: %[[R0:.*]] = sdy.func_data_flow_edge %[[CALL]]#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.func_data_flow_edge %[[CALL]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@maximal_mesh, []>]>} : tensor<f32>
  // CHECK-NEXT: %[[R2:.*]] = sdy.func_data_flow_edge %[[CALL]]#2 {sdy.sharding = #sdy.sharding_per_value<[<@maximal_mesh, []>]>} : tensor<8x8xf32>
  %0:3 = call @callee_single_device_multi_result(%arg0, %arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@maximal_mesh, []>, <@maximal_mesh, []>]>} : (tensor<8x8xf32>, tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<8x8xf32>)
  %1 = sdy.func_data_flow_edge %0#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %0#1 {sdy.sharding = #sdy.sharding_per_value<[<@maximal_mesh, []>]>} : tensor<f32>
  %3 = sdy.func_data_flow_edge %0#2 {sdy.sharding = #sdy.sharding_per_value<[<@maximal_mesh, []>]>} : tensor<8x8xf32>
  return %1, %2, %3 : tensor<8x8xf32>, tensor<f32>, tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Forwarding a multi-result `func.call`'s synthesized rank-0 `<@mesh, []>`
// edge into a downstream callee (`@consumer_rank0_placeholder` defined before
// `@main` so its argument edges are visited before `@main`'s call-result
// edges):
// - `%arg0` receives an unresolved `<@mesh, []>` edge -> stays unsharded.
// - `%arg1` receives a `<@mesh, []>` edge that resolves to `replicated={"x"}`
//   -> waits for worklist resolution and receives `replicated={"x"}`.
// CHECK-LABEL: func private @consumer_rank0_placeholder
func.func private @consumer_rank0_placeholder(
    %arg0: tensor<f32>,
    %arg1: tensor<f32>) -> tensor<f32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<f32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"x"}>]>} : tensor<f32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<f32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<f32>
  %2 = stablehlo.add %0, %1 : tensor<f32>
  return %2 : tensor<f32>
}

// CHECK-LABEL: func private @producer_rank0_placeholder
func.func private @producer_rank0_placeholder(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<f32>) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<f32>
  %2 = stablehlo.abs %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"x"}>]>} : tensor<f32>
  return %0, %1, %2 : tensor<8x8xf32>, tensor<f32>, tensor<f32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<f32>) -> tensor<f32> {
  // CHECK-NEXT: %[[PROD:.*]]:3 = call @producer_rank0_placeholder(%arg0, %arg1)
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %[[PROD]]#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %[[PROD]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : tensor<f32>
  // CHECK-NEXT: %[[E2:.*]] = sdy.func_data_flow_edge %[[PROD]]#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], replicated={"x"}>]>} : tensor<f32>
  %0:3 = call @producer_rank0_placeholder(%arg0, %arg1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, []>, <@mesh, []>]>} : (tensor<8x8xf32>, tensor<f32>) -> (tensor<8x8xf32>, tensor<f32>, tensor<f32>)
  %1 = sdy.func_data_flow_edge %0#0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %0#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : tensor<f32>
  %3 = sdy.func_data_flow_edge %0#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : tensor<f32>
  %4 = call @consumer_rank0_placeholder(%2, %3) : (tensor<f32>, tensor<f32>) -> tensor<f32>
  %5 = sdy.func_data_flow_edge %4 : tensor<f32>
  return %5 : tensor<f32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Worklist edge cases for a 3-caller shared callee:
// - `%arg0`: 1 immediate + 2 pending callers agreeing on `[{"x"}, {}]` -> copied.
// - `%arg1`: 1 immediate (`[{"x"}, {}]`) + 2 pending (`[{}, {"y"}]`,
//   `[{"x"}, {}]`) -> poisoned on mismatch; remaining caller skips via `poisoned`.
// - `%arg2`: open-vs-closed mismatch (`[{"x"}, {}]` vs `[{"x"}, {?}]`) -> skipped.
// CHECK-LABEL: func private @prod_closed_x
func.func private @prod_closed_x(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @prod_closed_y
func.func private @prod_closed_y(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @shared_worklist_branches
func.func private @shared_worklist_branches(
    %arg0: tensor<8x8xf32>,
    %arg1: tensor<8x8xf32>,
    %arg2: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  // CHECK-NEXT: %[[E2:.*]] = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<8x8xf32>
  %2 = sdy.func_data_flow_edge %arg2 : tensor<8x8xf32>
  %3 = stablehlo.add %0, %1 : tensor<8x8xf32>
  %4 = stablehlo.add %3, %2 : tensor<8x8xf32>
  return %4 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {?}]>})
    -> tensor<8x8xf32> {
  %px0 = call @prod_closed_x(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %ex0 = sdy.func_data_flow_edge %px0 : tensor<8x8xf32>
  %px1 = call @prod_closed_x(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %ex1 = sdy.func_data_flow_edge %px1 : tensor<8x8xf32>
  %py = call @prod_closed_y(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %ey = sdy.func_data_flow_edge %py : tensor<8x8xf32>
  %c0 = call @shared_worklist_branches(%arg0, %arg0, %arg0) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec0 = sdy.func_data_flow_edge %c0 : tensor<8x8xf32>
  %c1 = call @shared_worklist_branches(%ex0, %ey, %arg1) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec1 = sdy.func_data_flow_edge %c1 : tensor<8x8xf32>
  %c2 = call @shared_worklist_branches(%ex1, %ex1, %arg0) : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %ec2 = sdy.func_data_flow_edge %c2 : tensor<8x8xf32>
  %s0 = stablehlo.add %ec0, %ec1 : tensor<8x8xf32>
  %s1 = stablehlo.add %s0, %ec2 : tensor<8x8xf32>
  return %s1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>

// Skips copying a callee return sharding onto a call-result edge inside
// `sdy.manual_computation` (including nested `sdy.manual_computation` and
// worklist-chained returns) whenever any axis overlaps enclosing `manual_axes`,
// while still copying non-overlapping free-axis shardings.
// CHECK-LABEL: func private @callee_manual_overlap
func.func private @callee_manual_overlap(%arg0: tensor<4x8xf32>)
    -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<4x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x8xf32>
  %2 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x8xf32>
  return %1, %2 : tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func private @callee_nested_manual_overlap
func.func private @callee_nested_manual_overlap(%arg0: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<4x4xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x4xf32>
  %2 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x4xf32>
  %3 = stablehlo.sine %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"z"}]>]>} : tensor<4x4xf32>
  return %1, %2, %3 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func private @prod_x_local
func.func private @prod_x_local(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<4x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// CHECK-LABEL: func private @mid_manual_worklist
func.func private @mid_manual_worklist(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<4x8xf32>
  %1 = call @prod_x_local(%0) : (tensor<4x8xf32>) -> tensor<4x8xf32>
  %2 = sdy.func_data_flow_edge %1 : tensor<4x8xf32>
  return %2 : tensor<4x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK: sdy.manual_computation
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{"x"}, {}]>]
      out_shardings=[<@mesh, [{"x"}, {}]>]
      manual_axes={"x"} (%local: tensor<4x8xf32>) {
    // CHECK-NEXT: %[[C0:.*]]:2 = func.call @callee_manual_overlap
    // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %[[C0]]#0 : tensor<4x8xf32>
    // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %[[C0]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x8xf32>
    // CHECK-NEXT: %[[CW:.*]] = func.call @mid_manual_worklist
    // CHECK-NEXT: %[[EW:.*]] = sdy.func_data_flow_edge %[[CW]] : tensor<4x8xf32>
    %c0:2 = func.call @callee_manual_overlap(%local) : (tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>)
    %e0 = sdy.func_data_flow_edge %c0#0 : tensor<4x8xf32>
    %e1 = sdy.func_data_flow_edge %c0#1 : tensor<4x8xf32>
    %cw = func.call @mid_manual_worklist(%local) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %ew = sdy.func_data_flow_edge %cw : tensor<4x8xf32>
    // CHECK: sdy.manual_computation
    %inner = sdy.manual_computation(%e1)
        in_shardings=[<@mesh, [{}, {"y"}]>]
        out_shardings=[<@mesh, [{}, {"y"}]>]
        manual_axes={"y"} (%nested: tensor<4x4xf32>) {
      // CHECK-NEXT: %[[CN:.*]]:3 = func.call @callee_nested_manual_overlap
      // CHECK-NEXT: %[[N0:.*]] = sdy.func_data_flow_edge %[[CN]]#0 : tensor<4x4xf32>
      // CHECK-NEXT: %[[N1:.*]] = sdy.func_data_flow_edge %[[CN]]#1 : tensor<4x4xf32>
      // CHECK-NEXT: %[[N2:.*]] = sdy.func_data_flow_edge %[[CN]]#2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"z"}]>]>} : tensor<4x4xf32>
      %cn:3 = func.call @callee_nested_manual_overlap(%nested) : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>)
      %n0 = sdy.func_data_flow_edge %cn#0 : tensor<4x4xf32>
      %n1 = sdy.func_data_flow_edge %cn#1 : tensor<4x4xf32>
      %n2 = sdy.func_data_flow_edge %cn#2 : tensor<4x4xf32>
      %ns0 = stablehlo.add %n0, %n1 : tensor<4x4xf32>
      %ns1 = stablehlo.add %ns0, %n2 : tensor<4x4xf32>
      sdy.return %ns1 : tensor<4x4xf32>
    } : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %s0 = stablehlo.add %e0, %ew : tensor<4x8xf32>
    %s1 = stablehlo.add %s0, %inner : tensor<4x8xf32>
    sdy.return %s1 : tensor<4x8xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skipping shardings with unreduced axes prevents verifier failures when a
// callee or caller feeds the edge into `sdy.sharding_constraint` / `sdy.reshard`
// with a different reduction operator on the same unreduced axis.
// CHECK-LABEL: func private @callee_unreduced_constraint
func.func private @callee_unreduced_constraint(
    %arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{}, {}], unreduced=max{"x"}> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[C:.*]] = call @callee_unreduced_constraint(%arg0)
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %[[C]] : tensor<8x8xf32>
  %0 = call @callee_unreduced_constraint(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  %2 = sdy.reshard %1 <@mesh, [{}, {}], unreduced={"x"}> : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skips copying shardings that overlap `sdy.func_manual_axes` on the enclosing
// `func.func` (for both entry-block argument edges and call-result edges),
// while still copying non-overlapping shardings.
// CHECK-LABEL: func private @leaf_for_func_manual_axes
func.func private @leaf_for_func_manual_axes(
    %arg0: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %0 = sdy.func_data_flow_edge %arg0 : tensor<4x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<4x8xf32>
  %2 = stablehlo.negate %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x8xf32>
  return %1, %2 : tensor<4x8xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func private @mid_func_manual_axes
func.func private @mid_func_manual_axes(
    %arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>)
    -> tensor<4x8xf32> attributes {sdy.func_manual_axes = #sdy<manual_axes{"x"}>} {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<4x8xf32>
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x8xf32>
  // CHECK-NEXT: %[[C:.*]]:2 = call @leaf_for_func_manual_axes(%[[E0]])
  // CHECK-NEXT: %[[R0:.*]] = sdy.func_data_flow_edge %[[C]]#0 : tensor<4x8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.func_data_flow_edge %[[C]]#1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : tensor<4x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<4x8xf32>
  %1 = sdy.func_data_flow_edge %arg1 : tensor<4x8xf32>
  %c:2 = call @leaf_for_func_manual_axes(%0) : (tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>)
  %r0 = sdy.func_data_flow_edge %c#0 : tensor<4x8xf32>
  %r1 = sdy.func_data_flow_edge %c#1 : tensor<4x8xf32>
  %s0 = stablehlo.add %r0, %r1 : tensor<4x8xf32>
  %s1 = stablehlo.add %s0, %1 : tensor<4x8xf32>
  return %s1 : tensor<4x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %arg1: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>})
    -> tensor<4x8xf32> {
  %0 = call @mid_func_manual_axes(%arg0, %arg1) : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Skips copying shardings onto an edge directly consumed by a
// `CollectiveOpInterface` op so collective verifier invariants remain intact.
// CHECK-LABEL: func private @callee_collective_user
func.func private @callee_collective_user(%arg0: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}], replicated={"x"}>})
    -> tensor<8x8xf32> {
  %0 = call @callee_collective_user(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

// Nested `SymbolTable` ops with colliding bare function names do not confuse
// symbol lookups or cause out-of-bounds operand/result accesses.
// CHECK-LABEL: func @main
func.func @main() {
  call @foo() {ref = @nested::@foo} : () -> ()
  return
}

func.func private @foo() {
  return
}

// CHECK-LABEL: module @nested
module @nested {
  sdy.mesh @mesh = <["x"=2]>
  // CHECK-LABEL: func private @foo(%arg0:
  func.func private @foo(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 : tensor<8xf32>
    // CHECK-NEXT: %[[C:.*]] = call @inner(%[[E0]])
    // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %[[C]] : tensor<8xf32>
    %0 = sdy.func_data_flow_edge %arg0 : tensor<8xf32>
    %1 = call @inner(%0) : (tensor<8xf32>) -> tensor<8xf32>
    %2 = sdy.func_data_flow_edge %1 : tensor<8xf32>
    return %2 : tensor<8xf32>
  }
  func.func private @inner(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Multi-function module without a `@main` function propagates normally without
// aborting.
// CHECK-LABEL: func private @helper_no_main
func.func private @helper_no_main(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[E0:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %0 = sdy.func_data_flow_edge %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @entry
func.func @entry(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[C:.*]] = call @helper_no_main(%arg0)
  // CHECK-NEXT: %[[E1:.*]] = sdy.func_data_flow_edge %[[C]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xf32>
  %0 = call @helper_no_main(%arg0) : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.func_data_flow_edge %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}
