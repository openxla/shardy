// RUN: sdy_opt %s -sdy-apply-sharding-constraints=debug-sharding-origins=true 2>&1 | FileCheck %s

sdy.mesh @mesh = <["a"=2]>

// Non-call ops and 0-operand `func.call` ops referencing another function via
// `SymbolRefAttr` attributes (and nested `SymbolTable` ops with colliding bare
// names) are ignored by `seedFuncDataFlowEdgeOrigins`, while the direct caller
// still seeds `sdy.sharding_origins` on the edge.
// CHECK-NOT: Couldn't find sharding origin
// CHECK-LABEL: func.func @main
func.func @main(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> tensor<8xf32> {
  call @foo() {ref = @nested::@foo, other_ref = @callee_attr_ref} : () -> ()
  stablehlo.custom_call @sdy_testonly() {called_computations = [@callee_attr_ref], has_side_effect = true} : () -> ()
  %0 = call @callee_attr_ref(%arg0) : (tensor<8xf32>) -> tensor<8xf32>
  %e = sdy.func_data_flow_edge %0 : tensor<8xf32>
  return %e : tensor<8xf32>
}

func.func private @foo() {
  return
}

// CHECK-LABEL: func.func private @callee_attr_ref
func.func private @callee_attr_ref(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>,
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
    // CHECK-NEXT: %[[E:.*]] = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : tensor<8xf32>
    %0 = sdy.func_data_flow_edge %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
