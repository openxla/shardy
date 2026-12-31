// RUN: sdy_opt %s -split-input-file -sdy-unflatten-call-graph='verify-body-equivalence=true' | FileCheck %s

sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones with identical input/output shardings but different body shardings
// stay separate regardless of call order.
// CHECK-LABEL: func @same_signature_different_body_shardings
func.func @same_signature_different_body_shardings(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C1:.*]] = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%[[C1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // CHECK-NEXT: return %[[C0]] : tensor<3x8xf32>
  %0 = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  %1 = call @bar_0(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  return %1 : tensor<3x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

// -----
sdy.mesh @d0 = <[], device_ids=[0]>
sdy.mesh @d1 = <[], device_ids=[1]>

// Only the two clones whose arguments are pinned to the same device merge.
// CHECK-LABEL: func @single_device_arguments(
func.func @single_device_arguments(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // CHECK-NEXT: %[[A:.*]] = call @f(%arg0)
  // CHECK-NEXT: %[[B:.*]] = call @f_0(%[[A]])
  // CHECK-NEXT: %[[C:.*]] = call @f_0(%[[B]])
  // CHECK-NEXT: return %[[C]]
  %0 = call @f(%arg0) : (tensor<8xf32>) -> tensor<8xf32>
  %1 = call @f_0(%0) : (tensor<8xf32>) -> tensor<8xf32>
  %2 = call @f_1(%1) : (tensor<8xf32>) -> tensor<8xf32>
  return %2 : tensor<8xf32>
}

func.func private @f(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@d0, []>}) -> tensor<8xf32> {
  return %arg0 : tensor<8xf32>
}
func.func private @f_0(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@d1, []>}) -> tensor<8xf32> attributes {sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}
func.func private @f_1(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@d1, []>}) -> tensor<8xf32> attributes {sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}

// -----
sdy.mesh @d0 = <[], device_ids=[0]>

// A pinned result must not be redirected to an unannotated result.
// CHECK-LABEL: func @single_device_vs_missing_result(
func.func @single_device_vs_missing_result(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // CHECK-NEXT: %[[A:.*]] = call @f(%arg0)
  // CHECK-NEXT: %[[B:.*]] = call @f_0(%[[A]])
  // CHECK-NEXT: return %[[B]]
  %0 = call @f(%arg0) : (tensor<8xf32>) -> tensor<8xf32>
  %1 = call @f_0(%0) : (tensor<8xf32>) -> tensor<8xf32>
  return %1 : tensor<8xf32>
}

func.func private @f(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  return %arg0 : tensor<8xf32>
}
func.func private @f_0(%arg0: tensor<8xf32>) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@d0, []>}) attributes {sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Nested callers with identical signatures stay separate when their callees
// differ in body shardings and therefore do not merge.
// CHECK-LABEL: func @nested_calls_different_callee_body_shardings
func.func @nested_calls_different_callee_body_shardings(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @foo_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @foo_1(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<3x8xf32>
  %0 = call @foo_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  %1 = call @foo_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  return %1 : tensor<3x8xf32>
}

// CHECK-LABEL: func private @foo_0
func.func private @foo_0(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "foo"} {
  // CHECK-NEXT: %[[B0:.*]] = call @bar_0(%arg0)
  // CHECK-NEXT: return %[[B0]]
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

// CHECK-LABEL: func private @foo_1
func.func private @foo_1(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "foo"} {
  // CHECK-NEXT: %[[B1:.*]] = call @bar_1(%arg0)
  // CHECK-NEXT: return %[[B1]]
  %0 = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Nested callers merge bottom-up once their callees merge to the same
// canonical representative.
// CHECK-LABEL: func @nested_calls_same_body_shardings_merge_bottom_up
func.func @nested_calls_same_body_shardings_merge_bottom_up(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @foo_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @foo_0(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @foo_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @foo_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @foo_0
func.func private @foo_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "foo"} {
  // CHECK-NEXT: %[[B:.*]] = call @bar_0(%arg0)
  // CHECK-NEXT: return %[[B]]
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @foo_1(
// CHECK-NEXT: %[[B1:.*]] = call @bar_0(%arg0)
func.func private @foo_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "foo"} {
  %0 = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @bar_0(
func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones with identical signatures but structurally different bodies (e.g., an
// extra reshard op inside one clone) stay separate.
// CHECK-LABEL: func @same_signature_different_body_structure
func.func @same_signature_different_body_structure(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_1(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones with identical sharded bodies that differ only in propagation debug
// metadata still merge.
// CHECK-LABEL: func @same_body_shardings_different_debug_attrs_merge
func.func @same_body_shardings_different_debug_attrs_merge(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_0(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"a"}, {"b"}]>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a"} (%arg1: tensor<4x8xf32>) {
    %1 = stablehlo.abs %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>, sdy.sharding_origins = [{b = "input: 0"}]} : tensor<4x8xf32>
    sdy.return %1 : tensor<4x8xf32>
  } {sdy.sharding_origin_name = "mc_0"} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"a"}, {"b"}]>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a"} (%arg1: tensor<4x8xf32>) {
    %1 = stablehlo.abs %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>, sdy.sharding_origins = [{b = "input: 1"}]} : tensor<4x8xf32>
    sdy.return %1 : tensor<4x8xf32>
  } {sdy.sharding_origin_name = "mc_1"} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Both wrappers inherit axis "a" and can share @leaf_a even without
// sdy.func_manual_axes. If @wrap_1 lost its last call, test.keep would keep it
// alive and lowering would treat it as an entry point with no manual axes.
// CHECK-LABEL: func @enclosing_manual_axes()
func.func @enclosing_manual_axes() attributes {test.keep = @wrap_1} {
  // CHECK-NEXT: call @leaf()
  call @leaf() : () -> ()
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"a"} () {
    // CHECK: func.call @leaf_a()
    // CHECK-NEXT: func.call @wrap()
    // CHECK-NEXT: func.call @wrap_1()
    func.call @leaf_a() : () -> ()
    func.call @wrap() : () -> ()
    func.call @wrap_1() : () -> ()
    sdy.return
  } : () -> ()
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"b"} () {
    // CHECK: func.call @leaf_b()
    func.call @leaf_b() : () -> ()
    sdy.return
  } : () -> ()
  return
}

// CHECK-LABEL: func private @wrap()
func.func private @wrap() {
  // CHECK-NEXT: call @leaf_a()
  call @leaf_a_0() : () -> ()
  return
}

func.func private @wrap_1() attributes {sdy.original_func_name = "wrap"} {
  call @leaf_a() : () -> ()
  return
}

func.func private @leaf() { return }
func.func private @leaf_a() attributes {sdy.original_func_name = "leaf"} { return }
func.func private @leaf_a_0() attributes {sdy.original_func_name = "leaf"} { return }
func.func private @leaf_b() attributes {sdy.original_func_name = "leaf"} { return }

// -----
sdy.mesh @mesh = <["a"=2]>

// @shared is reached both inside and outside the manual computation. Its
// callee must not become the representative for either context, while the two
// unambiguous outside callees still merge.
// CHECK-LABEL: func private @shared()
func.func private @shared() {
  // CHECK-NEXT: call @leaf_shared()
  call @leaf_shared() : () -> ()
  return
}

// CHECK-LABEL: func @ambiguous_manual_axes()
func.func @ambiguous_manual_axes() {
  call @shared() : () -> ()
  // CHECK: call @leaf()
  // CHECK-NEXT: call @leaf()
  call @leaf() : () -> ()
  call @leaf_0() : () -> ()
  sdy.manual_computation() in_shardings=[] out_shardings=[] manual_axes={"a"} () {
    func.call @shared() : () -> ()
    // CHECK: func.call @leaf_a()
    func.call @leaf_a() : () -> ()
    sdy.return
  } : () -> ()
  return
}

func.func private @leaf_shared() attributes {sdy.original_func_name = "leaf"} { return }
func.func private @leaf() { return }
func.func private @leaf_0() attributes {sdy.original_func_name = "leaf"} { return }
func.func private @leaf_a() attributes {sdy.original_func_name = "leaf"} { return }

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Recursive functions do not hang bottom-up level traversal and still have
// calls to deduplicated acyclic callees rewritten.
// CHECK-LABEL: func @recursive_call_cycle_dedups_acyclic_callees
func.func @recursive_call_cycle_dedups_acyclic_callees(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[R:.*]] = call @rec(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[L:.*]] = call @leaf_1(%[[R]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[L]] : tensor<8x8xf32>
  %0 = call @rec(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @leaf_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @rec
func.func private @rec(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[L:.*]] = call @leaf_1(%arg0)
  // CHECK-NEXT: %[[R:.*]] = call @rec(%[[L]])
  // CHECK-NEXT: return %[[R]]
  %0 = call @leaf_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @rec(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @leaf_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    attributes {sdy.original_func_name = "leaf"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @leaf_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    attributes {sdy.original_func_name = "leaf"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["x"=2]>

// Keep both external calls without reading a nonexistent entry block argument
// to fill in the missing sharding for the second parameter.
func.func private @ext(tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, tensor<8xf32>)
func.func private @ext_0(tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, tensor<8xf32>)
    attributes {sdy.original_func_name = "ext"}

// CHECK-LABEL: func @partially_sharded_declarations(
func.func @partially_sharded_declarations(%arg0: tensor<8xf32>) {
  // CHECK-NEXT: call @ext(%arg0, %arg0)
  // CHECK-NEXT: call @ext_0(%arg0, %arg0)
  call @ext(%arg0, %arg0) : (tensor<8xf32>, tensor<8xf32>) -> ()
  call @ext_0(%arg0, %arg0) : (tensor<8xf32>, tensor<8xf32>) -> ()
  return
}

// -----

// Module-level calls merge, but the same names in a nested symbol table refer
// to different functions. Leave its calls and clone metadata untouched.
func.func private @f() { return }
// CHECK-LABEL: func private @f_0() {
func.func private @f_0() attributes {sdy.original_func_name = "f"} { return }
// CHECK:      func.call @f()
// CHECK-NEXT: func.call @f()
func.call @f() : () -> ()
func.call @f_0() : () -> ()

// CHECK-LABEL: module @nested
module @nested {
  func.func private @f() { return }
  // CHECK: func private @f_0()
  // CHECK-SAME: sdy.func_manual_axes = #sdy<manual_axes{"x"}>
  // CHECK-SAME: sdy.original_func_name = "f"
  func.func private @f_0() attributes {sdy.func_manual_axes = #sdy<manual_axes{"x"}>, sdy.original_func_name = "f"} { return }
  // CHECK: func.call @f_0()
  func.call @f_0() : () -> ()
}

// -----

// Computing the caller's level must not look up @inner in the outer module.
// CHECK-LABEL: func @nested_symbol_table_in_function() {
func.func @nested_symbol_table_in_function() attributes {sdy.original_func_name = "caller"} {
  builtin.module {
    func.func private @inner() { return }
    // CHECK: func.call @inner()
    func.call @inner() : () -> ()
  }
  return
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones that match everywhere except an op sharding inside a nested region
// stay separate.
// CHECK-LABEL: func @same_signature_different_nested_region_sharding
func.func @same_signature_different_nested_region_sharding(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_1(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"a"}, {"b"}]>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a"} (%arg1: tensor<4x8xf32>) {
    %1 = stablehlo.abs %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<4x8xf32>
    sdy.return %1 : tensor<4x8xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"a"}, {"b"}]>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a"} (%arg1: tensor<4x8xf32>) {
    %1 = stablehlo.abs %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<4x8xf32>
    sdy.return %1 : tensor<4x8xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones where only one clone carries propagation debug attributes still merge.
// CHECK-LABEL: func @asymmetric_debug_attr_merges
func.func @asymmetric_debug_attr_merges(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_0(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>, sdy.sharding_origins = [{b = "input: 0"}]} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones where only one clone carries a non-debug discardable attribute stay
// separate.
// CHECK-LABEL: func @asymmetric_non_debug_attr_stays_separate
func.func @asymmetric_non_debug_attr_stays_separate(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_1(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// All three clones have the same ops and shardings, but @bar_0 returns its
// argument instead of the abs result. Both calls to @bar_1 must redirect to
// @bar_2 because it is called first, even though @bar_1 is defined first.
// CHECK-LABEL: func @same_signature_multiple_equivalence_classes
func.func @same_signature_multiple_equivalence_classes(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_2(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C2:.*]] = call @bar_2(%[[C1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C3:.*]] = call @bar_2(%[[C2]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C3]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_2(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %2 = call @bar_1(%1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %3 = call @bar_1(%2) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %3 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %arg0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_2(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones with identical shardings that differ in a non-sharding discardable
// attribute stay separate.
// CHECK-LABEL: func @same_sharding_different_non_debug_attr_stays_separate
func.func @same_sharding_different_non_debug_attr_stays_separate(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_1(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {mhlo.frontend_attributes = {_xla_compute_type = "host"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {mhlo.frontend_attributes = {_xla_compute_type = "device"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Unsharded unranked arguments alongside sharded ranked arguments do not query
// tensor rank; identical clones still merge and different shardings stay apart.
// CHECK-LABEL: func @mixed_ranked_and_unranked_arguments(
func.func @mixed_ranked_and_unranked_arguments(
    %arg0: tensor<8xf32>, %arg1: tensor<*xf32>) {
  // CHECK-NEXT: call @f(%arg0, %arg1)
  // CHECK-NEXT: call @f(%arg0, %arg1)
  // CHECK-NEXT: call @f_1(%arg0, %arg1)
  // CHECK-NEXT: return
  call @f(%arg0, %arg1) : (tensor<8xf32>, tensor<*xf32>) -> ()
  call @f_0(%arg0, %arg1) : (tensor<8xf32>, tensor<*xf32>) -> ()
  call @f_1(%arg0, %arg1) : (tensor<8xf32>, tensor<*xf32>) -> ()
  return
}

func.func private @f(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
    %arg1: tensor<*xf32>) {
  return
}

func.func private @f_0(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
    %arg1: tensor<*xf32>) attributes {sdy.original_func_name = "f"} {
  return
}

func.func private @f_1(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}]>},
    %arg1: tensor<*xf32>) attributes {sdy.original_func_name = "f"} {
  return
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Unsharded unranked results alongside sharded ranked results do not query
// tensor rank; identical clones still merge and different shardings stay apart.
// CHECK-LABEL: func @mixed_ranked_and_unranked_results(
func.func @mixed_ranked_and_unranked_results(
    %arg0: tensor<8xf32>, %arg1: tensor<*xf32>)
    -> (tensor<8xf32>, tensor<*xf32>) {
  // CHECK-NEXT: %[[R0:.*]]:2 = call @f(%arg0, %arg1)
  // CHECK-NEXT: %[[R1:.*]]:2 = call @f(%[[R0]]#0, %[[R0]]#1)
  // CHECK-NEXT: %[[R2:.*]]:2 = call @f_1(%[[R1]]#0, %[[R1]]#1)
  // CHECK-NEXT: return %[[R2]]#0, %[[R2]]#1
  %0:2 = call @f(%arg0, %arg1) : (tensor<8xf32>, tensor<*xf32>) -> (tensor<8xf32>, tensor<*xf32>)
  %1:2 = call @f_0(%0#0, %0#1) : (tensor<8xf32>, tensor<*xf32>) -> (tensor<8xf32>, tensor<*xf32>)
  %2:2 = call @f_1(%1#0, %1#1) : (tensor<8xf32>, tensor<*xf32>) -> (tensor<8xf32>, tensor<*xf32>)
  return %2#0, %2#1 : tensor<8xf32>, tensor<*xf32>
}

func.func private @f(%arg0: tensor<8xf32>, %arg1: tensor<*xf32>)
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
        tensor<*xf32>) {
  return %arg0, %arg1 : tensor<8xf32>, tensor<*xf32>
}

func.func private @f_0(%arg0: tensor<8xf32>, %arg1: tensor<*xf32>)
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
        tensor<*xf32>) attributes {sdy.original_func_name = "f"} {
  return %arg0, %arg1 : tensor<8xf32>, tensor<*xf32>
}

func.func private @f_1(%arg0: tensor<8xf32>, %arg1: tensor<*xf32>)
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}]>},
        tensor<*xf32>) attributes {sdy.original_func_name = "f"} {
  return %arg0, %arg1 : tensor<8xf32>, tensor<*xf32>
}

// -----
sdy.mesh @mesh = <["a"=2]>

// Independent differences in non-debug argument, result, or function-level
// attributes/properties keep clones separate, while debug-only boundary
// differences still allow merging.
// CHECK-LABEL: func @different_function_and_boundary_attrs_stay_separate(
func.func @different_function_and_boundary_attrs_stay_separate(
    %arg0: tensor<8xf32>) -> tensor<8xf32> {
  // CHECK-NEXT: %[[C0:.*]] = call @f(%arg0)
  // CHECK-NEXT: %[[C1:.*]] = call @f_arg_attr(%[[C0]])
  // CHECK-NEXT: %[[C2:.*]] = call @f_res_attr(%[[C1]])
  // CHECK-NEXT: %[[C3:.*]] = call @f_no_inline(%[[C2]])
  // CHECK-NEXT: %[[C4:.*]] = call @f_exec_thread(%[[C3]])
  // CHECK-NEXT: %[[C5:.*]] = call @f(%[[C4]])
  // CHECK-NEXT: return %[[C5]]
  %0 = call @f(%arg0) : (tensor<8xf32>) -> tensor<8xf32>
  %1 = call @f_arg_attr(%0) : (tensor<8xf32>) -> tensor<8xf32>
  %2 = call @f_res_attr(%1) : (tensor<8xf32>) -> tensor<8xf32>
  %3 = call @f_no_inline(%2) : (tensor<8xf32>) -> tensor<8xf32>
  %4 = call @f_exec_thread(%3) : (tensor<8xf32>) -> tensor<8xf32>
  %5 = call @f_debug_only(%4) : (tensor<8xf32>) -> tensor<8xf32>
  return %5 : tensor<8xf32>
}

func.func private @f(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  return %arg0 : tensor<8xf32>
}

func.func private @f_arg_attr(
    %arg0: tensor<8xf32> {mhlo.parameter_replication = [true],
                          sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    attributes {sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}

func.func private @f_res_attr(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<8xf32> {mhlo.frontend_attributes = {_xla_compute_type = "host"},
                       sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    attributes {sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}

func.func private @f_no_inline(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    attributes {no_inline, sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}

func.func private @f_exec_thread(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    attributes {execution_thread = "sparsecore", sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}

func.func private @f_debug_only(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>,
                          sdy.sharding_origins = {a = "input: 0"}})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>,
                       sdy.sharding_origins = {a = "input: 0"}})
    attributes {sdy.original_func_name = "f"} {
  return %arg0 : tensor<8xf32>
}
