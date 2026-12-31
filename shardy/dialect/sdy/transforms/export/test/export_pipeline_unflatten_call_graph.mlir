// RUN: sdy_opt %s -split-input-file -sdy-export-pipeline | FileCheck %s --check-prefix=DEFAULT
// RUN: sdy_opt %s -split-input-file -sdy-export-pipeline='unflatten-call-graph=true' | FileCheck %s --check-prefixes=CHECK,TRUNC
// RUN: sdy_opt %s -split-input-file -sdy-export-pipeline='unflatten-call-graph=true update-non-divisible-input-output-shardings=false' | FileCheck %s --check-prefixes=CHECK,NO-TRUNC

sdy.mesh @mesh = <["a"=2, "b"=2]>

// By default, export leaves the call graph intact. With unflattening enabled,
// closing shardings lets us merge clones that differ only in open/closed
// dimensions or replicated axes.
// DEFAULT-LABEL: func @main(
// DEFAULT-NEXT: %[[C0:.*]] = call @bar_0(%arg0)
// DEFAULT-NEXT: call @bar_1(%[[C0]])
// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_0(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {?}], replicated={"b"}>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @bar_0
// CHECK-SAME:    (%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>}) {
func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// DEFAULT-LABEL: func private @bar_1(
// DEFAULT-SAME: sdy.original_func_name = "bar"
// CHECK-NOT: func private @bar_1
func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}], replicated={"b"}>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}], replicated={"b"}>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {?}], replicated={"b"}>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// Symbol DCE also removes unrelated private functions when enabled.
// DEFAULT-LABEL: func private @unused_private(
// CHECK-NOT: func private @unused_private(
func.func private @unused_private() {
  return
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones with distinct closed shardings remain separate.
// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[R:.*]] = sdy.reshard %[[C0]] <mesh<["a"=2, "b"=2]>, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @bar_1(%[[R]]) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @bar_0
// CHECK-SAME:    (%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>}) {
func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @bar_1
// CHECK-SAME:    (%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>}) {
func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Clones whose non-divisible input/output shardings truncate to the same
// boundary sharding still remain separate when their body shardings differ
// (even when the truncated clone `@bar_1` is called before `@bar_0`), avoiding
// routing `@bar_0`'s call site through `@bar_1`'s body sharding.
// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // TRUNC-NEXT: %[[C1:.*]] = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // TRUNC-NEXT: %[[C0:.*]] = call @bar_0(%[[C1]]) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // TRUNC-NEXT: return %[[C0]] : tensor<3x8xf32>
  // NO-TRUNC: call @bar_1(
  // NO-TRUNC: call @bar_0(
  %0 = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  %1 = call @bar_0(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  return %1 : tensor<3x8xf32>
}

// CHECK-LABEL: func private @bar_0
// CHECK-SAME:    (%arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>})
// CHECK-SAME:    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>}) {
// CHECK-NEXT:    %[[ABS0:.*]] = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>]>} : tensor<3x8xf32>
// CHECK-NEXT:    return %[[ABS0]] : tensor<3x8xf32>
func.func private @bar_0(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

// CHECK-LABEL: func private @bar_1
// TRUNC-SAME:    (%arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>})
// TRUNC-SAME:    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>}) {
// NO-TRUNC-SAME: (%arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {"b"}]>})
// NO-TRUNC-SAME: -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {"b"}]>}) {
// CHECK-NEXT:    %[[ABS1:.*]] = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {"b"}]>]>} : tensor<3x8xf32>
// CHECK-NEXT:    return %[[ABS1]] : tensor<3x8xf32>
func.func private @bar_1(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : tensor<3x8xf32>
  return %0 : tensor<3x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// With unflattening enabled, clones with matching bodies merge only when
// truncating non-divisible input/output shardings makes their boundaries match.
// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>}) {
  // TRUNC-NEXT: %[[C0:.*]] = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // TRUNC-NEXT: %[[C1:.*]] = call @bar_0(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  // TRUNC-NEXT: return %[[C1]] : tensor<3x8xf32>
  // NO-TRUNC: call @bar_0(%arg0)
  // NO-TRUNC: call @bar_1(
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  %1 = call @bar_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<3x8xf32>) -> tensor<3x8xf32>
  return %1 : tensor<3x8xf32>
}

// CHECK-LABEL: func private @bar_0
// CHECK-SAME:    (%arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>})
// CHECK-SAME:    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {"b"}]>}) {
func.func private @bar_0(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  return %arg0 : tensor<3x8xf32>
}

// TRUNC-NOT: func private @bar_1
// NO-TRUNC-LABEL: func private @bar_1
// NO-TRUNC-SAME: (%arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {"b"}]>})
// NO-TRUNC-SAME: -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {"b"}]>}) {
func.func private @bar_1(
    %arg0: tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<3x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    attributes {sdy.original_func_name = "bar"} {
  return %arg0 : tensor<3x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// Nested flattened calls (@main -> @foo_0/@foo_1 -> @bar_0/@bar_1) whose
// clones differ only in open/closed dimensions merge across both call levels.
// SymbolDCEPass removes both redundant clones.
// CHECK-LABEL: func @main
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[C0:.*]] = call @foo_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[C1:.*]] = call @foo_0(%[[C0]]) {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[C1]] : tensor<8x8xf32>
  %0 = call @foo_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = call @foo_1(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {?}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @foo_0
// CHECK-SAME:    (%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>}) {
func.func private @foo_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    attributes {sdy.original_func_name = "foo"} {
  // CHECK-NEXT: %[[B:.*]] = call @bar_0(%arg0)
  // CHECK-NEXT: return %[[B]]
  %0 = call @bar_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-NOT: func private @foo_1
func.func private @foo_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>})
    attributes {sdy.original_func_name = "foo"} {
  %0 = call @bar_1(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {?}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func private @bar_0
// CHECK-SAME:    (%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>}) {
func.func private @bar_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-NOT: func private @bar_1
func.func private @bar_1(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>})
    attributes {sdy.original_func_name = "bar"} {
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {?}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// By default, standalone export preserves unreferenced `nested` functions
// used by embedded callers while still closing their shardings.
// DEFAULT-LABEL: func nested @offload_entry
// DEFAULT-SAME:    (%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>})
// DEFAULT-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>}) {
func.func nested @offload_entry(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>}) {
  // DEFAULT-NEXT: %[[ABS:.*]] = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>]>} : tensor<8x8xf32>
  // DEFAULT-NEXT: return %[[ABS]] : tensor<8x8xf32>
  %0 = stablehlo.abs %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {?}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}
