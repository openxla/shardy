// RUN: sdy_opt %s -sdy-pad-for-divisibility -split-input-file -verify-diagnostics | FileCheck %s

sdy.mesh @mesh_x2 = <["x"=2]>
sdy.mesh @mesh_x2_y2 = <["x"=2, "y"=2]>

// Indivisible communication-free reduce_window with non-zero init masks the
// padded input slots with init and preserves high padding because the padded
// input already produces the padded output shape directly.
// CHECK-LABEL: func @pad_reduce_window_comm_free_nonzero_init
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
// CHECK-SAME: -> tensor<7xi32>
func.func @pad_reduce_window_comm_free_nonzero_init(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<7xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<-100> : tensor<i32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : tensor<8xi32>
  // CHECK-NEXT: %[[C7:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // CHECK-NEXT: %[[BCAST7:.*]] = stablehlo.broadcast_in_dim %[[C7]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[CMP:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST7]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  // CHECK-NEXT: %[[BCAST_INIT:.*]] = stablehlo.broadcast_in_dim %[[INIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[CMP]], %[[SLICE]], %[[BCAST_INIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : tensor<8xi1>, tensor<8xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SEL]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 2>, padding = dense<[[1, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 2>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[MAX]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<8xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<8xi32>) -> tensor<7xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<7xi32>
  %in = stablehlo.slice %arg0 [0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<7xi32>
  %init = stablehlo.constant dense<-100> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    base_dilations = array<i64: 2>,
    padding = dense<[[1, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %m = stablehlo.maximum %a, %b : tensor<i32>
    stablehlo.return %m : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<7xi32>, tensor<i32>) -> tensor<7xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<7xi32>
  return %1 : tensor<7xi32>
}

// Indivisible output on a communication-free reduce_window with omitted padding
// materializes explicit high padding to produce the divisible output shape.
// CHECK-LABEL: func @pad_reduce_window_comm_free_indivisible_output
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
// CHECK-SAME: -> tensor<3xi32>
func.func @pad_reduce_window_comm_free_indivisible_output(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<3xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : tensor<8xi32>
  // CHECK-NEXT: %[[C7:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // CHECK-NEXT: %[[BCAST7:.*]] = stablehlo.broadcast_in_dim %[[C7]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[CMP:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST7]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  // CHECK-NEXT: %[[BCAST_INIT:.*]] = stablehlo.broadcast_in_dim %[[INIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[CMP]], %[[SLICE]], %[[BCAST_INIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : tensor<8xi1>, tensor<8xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SEL]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<4xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<4xi32>) -> tensor<3xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<3xi32>
  %in = stablehlo.slice %arg0 [0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<7xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<7xi32>, tensor<i32>) -> tensor<3xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// Unit output (origOut == 1) padded to 2 shards normalizes large stride to
// sIn * baseDil (4), avoiding huge high padding and keeping the local offset
// shift zero, while preserving discardable attributes.
// CHECK-LABEL: func @pad_reduce_window_unit_output_large_stride_and_attrs
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
// CHECK-SAME: -> tensor<1xi32>
func.func @pad_reduce_window_unit_output_large_stride_and_attrs(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<1xi32> {
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[INIT]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 4>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {mhlo.frontend_attributes = {foo = "bar"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<2xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1000000>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {mhlo.frontend_attributes = {foo = "bar"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<8xi32>, tensor<i32>) -> tensor<1xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// Unit output on dimension 1 with omitted window_strides fills untouched
// dimensions with 1, materializes stride sIn * baseDil (4) on dimension 1, and
// eliminates negative high padding.
// CHECK-LABEL: func @pad_reduce_window_unit_output_omitted_stride
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {"x"}]>})
// CHECK-SAME: -> tensor<2x1xi32>
func.func @pad_reduce_window_unit_output_omitted_stride(
    %arg0: tensor<2x8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {"x"}]>})
    -> tensor<2x1xi32> {
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[INIT]])
  // CHECK-SAME: <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 4>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {"x"}]>]>} : (tensor<2x8xi32>, tensor<i32>) -> tensor<2x2xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{}, {"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}, {}]> : tensor<2x2xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {}]>]>} : (tensor<2x2xi32>) -> tensor<2x1xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<2x1xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{
    padding = dense<[[0, 0], [0, -7]]> : tensor<2x2xi64>,
    window_dimensions = array<i64: 1, 1>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {"x"}]>]>}
  : (tensor<2x8xi32>, tensor<i32>) -> tensor<2x1xi32>
  %1 = sdy.all_gather [{}, {"x"}] %0 out_sharding=<@mesh_x2, [{}, {}]> : tensor<2x1xi32>
  return %1 : tensor<2x1xi32>
}

// Unit output with base_dilations > 1 normalizes stride to sIn * baseDil
// (2 * 3 = 6, distinct from 2 + 3 = 5).
// CHECK-LABEL: func @pad_reduce_window_unit_output_base_dilation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
// CHECK-SAME: -> tensor<1xi32>
func.func @pad_reduce_window_unit_output_base_dilation(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<1xi32> {
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[INIT]])
  // CHECK-SAME: <{base_dilations = array<i64: 3>, padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 6>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<2xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{
    base_dilations = array<i64: 3>,
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1000000>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// Unit output with zero-sized input (paddedIn == 0) falls back to normalizing
// stride to 1.
// CHECK-LABEL: func @pad_reduce_window_unit_output_zero_sized_input
// CHECK-SAME: (%[[ARG0:.*]]: tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
// CHECK-SAME: -> tensor<1xi32>
func.func @pad_reduce_window_unit_output_zero_sized_input(
    %arg0: tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<1xi32> {
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 3]]> : tensor<1x2xi64>, window_dimensions = array<i64: 2>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<0xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<2xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 100>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<0xi32>, tensor<i32>) -> tensor<1xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// Standalone unit output where paddedIn is not a multiple of paddedOut (5 % 2
// != 0, because the input is unsharded while the output is sharded on 2 devices)
// falls back to normalizing stride to 1 rather than floor(5 / 2) = 2.
// CHECK-LABEL: func @pad_reduce_window_unit_output_non_multiple_input
// CHECK-SAME: (%[[ARG0:.*]]: tensor<5xi32>) -> tensor<1xi32>
func.func @pad_reduce_window_unit_output_non_multiple_input(%arg0: tensor<5xi32>)
    -> tensor<1xi32> {
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[INIT]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 4>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<5xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<2xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%arg0, %init) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 4>,
    window_strides = array<i64: 100>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<5xi32>, tensor<i32>) -> tensor<1xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// When PaddingCache already records zero padding matching init (from
// sdy.all_slice), reduce_window skips redundant select masking.
// CHECK-LABEL: func @pad_reduce_window_cached_zero_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7xi32>) -> tensor<3xi32>
func.func @pad_reduce_window_cached_zero_padding(%arg0: tensor<7xi32>)
    -> tensor<3xi32> {
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[C0]], low = [0], high = [1], interior = [0] : (tensor<7xi32>, tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = sdy.all_slice [{"x"}] %[[PAD]] out_sharding=<@mesh_x2, [{"x"}]> : tensor<8xi32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<4xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<4xi32>) -> tensor<3xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<3xi32>
  %in = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xi32>
  %init = stablehlo.constant dense<0> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %sum = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<7xi32>, tensor<i32>) -> tensor<3xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// Sharded indivisible passthrough dimension (dim 0) alongside a windowed
// dimension (dim 1) only masks dim 1 and leaves dim 0 unmasked.
// CHECK-LABEL: func @pad_reduce_window_passthrough_batch_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2_y2, [{"x"}, {"y"}]>})
// CHECK-SAME: -> tensor<3x3xi32>
func.func @pad_reduce_window_passthrough_batch_dim(
    %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2_y2, [{"x"}, {"y"}]>})
    -> tensor<3x3xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:4, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : (tensor<4x8xi32>) -> tensor<4x8xi32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<-100> : tensor<i32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : tensor<4x8xi32>
  // CHECK-NEXT: %[[C7:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // CHECK-NEXT: %[[BCAST7:.*]] = stablehlo.broadcast_in_dim %[[C7]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : (tensor<i32>) -> tensor<4x8xi32>
  // CHECK-NEXT: %[[CMP:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST7]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : (tensor<4x8xi32>, tensor<4x8xi32>) -> tensor<4x8xi1>
  // CHECK-NEXT: %[[BCAST_INIT:.*]] = stablehlo.broadcast_in_dim %[[INIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : (tensor<i32>) -> tensor<4x8xi32>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[CMP]], %[[SLICE]], %[[BCAST_INIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : tensor<4x8xi1>, tensor<4x8xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SEL]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 0], [0, 2]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[MAX]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<4x4xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}, {"y"}] %[[RW]] out_sharding=<@mesh_x2_y2, [{}, {}]> : tensor<4x4xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:3, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<3x3xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<3x3xi32>
  %in = stablehlo.slice %arg0 [0:3, 0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>} : (tensor<4x8xi32>) -> tensor<3x7xi32>
  %init = stablehlo.constant dense<-100> : tensor<i32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    padding = dense<[[0, 0], [0, 0]]> : tensor<2x2xi64>,
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 3>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %m = stablehlo.maximum %a, %b : tensor<i32>
    stablehlo.return %m : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2_y2, [{"x"}, {"y"}]>]>}
  : (tensor<3x7xi32>, tensor<i32>) -> tensor<3x3xi32>
  %1 = sdy.all_gather [{"x"}, {"y"}] %0 out_sharding=<@mesh_x2_y2, [{}, {}]> : tensor<3x3xi32>
  return %1 : tensor<3x3xi32>
}

// Variadic reduce_window with heterogeneous element types and different init
// values reuses cached zero padding for input 0 and masks input 1 with init 1.
// CHECK-LABEL: func @pad_reduce_window_variadic
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7xf32>, %[[ARG1:.*]]: tensor<7xi32>)
// CHECK-SAME: -> (tensor<3xf32>, tensor<3xi32>)
func.func @pad_reduce_window_variadic(
    %arg0: tensor<7xf32>, %arg1: tensor<7xi32>)
    -> (tensor<3xf32>, tensor<3xi32>) {
  // CHECK-NEXT: %[[C0F:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[C0F]], low = [0], high = [1], interior = [0] : (tensor<7xf32>, tensor<f32>) -> tensor<8xf32>
  // CHECK-NEXT: %[[SLICE0:.*]] = sdy.all_slice [{"x"}] %[[PAD0]] out_sharding=<@mesh_x2, [{"x"}]> : tensor<8xf32>
  // CHECK-NEXT: %[[C0I:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PAD1:.*]] = stablehlo.pad %[[ARG1]], %[[C0I]], low = [0], high = [1], interior = [0] : (tensor<7xi32>, tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[SLICE1:.*]] = sdy.all_slice [{"x"}] %[[PAD1]] out_sharding=<@mesh_x2, [{"x"}]> : tensor<8xi32>
  // CHECK-NEXT: %[[INIT0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[INIT1:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : tensor<8xi32>
  // CHECK-NEXT: %[[C7:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // CHECK-NEXT: %[[BCAST7:.*]] = stablehlo.broadcast_in_dim %[[C7]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[CMP:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST7]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  // CHECK-NEXT: %[[BCAST_INIT1:.*]] = stablehlo.broadcast_in_dim %[[INIT1]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: %[[SEL1:.*]] = stablehlo.select %[[CMP]], %[[SLICE1]], %[[BCAST_INIT1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : tensor<8xi1>, tensor<8xi32>
  // CHECK-NEXT: %[[RW:.*]]:2 = "stablehlo.reduce_window"(%[[SLICE0]], %[[SEL1]], %[[INIT0]], %[[INIT1]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<f32>, %[[A1:.*]]: tensor<i32>, %[[B0:.*]]: tensor<f32>, %[[B1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[A0]], %[[B0]] : tensor<f32>
  // CHECK-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[A1]], %[[B1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]], %[[MAX]] : tensor<f32>, tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>, <@mesh_x2, [{"x"}]>]>} : (tensor<8xf32>, tensor<8xi32>, tensor<f32>, tensor<i32>) -> (tensor<4xf32>, tensor<4xi32>)
  // CHECK-NEXT: %[[AG0:.*]] = sdy.all_gather [{"x"}] %[[RW]]#0 out_sharding=<@mesh_x2, [{}]> : tensor<4xf32>
  // CHECK-NEXT: %[[TRIM0:.*]] = stablehlo.slice %[[AG0]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<4xf32>) -> tensor<3xf32>
  // CHECK-NEXT: %[[AG1:.*]] = sdy.all_gather [{"x"}] %[[RW]]#1 out_sharding=<@mesh_x2, [{}]> : tensor<4xi32>
  // CHECK-NEXT: %[[TRIM1:.*]] = stablehlo.slice %[[AG1]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<4xi32>) -> tensor<3xi32>
  // CHECK-NEXT: return %[[TRIM0]], %[[TRIM1]] : tensor<3xf32>, tensor<3xi32>
  %in0 = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xf32>
  %in1 = sdy.all_slice [{"x"}] %arg1 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xi32>
  %init0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init1 = stablehlo.constant dense<-1> : tensor<i32>
  %0, %1 = "stablehlo.reduce_window"(%in0, %in1, %init0, %init1) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%a0: tensor<f32>, %a1: tensor<i32>, %b0: tensor<f32>, %b1: tensor<i32>):
    %sum = stablehlo.add %a0, %b0 : tensor<f32>
    %max = stablehlo.maximum %a1, %b1 : tensor<i32>
    stablehlo.return %sum, %max : tensor<f32>, tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>, <@mesh_x2, [{"x"}]>]>}
  : (tensor<7xf32>, tensor<7xi32>, tensor<f32>, tensor<i32>) -> (tensor<3xf32>, tensor<3xi32>)
  %ag0 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<3xf32>
  %ag1 = sdy.all_gather [{"x"}] %1 out_sharding=<@mesh_x2, [{}]> : tensor<3xi32>
  return %ag0, %ag1 : tensor<3xf32>, tensor<3xi32>
}

// Padding an indivisible input when origPadHigh overshoots paddedOut and
// minPadHigh is negative prefers 0 high padding when it still yields paddedOut.
// CHECK-LABEL: func @pad_reduce_window_prefer_zero_high_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<5xf32>) -> tensor<2xf32>
func.func @pad_reduce_window_prefer_zero_high_pad(%arg0: tensor<5xf32>)
    -> tensor<2xf32> {
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[C0]], low = [0], high = [1], interior = [0] : (tensor<5xf32>, tensor<f32>) -> tensor<6xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = sdy.all_slice [{"x"}] %[[PAD]] out_sharding=<@mesh_x2, [{"x"}]> : tensor<6xf32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 4>}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<6xf32>, tensor<f32>) -> tensor<2xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<2xf32>
  // CHECK-NEXT: return %[[AG]] : tensor<2xf32>
  %in = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<5xf32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    padding = dense<[[0, 3]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 4>
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %sum = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<5xf32>, tensor<f32>) -> tensor<2xf32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<2xf32>
  return %1 : tensor<2xf32>
}

// Padding an indivisible input with zero-sized output adjusts high padding
// negatively to keep the output dimension zero-sized.
// CHECK-LABEL: func @pad_reduce_window_zero_sized_output
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3xf32>) -> tensor<0xf32>
func.func @pad_reduce_window_zero_sized_output(%arg0: tensor<3xf32>)
    -> tensor<0xf32> {
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[C0]], low = [0], high = [1], interior = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = sdy.all_slice [{"x"}] %[[PAD]] out_sharding=<@mesh_x2, [{"x"}]> : tensor<4xf32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, -1]]> : tensor<1x2xi64>, window_dimensions = array<i64: 4>}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<4xf32>, tensor<f32>) -> tensor<0xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<0xf32>
  // CHECK-NEXT: return %[[AG]] : tensor<0xf32>
  %in = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<3xf32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 4>
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %sum = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<3xf32>, tensor<f32>) -> tensor<0xf32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<0xf32>
  return %1 : tensor<0xf32>
}

// Present but empty optional padding and strides on a passthrough dimension
// are treated as default 0/1 without masking.
// CHECK-LABEL: func @pad_reduce_window_empty_optional_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
// CHECK-SAME: -> tensor<7xi32>
func.func @pad_reduce_window_empty_optional_padding(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<7xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<8xi32>
  %in = stablehlo.slice %arg0 [0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<7xi32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<-100> : tensor<i32>
  %init = stablehlo.constant dense<-100> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<> : tensor<0x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64>}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<i32>, %[[B:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[A]], %[[B]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[MAX]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    padding = dense<> : tensor<0x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64>
  }> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %m = stablehlo.maximum %a, %b : tensor<i32>
    stablehlo.return %m : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<7xi32>, tensor<i32>) -> tensor<7xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<8xi32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<8xi32>) -> tensor<7xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<7xi32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<7xi32>
  return %1 : tensor<7xi32>
}

// Mixed-precision reduce_window succeeds when PaddingCache already matches
// the init value (no select masking needed).
// CHECK-LABEL: func @pad_reduce_window_mixed_precision_cached_zero
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7xbf16>) -> tensor<3xf32>
func.func @pad_reduce_window_mixed_precision_cached_zero(%arg0: tensor<7xbf16>)
    -> tensor<3xf32> {
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[C0]], low = [0], high = [1], interior = [0] : (tensor<7xbf16>, tensor<bf16>) -> tensor<8xbf16>
  // CHECK-NEXT: %[[SLICE:.*]] = sdy.all_slice [{"x"}] %[[PAD]] out_sharding=<@mesh_x2, [{"x"}]> : tensor<8xbf16>
  %in = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xbf16>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[INIT]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[A:.*]]: tensor<f32>, %[[B:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[A]], %[[B]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xbf16>, tensor<f32>) -> tensor<4xf32>
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %sum = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<7xbf16>, tensor<f32>) -> tensor<3xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}] %[[RW]] out_sharding=<@mesh_x2, [{}]> : tensor<4xf32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}]>]>} : (tensor<4xf32>) -> tensor<3xf32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<3xf32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<3xf32>
  return %1 : tensor<3xf32>
}

// -----

sdy.mesh @mesh_x2 = <["x"=2]>

// Mixed-precision reduce_window requiring init-value masking fails legalization
// cleanly rather than emitting an invalid broadcast_in_dim.
func.func @pad_reduce_window_mixed_precision_masking_unsupported(
    %arg0: tensor<8xbf16> {sdy.sharding = #sdy.sharding<@mesh_x2, [{"x"}]>})
    -> tensor<3xf32> {
  %in = stablehlo.slice %arg0 [0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>} : (tensor<8xbf16>) -> tensor<7xbf16>
  %init = stablehlo.constant dense<-1.000000e+00> : tensor<f32>
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window'}}
  %0 = "stablehlo.reduce_window"(%in, %init) <{
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %sum = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>]>}
  : (tensor<7xbf16>, tensor<f32>) -> tensor<3xf32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh_x2, [{}]> : tensor<3xf32>
  return %1 : tensor<3xf32>
}

// -----

sdy.mesh @mesh_x2 = <["x"=2]>

// Variadic reduce_window with mismatched padded input shapes (sharded vs
// unsharded inputs) fails legalization cleanly.
func.func @pad_reduce_window_variadic_mismatched_input_padding(
    %arg0: tensor<7xf32>, %arg1: tensor<7xi32>)
    -> (tensor<7xf32>, tensor<7xi32>) {
  %in0 = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xf32>
  %init0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init1 = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window'}}
  %0:2 = "stablehlo.reduce_window"(%in0, %arg1, %init0, %init1) <{
    window_dimensions = array<i64: 1>
  }> ({
  ^bb0(%a0: tensor<f32>, %a1: tensor<i32>, %b0: tensor<f32>, %b1: tensor<i32>):
    %s0 = stablehlo.add %a0, %b0 : tensor<f32>
    %s1 = stablehlo.add %a1, %b1 : tensor<i32>
    stablehlo.return %s0, %s1 : tensor<f32>, tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>, <@mesh_x2, [{"x"}]>]>}
  : (tensor<7xf32>, tensor<7xi32>, tensor<f32>, tensor<i32>)
    -> (tensor<7xf32>, tensor<7xi32>)
  %r0 = sdy.all_gather [{"x"}] %0#0 out_sharding=<@mesh_x2, [{}]> : tensor<7xf32>
  %r1 = sdy.all_gather [{"x"}] %0#1 out_sharding=<@mesh_x2, [{}]> : tensor<7xi32>
  return %r0, %r1 : tensor<7xf32>, tensor<7xi32>
}

// -----

sdy.mesh @mesh_x2 = <["x"=2]>

// Variadic reduce_window with mismatched padded result shapes (sharded vs
// unsharded results) fails legalization cleanly.
func.func @pad_reduce_window_variadic_mismatched_result_padding(
    %arg0: tensor<7xf32>, %arg1: tensor<7xi32>)
    -> (tensor<7xf32>, tensor<7xi32>) {
  %in0 = sdy.all_slice [{"x"}] %arg0 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xf32>
  %in1 = sdy.all_slice [{"x"}] %arg1 out_sharding=<@mesh_x2, [{"x"}]> : tensor<7xi32>
  %init0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %init1 = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window'}}
  %0:2 = "stablehlo.reduce_window"(%in0, %in1, %init0, %init1) <{
    window_dimensions = array<i64: 1>
  }> ({
  ^bb0(%a0: tensor<f32>, %a1: tensor<i32>, %b0: tensor<f32>, %b1: tensor<i32>):
    %s0 = stablehlo.add %a0, %b0 : tensor<f32>
    %s1 = stablehlo.add %a1, %b1 : tensor<i32>
    stablehlo.return %s0, %s1 : tensor<f32>, tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{"x"}]>, <@mesh_x2, [{}]>]>}
  : (tensor<7xf32>, tensor<7xi32>, tensor<f32>, tensor<i32>)
    -> (tensor<7xf32>, tensor<7xi32>)
  %r0 = sdy.all_gather [{"x"}] %0#0 out_sharding=<@mesh_x2, [{}]> : tensor<7xf32>
  return %r0, %0#1 : tensor<7xf32>, tensor<7xi32>
}
