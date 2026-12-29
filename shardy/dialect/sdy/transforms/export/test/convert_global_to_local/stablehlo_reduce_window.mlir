// RUN: sdy_opt %s -sdy-convert-global-to-local -split-input-file -verify-diagnostics | FileCheck %s

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @mesh_1 = <["one"=1]>
sdy.mesh @mesh_4 = <["x"=4]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// CHECK-LABEL: func @batch_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x16x16x8xf32>
// CHECK-SAME: -> (tensor<16x8x8x8xf32>
func.func @batch_sharded(
    %arg0: tensor<32x16x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}, {}]>})
    -> (tensor<32x8x8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]]) <{
  // CHECK-SAME:   padding = dense<{{\[\[}}0, 0], [1, 1], [1, 1], [0, 0]]> : tensor<4x2xi64>,
  // CHECK-SAME:   window_dimensions = array<i64: 1, 3, 3, 1>,
  // CHECK-SAME:   window_strides = array<i64: 1, 2, 2, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<f32>, %[[ARG2:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[ARG1]], %[[ARG2]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[MAX]] : tensor<f32>
  // CHECK-NEXT: })
  // CHECK-SAME: (tensor<16x16x16x8xf32>, tensor<f32>) -> tensor<16x8x8x8xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 0], [1, 1], [1, 1], [0, 0]]> : tensor<4x2xi64>,
    window_dimensions = array<i64: 1, 3, 3, 1>,
    window_strides = array<i64: 1, 2, 2, 1>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {}, {}]>]>}
  : (tensor<32x16x16x8xf32>, tensor<f32>) -> tensor<32x8x8x8xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<16x8x8x8xf32>
  return %0 : tensor<32x8x8x8xf32>
}

// CHECK-LABEL: func @reduce_window_stride_greater_than_window
// CHECK-SAME: (%[[ARG0:[^ :]+]]: tensor<16x16xf32> {{.*}}) -> (tensor<16x8xf32> {{.*}})
func.func @reduce_window_stride_greater_than_window(
    %arg0: tensor<16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]]) <{
  // CHECK-SAME:   padding = dense<0> : tensor<2x2xi64>,
  // CHECK-SAME:   window_dimensions = array<i64: 1, 2>,
  // CHECK-SAME:   window_strides = array<i64: 1, 2>}>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<0> : tensor<2x2xi64>,
    window_dimensions = array<i64: 1, 2>,
    window_strides = array<i64: 1, 2>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>}
  : (tensor<16x32xf32>, tensor<f32>) -> tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}

// CHECK-LABEL: func @reduce_window_empty_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x16xf32>
// CHECK-SAME: -> (tensor<16x8xf32>
func.func @reduce_window_empty_padding(
    %arg0: tensor<16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<> : tensor<0x2xi64>, window_dimensions = array<i64: 1, 2>, window_strides = array<i64: 1, 2>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<f32>, %[[ARG2:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[ARG1]], %[[ARG2]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[MAX]] : tensor<f32>
  // CHECK-NEXT: })
  // CHECK-SAME: : (tensor<16x16xf32>, tensor<f32>) -> tensor<16x8xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<> : tensor<0x2xi64>,
    window_dimensions = array<i64: 1, 2>,
    window_strides = array<i64: 1, 2>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>}
  : (tensor<16x32xf32>, tensor<f32>) -> tensor<16x16xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<16x8xf32>
  return %0 : tensor<16x16xf32>
}

// Uniform communication-free dilated+padded reduce_window (sIn * baseDil ==
// sOut * stride) lowers directly to local reduce_window with local padding
// [[1, 0]] and no dynamic_slice.
// CHECK-LABEL: func @reduce_window_comm_free_uniform_dilated_padded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_uniform_dilated_padded(
    %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 2>, padding = dense<[[1, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 2>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<f32>, %[[RARG1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xf32>, tensor<f32>) -> tensor<2xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 2>,
    padding = dense<[[1, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xf32>
  return %0 : tensor<4xf32>
}

// Non-uniform communication-free reduce_window with (sIn * baseDil) % stride
// == 0 keeps base_dilations fused and slices the local output via
// dynamic_slice.
// CHECK-LABEL: func @reduce_window_comm_free_post_op_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_post_op_slice(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3>, padding = dense<1> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<6xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[1, 0]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], sizes = [5] : (tensor<6xi32>, tensor<i32>) -> tensor<5xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 3>,
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<10xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<5xi32>
  return %0 : tensor<10xi32>
}

// Non-uniform communication-free reduce_window with (sIn * baseDil) % stride
// != 0 pads and dynamically slices the local input before running local
// reduce_window with zero padding.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_slice(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0], high = [2], interior = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<6xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] : (tensor<6xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<8xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Variadic communication-free reduce_window hoists pre-op slice offset lookup
// across inputs and preserves discardable attributes.
// CHECK-LABEL: func @reduce_window_comm_free_variadic_pre_op_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_variadic_pre_op_slice(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %arg1: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
        tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst0 = stablehlo.constant dense<0> : tensor<i32>
  %cst1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST0]], low = [0], high = [2], interior = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<6xi32>
  // CHECK-NEXT: %[[SLICE0:.*]] = stablehlo.dynamic_slice %[[PAD0]], %[[OFF]], sizes = [4] : (tensor<6xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: %[[PAD1:.*]] = stablehlo.pad %[[ARG1]], %[[CST1]], low = [0], high = [2], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<6xf32>
  // CHECK-NEXT: %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], %[[OFF]], sizes = [4] : (tensor<6xf32>, tensor<i32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[RES:.*]]:2 = "stablehlo.reduce_window"(%[[SLICE0]], %[[SLICE1]], %[[CST0]], %[[CST1]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<i32>, %[[A1:.*]]: tensor<f32>, %[[B0:.*]]: tensor<i32>, %[[B1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[A0]], %[[B0]] : tensor<i32>
  // CHECK-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[A1]], %[[B1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD0]], %[[ADD1]] : tensor<i32>, tensor<f32>
  // CHECK-NEXT: }) {mhlo.frontend_attributes = {foo = "bar"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<4xi32>, tensor<4xf32>, tensor<i32>, tensor<f32>) -> (tensor<2xi32>, tensor<2xf32>)
  %0:2 = "stablehlo.reduce_window"(%arg0, %arg1, %cst0, %cst1) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%a0: tensor<i32>, %a1: tensor<f32>, %b0: tensor<i32>, %b1: tensor<f32>):
    %s0 = stablehlo.add %a0, %b0 : tensor<i32>
    %s1 = stablehlo.add %a1, %b1 : tensor<f32>
    stablehlo.return %s0, %s1 : tensor<i32>, tensor<f32>
  }) {mhlo.frontend_attributes = {foo = "bar"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>}
  : (tensor<8xi32>, tensor<8xf32>, tensor<i32>, tensor<f32>) -> (tensor<4xi32>, tensor<4xf32>)
  // CHECK-NEXT: return %[[RES]]#0, %[[RES]]#1 : tensor<2xi32>, tensor<2xf32>
  return %0#0, %0#1 : tensor<4xi32>, tensor<4xf32>
}

// Communication-free stride-2 window-1 reduce_window with diff == 0 takes the
// generic passthrough lowering path without introducing negative high padding.
// CHECK-LABEL: func @reduce_window_comm_free_diff_zero_stride2_no_neg_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_diff_zero_stride2_no_neg_pad(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<1xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<1xi32>
  return %0 : tensor<2xi32>
}

// Communication-free reduce_window with base_dilations > 1 and
// (sIn * baseDil) % stride != 0 moves base dilation into pre-op interior
// padding and resets local base_dilations to 1.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_base_dilation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_base_dilation(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0], high = [3], interior = [1] : (tensor<2xi32>, tensor<i32>) -> tensor<6xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] : (tensor<6xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 1>, padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 2>,
    padding = dense<[[0, 3]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Variadic communication-free reduce_window with post-op slice and diff < 0
// shares the per-device post-op offset lookup across all results.
// CHECK-LABEL: func @reduce_window_comm_free_variadic_post_op_slice_neg_diff
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}, tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_variadic_post_op_slice_neg_diff(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
        tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst0 = stablehlo.constant dense<0> : tensor<i32>
  %cst1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[RW:.*]]:2 = "stablehlo.reduce_window"(%[[ARG0]], %[[ARG1]], %[[CST0]], %[[CST1]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 2>, padding = dense<2> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<i32>, %[[A1:.*]]: tensor<f32>, %[[B0:.*]]: tensor<i32>, %[[B1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[A0]], %[[B0]] : tensor<i32>
  // CHECK-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[A1]], %[[B1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD0]], %[[ADD1]] : tensor<i32>, tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<2xf32>, tensor<i32>, tensor<f32>) -> (tensor<4xi32>, tensor<4xf32>)
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 1]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES0:.*]] = stablehlo.dynamic_slice %[[RW]]#0, %[[OFF]], sizes = [3] : (tensor<4xi32>, tensor<i32>) -> tensor<3xi32>
  // CHECK-NEXT: %[[RES1:.*]] = stablehlo.dynamic_slice %[[RW]]#1, %[[OFF]], sizes = [3] : (tensor<4xf32>, tensor<i32>) -> tensor<3xf32>
  %0:2 = "stablehlo.reduce_window"(%arg0, %arg1, %cst0, %cst1) <{
    base_dilations = array<i64: 2>,
    padding = dense<[[2, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%a0: tensor<i32>, %a1: tensor<f32>, %b0: tensor<i32>, %b1: tensor<f32>):
    %s0 = stablehlo.add %a0, %b0 : tensor<i32>
    %s1 = stablehlo.add %a1, %b1 : tensor<f32>
    stablehlo.return %s0, %s1 : tensor<i32>, tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>, <@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<4xf32>, tensor<i32>, tensor<f32>) -> (tensor<6xi32>, tensor<6xf32>)
  // CHECK-NEXT: return %[[RES0]], %[[RES1]] : tensor<3xi32>, tensor<3xf32>
  return %0#0, %0#1 : tensor<6xi32>, tensor<6xf32>
}

// Mixed 2D reduce_window with one pre-op dim and one post-op dim reuses a
// single stablehlo.partition_id across both offset lookups.
// CHECK-LABEL: func @reduce_window_comm_free_mixed_pre_and_post_op
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>})
// CHECK-SAME: -> (tensor<2x5xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>})
func.func @reduce_window_comm_free_mixed_pre_and_post_op(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>})
    -> (tensor<4x10xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[PRE_TBL:.*]] = stablehlo.constant dense<[0, 0, 2, 2]> : tensor<4xi32>
  // CHECK-NEXT: %[[PRE_1D:.*]] = stablehlo.dynamic_slice %[[PRE_TBL]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[PRE_OFF:.*]] = stablehlo.reshape %[[PRE_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<4x2xi32>, tensor<i32>) -> tensor<6x2xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[PRE_OFF]], %[[C0]], sizes = [4, 2] : (tensor<6x2xi32>, tensor<i32>, tensor<i32>) -> tensor<4x2xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 1, 3>, padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 3, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>} : (tensor<4x2xi32>, tensor<i32>) -> tensor<2x6xi32>
  // CHECK-NEXT: %[[POST_C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[POST_TBL:.*]] = stablehlo.constant dense<[1, 0, 1, 0]> : tensor<4xi32>
  // CHECK-NEXT: %[[POST_1D:.*]] = stablehlo.dynamic_slice %[[POST_TBL]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[POST_OFF:.*]] = stablehlo.reshape %[[POST_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[RW]], %[[POST_C0]], %[[POST_OFF]], sizes = [2, 5] : (tensor<2x6xi32>, tensor<i32>, tensor<i32>) -> tensor<2x5xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 1, 3>,
    padding = dense<[[0, 2], [0, 0]]> : tensor<2x2xi64>,
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 3, 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>}
  : (tensor<8x4xi32>, tensor<i32>) -> tensor<4x10xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x5xi32>
  return %0 : tensor<4x10xi32>
}

// Post-op slice clamps gratuitous negative safePadHigh in (-stride, 0) to 0
// while preserving local output shape.
// CHECK-LABEL: func @reduce_window_comm_free_post_op_clamp_neg_high_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_post_op_clamp_neg_high_pad(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3>, padding = dense<[[2, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<3xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[1, 0]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], sizes = [2] : (tensor<3xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 3>,
    padding = dense<[[0, -3]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Mixed-precision reduce_window widens local input to the reducer element
// type before pre-op stablehlo.pad.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_mixed_precision
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_mixed_precision(
    %arg0: tensor<8xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[CVT:.*]] = stablehlo.convert %[[ARG0]] : (tensor<4xbf16>) -> tensor<4xf32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[CVT]], %[[CST]], low = [0], high = [2], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<6xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] : (tensor<6xf32>, tensor<i32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<f32>, %[[RARG1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xf32>, tensor<f32>) -> tensor<2xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<8xbf16>, tensor<f32>) -> tensor<4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xf32>
  return %0 : tensor<4xf32>
}

// Mixed-precision reduce_window with narrower init_value widens only the
// scalar padding value to the reducer element type without truncating input.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_mixed_precision_narrow_init
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_mixed_precision_narrow_init(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[CVT_PAD:.*]] = stablehlo.convert %[[CST]] : (tensor<bf16>) -> tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CVT_PAD]], low = [0], high = [2], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<6xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] : (tensor<6xf32>, tensor<i32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<f32>, %[[RARG1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xf32>, tensor<bf16>) -> tensor<2xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<8xf32>, tensor<bf16>) -> tensor<4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xf32>
  return %0 : tensor<4xf32>
}

// Mixed-precision reduce_window with f16 input, bf16 init_value, and f32
// reducer widens both input and padding value to f32 before pre-op pad.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_mixed_precision_f16_bf16_to_f32
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xf16> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_mixed_precision_f16_bf16_to_f32(
    %arg0: tensor<8xf16> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[CVT_IN:.*]] = stablehlo.convert %[[ARG0]] : (tensor<4xf16>) -> tensor<4xf32>
  // CHECK-NEXT: %[[CVT_PAD:.*]] = stablehlo.convert %[[CST]] : (tensor<bf16>) -> tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[CVT_IN]], %[[CVT_PAD]], low = [0], high = [2], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<6xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] : (tensor<6xf32>, tensor<i32>) -> tensor<4xf32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<f32>, %[[RARG1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xf32>, tensor<bf16>) -> tensor<2xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<8xf16>, tensor<bf16>) -> tensor<4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xf32>
  return %0 : tensor<4xf32>
}

// Size-1 axis present only on input is skipped without tripping the sharding
// axis equality check.
// CHECK-LABEL: func @reduce_window_comm_free_size_one_axis_mismatch
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_1, [{"one"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh_1, [{}]>})
func.func @reduce_window_comm_free_size_one_axis_mismatch(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_1, [{"one"}]>})
    -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh_1, [{}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME: <{window_dimensions = array<i64: 3>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_1, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    window_dimensions = array<i64: 3>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_1, [{}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<2xi32>
}

// sOut == 0 with negative local padded length and sInDilated < dilatedWin
// resets local padding to [0, 0].
// CHECK-LABEL: func @reduce_window_comm_free_sout_zero_pad_zero
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_sout_zero_pad_zero(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 4>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<0xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, -3]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 4>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<0xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<0xi32>
  return %0 : tensor<0xi32>
}

// sOut == 0 with negative local padded length and sInDilated >= dilatedWin
// sets local padding to [0, -sInDilated].
// CHECK-LABEL: func @reduce_window_comm_free_sout_zero_neg_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_sout_zero_neg_pad(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, -2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 2>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<0xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, -3]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<0xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<0xi32>
  return %0 : tensor<0xi32>
}

// sIn == 0 with sOut > 0 sets local padding to [0, sFootprintDilated].
// CHECK-LABEL: func @reduce_window_comm_free_sin_zero_sout_pos
// CHECK-SAME: (%[[ARG0:.*]]: tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_sin_zero_sout_pos(
    %arg0: tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 3]]> : tensor<1x2xi64>, window_dimensions = array<i64: 2>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<0xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 5]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<0xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Per-device slice offset exceeding INT32_MAX (2147483648) uses i64 offsets.
// CHECK-LABEL: func @reduce_window_comm_free_i64_offsets
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2147483649xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_i64_offsets(
    %arg0: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4294967298xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME: <{base_dilations = array<i64: 4294967297>, padding = dense<2147483648> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<4294967297xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[2147483648, 0]> : tensor<2xi64>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi64>, tensor<ui32>) -> tensor<1xi64>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi64>) -> tensor<i64>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], sizes = [2147483649] : (tensor<4294967297xi32>, tensor<i64>) -> tensor<2147483649xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 4294967297>,
    padding = dense<0> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<2xi32>, tensor<i32>) -> tensor<4294967298xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2147483649xi32>
  return %0 : tensor<4294967298xi32>
}

// Trailing all-padding shards on the post-op path (post-divisibility-padding
// from origIn = 1) clamp local low padding to -sInDilated (-1) instead of
// growing the local buffer with shardCount.
// CHECK-LABEL: func @reduce_window_comm_free_post_op_clamp_trailing_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
// CHECK-SAME: -> (tensor<10xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
func.func @reduce_window_comm_free_post_op_clamp_trailing_padding(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
    -> (tensor<40xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 10]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<11xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 1, 1, 1]> : tensor<4xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], sizes = [10] : (tensor<11xi32>, tensor<i32>) -> tensor<10xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 36]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<40xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10xi32>
  return %0 : tensor<40xi32>
}

// Post-op clamping with stride = 2, base dilation = 3, and positive diff (+4)
// preserves congruence modulo stride on both ends: raw local low padding
// [-7, -3, 1, 5] clamps to [-5, -3, 1, 3] for sInDilated = 4 and
// sFootprintDilated = 2.
// CHECK-LABEL: func @reduce_window_comm_free_post_op_clamp_both_sides_strided
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
// CHECK-SAME: -> (tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
func.func @reduce_window_comm_free_post_op_clamp_both_sides_strided(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME: <{base_dilations = array<i64: 3>, padding = dense<3> : tensor<1x2xi64>, window_dimensions = array<i64: 2>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<5xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[4, 3, 1, 0]> : tensor<4xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], sizes = [1] : (tensor<5xi32>, tensor<i32>) -> tensor<1xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 3>,
    padding = dense<-7> : tensor<1x2xi64>,
    window_dimensions = array<i64: 2>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>}
  : (tensor<8xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<1xi32>
  return %0 : tensor<4xi32>
}

// Trailing all-padding shards on the pre-op path (post-divisibility-padding
// from origIn = 1) clamp local low padding to -sInDilated (-1), bounding high
// padding on stablehlo.pad to 4.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_clamp_trailing_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_clamp_trailing_padding(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
    -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 1, 1, 1]> : tensor<4xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0], high = [4], interior = [0] : (tensor<1xi32>, tensor<i32>) -> tensor<5xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] : (tensor<5xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 18]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<8xi32>
}

// Leading all-padding shards on the pre-op path clamp local low padding to
// sFootprintDilated (1), bounding low padding on stablehlo.pad to 1.
// CHECK-LABEL: func @reduce_window_comm_free_pre_op_clamp_leading_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
// CHECK-SAME: -> (tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
func.func @reduce_window_comm_free_pre_op_clamp_leading_padding(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 1]> : tensor<4xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [1], high = [0], interior = [0] : (tensor<1xi32>, tensor<i32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [1] : (tensor<2xi32>, tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[CST]])
  // CHECK-SAME: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 5>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<1xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[12, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 5>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<1xi32>
  return %0 : tensor<4xi32>
}

// When every shard clamps to the same trailing all-padding offset (-1), local
// padding collapses to [[-1, 2]] without emitting a dynamic_slice.
// CHECK-LABEL: func @reduce_window_comm_free_uniform_all_padding_collapse
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
func.func @reduce_window_comm_free_uniform_all_padding_collapse(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>})
    -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[-1, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[-10, 14]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<8xi32>
}

// When every shard clamps to the same leading all-padding offset (3), uniform
// negative high padding in (-stride, 0) clamps to 0 without pad or slice ops.
// CHECK-LABEL: func @reduce_window_comm_free_uniform_all_padding_clamp_neg_high_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_uniform_all_padding_clamp_neg_high_pad(
    %arg0: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[3, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[10, -5]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<2xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Uniform leading all-padding collapse on the post-op path drops the non-zero
// remainder modulo stride (raw [16, 12] both clamp to 8 for stride = 4) and
// clamps high padding to 0 because sInDilated (1) < stride (4).
// CHECK-LABEL: func @reduce_window_comm_free_uniform_leading_post_op_drop_remainder
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_uniform_leading_post_op_drop_remainder(
    %arg0: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 4>, padding = dense<[[5, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 4>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 4>,
    padding = dense<[[16, -6]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 4>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<2xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Uniform leading all-padding collapse on the post-op path drops the non-zero
// remainder modulo stride (raw [8, 6] both clamp to 4 for stride = 2) and sets
// high padding to -sInDilated (-2) because sInDilated (2) >= stride (2).
// CHECK-LABEL: func @reduce_window_comm_free_uniform_leading_post_op_neg_high_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_uniform_leading_post_op_neg_high_pad(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[3, -2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[8, -5]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 2>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// Uniform trailing all-padding collapse on the post-op path drops the non-zero
// remainder modulo stride (raw [-12, -16] both clamp to -4 for stride = 4) and
// emits [[-1, 5]] directly.
// CHECK-LABEL: func @reduce_window_comm_free_uniform_trailing_post_op_drop_remainder
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// CHECK-SAME: -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reduce_window_comm_free_uniform_trailing_post_op_drop_remainder(
    %arg0: tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 4>, padding = dense<[[-1, 5]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 4>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<1xi32>, tensor<i32>) -> tensor<2xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 4>,
    padding = dense<[[-12, 22]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 4>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<2xi32>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %0 : tensor<4xi32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

// Dynamic unsharded dimension with non-uniform communication-free window fails
// conversion cleanly because dynamic_slice requires static slice sizes.
func.func @reduce_window_comm_free_dynamic_shape_unsupported(
    %arg0: tensor<4x?xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<10x?xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window' that was explicitly marked illegal}}
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    base_dilations = array<i64: 3, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>}
  : (tensor<4x?xi32>, tensor<i32>) -> tensor<10x?xi32>
  return %0 : tensor<10x?xi32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

// Mixed-precision reduce_window where widening input to the reducer element
// type would lose precision fails conversion instead of truncating input.
func.func @reduce_window_comm_free_pre_op_mixed_precision_narrowing_unsupported(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window' that was explicitly marked illegal}}
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<bf16>, %arg2: tensor<bf16>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<bf16>
    stablehlo.return %1 : tensor<bf16>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  : (tensor<8xf32>, tensor<bf16>) -> tensor<4xbf16>
  return %0 : tensor<4xbf16>
}

// -----

sdy.mesh @mesh_a = <["x"=2]>
sdy.mesh @mesh_b = <["x"=2, "y"=2]>

// Mismatched input and output meshes on reduce_window fail conversion cleanly.
func.func @reduce_window_mismatched_in_out_mesh(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_a, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_b, [{"x"}]>}) {
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window' that was explicitly marked illegal}}
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_b, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

// Mismatched input and output sharding axes on the same mesh fail conversion
// cleanly instead of aborting.
func.func @reduce_window_mismatched_in_out_axes(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+2 {{'stablehlo.reduce_window' op dimension 0 has mismatched sharding axes ([axis_ref"x"] vs []). This requires a reshard which should have been handled by previous passes.}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window' that was explicitly marked illegal}}
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

sdy.mesh @mesh_2_1 = <["x"=2, "one"=1]>

// Mismatched axes on a sharded dimension with an extra size-1 axis also fail
// conversion cleanly instead of aborting.
func.func @reduce_window_mismatched_in_out_axes_with_size_one(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{"x", "one"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{"x"}]>}) {
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // expected-error @+2 {{'stablehlo.reduce_window' op dimension 0 has mismatched sharding axes ([axis_ref"x", axis_ref"one"] vs [axis_ref"x"]). This requires a reshard which should have been handled by previous passes.}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.reduce_window' that was explicitly marked illegal}}
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>
  }> ({
  ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_1, [{"x"}]>]>}
  : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}
