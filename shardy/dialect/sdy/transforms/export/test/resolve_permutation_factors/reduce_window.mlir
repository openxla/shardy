// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=false rng-bit-generator-unsafe=false" | FileCheck %s --check-prefixes=CHECK,REPL
// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=true rng-bit-generator-unsafe=true" | FileCheck %s --check-prefixes=CHECK,HALO

// CHECK: sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @mesh = <["a"=2, "b"=2]>
// CHECK: @mesh_a4 = <["a"=4, "b"=2]>
sdy.mesh @mesh_a4 = <["a"=4, "b"=2]>
// CHECK: @mesh_a6 = <["a"=6]>
sdy.mesh @mesh_a6 = <["a"=6]>
// CHECK: @mesh_a_4 = <["a"=4]>
sdy.mesh @mesh_a_4 = <["a"=4]>

// 1D window (3x1) with stride 1 and zero padding on tensor<8x8xi32> ->
// tensor<6x8xi32>, sharded 2-way on dim 0 along sub-axis "a":(2)2 (sIn = 4,
// sOut = 3) and 2-way on dim 1 along "b" (sIn = 4, sOut = 4, passthrough):
// - Replication mode: Replicates dim 0 before reduce_window and reshards the output.
// - HALO mode: Dim 0 has sFootprint = (3 - 1) * 1 + 3 = 5. Shard 0 needs global
//   elements [0..4] (rightHops = 1) and shard 1 needs [3..7] (leftHops = 1).
//   Exchanges 1 left and 1 right sliced halo neighbor along "a":(2)2, slices a
//   5x4 footprint at offset max(id * (-1) + 1, 0), and runs local reduce_window
//   producing tensor<3x4xi32>.
// CHECK-LABEL: func @reduce_window_1d_sharded_no_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_1d_sharded_no_pad(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>}) -> (tensor<6x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a4, [{"a":(2)2}, {"b"}]> : tensor<6x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a":(2)2}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a":(2)2}, {"b"}]>] manual_axes={"a":(2)2, "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [3:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg1 [0:1, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [6, 4], [7, 5]]> : tensor<4x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[C_MOD1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM1:.*]] = stablehlo.remainder %[[DIV1]], %[[C_MOD1]] : tensor<ui32>
  // HALO-NEXT:   %[[ID1:.*]] = stablehlo.convert %[[REM1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID1]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFFSET1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[ADD1]], %[[C_ZERO1]], sizes = [5, 4]
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE1]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<6x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<6x8xi32>

  // CHECK: return %[[RES]] : tensor<6x8xi32>
  return %0 : tensor<6x8xi32>
}

// 1D window (3x1) with stride [2, 1] and symmetric padding [[1, 1], [0, 0]] on
// tensor<8x8xi32> -> tensor<4x8xi32>, sharded 2-way on dim 0 (sIn = 4,
// sOut = 2) and 2-way on dim 1 (passthrough):
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Dim 0 has sFootprint = (2 - 1) * 2 + 3 = 5. Shard 0 needs global
//   elements [-1..3] (within shard 0 plus low padding) and shard 1 needs [3..7]
//   (element 3 from shard 0, elements [4..7] from shard 1), so leftHops = 1 and
//   rightHops = 0. Concatenates [left, self], slices a 5x4 footprint at offset 0
//   (diffSize = sOut * stride - sIn = 0), and runs local reduce_window with zero
//   local padding producing tensor<2x4xi32>.
// CHECK-LABEL: func @reduce_window_1d_sharded_padding_and_stride
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_1d_sharded_padding_and_stride(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<4x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [3:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, dim = 0
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT1]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>

  // CHECK: return %[[RES]] : tensor<4x8xi32>
  return %0 : tensor<4x8xi32>
}

// 1D window (3x1) with window_dilations = [2, 1], stride 1, and zero padding on
// tensor<8x8xi32> -> tensor<4x8xi32>, sharded 2-way on dim 0 (sIn = 4,
// sOut = 2):
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Dilated window size on dim 0 is 1 + (3 - 1) * 2 = 5, so
//   sFootprint = (2 - 1) * 1 + 5 = 6. Shard 0 needs [0..5] (rightHops = 1) and
//   shard 1 needs [2..7] (leftHops = 1). Exchanges 2-element left and right
//   sliced halos, slices a 6x4 footprint at offset max(id * (-2) + 2, 0), and
//   runs local reduce_window producing tensor<2x4xi32>.
// CHECK-LABEL: func @reduce_window_1d_window_dilation_only
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_1d_window_dilation_only(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]]) <{window_dilations = array<i64: 2, 1>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<4x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [2:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg1 [0:2, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_DIL:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID_DIL]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFFSET1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[ADD1]], %[[C_ZERO1]], sizes = [6, 4]
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE1]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dilations = array<i64: 2, 1>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    window_dilations = array<i64: 2, 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>

  // CHECK: return %[[RES]] : tensor<4x8xi32>
  return %0 : tensor<4x8xi32>
}

// 1D window (3x1) with base_dilations = [3, 1], window_dilations = [2, 1],
// stride 1, and padding [[4, 6], [0, 0]] on tensor<4x8xi32> ->
// tensor<16x8xi32>, sharded 2-way on dim 0 (sIn = 2, sOut = 8):
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: On dim 0, exact ceil/floor undilated bounds yield leftHops = 0,
//   rightHops = 1 (rightHaloSize = 1), sFootprint = 4, localPadding = [[2, 1],
//   [0, 0]], dilatedOffset = id * 2 + 1, local reduce_window output
//   tensor<9x4xi32>, and post-op dynamic_slice at non-wrapping affine offset
//   1 - id to tensor<8x4xi32>.
// CHECK-LABEL: func @reduce_window_1d_base_and_window_dilations_low_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @reduce_window_1d_base_and_window_dilations_low_pad(%arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<16x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[4, 6], [0, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 2, 1>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<16x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg1 [0:1, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %arg1, %[[CP1]], dim = 0
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [1, 0], high = [1, 0], interior = [0, 0]
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[ID1:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID1]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFFSET1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_BD1:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[UNDIL1:.*]] = stablehlo.divide %[[ADD1]], %[[C_BD1]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], %[[UNDIL1]], %[[C_ZERO1]], sizes = [4, 4]
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE1]], %arg2)
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[2, 1], [0, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 2, 1>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   %[[C_ZERO2:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID2]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[ID2:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.subtract %[[C_OFFSET2]], %[[ID2]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO2]], sizes = [8, 4]
  // HALO-NEXT:   sdy.return %[[SLICE2]] : tensor<8x4xi32>
  // HALO-NEXT: } : (tensor<4x8xi32>, tensor<i32>) -> tensor<16x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    window_dilations = array<i64: 2, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<[[4, 6], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4x8xi32>, tensor<i32>) -> tensor<16x8xi32>

  // CHECK: return %[[RES]] : tensor<16x8xi32>
  return %0 : tensor<16x8xi32>
}

// 1D window (4x1) with stride 1 and padding [[5, 4], [0, 0]] on
// tensor<12x8xi32> -> tensor<18x8xi32>, sharded 6-way on dim 0 along @mesh_a6
// (sIn = 2, sOut = 3):
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Dim 0 has sFootprint = (3 - 1) * 1 + 4 = 6. Shard t needs global
//   elements [3 * t - 5 .. 3 * t], reaching up to 2 shards to the left
//   (leftHops = 2) and 1 shard to the right (rightHops = 1). Since
//   leftHops + rightHops + 1 = 4 < 6, performs 2 left and 1 right
//   collective-permutes, slices a 6x8 footprint at offset max(id * 1 + 5, 0),
//   and runs local reduce_window producing tensor<3x8xi32>.
// CHECK-LABEL: func @reduce_window_1d_multi_hop_left_2_right_1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12x8xi32>
func.func @reduce_window_1d_multi_hop_left_2_right_1(%arg0: tensor<12x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a6, [{"a"}, {}]>}) -> (tensor<18x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a6, [{"a"}, {}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a6, [{}, {}]> : tensor<12x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[5, 4], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a6, [{"a"}, {}]> : tensor<18x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a6, [{"a"}, {}]>, <@mesh_a6, []>] out_shardings=[<@mesh_a6, [{"a"}, {}]>] manual_axes={"a"} (%arg1: tensor<2x8xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5]]> : tensor<4x2xi64>}>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]> : tensor<5x2xi64>}>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [2, 1], [3, 2], [4, 3], [5, 4]]> : tensor<5x2xi64>}>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %[[CP2]], %arg1, %[[CP3]], dim = 0
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %arg2, low = [1, 0], high = [2, 0], interior = [0, 0]
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[ADD]], %[[C_ZERO]], sizes = [6, 8]
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD_RW:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD_RW]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<3x8xi32>
  // HALO-NEXT: } : (tensor<12x8xi32>, tensor<i32>) -> tensor<18x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 4, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[5, 4], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a6, [{"a"}, {}]>]>
  } : (tensor<12x8xi32>, tensor<i32>) -> tensor<18x8xi32>

  // CHECK: return %[[RES]] : tensor<18x8xi32>
  return %0 : tensor<18x8xi32>
}

// 2D window (3x3) with stride [1, 1] and padding [[1, 1], [1, 1]] on
// tensor<8x8xi32> -> tensor<8x8xi32>, sharded 2x2 on [{"a"}, {"b"}] (sIn = 4,
// sOut = 4, sFootprint = 6 on both dims):
// - Replication mode: Replicates both dim 0 and dim 1 before reduce_window.
// - HALO mode: Performs sequential 2D HALO exchange inside sdy.manual_computation:
//   first exchanges 1 left and 1 right neighbor along dim 0 (axis "a") and
//   slices from 4x4 to 6x4, then exchanges 1 left and 1 right neighbor along
//   dim 1 (axis "b") and slices to 6x6, and runs local reduce_window with zero
//   local padding producing tensor<4x4xi32>.
// CHECK-LABEL: func @reduce_window_2d_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_2d_sharded(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]]) <{padding = dense<1> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L1:.*]] = stablehlo.slice %arg1 [3:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R1:.*]] = stablehlo.slice %arg1 [0:1, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[SLICE_L2:.*]] = stablehlo.slice %[[CONCAT1]] [0:6, 3:4]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R2:.*]] = stablehlo.slice %[[CONCAT1]] [0:6, 0:1]
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[CONCAT1]], %[[CP4]], dim = 1
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT2]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 3>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>

  // CHECK: return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// 2D window (3x3) on tensor<7x8xi32> -> tensor<7x8xi32> where sharded dim 0
// has size 7, which is not evenly divisible by shardCount = 2:
// - Replication mode: Replicates both dim 0 and dim 1 before reduce_window.
// - HALO mode: High-side pads the input with the init value (%c) to tensor<8x8xi32>
//   (sIn = 4), performs 2D HALO exchange and local reduce_window inside
//   sdy.manual_computation to produce tensor<8x8xi32> (sOut = 4), and trims
//   the global output back to tensor<7x8xi32> via stablehlo.slice [0:7, 0:8].
// CHECK-LABEL: func @reduce_window_1d_indivisible_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7x8xi32>
func.func @reduce_window_1d_indivisible_dim(%arg0: tensor<7x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<7x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<7x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]]) <{padding = dense<1> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<7x8xi32>

  // HALO:      %[[PAD_IN:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0]
  // HALO-NEXT: %[[MANUAL:.*]] = sdy.manual_computation(%[[PAD_IN]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L1:.*]] = stablehlo.slice %arg1 [3:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R1:.*]] = stablehlo.slice %arg1 [0:1, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[SLICE_L2:.*]] = stablehlo.slice %[[CONCAT1]] [0:6, 3:4]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R2:.*]] = stablehlo.slice %[[CONCAT1]] [0:6, 0:1]
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[CONCAT1]], %[[CP4]], dim = 1
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT2]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MANUAL]] [0:7, 0:8]
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 3>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<7x8xi32>, tensor<i32>) -> tensor<7x8xi32>

  // CHECK: return %[[RES]] : {{.*}}
  return %0 : tensor<7x8xi32>
}

// Variadic 1D window (3x1) with stride 1 and padding [[1, 1], [0, 0]] on two
// inputs (tensor<8x8xf32>, tensor<8x8xi32>) sharded 2-way on dim 0:
// - Replication mode: Replicates dim 0 of both inputs before reduce_window.
// - HALO mode: Enters a single sdy.manual_computation taking both inputs and both
//   init values (0.0 : f32 and 10 : i32), performs the 1D HALO exchange
//   (leftHops = 1, rightHops = 1, sFootprint = 6) on each input padded with
//   its respective init value, and executes a single variadic local
//   reduce_window returning (tensor<4x8xf32>, tensor<4x8xi32>).
// CHECK-LABEL: func @reduce_window_variadic_1d_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<8x8xi32>
func.func @reduce_window_variadic_1d_sharded(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
    %arg1: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x8xf32>, tensor<8x8xi32>) {
  // CHECK:      %[[C0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[C1:.*]] = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %c1 = stablehlo.constant dense<10> : tensor<i32>

  // REPL:      %[[RESHARD_IN0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[RESHARD_IN1:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]]:2 = "stablehlo.reduce_window"(%[[RESHARD_IN0]], %[[RESHARD_IN1]], %[[C0]], %[[C1]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg2: tensor<f32>, %arg3: tensor<i32>, %arg4: tensor<f32>, %arg5: tensor<i32>):
  // REPL-NEXT:   %[[ADD0:.*]] = stablehlo.add %arg2, %arg4 : tensor<f32>
  // REPL-NEXT:   %[[ADD1:.*]] = stablehlo.add %arg3, %arg5 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD0]], %[[ADD1]] : tensor<f32>, tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES0:.*]] = sdy.reshard %[[RW]]#0 <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[RES1:.*]] = sdy.reshard %[[RW]]#1 <@mesh, [{"a"}, {}]> : tensor<8x8xi32>

  // HALO:      %[[MANUAL:.*]]:2 = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[C0]], %[[C1]])
  // HALO-SAME:     in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, [{"a"}, {}]>, <@mesh, []>, <@mesh, []>]
  // HALO-SAME:     out_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, [{"a"}, {}]>]
  // HALO-SAME:     manual_axes={"a"}
  // HALO-SAME:     (%[[ARG0_LOC:.*]]: tensor<4x8xf32>, %[[ARG1_LOC:.*]]: tensor<4x8xi32>, %[[C0_LOC:.*]]: tensor<f32>, %[[C1_LOC:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L1:.*]] = stablehlo.slice %[[ARG0_LOC]] [3:4, 0:8]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R1:.*]] = stablehlo.slice %[[ARG0_LOC]] [0:1, 0:8]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %[[ARG0_LOC]], %[[CP2]], dim = 0
  // HALO-NEXT:   %[[SLICE_L2:.*]] = stablehlo.slice %[[ARG1_LOC]] [3:4, 0:8]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R2:.*]] = stablehlo.slice %[[ARG1_LOC]] [0:1, 0:8]
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[ARG1_LOC]], %[[CP4]], dim = 0
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID2]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[ID2:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID2]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VSTART:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<9> : tensor<i32>
  // HALO-NEXT:   %[[VEND:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<6x8xi32>
  // HALO-NEXT:   %[[BSTART:.*]] = stablehlo.broadcast_in_dim %[[VSTART]], dims = [] : (tensor<i32>) -> tensor<6x8xi32>
  // HALO-NEXT:   %[[PRED_L:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BSTART]] : (tensor<6x8xi32>, tensor<6x8xi32>) -> tensor<6x8xi1>
  // HALO-NEXT:   %[[BEND:.*]] = stablehlo.broadcast_in_dim %[[VEND]], dims = [] : (tensor<i32>) -> tensor<6x8xi32>
  // HALO-NEXT:   %[[PRED_R:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BEND]] : (tensor<6x8xi32>, tensor<6x8xi32>) -> tensor<6x8xi1>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.and %[[PRED_L]], %[[PRED_R]] : tensor<6x8xi1>
  // HALO-NEXT:   %[[BPAD:.*]] = stablehlo.broadcast_in_dim %[[C1_LOC]], dims = [] : (tensor<i32>) -> tensor<6x8xi32>
  // HALO-NEXT:   %[[MASKED2:.*]] = stablehlo.select %[[PRED]], %[[CONCAT2]], %[[BPAD]] : tensor<6x8xi1>, tensor<6x8xi32>
  // HALO-NEXT:   %[[RW_LOC:.*]]:2 = "stablehlo.reduce_window"(%[[CONCAT1]], %[[MASKED2]], %[[C0_LOC]], %[[C1_LOC]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<i32>, %arg8: tensor<f32>, %arg9: tensor<i32>):
  // HALO-NEXT:     %[[ADD0:.*]] = stablehlo.add %arg6, %arg8 : tensor<f32>
  // HALO-NEXT:     %[[ADD1:.*]] = stablehlo.add %arg7, %arg9 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD0]], %[[ADD1]] : tensor<f32>, tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>]>} : (tensor<6x8xf32>, tensor<6x8xi32>, tensor<f32>, tensor<i32>) -> (tensor<4x8xf32>, tensor<4x8xi32>)
  // HALO-NEXT:   sdy.return %[[RW_LOC]]#0, %[[RW_LOC]]#1 : tensor<4x8xf32>, tensor<4x8xi32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<8x8xi32>, tensor<f32>, tensor<i32>) -> (tensor<8x8xf32>, tensor<8x8xi32>)
  %0:2 = "stablehlo.reduce_window"(%arg0, %arg1, %c0, %c1) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<i32>, %arg4: tensor<f32>, %arg5: tensor<i32>):
      %1 = stablehlo.add %arg2, %arg4 : tensor<f32>
      %2 = stablehlo.add %arg3, %arg5 : tensor<i32>
      stablehlo.return %1, %2 : tensor<f32>, tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>, #sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<8x8xf32>, tensor<8x8xi32>, tensor<f32>, tensor<i32>) -> (tensor<8x8xf32>, tensor<8x8xi32>)

  // REPL: return %[[RES0]], %[[RES1]] : tensor<8x8xf32>, tensor<8x8xi32>
  // HALO: return %[[MANUAL]]#0, %[[MANUAL]]#1 : tensor<8x8xf32>, tensor<8x8xi32>
  return %0#0, %0#1 : tensor<8x8xf32>, tensor<8x8xi32>
}

// Passthrough 1x1 window with stride 1 and zero padding on tensor<8x8xi32>,
// sharded 2x2 on [{"a"}, {"b"}]:
// - Both modes: All dimensions are passthrough (kPassThrough factors
//   in the sharding rule), so no communication, resharding, or manual
//   computation is needed; the op is left unchanged.
// CHECK-LABEL: func @reduce_window_1d_passthrough_only
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_1d_passthrough_only(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK:      %[[RW:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: })
  // CHECK-NEXT: return %[[RW]] : tensor<8x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>

  return %0 : tensor<8x8xi32>
}

// Mixed sharding with a 3x1 window (stride 1, zero padding) on tensor<8x8xi32>
// -> tensor<6x8xi32>, sharded 2x2 on [{"a"}, {"b"}]:
// - Replication mode: Dim 0 is a permutation factor while dim 1 (window size 1) is
//   passthrough, so only dim 0 is replicated ([{}, {"b"}]).
// - HALO mode: Performs HALO exchange only on dim 0 (sFootprint = 5, leftHops = 1,
//   rightHops = 1) while leaving sharded dim 1 untouched (local size 4),
//   slicing tensor<5x4xi32> and producing local output tensor<3x4xi32>.
// CHECK-LABEL: func @reduce_window_2d_mixed_sharding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_2d_mixed_sharding(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<6x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [3:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg1 [0:1, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[ID1:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID1]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFFSET1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[ADD1]], %[[C_ZERO1]], sizes = [5, 4]
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE1]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<6x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<6x8xi32>

  // CHECK: return %[[RES]] : tensor<6x8xi32>
  return %0 : tensor<6x8xi32>
}

// Unit window (1x1) with stride 1, zero padding, and base_dilations = [3, 1] on
// tensor<4x8xi32> -> tensor<10x8xi32>, sharded 2-way on dim 0 (sIn = 2,
// sOut = 5) and dim 1 (passthrough):
// - Both modes: Shard 0 reads undilated [0..1] and shard 1 reads undilated
//   [2..3], so dim 0 is communication-free and remains sharded in place without
//   reshards or manual_computation.
// CHECK-LABEL: func @reduce_window_base_dilation_permutation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
func.func @reduce_window_base_dilation_permutation(%arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<i32>, %[[ARG2:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10x8xi32>
  return %0 : tensor<10x8xi32>
}

// CHECK-LABEL: func @reduce_window_window_dilation_permutation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
func.func @reduce_window_window_dilation_permutation(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dilations = array<i64: 2, 1>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<i32>, %[[ARG2:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 1>,
    window_dilations = array<i64: 2, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// Large 1D window (size 7, stride 1, padding [[3, 3]]) on tensor<8xi32>,
// sharded 4-way on @mesh_a_4 (sIn = 2, sOut = 2):
// - Both modes: sFootprint = (2 - 1) * 1 + 7 = 8 requires leftHops = 2
//   and rightHops = 2. Because leftHops + rightHops + 1 = 5 >= shardCount = 4
//   and max(leftHops, rightHops) > 1, canUseHalo is false and HALO falls back
//   to replicating dim 0.
// CHECK-LABEL: func @reduce_window_large_window_replication_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @reduce_window_large_window_replication_fallback(%arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}]>}) -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}]> : tensor<8xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]]) <{padding = dense<3> : tensor<1x2xi64>, window_dimensions = array<i64: 7>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: })
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}]> : tensor<8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 7>,
    window_strides = array<i64: 1>,
    padding = dense<[[3, 3]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}]>]>
  } : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>

  // CHECK: return %[[RES]] : tensor<8xi32>
  return %0 : tensor<8xi32>
}

// 1D window (size 3, stride 2, base_dilations = [3], zero padding) on
// tensor<4xi32> -> tensor<4xi32>, sharded 2-way on @mesh (sIn = 2, sOut = 2):
// - Both modes: Shard 0 reads dilated [0..4] (undilated [0..1]) and shard 1
//   reads dilated [4..8] (undilated [2..2]), so every shard reads only local
//   elements and the op is communication-free.
// CHECK-LABEL: func @reduce_window_base_dilation_unaligned_stride_comm_free
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
// CHECK-SAME: -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
func.func @reduce_window_base_dilation_unaligned_stride_comm_free(%arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]]) <{base_dilations = array<i64: 3>, padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 3>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<i32>, %[[ARG2:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3>,
    window_strides = array<i64: 2>,
    base_dilations = array<i64: 3>,
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<4xi32>
  return %0 : tensor<4xi32>
}

// 1D window (size 4, stride 2, base_dilations = [3], padding [[1, 0]]) on
// tensor<4xi32> -> tensor<4xi32>, sharded 2-way on @mesh (sIn = 2, sOut = 2):
// - Both modes: Shard 1 reads dilated [3..8] (undilated [1..2]), crossing into
//   shard 0, while (sOut * stride) % baseDilation = 4 % 3 != 0 and
//   deltas = {1, 0} are not congruent mod stride = 2, so HALO marks
//   canUseHalo = false and falls back to replicating dim 0.
// CHECK-LABEL: func @reduce_window_base_dilation_unaligned_stride_replication_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32>
func.func @reduce_window_base_dilation_unaligned_stride_replication_fallback(%arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<4xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3>, padding = dense<[[1, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 4>, window_strides = array<i64: 2>}> ({
  // CHECK-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: })
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}]> : tensor<4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 4>,
    window_strides = array<i64: 2>,
    base_dilations = array<i64: 3>,
    padding = dense<[[1, 0]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>

  // CHECK: return %[[RES]] : tensor<4xi32>
  return %0 : tensor<4xi32>
}

// 1D window (size 6, stride 2, base_dilations = [3], padding [[5, 2]]) on
// tensor<8xi32> -> tensor<12xi32>, sharded 4-way on @mesh_a_4 (sIn = 2,
// sOut = 3):
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Even though stride = 2 > 1 and baseDilation = 3 > 1,
//   sOut * stride = 6 is divisible by baseDilation = 3, so all shards share
//   the same dilation phase (localPadLow = 5 mod 3 = 2, effectivePadLow = 3,
//   sFootprint = 3, localPadHigh = 1). Performs 1 left-hop HALO exchange,
//   slices tensor<3xi32> at undilated offset dilatedOffset / 3, and runs local
//   reduce_window with residual local padding [[2, 1]] to directly produce
//   tensor<3xi32> without a post-op slice.
// CHECK-LABEL: func @reduce_window_base_dilation_phase_aligned_stride
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @reduce_window_base_dilation_phase_aligned_stride(%arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}]>}) -> (tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 3>, padding = dense<[[5, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 6>, window_strides = array<i64: 2>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}]> : tensor<12xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a_4, [{"a"}]>, <@mesh_a_4, []>] out_shardings=[<@mesh_a_4, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [1:2]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %arg1, dim = 0
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %arg2)
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 3>, padding = dense<[[2, 1]]> : tensor<1x2xi64>, window_dimensions = array<i64: 6>, window_strides = array<i64: 2>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD_RW:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD_RW]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<3xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 6>,
    window_strides = array<i64: 2>,
    base_dilations = array<i64: 3>,
    padding = dense<[[5, 2]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}]>]>
  } : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>

  // CHECK: return %[[RES]] : tensor<12xi32>
  return %0 : tensor<12xi32>
}

// Variadic 2D window (3x3, stride 1, padding [[1, 1], [1, 1]]) on two inputs
// (tensor<8x8xi32>, tensor<8x8xi32>) sharded 2x2 on [{"a"}, {"b"}]:
// - Replication mode: Replicates both dims of both inputs before reduce_window.
// - HALO mode: Performs sequential 2D HALO exchange (4x4 -> 6x4 -> 6x6) on each of
//   the two inputs using its respective init value (0 and 10), then runs a
//   single variadic local reduce_window producing
//   (tensor<4x4xi32>, tensor<4x4xi32>).
// CHECK-LABEL: func @reduce_window_variadic_2d_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}, %[[ARG1:.*]]: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @reduce_window_variadic_2d_sharded(
    %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xi32>, tensor<8x8xi32>) {
  // CHECK:      %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[C1:.*]] = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<10> : tensor<i32>

  // REPL:      %[[RESHARD_IN0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RESHARD_IN1:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]]:2 = "stablehlo.reduce_window"(%[[RESHARD_IN0]], %[[RESHARD_IN1]], %[[C0]], %[[C1]]) <{padding = dense<1> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>, %arg5: tensor<i32>):
  // REPL-NEXT:   %[[ADD0:.*]] = stablehlo.add %arg2, %arg4 : tensor<i32>
  // REPL-NEXT:   %[[ADD1:.*]] = stablehlo.add %arg3, %arg5 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD0]], %[[ADD1]] : tensor<i32>, tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES0:.*]] = sdy.reshard %[[RW]]#0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RES1:.*]] = sdy.reshard %[[RW]]#1 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xi32>

  // HALO:      %[[MANUAL:.*]]:2 = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[C0]], %[[C1]])
  // HALO-SAME:     in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>]
  // HALO-SAME:     out_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>]
  // HALO-SAME:     manual_axes={"a", "b"}
  // HALO-SAME:     (%[[ARG0_LOC:.*]]: tensor<4x4xi32>, %[[ARG1_LOC:.*]]: tensor<4x4xi32>, %[[C0_LOC:.*]]: tensor<i32>, %[[C1_LOC:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L1:.*]] = stablehlo.slice %[[ARG0_LOC]] [3:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R1:.*]] = stablehlo.slice %[[ARG0_LOC]] [0:1, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %[[ARG0_LOC]], %[[CP2]], dim = 0
  // HALO-NEXT:   %[[SLICE_L2:.*]] = stablehlo.slice %[[CONCAT1]] [0:6, 3:4]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R2:.*]] = stablehlo.slice %[[CONCAT1]] [0:6, 0:1]
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[CONCAT1]], %[[CP4]], dim = 1
  // HALO-NEXT:   %[[SLICE_L3:.*]] = stablehlo.slice %[[ARG1_LOC]] [3:4, 0:4]
  // HALO-NEXT:   %[[CP5:.*]] = "stablehlo.collective_permute"(%[[SLICE_L3]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R3:.*]] = stablehlo.slice %[[ARG1_LOC]] [0:1, 0:4]
  // HALO-NEXT:   %[[CP6:.*]] = "stablehlo.collective_permute"(%[[SLICE_R3]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT3:.*]] = stablehlo.concatenate %[[CP5]], %[[ARG1_LOC]], %[[CP6]], dim = 0
  // HALO-NEXT:   %[[PID3:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV3:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV3:.*]] = stablehlo.divide %[[PID3]], %[[C_DIV3]] : tensor<ui32>
  // HALO-NEXT:   %[[ID3:.*]] = stablehlo.convert %[[DIV3]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN3:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL3:.*]] = stablehlo.multiply %[[ID3]], %[[C_SIN3]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE3:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VS3:.*]] = stablehlo.subtract %[[C_LBASE3]], %[[ID_MUL3]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE3:.*]] = stablehlo.constant dense<9> : tensor<i32>
  // HALO-NEXT:   %[[VE3:.*]] = stablehlo.subtract %[[C_RBASE3]], %[[ID_MUL3]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA3:.*]] = stablehlo.iota dim = 0 : tensor<6x4xi32>
  // HALO-NEXT:   %[[BS3:.*]] = stablehlo.broadcast_in_dim %[[VS3]], dims = [] : (tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[PL3:.*]] = stablehlo.compare GE, %[[IOTA3]], %[[BS3]] : (tensor<6x4xi32>, tensor<6x4xi32>) -> tensor<6x4xi1>
  // HALO-NEXT:   %[[BE3:.*]] = stablehlo.broadcast_in_dim %[[VE3]], dims = [] : (tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[PR3:.*]] = stablehlo.compare LT, %[[IOTA3]], %[[BE3]] : (tensor<6x4xi32>, tensor<6x4xi32>) -> tensor<6x4xi1>
  // HALO-NEXT:   %[[P3:.*]] = stablehlo.and %[[PL3]], %[[PR3]] : tensor<6x4xi1>
  // HALO-NEXT:   %[[BP3:.*]] = stablehlo.broadcast_in_dim %[[C1_LOC]], dims = [] : (tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[MASKED3:.*]] = stablehlo.select %[[P3]], %[[CONCAT3]], %[[BP3]] : tensor<6x4xi1>, tensor<6x4xi32>
  // HALO-NEXT:   %[[SLICE_L4:.*]] = stablehlo.slice %[[MASKED3]] [0:6, 3:4]
  // HALO-NEXT:   %[[CP7:.*]] = "stablehlo.collective_permute"(%[[SLICE_L4]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R4:.*]] = stablehlo.slice %[[MASKED3]] [0:6, 0:1]
  // HALO-NEXT:   %[[CP8:.*]] = "stablehlo.collective_permute"(%[[SLICE_R4]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT4:.*]] = stablehlo.concatenate %[[CP7]], %[[MASKED3]], %[[CP8]], dim = 1
  // HALO-NEXT:   %[[PID4:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_MOD4:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM4:.*]] = stablehlo.remainder %[[PID4]], %[[C_MOD4]] : tensor<ui32>
  // HALO-NEXT:   %[[ID4:.*]] = stablehlo.convert %[[REM4]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN4:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL4:.*]] = stablehlo.multiply %[[ID4]], %[[C_SIN4]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE4:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VS4:.*]] = stablehlo.subtract %[[C_LBASE4]], %[[ID_MUL4]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE4:.*]] = stablehlo.constant dense<9> : tensor<i32>
  // HALO-NEXT:   %[[VE4:.*]] = stablehlo.subtract %[[C_RBASE4]], %[[ID_MUL4]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA4:.*]] = stablehlo.iota dim = 1 : tensor<6x6xi32>
  // HALO-NEXT:   %[[BS4:.*]] = stablehlo.broadcast_in_dim %[[VS4]], dims = [] : (tensor<i32>) -> tensor<6x6xi32>
  // HALO-NEXT:   %[[PL4:.*]] = stablehlo.compare GE, %[[IOTA4]], %[[BS4]] : (tensor<6x6xi32>, tensor<6x6xi32>) -> tensor<6x6xi1>
  // HALO-NEXT:   %[[BE4:.*]] = stablehlo.broadcast_in_dim %[[VE4]], dims = [] : (tensor<i32>) -> tensor<6x6xi32>
  // HALO-NEXT:   %[[PR4:.*]] = stablehlo.compare LT, %[[IOTA4]], %[[BE4]] : (tensor<6x6xi32>, tensor<6x6xi32>) -> tensor<6x6xi1>
  // HALO-NEXT:   %[[P4:.*]] = stablehlo.and %[[PL4]], %[[PR4]] : tensor<6x6xi1>
  // HALO-NEXT:   %[[BP4:.*]] = stablehlo.broadcast_in_dim %[[C1_LOC]], dims = [] : (tensor<i32>) -> tensor<6x6xi32>
  // HALO-NEXT:   %[[MASKED4:.*]] = stablehlo.select %[[P4]], %[[CONCAT4]], %[[BP4]] : tensor<6x6xi1>, tensor<6x6xi32>
  // HALO-NEXT:   %[[RW_LOC:.*]]:2 = "stablehlo.reduce_window"(%[[CONCAT2]], %[[MASKED4]], %[[C0_LOC]], %[[C1_LOC]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<i32>, %arg7: tensor<i32>, %arg8: tensor<i32>, %arg9: tensor<i32>):
  // HALO-NEXT:     %[[ADD0:.*]] = stablehlo.add %arg6, %arg8 : tensor<i32>
  // HALO-NEXT:     %[[ADD1:.*]] = stablehlo.add %arg7, %arg9 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD0]], %[[ADD1]] : tensor<i32>, tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>]>} : (tensor<6x6xi32>, tensor<6x6xi32>, tensor<i32>, tensor<i32>) -> (tensor<4x4xi32>, tensor<4x4xi32>)
  // HALO-NEXT:   sdy.return %[[RW_LOC]]#0, %[[RW_LOC]]#1 : tensor<4x4xi32>, tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<8x8xi32>, tensor<i32>, tensor<i32>) -> (tensor<8x8xi32>, tensor<8x8xi32>)
  %0:2 = "stablehlo.reduce_window"(%arg0, %arg1, %c0, %c1) ({
    ^bb0(%arg2: tensor<i32>, %arg3: tensor<i32>, %arg4: tensor<i32>, %arg5: tensor<i32>):
      %1 = stablehlo.add %arg2, %arg4 : tensor<i32>
      %2 = stablehlo.add %arg3, %arg5 : tensor<i32>
      stablehlo.return %1, %2 : tensor<i32>, tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 3>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>, #sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<8x8xi32>, tensor<i32>, tensor<i32>) -> (tensor<8x8xi32>, tensor<8x8xi32>)

  // REPL: return %[[RES0]], %[[RES1]] : tensor<8x8xi32>, tensor<8x8xi32>
  // HALO: return %[[MANUAL]]#0, %[[MANUAL]]#1 : tensor<8x8xi32>, tensor<8x8xi32>
  return %0#0, %0#1 : tensor<8x8xi32>, tensor<8x8xi32>
}

// 1D window (3x1, stride [2, 1], padding [[1, 1], [0, 0]]) on
// tensor<7x8xi32> -> tensor<4x8xi32>, sharded 2x2 on [{"a"}, {"b"}]:
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Input dim 0 has size 7 (not divisible by 2) while output dim 0 has
//   size 4 (already divisible by 2, sOut = 2). High-side pads only the input
//   from 7x8 to 8x8 (sIn = 4), performs 1 left-hop HALO exchange
//   (sFootprint = 5) and local reduce_window producing tensor<2x4xi32> (global
//   4x8), with no output trimming needed.
// CHECK-LABEL: func @reduce_window_1d_indivisible_dim_padding_and_stride
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7x8xi32>
func.func @reduce_window_1d_indivisible_dim_padding_and_stride(%arg0: tensor<7x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<7x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<4x8xi32>

  // HALO:      %[[PAD_IN:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0]
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[PAD_IN]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [3:4, 0:4]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %arg1, dim = 0
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD_RW:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD_RW]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<7x8xi32>, tensor<i32>) -> tensor<4x8xi32>

  // CHECK: return %[[RES]] : tensor<4x8xi32>
  return %0 : tensor<4x8xi32>
}

// Asymmetric causal padding [[2, 0], [0, 0]] with a 3x1 window (stride 1) on
// tensor<8x8xi32> -> tensor<8x8xi32>, sharded 2x2 on [{"a"}, {"b"}] (sIn = 4,
// sOut = 4):
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Shard 0 needs global elements [-2..3] (within shard 0 plus low
//   padding) and shard 1 needs [2..7] (elements [2, 3] from shard 0 and [4..7]
//   from shard 1). Only a left neighbor exchange is needed (leftHops = 1,
//   rightHops = 0, sFootprint = 6), slicing tensor<6x4xi32> at offset 0
//   (baseOffset = -2 + 2 = 0).
// CHECK-LABEL: func @reduce_window_1d_asymmetric_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_1d_asymmetric_padding(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [2:4, 0:4]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %arg1, dim = 0
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD_RW:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD_RW]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>

  // CHECK: return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// Compound axis sharding [{"a", "b"}, {}] on @mesh (a=2, b=2, so dim 0 is
// 4-way sharded with sIn = 2, sOut = 2) with a 3x1 window, stride 1, and
// padding [[1, 1], [0, 0]]:
// - Replication mode: Replicates dim 0 before reduce_window.
// - HALO mode: Computes the linearized 4-way partition index along {"a", "b"}
//   (id = ((pid / 2) % 2) * 2 + (pid % 2)), exchanges 1 left and 1 right
//   neighbor across the 4-device chain, slices tensor<4x8xi32>
//   (sFootprint = 4), and runs local reduce_window producing tensor<2x8xi32>.
// CHECK-LABEL: func @reduce_window_1d_compound_axis_sharding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @reduce_window_1d_compound_axis_sharding(%arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}) -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a", "b"}, {}]> : tensor<8x8xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a", "b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a", "b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<2x8xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [1:2, 0:8]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg1 [0:1, 0:8]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [2, 1], [3, 2]]> : tensor<3x2xi64>}>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %arg2) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD_RW:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD_RW]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x8xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a", "b"}, {}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<8x8xi32>

  // CHECK: return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// 4D NHWC tensor<2x8x8x4xi32> sharded on spatial dimensions [{}, {"a"}, {"b"},
// {}] with window [1, 3, 3, 1], stride 1, and padding
// [[0, 0], [1, 1], [1, 1], [0, 0]]:
// - Replication mode: Replicates spatial dims 1 and 2 before reduce_window.
// - HALO mode: Performs 2D HALO exchange across the middle spatial dimensions
//   (dim 1 on axis "a" and dim 2 on axis "b", expanding local shape
//   2x4x4x4 -> 2x6x4x4 -> 2x6x6x4) while keeping batch (dim 0) and feature
//   (dim 3) dimensions unsharded, then executes local reduce_window producing
//   tensor<2x4x4x4xi32>.
// CHECK-LABEL: func @reduce_window_4d_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x8x8x4xi32>
func.func @reduce_window_4d_sharded(%arg0: tensor<2x8x8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>}) -> (tensor<2x8x8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>}) {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<2x8x8x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[0, 0], [1, 1], [1, 1], [0, 0]]> : tensor<4x2xi64>, window_dimensions = array<i64: 1, 3, 3, 1>, window_strides = array<i64: 1, 1, 1, 1>}> ({
  // REPL-NEXT: ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
  // REPL-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg2 : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // REPL-NEXT: })
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{}, {"a"}, {"b"}, {}]> : tensor<2x8x8x4xi32>

  // HALO:      %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{}, {"a"}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4x4x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L1:.*]] = stablehlo.slice %arg1 [0:2, 3:4, 0:4, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R1:.*]] = stablehlo.slice %arg1 [0:2, 0:1, 0:4, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 1
  // HALO-NEXT:   %[[SLICE_L2:.*]] = stablehlo.slice %[[CONCAT1]] [0:2, 0:6, 3:4, 0:4]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[SLICE_R2:.*]] = stablehlo.slice %[[CONCAT1]] [0:2, 0:6, 0:1, 0:4]
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[CONCAT1]], %[[CP4]], dim = 2
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT2]], %arg2) <{padding = dense<0> : tensor<4x2xi64>, window_dimensions = array<i64: 1, 3, 3, 1>, window_strides = array<i64: 1, 1, 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
  // HALO-NEXT:     %[[ADD:.*]] = stablehlo.add %arg3, %arg4 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD]] : tensor<i32>
  // HALO-NEXT:   })
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x4x4x4xi32>
  // HALO-NEXT: } : (tensor<2x8x8x4xi32>, tensor<i32>) -> tensor<2x8x8x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 3, 3, 1>,
    window_strides = array<i64: 1, 1, 1, 1>,
    padding = dense<[[0, 0], [1, 1], [1, 1], [0, 0]]> : tensor<4x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>]>
  } : (tensor<2x8x8x4xi32>, tensor<i32>) -> tensor<2x8x8x4xi32>

  // CHECK: return %[[RES]] : tensor<2x8x8x4xi32>
  return %0 : tensor<2x8x8x4xi32>
}


// Same as @reduce_window_base_dilation_permutation, but with dim 1 unsharded.
// CHECK-LABEL: func @reduce_window_unit_window_base_dilation_unsharded_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @reduce_window_unit_window_base_dilation_unsharded_dim(%arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[ARG0]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<i32>, %[[ARG2:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<10x8xi32>
  return %0 : tensor<10x8xi32>
}

// Large sharded reduce_window with base_dilation=3 where diffSize < INT32_MIN
// and baseOffset > INT32_MAX, exercising 64-bit offsets in computeHaloSliceOffset
// (pre-op slice), while modular post-op slice offsets simplify to 1 - id in i32.
// CHECK-LABEL: func @reduce_window_base_dilation_large_dim_i64_offsets
func.func @reduce_window_base_dilation_large_dim_i64_offsets(%arg0: tensor<4294967298x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8589934594x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  %c = stablehlo.constant dense<0> : tensor<i32>
  // HALO:        sdy.manual_computation(%arg0, %{{.*}})
  // HALO:        %[[ID1_64:.*]] = stablehlo.convert %{{.*}} : (tensor<i32>) -> tensor<i64>
  // HALO-NEXT:   %[[DIFF1:.*]] = stablehlo.constant dense<-2147483650> : tensor<i64>
  // HALO-NEXT:   %[[BASE1:.*]] = stablehlo.constant dense<2147483651> : tensor<i64>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID1_64]], %[[DIFF1]] : tensor<i64>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[BASE1]] : tensor<i64>
  // HALO-NEXT:   %[[ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[DIL1:.*]] = stablehlo.constant dense<3> : tensor<i64>
  // HALO-NEXT:   %[[UNDIL1:.*]] = stablehlo.divide %[[ADD1]], %[[DIL1]] : tensor<i64>
  // HALO-NEXT:   stablehlo.dynamic_slice %{{.*}}, %[[UNDIL1]], %[[ZERO1]], sizes = [2863311532, 4]
  // HALO:        stablehlo.reduce_window
  // HALO:        %[[POST_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO:        %[[ID2:.*]] = stablehlo.convert %{{.*}} : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_ONE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF2:.*]] = stablehlo.subtract %[[C_ONE]], %[[ID2]] : tensor<i32>
  // HALO-NEXT:   %[[POST_SLICE:.*]] = stablehlo.dynamic_slice %{{.*}}, %[[OFF2]], %[[POST_ZERO]], sizes = [4294967297, 4] {{.*}} : (tensor<4294967298x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4294967297x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 4294967299, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4294967298x8xi32>, tensor<i32>) -> tensor<8589934594x8xi32>
  return %0 : tensor<8589934594x8xi32>
}

// 2D sharded reduce_window where dim 0 has large sOut (64-bit pre-op offsets)
// and small base_dilation=3, while dim 1 also has base_dilation=3; modular
// post-op slice offsets simplify to i32 subtractions on both dimensions.
// CHECK-LABEL: func @reduce_window_2d_mixed_large_and_small_base_dilation
func.func @reduce_window_2d_mixed_large_and_small_base_dilation(%arg0: tensor<4294967298x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8589934594x10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  %c = stablehlo.constant dense<0> : tensor<i32>
  // HALO:      %[[POST_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO:      %[[OFF0:.*]] = stablehlo.subtract %{{.*}}, %{{.*}} : tensor<i32>
  // HALO:      %[[OFF1:.*]] = stablehlo.subtract %{{.*}}, %{{.*}} : tensor<i32>
  // HALO-NEXT: %[[POST_SLICE:.*]] = stablehlo.dynamic_slice %{{.*}}, %[[OFF0]], %[[OFF1]], sizes = [4294967297, 5] {{.*}} : (tensor<4294967298x6xi32>, tensor<i32>, tensor<i32>) -> tensor<4294967297x5xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 4294967299, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 3>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4294967298x4xi32>, tensor<i32>) -> tensor<8589934594x10xi32>
  return %0 : tensor<8589934594x10xi32>
}

// Mixed 2D reduce_window: dim 0 is communication-free (base_dilations = 3,
// window = 1) while dim 1 requires HALO exchange (window = 3, pad = [1, 1]).
// - REPL mode: Keeps dim 0 sharded (communication-free) and replicates only
//   dim 1.
// - HALO mode: Runs HALO exchange on dim 1 inside manual_computation and
//   handles dim 0 locally with post-op dynamic_slice and zero dim-0 hops.
// CHECK-LABEL: func @reduce_window_2d_mixed_comm_free_and_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @reduce_window_2d_mixed_comm_free_and_halo(
    %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<10x8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [0:2, 3:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<2x1xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_IN]] [0:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<2x1xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x1xi32>, tensor<2x4xi32>, tensor<2x1xi32>) -> tensor<2x6xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x6xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.subtract %[[C_BASE]], %[[CONV]] : tensor<i32>
  // HALO-NEXT:   %[[POST:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], %[[C_ZERO0]], sizes = [5, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   sdy.return %[[POST]] : tensor<5x4xi32>
  // HALO-NEXT: } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 3>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10x8xi32>
  return %0 : tensor<10x8xi32>
}

// Mixed 2D reduce_window where dim 0 is communication-free (in = 8, window = 1,
// stride = 3, pad = [0, 2] -> out = 4 across 2 shards) and requires
// exchangeDimWithDynamicOffset to pad and dynamically slice the local operand
// after promotion by promoteWindowDimsForManual, while dim 1 requires HALO
// exchange (window = 3, pad = [1, 1]):
// - REPL mode: Keeps comm-free dim 0 sharded and replicates only dim 1.
// - HALO mode: Pads and dynamically slices dim 0 locally with zero dim-0 hops,
//   and exchanges boundary halos on dim 1.
// CHECK-LABEL: func @reduce_window_2d_mixed_comm_free_pre_op_and_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @reduce_window_2d_mixed_comm_free_pre_op_and_halo(
    %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[0, 2], [1, 1]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 3, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {"b"}]> : tensor<4x8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<4x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[PAD0:.*]] = stablehlo.pad %[[MC_IN]], %[[MC_INIT]], low = [0, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE0:.*]] = stablehlo.dynamic_slice %[[PAD0]], %[[OFF]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[SLICE0]] [0:4, 3:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<4x1xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<4x1xi32>) -> tensor<4x1xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[SLICE0]] [0:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<4x1xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<4x1xi32>) -> tensor<4x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[SLICE0]], %[[CP_R]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x1xi32>, tensor<4x4xi32>, tensor<4x1xi32>) -> tensor<4x6xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 3, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x6xi32>, tensor<i32>) -> tensor<2x4xi32>
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 3>,
    window_strides = array<i64: 3, 1>,
    padding = dense<[[0, 2], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<4x8xi32>
  return %0 : tensor<4x8xi32>
}

// When input is sharded but result has no sharding (implicitly replicated),
// HALO mode must not treat reduce_window as communication-free and must fall
// back to replicating the input.
// CHECK-LABEL: func @reduce_window_missing_result_sharding_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> tensor<10xi32>
func.func @reduce_window_missing_result_sharding_replicated(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> tensor<10xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<4xi32>
  // CHECK-NEXT: %[[RES:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3>, padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 1>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<i32>, %[[ARG2:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) : (tensor<4xi32>, tensor<i32>) -> tensor<10xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 1>,
    base_dilations = array<i64: 3>,
    padding = dense<[[0, 0]]> : tensor<1x2xi64>
  } : (tensor<4xi32>, tensor<i32>) -> tensor<10xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10xi32>
  return %0 : tensor<10xi32>
}

// Unaligned base_dilations = [2, 1] with sIn = 2, sOut = 3, window = 3, and
// padLow = 1 across 4 shards: exact ceil/floor undilated shard bounds yield
// sFootprint = 3, localPadLow = 1, leftHops = 1, and rightHops = 0 (no right
// neighbor collective_permute).
// CHECK-LABEL: func @reduce_window_base_dilation_no_right_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<11x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_no_right_halo(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
    -> (tensor<11x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}, {}]> : tensor<8x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 2, 1>, padding = dense<[[1, -3], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>) -> tensor<11x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}, {}]> : tensor<11x4xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a_4, [{"a"}, {}]>, <@mesh_a_4, []>] out_shardings=[<@mesh_a_4, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}> : (tensor<2x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_INIT]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[CONV0:.*]] = stablehlo.convert %[[PID0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL0:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD0:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[MUL0:.*]] = stablehlo.multiply %[[CONV0]], %[[C_MUL0]] : tensor<i32>
  // HALO-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[MUL0]], %[[C_ADD0]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL0:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD0]], %[[C_DIL0]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF_IN]], %[[C_ZERO0]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<5x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE1]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 2, 1>, padding = dense<[[1, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[CONV1:.*]] = stablehlo.convert %[[PID1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_DIL1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.remainder %[[CONV1]], %[[C_DIL1]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO1]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE2]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<8x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:11, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{"a"}, {}]>]>} : (tensor<12x4xi32>) -> tensor<11x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 2, 1>,
    padding = dense<[[1, -3], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}, {}]>]>
  } : (tensor<8x4xi32>, tensor<i32>) -> tensor<11x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<11x4xi32>
  return %0 : tensor<11x4xi32>
}

// Multi-hop HALO exchange with base_dilations = [2, 1], window_strides = [2, 1]
// on indivisible input tensor<19x4xi32> -> tensor<18x4xi32> across 6 shards
// (sIn = 4, sOut = 3, sFootprint = 3, leftHops = 2, rightHops = 0):
// canTrimLeft and canTrimRight trim the leftmost 2-hop segment from 4 to 1
// element and the local shard from 4 to 3 elements before concatenating
// (size 8 instead of 12).
// CHECK-LABEL: func @reduce_window_base_dilation_multi_hop_trim_segments
// CHECK-SAME: (%[[ARG0:.*]]: tensor<19x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a6, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<18x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a6, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_multi_hop_trim_segments(
    %arg0: tensor<19x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a6, [{"a"}, {}]>})
    -> (tensor<18x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a6, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a6, [{}, {}]> : tensor<19x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 2, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 2, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{}, {}]>]>} : (tensor<19x4xi32>, tensor<i32>) -> tensor<18x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a6, [{"a"}, {}]> : tensor<18x4xi32>

  // HALO-NEXT: %[[IN_PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [5, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{"a"}, {}]>]>} : (tensor<19x4xi32>, tensor<i32>) -> tensor<24x4xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[IN_PAD]], %[[CST]]) in_shardings=[<@mesh_a6, [{"a"}, {}]>, <@mesh_a6, []>] out_shardings=[<@mesh_a6, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<4x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[TRIM_L2:.*]] = stablehlo.slice %[[MC_IN]] [3:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[TRIM_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5]]> : tensor<4x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]]> : tensor<5x2xi64>}> : (tensor<4x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[TRIM_LOCAL:.*]] = stablehlo.slice %[[MC_IN]] [0:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP2]], %[[CP1]], %[[TRIM_LOCAL]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<4x4xi32>, tensor<3x4xi32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<5> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[OFF_IN]], %[[C_ZERO]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 2, 1>, padding = dense<[[0, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 2, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a6, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<24x4xi32>, tensor<i32>) -> tensor<18x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 2, 1>,
    window_strides = array<i64: 2, 1>,
    base_dilations = array<i64: 2, 1>,
    padding = dense<[[0, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a6, [{"a"}, {}]>]>
  } : (tensor<19x4xi32>, tensor<i32>) -> tensor<18x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<18x4xi32>
  return %0 : tensor<18x4xi32>
}

// Unaligned base_dilations = [5, 1] with sIn = 1, sOut = 3, window = 4, and
// pad = [[0, 3], [0, 0]] across 2 shards (base = 4, step = 3, negStep = 2,
// minRem = 2): exercises the non-wrapping negative-step multiply path
// (offset = 2 - 2 * id) in computeWindowPostOpSliceOffsets without
// stablehlo.remainder.
// CHECK-LABEL: func @reduce_window_base_dilation_neg_step_mul
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_neg_step_mul(
    %arg0: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<2x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 5, 1>, padding = dense<[[0, 3], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {}]> : tensor<6x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<1x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[MC_IN]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 5, 1>, padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.subtract %[[C_BASE]], %[[MUL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<2x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 4, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 5, 1>,
    padding = dense<[[0, 3], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<2x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<6x4xi32>
  return %0 : tensor<6x4xi32>
}

// Unaligned base_dilations = [4, 1] with sOut = 6, padLow = 0 across 4 shards
// (step = 2, deltas = {0, 2, 0, 2}, maxDelta = 2, minRem = 1, base = 3):
// exercises the wrapping stablehlo.remainder followed by stablehlo.subtract by
// minRem = 1 in computeWindowPostOpSliceOffsets.
// CHECK-LABEL: func @reduce_window_base_dilation_wrapping_min_rem
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<24x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_wrapping_min_rem(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
    -> (tensor<24x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}, {}]> : tensor<8x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 4, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 6, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>) -> tensor<24x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}, {}]> : tensor<24x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a_4, [{"a"}, {}]>, <@mesh_a_4, []>] out_shardings=[<@mesh_a_4, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_IN]] [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [2, 1], [3, 2]]> : tensor<3x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<2x4xi32>, tensor<1x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[ID0:.*]] = stablehlo.convert %[[PID0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL0:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD0:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // HALO-NEXT:   %[[MUL0:.*]] = stablehlo.multiply %[[ID0]], %[[C_MUL0]] : tensor<i32>
  // HALO-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[MUL0]], %[[C_ADD0]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL0:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD0]], %[[C_DIL0]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_IN:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[OFF_IN]], %[[C_ZERO0]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE_IN]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 4, 1>, padding = dense<[[2, 2], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 6, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[ID1:.*]] = stablehlo.convert %[[PID1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID1]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_DIL1:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[ADD1]], %[[C_DIL1]] : tensor<i32>
  // HALO-NEXT:   %[[C_MIN_REM:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.subtract %[[REM]], %[[C_MIN_REM]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<6x4xi32>
  // HALO-NEXT: } : (tensor<8x4xi32>, tensor<i32>) -> tensor<24x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 6, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 4, 1>,
    padding = dense<[[0, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}, {}]>]>
  } : (tensor<8x4xi32>, tensor<i32>) -> tensor<24x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<24x4xi32>
  return %0 : tensor<24x4xi32>
}

// 2D sharded reduce_window where dim 0 has base_dilation = 1000000000 (fits in
// i32, but > INT32_MAX / 4 so id * step + base reaches 2499999999 > INT32_MAX)
// and dim 1 has small base_dilation = 3: exercises useI64 == true in
// computeWindowPostOpSliceOffsets (wrapping remainder minus minRem in i64 on
// dim 0, plus mixed-dimension promotion of dim 1 to i64).
// CHECK-LABEL: func @reduce_window_base_dilation_i64_post_op_mixed_dims
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<2000000000x10xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
func.func @reduce_window_base_dilation_i64_post_op_mixed_dims(
    %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
    -> (tensor<2000000000x10xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<4x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 1000000000, 3>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1000000002, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<2000000000x10xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<2000000000x10xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<1x2xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<1x2xi32>) -> tensor<1x2xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<1x2xi32>) -> tensor<1x2xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1x2xi32>, tensor<1x2xi32>, tensor<1x2xi32>) -> tensor<3x2xi32>
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV0:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV0:.*]] = stablehlo.divide %[[PID0]], %[[C_DIV0]] : tensor<ui32>
  // HALO-NEXT:   %[[ID0_32:.*]] = stablehlo.convert %[[DIV0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL0:.*]] = stablehlo.constant dense<-500000000> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD0:.*]] = stablehlo.constant dense<1999999999> : tensor<i32>
  // HALO-NEXT:   %[[MUL0:.*]] = stablehlo.multiply %[[ID0_32]], %[[C_MUL0]] : tensor<i32>
  // HALO-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[MUL0]], %[[C_ADD0]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL0:.*]] = stablehlo.constant dense<1000000000> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD0]], %[[C_DIL0]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_IN:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[OFF_IN]], %[[C_ZERO0]], sizes = [2, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<3x2xi32>, tensor<i32>, tensor<i32>) -> tensor<2x2xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE_IN]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 1000000000, 3>, padding = dense<[[500000000, 500000000], [1, 1]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1000000002, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<2x2xi32>, tensor<i32>) -> tensor<1000000000x6xi32>
  // HALO-NEXT:   %[[C_ZERO64:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[ID0_64:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_STEP0:.*]] = stablehlo.constant dense<500000000> : tensor<i64>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[ID0_64]], %[[C_STEP0]] : tensor<i64>
  // HALO-NEXT:   %[[C_BASE0:.*]] = stablehlo.constant dense<999999999> : tensor<i64>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_BASE0]] : tensor<i64>
  // HALO-NEXT:   %[[C_DIL1:.*]] = stablehlo.constant dense<1000000000> : tensor<i64>
  // HALO-NEXT:   %[[REM0:.*]] = stablehlo.remainder %[[ADD1]], %[[C_DIL1]] : tensor<i64>
  // HALO-NEXT:   %[[C_MIN_REM0:.*]] = stablehlo.constant dense<499999999> : tensor<i64>
  // HALO-NEXT:   %[[OFF_OUT0:.*]] = stablehlo.subtract %[[REM0]], %[[C_MIN_REM0]] : tensor<i64>
  // HALO-NEXT:   %[[C_REM1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM1:.*]] = stablehlo.remainder %[[PID1]], %[[C_REM1]] : tensor<ui32>
  // HALO-NEXT:   %[[ID1_64:.*]] = stablehlo.convert %[[REM1]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_BASE1:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[OFF_OUT1:.*]] = stablehlo.subtract %[[C_BASE1]], %[[ID1_64]] : tensor<i64>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT0]], %[[OFF_OUT1]], sizes = [500000000, 5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1000000000x6xi32>, tensor<i64>, tensor<i64>) -> tensor<500000000x5xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<500000000x5xi32>
  // HALO-NEXT: } : (tensor<4x4xi32>, tensor<i32>) -> tensor<2000000000x10xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1000000002, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 1000000000, 3>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>]>
  } : (tensor<4x4xi32>, tensor<i32>) -> tensor<2000000000x10xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2000000000x10xi32>
  return %0 : tensor<2000000000x10xi32>
}

// Multi-hop non-zero reduce_window with both leftTrim and rightTrim (0.425e18
// each) where localZeroOffset + globalDimSize (1.775e18 + 8.8e18 = 10.575e18)
// overflows int64_t while concatDimSize (4.65e18) and globalDimSize (8.8e18)
// fit. maskHaloConcatBuffer splits the right bound into
// min(globalDimSize - id * sIn, concatDimSize - localZeroOffset) +
// localZeroOffset without overflowing signed 64-bit arithmetic.
// CHECK-LABEL: func @reduce_window_nonzero_split_right_bound_i64
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8800000000000000000xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a", "b"}]>}) -> (tensor<7000000000000000000xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a", "b"}]>})
func.func @reduce_window_nonzero_split_right_bound_i64(
    %arg0: tensor<8800000000000000000xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a", "b"}]>})
    -> (tensor<7000000000000000000xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a", "b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8800000000000000000xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a4, [{"a", "b"}]> : tensor<7000000000000000000xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a", "b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a", "b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<1100000000000000000xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO:        %[[CONCAT:.*]] = stablehlo.concatenate {{.*}}, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : {{.*}} -> tensor<4650000000000000000xi32>
  // HALO:        %[[ID64:.*]] = stablehlo.convert {{.*}} : (tensor<i32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<1100000000000000000> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID64]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<1775000000000000000> : tensor<i64>
  // HALO-NEXT:   %[[VSTART:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i64>
  // HALO-NEXT:   %[[C_GLOBAL:.*]] = stablehlo.constant dense<8800000000000000000> : tensor<i64>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.subtract %[[C_GLOBAL]], %[[ID_MUL]] : tensor<i64>
  // HALO-NEXT:   %[[C_REMLIM:.*]] = stablehlo.constant dense<2875000000000000000> : tensor<i64>
  // HALO-NEXT:   %[[MIN_REM:.*]] = stablehlo.minimum %[[REM]], %[[C_REMLIM]] : tensor<i64>
  // HALO-NEXT:   %[[C_LZERO:.*]] = stablehlo.constant dense<1775000000000000000> : tensor<i64>
  // HALO-NEXT:   %[[VEND:.*]] = stablehlo.add %[[MIN_REM]], %[[C_LZERO]] : tensor<i64>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<4650000000000000000xi64>
  // HALO-NEXT:   %[[BSTART:.*]] = stablehlo.broadcast_in_dim %[[VSTART]], dims = [] : (tensor<i64>) -> tensor<4650000000000000000xi64>
  // HALO-NEXT:   %[[CMP_GE:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BSTART]] : (tensor<4650000000000000000xi64>, tensor<4650000000000000000xi64>) -> tensor<4650000000000000000xi1>
  // HALO-NEXT:   %[[BEND:.*]] = stablehlo.broadcast_in_dim %[[VEND]], dims = [] : (tensor<i64>) -> tensor<4650000000000000000xi64>
  // HALO-NEXT:   %[[CMP_LT:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BEND]] : (tensor<4650000000000000000xi64>, tensor<4650000000000000000xi64>) -> tensor<4650000000000000000xi1>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.and %[[CMP_GE]], %[[CMP_LT]] : tensor<4650000000000000000xi1>
  // HALO-NEXT:   %[[BPAD:.*]] = stablehlo.broadcast_in_dim %[[MC_INIT]], dims = [] : (tensor<i32>) -> tensor<4650000000000000000xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BPAD]] : tensor<4650000000000000000xi1>, tensor<4650000000000000000xi32>
  // HALO:        sdy.return {{.*}} : tensor<875000000000000000xi32>
  // HALO-NEXT: } : (tensor<8800000000000000000xi32>, tensor<i32>) -> tensor<7000000000000000000xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 2200000000000000001>,
    window_strides = array<i64: 1>,
    padding = dense<[[200000000000000000, 200000000000000000]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a", "b"}]>]>
  } : (tensor<8800000000000000000xi32>, tensor<i32>) -> tensor<7000000000000000000xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<7000000000000000000xi32>
  return %0 : tensor<7000000000000000000xi32>
}

// Dynamic unsharded dimension with an otherwise communication-free sharded
// window dimension must fall back to replication in both REPL and HALO modes so
// downstream passes do not partition dynamic-shaped reduce_window ops.
// CHECK-LABEL: func @reduce_window_comm_free_dynamic_unsharded_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x?xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<10x?xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @reduce_window_comm_free_dynamic_unsharded_dim(
    %arg0: tensor<4x?xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<10x?xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<4x?xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<i32>, %[[ARG2:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x?xi32>, tensor<i32>) -> tensor<10x?xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {}]> : tensor<10x?xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 1>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<4x?xi32>, tensor<i32>) -> tensor<10x?xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10x?xi32>
  return %0 : tensor<10x?xi32>
}

// Mixed-precision reduce_window (f32 input with bf16 init value and reducer)
// must fall back to replication in both REPL and HALO modes even when the
// window is otherwise communication-free.
// CHECK-LABEL: func @reduce_window_comm_free_mixed_precision_narrowing
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
// CHECK-SAME: -> (tensor<4xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
func.func @reduce_window_comm_free_mixed_precision_narrowing(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<4xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<bf16>

  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<8xf32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[0, 2]]> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<bf16>, %[[ARG2:.*]]: tensor<bf16>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<bf16>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<bf16>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<8xf32>, tensor<bf16>) -> tensor<4xbf16>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}]> : tensor<4xbf16>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 2]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<bf16>, %arg2: tensor<bf16>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<bf16>
    stablehlo.return %1 : tensor<bf16>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>}
  : (tensor<8xf32>, tensor<bf16>) -> tensor<4xbf16>
  // CHECK-NEXT: return %[[RES]] : tensor<4xbf16>
  return %0 : tensor<4xbf16>
}

// Mixed-precision reduce_window on an indivisible dimension (bf16 input with
// f32 init value and reducer) must fall back to replication in both REPL and
// HALO modes because sdy-pad-for-divisibility rejects mismatched element types
// when masking padded input slots.
// CHECK-LABEL: func @reduce_window_comm_free_mixed_precision_widening_indivisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<7xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
// CHECK-SAME: -> (tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
func.func @reduce_window_comm_free_mixed_precision_widening_indivisible(
    %arg0: tensor<7xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<7xbf16>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 1>, window_strides = array<i64: 3>}> ({
  // CHECK-NEXT: ^bb0(%[[ARG1:.*]]: tensor<f32>, %[[ARG2:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[ARG1]], %[[ARG2]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<7xbf16>, tensor<f32>) -> tensor<3xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}]> : tensor<3xf32>
  %0 = "stablehlo.reduce_window"(%arg0, %cst) <{
    padding = dense<[[0, 0]]> : tensor<1x2xi64>,
    window_dimensions = array<i64: 1>,
    window_strides = array<i64: 3>
  }> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %1 = stablehlo.add %arg1, %arg2 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>}
  : (tensor<7xbf16>, tensor<f32>) -> tensor<3xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<3xf32>
  return %0 : tensor<3xf32>
}

// Mixed 2D reduce_window where input and result share the same per-dimension
// sharding axes but differ in closedness and priority:
// - REPL mode: Keeps communication-free dim 0 sharded and replicates dim 1.
// - HALO mode: Compares shardings with isEquivalent so metadata differences do
//   not force fallback to replication, and drops priority on empty closed local
//   dims inside sdy.manual_computation.
// CHECK-LABEL: func @reduce_window_2d_mixed_comm_free_and_halo_sharding_metadata_diff
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}p1, {"b"}]>})
// CHECK-SAME: -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>})
func.func @reduce_window_2d_mixed_comm_free_and_halo_sharding_metadata_diff(
    %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}p1, {"b"}]>})
    -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a", ?}, {"b", ?}]> : tensor<10x8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}p1, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}p1, {"b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [0:2, 3:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<2x1xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_IN]] [0:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<2x1xi32>) -> tensor<2x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x1xi32>, tensor<2x4xi32>, tensor<2x1xi32>) -> tensor<2x6xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x6xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.subtract %[[C_BASE]], %[[CONV]] : tensor<i32>
  // HALO-NEXT:   %[[POST:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF]], %[[C_ZERO0]], sizes = [5, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   sdy.return %[[POST]] : tensor<5x4xi32>
  // HALO-NEXT: } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 1, 3>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>]>
  } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10x8xi32>
  return %0 : tensor<10x8xi32>
}

// Variadic mixed 2D reduce_window where inputs and results share the same
// per-dimension axes but differ in closedness and priority:
// - REPL mode: Keeps communication-free dim 0 sharded and replicates dim 1.
// - HALO mode: Accepts equivalent input and result shardings and lowers via
//   sdy.manual_computation without falling back to replication.
// CHECK-LABEL: func @reduce_window_variadic_2d_mixed_sharding_metadata_diff
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}p1]>}, %[[ARG1:.*]]: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>})
// CHECK-SAME: -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}p2, {"b"}]>}, tensor<10x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b", ?}]>})
func.func @reduce_window_variadic_2d_mixed_sharding_metadata_diff(
    %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}p1]>},
    %arg1: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>})
    -> (tensor<10x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}p2, {"b"}]>},
        tensor<10x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b", ?}]>}) {
  // CHECK-NEXT: %[[CI:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[CF:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %ci = stablehlo.constant dense<0> : tensor<i32>
  %cf = stablehlo.constant dense<0.0> : tensor<f32>

  // REPL-NEXT: %[[R0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[R1:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a", ?}, {?}]> : tensor<4x8xf32>
  // REPL-NEXT: %[[RW:.*]]:2 = "stablehlo.reduce_window"(%[[R0]], %[[R1]], %[[CI]], %[[CF]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 3, 1>, padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>, window_dimensions = array<i64: 1, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%{{.*}}: tensor<i32>, %{{.*}}: tensor<f32>, %{{.*}}: tensor<i32>, %{{.*}}: tensor<f32>):
  // REPL-NEXT:   %{{.*}} = stablehlo.add
  // REPL-NEXT:   %{{.*}} = stablehlo.add
  // REPL-NEXT:   stablehlo.return
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {}]>, <@mesh, [{"a"}, {?}]>]>} : (tensor<4x8xi32>, tensor<4x8xf32>, tensor<i32>, tensor<f32>) -> (tensor<10x8xi32>, tensor<10x8xf32>)
  // REPL-NEXT: %[[RES0:.*]] = sdy.reshard %[[RW]]#0 <@mesh, [{"a", ?}p2, {"b"}]> : tensor<10x8xi32>
  // REPL-NEXT: %[[RES1:.*]] = sdy.reshard %[[RW]]#1 <@mesh, [{"a"}, {"b", ?}]> : tensor<10x8xf32>

  // HALO-NEXT: %[[RES:.*]]:2 = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CI]], %[[CF]]) in_shardings=[<@mesh, [{"a"}, {"b"}p1]>, <@mesh, [{"a"}, {"b"}p1]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}p1]>, <@mesh, [{"a"}, {"b"}p1]>] manual_axes={"a", "b"} (%[[MC_IN0:.*]]: tensor<2x4xi32>, %[[MC_IN1:.*]]: tensor<2x4xf32>, %[[MC_CI:.*]]: tensor<i32>, %[[MC_CF:.*]]: tensor<f32>) {
  // HALO:        "stablehlo.reduce_window"
  // HALO-SAME{LITERAL}: padding = dense<[[1, 1], [0, 0]]>
  // HALO:        sdy.return %{{.*}}, %{{.*}} : tensor<5x4xi32>, tensor<5x4xf32>
  // HALO-NEXT: } : (tensor<4x8xi32>, tensor<4x8xf32>, tensor<i32>, tensor<f32>) -> (tensor<10x8xi32>, tensor<10x8xf32>)
  %0:2 = "stablehlo.reduce_window"(%arg0, %arg1, %ci, %cf) ({
    ^bb0(%a0: tensor<i32>, %a1: tensor<f32>, %b0: tensor<i32>, %b1: tensor<f32>):
      %s0 = stablehlo.add %a0, %b0 : tensor<i32>
      %s1 = stablehlo.add %a1, %b1 : tensor<f32>
      stablehlo.return %s0, %s1 : tensor<i32>, tensor<f32>
  }) {
    window_dimensions = array<i64: 1, 3>,
    window_strides = array<i64: 1, 1>,
    base_dilations = array<i64: 3, 1>,
    padding = dense<[[0, 0], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[
      #sdy.sharding<@mesh, [{"a", ?}p2, {"b"}]>,
      #sdy.sharding<@mesh, [{"a"}, {"b", ?}]>
    ]>
  } : (tensor<4x8xi32>, tensor<4x8xf32>, tensor<i32>, tensor<f32>) -> (tensor<10x8xi32>, tensor<10x8xf32>)
  // REPL-NEXT: return %[[RES0]], %[[RES1]] : tensor<10x8xi32>, tensor<10x8xf32>
  // HALO-NEXT: return %[[RES]]#0, %[[RES]]#1 : tensor<10x8xi32>, tensor<10x8xf32>
  return %0#0, %0#1 : tensor<10x8xi32>, tensor<10x8xf32>
}

// When input and result differ in unreduced axes, isEquivalent returns false
// and HALO mode falls back to replication rather than dropping unreduced axes.
// CHECK-LABEL: func @reduce_window_mismatched_unreduced_axes_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}], unreduced={"b"}>})
func.func @reduce_window_mismatched_unreduced_axes_fallback(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}], unreduced={"b"}>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NOT: sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x4xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"b"}>]>} : (tensor<8x4xi32>, tensor<i32>) -> tensor<8x4xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {}], unreduced={"b"}> : tensor<8x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}], unreduced={"b"}>]>
  } : (tensor<8x4xi32>, tensor<i32>) -> tensor<8x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x4xi32>
  return %0 : tensor<8x4xi32>
}

// Asymmetric low padding (lowPad = 1 > 0, highPad = 0) with leftHops = 1,
// rightHops = 0: canTrimRight trims the unused trailing element of the local
// shard before concatenation and low-side padding.
// CHECK-LABEL: func @reduce_window_trim_right_with_low_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @reduce_window_trim_right_with_low_pad(
    %arg0: tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<6x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[3, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 2, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {}]> : tensor<4x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<3x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [1:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[TRIM_LOCAL:.*]] = stablehlo.slice %[[MC_IN]] [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[TRIM_LOCAL]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_INIT]], low = [1, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[ADD]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 2, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<2x4xi32>
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<2x4xi32>
  // HALO-NEXT: } : (tensor<6x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 2, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[3, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<6x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<4x4xi32>
  return %0 : tensor<4x4xi32>
}

// Multi-hop exchange (leftHops = 2, rightHops = 0, useSlicedHalo = false) with
// asymmetric high padding (lowPad = 0, highPad = 1 > 0): canTrimLeft trims the
// remote 2-hop left neighbor to [1:4, 0:4] before collective_permute, while the
// local shard stays untrimmed and keeps high = [1, 0].
// CHECK-LABEL: func @reduce_window_multi_hop_trim_left_with_high_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<20x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
func.func @reduce_window_multi_hop_trim_left_with_high_pad(
    %arg0: tensor<16x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
    -> (tensor<20x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}, {}]> : tensor<16x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[7, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 5, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<16x4xi32>, tensor<i32>) -> tensor<20x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}, {}]> : tensor<20x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a_4, [{"a"}, {}]>, <@mesh_a_4, []>] out_shardings=[<@mesh_a_4, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<4x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[TRIM_L2:.*]] = stablehlo.slice %[[MC_IN]] [1:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[TRIM_L2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<3x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}> : (tensor<4x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP2]], %[[CP1]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<4x4xi32>, tensor<4x4xi32>) -> tensor<11x4xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_INIT]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<11x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[ADD]], %[[C_ZERO]], sizes = [9, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<12x4xi32>, tensor<i32>, tensor<i32>) -> tensor<9x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 5, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<9x4xi32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   sdy.return %[[RW]] : tensor<5x4xi32>
  // HALO-NEXT: } : (tensor<16x4xi32>, tensor<i32>) -> tensor<20x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 5, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[7, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}, {}]>]>
  } : (tensor<16x4xi32>, tensor<i32>) -> tensor<20x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<20x4xi32>
  return %0 : tensor<20x4xi32>
}

// Strided unaligned base_dilations = [4], stride = 2 across 4 shards
// (sOut = 3, (sOut * stride) % 4 = 2, deltas = {0, 2, 0, 2}, (maxDelta - d) %
// stride == 0): uses HALO with wrapping post-op slice offset folded to
// (id + 1) % 2 without stablehlo.divide.
// CHECK-LABEL: func @reduce_window_base_dilation_strided_wrapping
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<12x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_strided_wrapping(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
    -> (tensor<12x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}, {}]> : tensor<8x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 4, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 7, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}, {}]> : tensor<12x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a_4, [{"a"}, {}]>, <@mesh_a_4, []>] out_shardings=[<@mesh_a_4, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_IN]] [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [2, 1], [3, 2]]> : tensor<3x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<2x4xi32>, tensor<1x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD]], %[[C_DIL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_IN:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[OFF_IN]], %[[C_ZERO]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE_IN]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 4, 1>, padding = dense<[[2, 2], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 7, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[C_ZERO2:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[ID2:.*]] = stablehlo.convert %[[PID2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_ONE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[ADD2:.*]] = stablehlo.add %[[ID2]], %[[C_ONE]] : tensor<i32>
  // HALO-NEXT:   %[[C_MOD:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.remainder %[[ADD2]], %[[C_MOD]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO2]], sizes = [3, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<8x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 7, 1>,
    window_strides = array<i64: 2, 1>,
    base_dilations = array<i64: 4, 1>,
    padding = dense<[[0, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}, {}]>]>
  } : (tensor<8x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<12x4xi32>
  return %0 : tensor<12x4xi32>
}

// Strided unaligned base_dilations = [8], stride = 2 across 4 shards
// (sOut = 2, (sOut * stride) % 8 = 4, deltas = {0, 4, 0, 4}, base = 7,
// minRem = 3): exercises the wrapping branch with scaledDilation = 4,
// scaledStep = 2, scaledBase = 3, and scaledMinRem = 1, emitting
// ((id * 2 + 3) % 4) - 1 without stablehlo.divide.
// CHECK-LABEL: func @reduce_window_base_dilation_strided_wrapping_min_rem
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_strided_wrapping_min_rem(
    %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
    -> (tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}, {}]> : tensor<4x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 8, 1>, padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 11, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<8x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}, {}]> : tensor<8x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a_4, [{"a"}, {}]>, <@mesh_a_4, []>] out_shardings=[<@mesh_a_4, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<1x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3]]> : tensor<3x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[MC_IN]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [2, 1], [3, 2]]> : tensor<3x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<1x4xi32>, tensor<1x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-4> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<15> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL:.*]] = stablehlo.constant dense<8> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD]], %[[C_DIL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_IN:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[OFF_IN]], %[[C_ZERO]], sizes = [2, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>, tensor<i32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE_IN]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 8, 1>, padding = dense<[[4, 4], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 11, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[C_ZERO2:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[ID2:.*]] = stablehlo.convert %[[PID2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL2:.*]] = stablehlo.multiply %[[ID2]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ADD2:.*]] = stablehlo.add %[[MUL2]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_MOD:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[ADD2]], %[[C_MOD]] : tensor<i32>
  // HALO-NEXT:   %[[C_MIN_REM:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.subtract %[[REM]], %[[C_MIN_REM]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO2]], sizes = [2, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>, tensor<i32>) -> tensor<2x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<2x4xi32>
  // HALO-NEXT: } : (tensor<4x4xi32>, tensor<i32>) -> tensor<8x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 11, 1>,
    window_strides = array<i64: 2, 1>,
    base_dilations = array<i64: 8, 1>,
    padding = dense<[[0, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}, {}]>]>
  } : (tensor<4x4xi32>, tensor<i32>) -> tensor<8x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x4xi32>
  return %0 : tensor<8x4xi32>
}

// Strided unaligned base_dilations = [5], stride = 2, pad = [[2, 0], [0, 0]]
// across 2 shards (sOut = 6, deltas = {2, 0}, baseDilation % stride != 0):
// rising non-wrapping post-op slice offset simplifies directly to shard id
// without stablehlo.remainder or stablehlo.divide.
// CHECK-LABEL: func @reduce_window_base_dilation_strided_rising
// CHECK-SAME: (%[[ARG0:.*]]: tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<12x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_strided_rising(
    %arg0: tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<12x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<6x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 5, 1>, padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 6, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {}]> : tensor<12x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<3x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<3x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_INIT]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-3> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL:.*]] = stablehlo.constant dense<5> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD]], %[[C_DIL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_IN:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF_IN]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[SLICE_IN]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 5, 1>, padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 6, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<7x4xi32>
  // HALO-NEXT:   %[[C_ZERO2:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID2]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO2]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x4xi32>, tensor<i32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<6x4xi32>
  // HALO-NEXT: } : (tensor<6x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 6, 1>,
    window_strides = array<i64: 2, 1>,
    base_dilations = array<i64: 5, 1>,
    padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<6x4xi32>, tensor<i32>) -> tensor<12x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<12x4xi32>
  return %0 : tensor<12x4xi32>
}

// Strided unaligned base_dilations = [7], stride = 2, pad = [[0, 5], [0, 0]]
// across 2 shards (sOut = 5, step = 3, negStep = 4, deltas = {0, 4},
// scaledNegStep = 2 != 1): exercises the falling non-wrapping branch with a
// non-unit scaled step, emitting 2 - id * 2 without remainder or divide.
// CHECK-LABEL: func @reduce_window_base_dilation_strided_falling_mul
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<10x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_strided_falling_mul(
    %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<10x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<4x4xi32>
  // REPL-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // REPL-SAME{LITERAL}: <{base_dilations = array<i64: 7, 1>, padding = dense<[[0, 5], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 9, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<10x4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh, [{"a"}, {}]> : tensor<10x4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_INIT:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_IN]] [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[MC_IN]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<1x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[RW:.*]] = "stablehlo.reduce_window"(%[[CONCAT]], %[[MC_INIT]])
  // HALO-SAME{LITERAL}: <{base_dilations = array<i64: 7, 1>, padding = dense<[[4, 2], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 9, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // HALO-NEXT:     %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[RADD]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<7x4xi32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.subtract %[[C_BASE]], %[[MUL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[RW]], %[[OFF_OUT]], %[[C_ZERO]], sizes = [5, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x4xi32>, tensor<i32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<5x4xi32>
  // HALO-NEXT: } : (tensor<4x4xi32>, tensor<i32>) -> tensor<10x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 9, 1>,
    window_strides = array<i64: 2, 1>,
    base_dilations = array<i64: 7, 1>,
    padding = dense<[[0, 5], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<4x4xi32>, tensor<i32>) -> tensor<10x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<10x4xi32>
  return %0 : tensor<10x4xi32>
}

// Strided unaligned base_dilations = [5], stride = 2, pad = [[2, 0], [0, 0]]
// across 4 shards (sOut = 1, step = 2, deltas = {2, 0, 3, 1}): passes t = 1
// (0 % 2 == 2 % 2) but fails at t = 2 when the phase wraps (3 % 2 != 0), so
// HALO safely falls back to replication.
// CHECK-LABEL: func @reduce_window_base_dilation_strided_incompatible_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
func.func @reduce_window_base_dilation_strided_incompatible_fallback(
    %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>})
    -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a_4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a_4, [{}, {}]> : tensor<4x4xi32>
  // CHECK-NEXT: %[[RW:.*]] = "stablehlo.reduce_window"(%[[RESHARD_IN]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{base_dilations = array<i64: 5, 1>, padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 12, 1>, window_strides = array<i64: 2, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<i32>, %[[RARG1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[RADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[RADD]] : tensor<i32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a_4, [{}, {}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[RW]] <@mesh_a_4, [{"a"}, {}]> : tensor<4x4xi32>
  %0 = "stablehlo.reduce_window"(%arg0, %c) ({
    ^bb0(%arg1: tensor<i32>, %arg2: tensor<i32>):
      %1 = stablehlo.add %arg1, %arg2 : tensor<i32>
      stablehlo.return %1 : tensor<i32>
  }) {
    window_dimensions = array<i64: 12, 1>,
    window_strides = array<i64: 2, 1>,
    base_dilations = array<i64: 5, 1>,
    padding = dense<[[2, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a_4, [{"a"}, {}]>]>
  } : (tensor<4x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<4x4xi32>
  return %0 : tensor<4x4xi32>
}
