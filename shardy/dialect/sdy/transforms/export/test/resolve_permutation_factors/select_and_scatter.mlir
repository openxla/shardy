// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=false rng-bit-generator-unsafe=false" | FileCheck %s --check-prefixes=CHECK,REPL
// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=true rng-bit-generator-unsafe=true" | FileCheck %s --check-prefixes=CHECK,HALO

// CHECK: sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @mesh = <["a"=2, "b"=2]>
// CHECK: sdy.mesh @mesh_a4 = <["a"=4, "b"=2]>
sdy.mesh @mesh_a4 = <["a"=4, "b"=2]>

// CHECK-LABEL: func @select_and_scatter_permutation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf32>)
func.func @select_and_scatter_permutation(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<3x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x4xf32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<5x4xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<4x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_permutation_min
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf32>)
func.func @select_and_scatter_permutation_min(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare LT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[POS_INF:.*]] = stablehlo.constant dense<0x7F800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[POS_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<3x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x4xf32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<5x4xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare LT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<4x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare LT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_permutation_int
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xi32>)
func.func @select_and_scatter_permutation_int(
    %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xi32>)
    -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<i32>, %[[R_ARG3:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<i32>, %[[R_ARG3:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xi32>, tensor<6x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xi32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xi32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<i32>
  // HALO-NEXT: %[[INT_MIN:.*]] = stablehlo.constant dense<-2147483648> : tensor<i32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[INT_MIN]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xi32>, %arg3: tensor<3x4xi32>, %arg4: tensor<i32>, %arg5: tensor<i32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<4x4xi32>, tensor<2x4xi32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<3x4xi32>, tensor<1x4xi32>) -> tensor<5x4xi32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<i32>, %arg7: tensor<i32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<i32>, %arg7: tensor<i32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<4x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<6x8xi32>, tensor<i32>, tensor<i32>) -> tensor<8x8xi32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<i32>
      stablehlo.return %2 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<6x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// CHECK-LABEL: func @select_and_scatter_permutation_f64
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf64> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf64>)
func.func @select_and_scatter_permutation_f64(
    %arg0: tensor<8x8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf64>)
    -> (tensor<8x8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f64>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf64>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f64>, %[[R_ARG3:.*]]: tensor<f64>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f64>, tensor<f64>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f64>, %[[R_ARG3:.*]]: tensor<f64>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f64>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f64>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf64>, tensor<6x8xf64>, tensor<f64>) -> tensor<8x8xf64>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf64>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xf64>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f64>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFFF0000000000000> : tensor<f64>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf64>, %arg3: tensor<3x4xf64>, %arg4: tensor<f64>, %arg5: tensor<f64>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf64>) -> tensor<2x4xf64>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xf64>) -> tensor<2x4xf64>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf64>) -> tensor<2x4xf64>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf64>) -> tensor<2x4xf64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf64>, tensor<4x4xf64>, tensor<2x4xf64>) -> tensor<8x4xf64>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf64>, tensor<i32>, tensor<i32>) -> tensor<6x4xf64>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf64>) -> tensor<1x4xf64>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xf64>) -> tensor<1x4xf64>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf64>) -> tensor<1x4xf64>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xf64>) -> tensor<1x4xf64>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf64>, tensor<3x4xf64>, tensor<1x4xf64>) -> tensor<5x4xf64>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f64>, %arg7: tensor<f64>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f64>, tensor<f64>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f64>, %arg7: tensor<f64>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f64>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f64>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf64>, tensor<4x4xf64>, tensor<f64>) -> tensor<6x4xf64>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf64>, tensor<i32>, tensor<i32>) -> tensor<4x4xf64>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xf64>
  // HALO-NEXT: } : (tensor<8x8xf64>, tensor<6x8xf64>, tensor<f64>, tensor<f64>) -> tensor<8x8xf64>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f64>, %arg4: tensor<f64>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f64>, tensor<f64>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f64>, %arg4: tensor<f64>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f64>
      stablehlo.return %2 : tensor<f64>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf64>, tensor<6x8xf64>, tensor<f64>) -> tensor<8x8xf64>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf64>
  return %0 : tensor<8x8xf64>
}

// CHECK-LABEL: func @select_and_scatter_stride_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<4x8xf32>)
func.func @select_and_scatter_stride_padding(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<4x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<4x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<2x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [3:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<4x4xf32>, tensor<2x4xf32>) -> tensor<7x4xf32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN1:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL1:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN1]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VSTART1:.*]] = stablehlo.subtract %[[C_LBASE1]], %[[ID_MUL1]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE1:.*]] = stablehlo.constant dense<9> : tensor<i32>
  // HALO-NEXT:   %[[VEND1:.*]] = stablehlo.subtract %[[C_RBASE1]], %[[ID_MUL1]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA1:.*]] = stablehlo.iota dim = 0 : tensor<7x4xi32>
  // HALO-NEXT:   %[[BSTART1:.*]] = stablehlo.broadcast_in_dim %[[VSTART1]], dims = [] : (tensor<i32>) -> tensor<7x4xi32>
  // HALO-NEXT:   %[[PL1:.*]] = stablehlo.compare GE, %[[IOTA1]], %[[BSTART1]] : (tensor<7x4xi32>, tensor<7x4xi32>) -> tensor<7x4xi1>
  // HALO-NEXT:   %[[BEND1:.*]] = stablehlo.broadcast_in_dim %[[VEND1]], dims = [] : (tensor<i32>) -> tensor<7x4xi32>
  // HALO-NEXT:   %[[PR1:.*]] = stablehlo.compare LT, %[[IOTA1]], %[[BEND1]] : (tensor<7x4xi32>, tensor<7x4xi32>) -> tensor<7x4xi1>
  // HALO-NEXT:   %[[PRED1:.*]] = stablehlo.and %[[PL1]], %[[PR1]] : tensor<7x4xi1>
  // HALO-NEXT:   %[[BD1_VAL:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<7x4xf32>
  // HALO-NEXT:   %[[MASKED1:.*]] = stablehlo.select %[[PRED1]], %[[CONCAT1]], %[[BD1_VAL]] : tensor<7x4xi1>, tensor<7x4xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<1x4xf32>) -> tensor<3x4xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[MASKED1]], %[[CONCAT2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 2, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x4xf32>, tensor<3x4xf32>, tensor<f32>) -> tensor<7x4xf32>
  // HALO-NEXT:   %[[OUT_SLICE:.*]] = stablehlo.slice %[[SS]] [1:5, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x4xf32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[OUT_SLICE]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_asymmetric_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<16x8xf32>)
func.func @select_and_scatter_asymmetric_padding(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<16x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[4, 6], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<16x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<16x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<8x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x4xf32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN1:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL1:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN1]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[VSTART1:.*]] = stablehlo.subtract %[[C_LBASE1]], %[[ID_MUL1]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE1:.*]] = stablehlo.constant dense<10> : tensor<i32>
  // HALO-NEXT:   %[[VEND1:.*]] = stablehlo.subtract %[[C_RBASE1]], %[[ID_MUL1]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA1:.*]] = stablehlo.iota dim = 0 : tensor<8x4xi32>
  // HALO-NEXT:   %[[BSTART1:.*]] = stablehlo.broadcast_in_dim %[[VSTART1]], dims = [] : (tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PL1:.*]] = stablehlo.compare GE, %[[IOTA1]], %[[BSTART1]] : (tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi1>
  // HALO-NEXT:   %[[BEND1:.*]] = stablehlo.broadcast_in_dim %[[VEND1]], dims = [] : (tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PR1:.*]] = stablehlo.compare LT, %[[IOTA1]], %[[BEND1]] : (tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi1>
  // HALO-NEXT:   %[[PRED1:.*]] = stablehlo.and %[[PL1]], %[[PR1]] : tensor<8x4xi1>
  // HALO-NEXT:   %[[BD1_VAL:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[MASKED1:.*]] = stablehlo.select %[[PRED1]], %[[CONCAT1]], %[[BD1_VAL]] : tensor<8x4xi1>, tensor<8x4xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [6:8, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<8x4xf32>) -> tensor<10x4xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<8> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<10x4xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[MASKED1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>, tensor<6x4xf32>, tensor<f32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[OUT_SLICE:.*]] = stablehlo.slice %[[SS]] [2:6, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[OUT_SLICE]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<16x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[4, 6], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<16x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_2d_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<8x8xf32>)
func.func @select_and_scatter_2d_sharded(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<8x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<1> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<4x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x4xf32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[C_SIN1:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL1:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN1]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[VSTART1:.*]] = stablehlo.subtract %[[C_LBASE1]], %[[ID_MUL1]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE1:.*]] = stablehlo.constant dense<10> : tensor<i32>
  // HALO-NEXT:   %[[VEND1:.*]] = stablehlo.subtract %[[C_RBASE1]], %[[ID_MUL1]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA1:.*]] = stablehlo.iota dim = 0 : tensor<8x4xi32>
  // HALO-NEXT:   %[[BSTART1:.*]] = stablehlo.broadcast_in_dim %[[VSTART1]], dims = [] : (tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PL1:.*]] = stablehlo.compare GE, %[[IOTA1]], %[[BSTART1]] : (tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi1>
  // HALO-NEXT:   %[[BEND1:.*]] = stablehlo.broadcast_in_dim %[[VEND1]], dims = [] : (tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PR1:.*]] = stablehlo.compare LT, %[[IOTA1]], %[[BEND1]] : (tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi1>
  // HALO-NEXT:   %[[PRED1:.*]] = stablehlo.and %[[PL1]], %[[PR1]] : tensor<8x4xi1>
  // HALO-NEXT:   %[[BD1_VAL:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[MASKED1:.*]] = stablehlo.select %[[PRED1]], %[[CONCAT1]], %[[BD1_VAL]] : tensor<8x4xi1>, tensor<8x4xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[MASKED1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [7, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<7x4xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [3:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<4x4xf32>, tensor<1x4xf32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [5, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<5x4xf32>
  // HALO-NEXT:   %[[C_MOD_D1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[MOD_D1:.*]] = stablehlo.remainder %[[PID1]], %[[C_MOD_D1]] : tensor<ui32>
  // HALO-NEXT:   %[[REM_D1:.*]] = stablehlo.convert %[[MOD_D1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN_D1:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN_D1:.*]] = stablehlo.multiply %[[REM_D1]], %[[C_SIN_D1]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET_D1:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM_D1:.*]] = stablehlo.add %[[ID_MUL_SIN_D1]], %[[C_WIN_OFFSET_D1]] : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP_D1:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM_D1]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1_D1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_D1:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP_D1]], %[[C_STRIDE1_D1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2_D1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE_D1:.*]] = stablehlo.multiply %[[FIRST_WIN_D1]], %[[C_STRIDE2_D1]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW_D1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD_D1:.*]] = stablehlo.add %[[ID_MUL_SIN_D1]], %[[C_PAD_LOW_D1]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET_D1:.*]] = stablehlo.subtract %[[ID_PLUS_PAD_D1]], %[[FIRST_WIN_MUL_STRIDE_D1]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L_D1:.*]] = stablehlo.slice %[[SLICE1]] [0:7, 2:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x4xf32>) -> tensor<7x2xf32>
  // HALO-NEXT:   %[[CP5:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_D1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<7x2xf32>) -> tensor<7x2xf32>
  // HALO-NEXT:   %[[SLICE_R_D1:.*]] = stablehlo.slice %[[SLICE1]] [0:7, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x4xf32>) -> tensor<7x2xf32>
  // HALO-NEXT:   %[[CP6:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_D1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<7x2xf32>) -> tensor<7x2xf32>
  // HALO-NEXT:   %[[CONCAT3:.*]] = stablehlo.concatenate %[[CP5]], %[[SLICE1]], %[[CP6]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x2xf32>, tensor<7x4xf32>, tensor<7x2xf32>) -> tensor<7x8xf32>
  // HALO-NEXT:   %[[C_SIN5:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL5:.*]] = stablehlo.multiply %[[REM_D1]], %[[C_SIN5]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE5:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[VSTART5:.*]] = stablehlo.subtract %[[C_LBASE5]], %[[ID_MUL5]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE5:.*]] = stablehlo.constant dense<10> : tensor<i32>
  // HALO-NEXT:   %[[VEND5:.*]] = stablehlo.subtract %[[C_RBASE5]], %[[ID_MUL5]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA5:.*]] = stablehlo.iota dim = 1 : tensor<7x8xi32>
  // HALO-NEXT:   %[[BSTART5:.*]] = stablehlo.broadcast_in_dim %[[VSTART5]], dims = [] : (tensor<i32>) -> tensor<7x8xi32>
  // HALO-NEXT:   %[[PL5:.*]] = stablehlo.compare GE, %[[IOTA5]], %[[BSTART5]] : (tensor<7x8xi32>, tensor<7x8xi32>) -> tensor<7x8xi1>
  // HALO-NEXT:   %[[BEND5:.*]] = stablehlo.broadcast_in_dim %[[VEND5]], dims = [] : (tensor<i32>) -> tensor<7x8xi32>
  // HALO-NEXT:   %[[PR5:.*]] = stablehlo.compare LT, %[[IOTA5]], %[[BEND5]] : (tensor<7x8xi32>, tensor<7x8xi32>) -> tensor<7x8xi1>
  // HALO-NEXT:   %[[PRED5:.*]] = stablehlo.and %[[PL5]], %[[PR5]] : tensor<7x8xi1>
  // HALO-NEXT:   %[[BD5_VAL:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<7x8xf32>
  // HALO-NEXT:   %[[MASKED3:.*]] = stablehlo.select %[[PRED5]], %[[CONCAT3]], %[[BD5_VAL]] : tensor<7x8xi1>, tensor<7x8xf32>
  // HALO-NEXT:   %[[C_OP_BASE_D1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET_D1:.*]] = stablehlo.subtract %[[C_OP_BASE_D1]], %[[OUT_OFFSET_D1]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE3:.*]] = stablehlo.dynamic_slice %[[MASKED3]], %[[C_ZERO1]], %[[OP_OFFSET_D1]], sizes = [7, 7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x8xf32>, tensor<i32>, tensor<i32>) -> tensor<7x7xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC_D1:.*]] = stablehlo.slice %[[SLICE2]] [0:5, 3:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xf32>) -> tensor<5x1xf32>
  // HALO-NEXT:   %[[CP7:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC_D1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<5x1xf32>) -> tensor<5x1xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC_D1:.*]] = stablehlo.slice %[[SLICE2]] [0:5, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xf32>) -> tensor<5x1xf32>
  // HALO-NEXT:   %[[CP8:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC_D1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<5x1xf32>) -> tensor<5x1xf32>
  // HALO-NEXT:   %[[CONCAT4:.*]] = stablehlo.concatenate %[[CP7]], %[[SLICE2]], %[[CP8]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x1xf32>, tensor<5x4xf32>, tensor<5x1xf32>) -> tensor<5x6xf32>
  // HALO-NEXT:   %[[C_SSRC_D1:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC_D1:.*]] = stablehlo.multiply %[[REM_D1]], %[[C_SSRC_D1]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN_D1:.*]] = stablehlo.subtract %[[FIRST_WIN_D1]], %[[ID_MUL_SSRC_D1]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE_D1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET_D1:.*]] = stablehlo.add %[[C_SRC_BASE_D1]], %[[REL_FIRST_WIN_D1]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE4:.*]] = stablehlo.dynamic_slice %[[CONCAT4]], %[[C_ZERO1]], %[[SRC_OFFSET_D1]], sizes = [5, 5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x6xf32>, tensor<i32>, tensor<i32>) -> tensor<5x5xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE3]], %[[SLICE4]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 3>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x7xf32>, tensor<5x5xf32>, tensor<f32>) -> tensor<7x7xf32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[OUT_OFFSET_D1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<7x7xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 3>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[1, 1], [1, 1]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_subaxis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf32>)
func.func @select_and_scatter_subaxis(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>},
    %arg1: tensor<6x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh_a4, [{"a":(2)2}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh_a4, [{"a":(2)2}, {"b"}]> : tensor<6x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh_a4, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh_a4, [{"a":(2)2}, {"b"}]>, <@mesh_a4, [{"a":(2)2}, {"b"}]>, <@mesh_a4, []>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a":(2)2}, {"b"}]>] manual_axes={"a":(2)2, "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<3x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[C_MOD2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[MOD2:.*]] = stablehlo.remainder %[[DIV2]], %[[C_MOD2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[MOD2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<4x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [6, 4], [7, 5]]> : tensor<4x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x4xf32>) -> tensor<8x4xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<3x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [6, 4], [7, 5]]> : tensor<4x2xi64>}> : (tensor<1x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<3x4xf32>, tensor<1x4xf32>) -> tensor<5x4xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<5x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<4x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_passthrough
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<2x8xf32> {{.*}})
func.func @select_and_scatter_passthrough(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {"b"}]> : tensor<2x8xf32>
  // REPL-NEXT: %[[SS_REPL:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[RESHARD_SRC]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 4, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES_REPL:.*]] = sdy.reshard %[[SS_REPL]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: return %[[RES_REPL]] : tensor<8x8xf32>

  // HALO-NOT:  sdy.manual_computation
  // HALO-NEXT: %[[SS_HALO:.*]] = "stablehlo.select_and_scatter"(%[[ARG0]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 4, 1>}> ({
  // HALO-NEXT: ^bb0(%[[H_ARG2:.*]]: tensor<f32>, %[[H_ARG3:.*]]: tensor<f32>):
  // HALO-NEXT:   %[[H_CMP:.*]] = stablehlo.compare GT, %[[H_ARG2]], %[[H_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:   stablehlo.return %[[H_CMP]] : tensor<i1>
  // HALO-NEXT: }, {
  // HALO-NEXT: ^bb0(%[[H_ARG2:.*]]: tensor<f32>, %[[H_ARG3:.*]]: tensor<f32>):
  // HALO-NEXT:   %[[H_ADD:.*]] = stablehlo.add %[[H_ARG2]], %[[H_ARG3]] : tensor<f32>
  // HALO-NEXT:   stablehlo.return %[[H_ADD]] : tensor<f32>
  // HALO-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // HALO-NEXT: return %[[SS_HALO]] : tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 4, 1>,
    window_strides = array<i64: 4, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_negative_padding_sharded_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<5x8xf32>)
func.func @select_and_scatter_negative_padding_sharded_fallback(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<5x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // CHECK-NOT:  sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // CHECK-SAME{LITERAL}: <{padding = dense<[[-1, 0], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // CHECK-NEXT: ^bb0(%[[C_ARG2:.*]]: tensor<f32>, %[[C_ARG3:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[C_CMP:.*]] = stablehlo.compare GT, %[[C_ARG2]], %[[C_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[C_CMP]] : tensor<i1>
  // CHECK-NEXT: }, {
  // CHECK-NEXT: ^bb0(%[[C_ARG2:.*]]: tensor<f32>, %[[C_ARG3:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[C_ADD:.*]] = stablehlo.add %[[C_ARG2]], %[[C_ARG3]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[C_ADD]] : tensor<f32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<5x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[-1, 0], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<5x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_passthrough_unsharded_source_and_unused_pad_high
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<2x8xf32> {{.*}})
func.func @select_and_scatter_passthrough_unsharded_source_and_unused_pad_high(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS_REPL:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<[[0, 2], [0, 0]]> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 4, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES_REPL:.*]] = sdy.reshard %[[SS_REPL]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: return %[[RES_REPL]] : tensor<8x8xf32>

  // HALO-NOT:  sdy.manual_computation
  // HALO-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<2x8xf32>
  // HALO-NEXT: %[[SS_HALO:.*]] = "stablehlo.select_and_scatter"(%[[ARG0]], %[[RESHARD_SRC]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 4, 1>, window_strides = array<i64: 4, 1>}> ({
  // HALO-NEXT: ^bb0(%[[H_ARG2:.*]]: tensor<f32>, %[[H_ARG3:.*]]: tensor<f32>):
  // HALO-NEXT:   %[[H_CMP:.*]] = stablehlo.compare GT, %[[H_ARG2]], %[[H_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:   stablehlo.return %[[H_CMP]] : tensor<i1>
  // HALO-NEXT: }, {
  // HALO-NEXT: ^bb0(%[[H_ARG2:.*]]: tensor<f32>, %[[H_ARG3:.*]]: tensor<f32>):
  // HALO-NEXT:   %[[H_ADD:.*]] = stablehlo.add %[[H_ARG2]], %[[H_ARG3]] : tensor<f32>
  // HALO-NEXT:   stablehlo.return %[[H_ADD]] : tensor<f32>
  // HALO-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // HALO-NEXT: return %[[SS_HALO]] : tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 4, 1>,
    window_strides = array<i64: 4, 1>,
    padding = dense<[[0, 2], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_unsigned_i32_gt
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xi32>)
func.func @select_and_scatter_unsigned_i32_gt(
    %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xi32>)
    -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %cst = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[SS_REPL:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<i32>, %[[R_ARG3:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]], UNSIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<i32>, %[[R_ARG3:.*]]: tensor<i32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<i32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<i32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xi32>, tensor<6x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS_REPL]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xi32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xi32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<i32>
  // HALO-NEXT:   %[[UINT_MIN:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[UINT_MIN]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xi32>, %arg3: tensor<3x4xi32>, %arg4: tensor<i32>, %arg5: tensor<i32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xi32>) -> tensor<2x4xi32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>, tensor<4x4xi32>, tensor<2x4xi32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<3x4xi32>, tensor<1x4xi32>) -> tensor<5x4xi32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<i32>, %arg7: tensor<i32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %arg6, %arg7, UNSIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<i32>, %arg7: tensor<i32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %arg6, %arg7 : tensor<i32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<i32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<4x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<6x8xi32>, tensor<i32>, tensor<i32>) -> tensor<8x8xi32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
      %2 = stablehlo.compare GT, %arg3, %arg4, UNSIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<i32>
      stablehlo.return %2 : tensor<i32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>, tensor<6x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// CHECK-LABEL: func @select_and_scatter_f8E4M3FN_gt_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf8E4M3FN> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf8E4M3FN>)
func.func @select_and_scatter_f8E4M3FN_gt_fallback(
    %arg0: tensor<8x8xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf8E4M3FN>)
    -> (tensor<8x8xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f8E4M3FN>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f8E4M3FN>
  // CHECK-NOT:  sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf8E4M3FN>
  // CHECK-NEXT: %[[SS_REPL:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // CHECK:      %[[RES:.*]] = sdy.reshard %[[SS_REPL]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf8E4M3FN>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f8E4M3FN>, %arg4: tensor<f8E4M3FN>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f8E4M3FN>, tensor<f8E4M3FN>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f8E4M3FN>, %arg4: tensor<f8E4M3FN>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f8E4M3FN>
      stablehlo.return %2 : tensor<f8E4M3FN>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf8E4M3FN>, tensor<6x8xf8E4M3FN>, tensor<f8E4M3FN>) -> tensor<8x8xf8E4M3FN>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf8E4M3FN>
  return %0 : tensor<8x8xf8E4M3FN>
}

// CHECK-LABEL: func @select_and_scatter_f8E5M2_gt
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf8E5M2> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf8E5M2>)
func.func @select_and_scatter_f8E5M2_gt(
    %arg0: tensor<8x8xf8E5M2> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf8E5M2>)
    -> (tensor<8x8xf8E5M2> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f8E5M2>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f8E5M2>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf8E5M2>
  // REPL-NEXT: %[[SS_REPL:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS_REPL]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf8E5M2>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xf8E5M2>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f8E5M2>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFC> : tensor<f8E5M2>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf8E5M2>, %arg3: tensor<3x4xf8E5M2>, %arg4: tensor<f8E5M2>, %arg5: tensor<f8E5M2>) {
  // HALO:      "stablehlo.select_and_scatter"({{.*}}, {{.*}}, %arg4)
  // HALO:      sdy.return {{.*}} : tensor<4x4xf8E5M2>
  // HALO-NEXT: } : (tensor<8x8xf8E5M2>, tensor<6x8xf8E5M2>, tensor<f8E5M2>, tensor<f8E5M2>) -> tensor<8x8xf8E5M2>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f8E5M2>, %arg4: tensor<f8E5M2>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f8E5M2>, tensor<f8E5M2>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f8E5M2>, %arg4: tensor<f8E5M2>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f8E5M2>
      stablehlo.return %2 : tensor<f8E5M2>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf8E5M2>, tensor<6x8xf8E5M2>, tensor<f8E5M2>) -> tensor<8x8xf8E5M2>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf8E5M2>
  return %0 : tensor<8x8xf8E5M2>
}

// CHECK-LABEL: func @select_and_scatter_overlapping_windows_tight_right_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<11x4xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x2xf32>)
func.func @select_and_scatter_overlapping_windows_tight_right_halo(
    %arg0: tensor<11x4xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}]>},
    %arg1: tensor<6x2xf32>)
    -> (tensor<11x4xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}]> : tensor<11x4xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh_a4, [{"a"}, {}]> : tensor<11x4xf32>

  // HALO-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh_a4, [{"a"}, {}]> : tensor<6x2xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh_a4, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[PAD_IN:.*]] = stablehlo.pad %[[ARG0]], %[[NEG_INF]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {}]>]>} : (tensor<11x4xf32>, tensor<f32>) -> tensor<12x4xf32>
  // HALO-NEXT: %[[PAD_SRC:.*]] = stablehlo.pad %[[RESHARD_SRC]], %[[RESHARD_INIT]], low = [0, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {}]>]>} : (tensor<6x2xf32>, tensor<f32>) -> tensor<8x2xf32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[PAD_IN]], %[[PAD_SRC]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh_a4, [{"a"}, {}]>, <@mesh_a4, [{"a"}, {}]>, <@mesh_a4, []>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {}]>] manual_axes={"a"} (%arg2: tensor<3x4xf32>, %arg3: tensor<2x2xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // Operand uses leftHalo=2 and rightHalo=2 (concat 7 -> pad [0, 1] -> 8 -> slice 7).
  // HALO:      "stablehlo.collective_permute"({{.*}}) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO:      "stablehlo.collective_permute"({{.*}}) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO:      %[[OP_PAD:.*]] = stablehlo.pad {{.*}}, %arg5, low = [0, 0], high = [1, 0], interior = [0, 0] {{.*}} : (tensor<7x4xf32>, tensor<f32>) -> tensor<8x4xf32>
  // HALO:      %[[OP_SLICE:.*]] = stablehlo.dynamic_slice %[[OP_PAD]], {{.*}} sizes = [7, 4] {{.*}} : (tensor<8x4xf32>, tensor<i32>, tensor<i32>) -> tensor<7x4xf32>
  // Source only needs leftHalo=2 (rightHalo=0), padded high by 1 for safe dynamic_slice of size 3.
  // HALO:      %[[SRC_CP_L:.*]] = "stablehlo.collective_permute"({{.*}}) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  // HALO-NOT:  stablehlo.collective_permute
  // HALO:      %[[SRC_CONCAT:.*]] = stablehlo.concatenate {{.*}} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
  // HALO:      %[[SRC_PAD:.*]] = stablehlo.pad %[[SRC_CONCAT]], %arg4, low = [0, 0], high = [1, 0], interior = [0, 0] {{.*}} : (tensor<4x2xf32>, tensor<f32>) -> tensor<5x2xf32>
  // HALO:      %[[SRC_SLICE:.*]] = stablehlo.dynamic_slice %[[SRC_PAD]], {{.*}} sizes = [3, 2] {{.*}} : (tensor<5x2xf32>, tensor<i32>, tensor<i32>) -> tensor<3x2xf32>
  // HALO:      "stablehlo.select_and_scatter"(%[[OP_SLICE]], %[[SRC_SLICE]], %arg4)
  // HALO:      sdy.return {{.*}} : tensor<3x4xf32>
  // HALO:      %[[RES:.*]] = stablehlo.slice %[[MC]] [0:11, 0:4] {{.*}} : (tensor<12x4xf32>) -> tensor<11x4xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %cmp = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %cmp : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %sum = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %sum : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 3>,
    window_strides = array<i64: 2, 2>,
    padding = dense<1> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {}]>]>
  } : (tensor<11x4xf32>, tensor<6x2xf32>, tensor<f32>) -> tensor<11x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<11x4xf32>
  return %0 : tensor<11x4xf32>
}

// CHECK-LABEL: func @select_and_scatter_mixed_precision
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xbf16> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf32>)
func.func @select_and_scatter_mixed_precision(
    %arg0: tensor<8x8xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xbf16>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF80> : tensor<bf16>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xbf16>, %arg3: tensor<3x4xf32>, %arg4: tensor<f32>, %arg5: tensor<bf16>) {
  // HALO:      "stablehlo.select_and_scatter"({{.*}}, {{.*}}, %arg4)
  // HALO:      : (tensor<6x4xbf16>, tensor<4x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  // HALO:      sdy.return {{.*}} : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<8x8xbf16>, tensor<6x8xf32>, tensor<f32>, tensor<bf16>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<bf16>, %arg3: tensor<bf16>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xbf16>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_missing_result_sharding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf32>)
func.func @select_and_scatter_missing_result_sharding(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NOT:  sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // CHECK:      return %[[SS]] : tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<0> : tensor<2x2xi64>
  } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_dynamic_shape
// CHECK-SAME: (%[[ARG0:.*]]: tensor<?x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<?x8xf32>)
func.func @select_and_scatter_dynamic_shape(
    %arg0: tensor<?x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<?x8xf32>)
    -> (tensor<?x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NOT:  sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<?x8xf32>
  // CHECK-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // CHECK:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<?x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<?x8xf32>, tensor<?x8xf32>, tensor<f32>) -> tensor<?x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<?x8xf32>
  return %0 : tensor<?x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_synthetic_windows_nonzero_init_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<4x8xf32>)
func.func @select_and_scatter_synthetic_windows_nonzero_init_fallback(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<4x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  // CHECK-NOT:  sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // CHECK:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_synthetic_windows_non_identity_scatter_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<4x8xf32>)
func.func @select_and_scatter_synthetic_windows_non_identity_scatter_fallback(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<4x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NOT:  sdy.manual_computation
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // CHECK:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.subtract %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// CHECK-LABEL: func @select_and_scatter_synthetic_windows_mul_one_identity
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<4x8xf32>)
func.func @select_and_scatter_synthetic_windows_mul_one_identity(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<4x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant dense<1.000000e+00> : tensor<f32>
  %cst = sdy.constant dense<1.000000e+00> : tensor<f32>
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<4x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x4xf32>, %arg3: tensor<2x4xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO:      "stablehlo.select_and_scatter"({{.*}}, {{.*}}, %arg4)
  // HALO:      stablehlo.multiply
  // HALO:      } : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.multiply %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 2, 1>,
    padding = dense<[[1, 1], [0, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xf32>, tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// Uses i64 offset constants and arithmetic when window padding or base offsets
// exceed signed 32-bit range, while keeping small post-concat mask bounds in
// i32.
// CHECK-LABEL: func @select_and_scatter_64bit_offset_constants
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2xf32> {{.*}}, %[[ARG1:.*]]: tensor<1xf32>)
func.func @select_and_scatter_64bit_offset_constants(
    %arg0: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
    %arg1: tensor<1xf32>)
    -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<2xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}]> : tensor<2xf32>

  // HALO-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}]> : tensor<1xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[PAD_SRC:.*]] = stablehlo.pad %[[RESHARD_SRC]], %[[RESHARD_INIT]], low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<1xf32>, tensor<f32>) -> tensor<2xf32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[PAD_SRC]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, [{"a"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%arg2: tensor<1xf32>, %arg3: tensor<1xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_WIN_OFF:.*]] = stablehlo.constant dense<-1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFF]] : tensor<i64>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i64>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<2147483648> : tensor<i64>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i64>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i64>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg2) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1xf32>) -> tensor<1xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%arg2) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1xf32>) -> tensor<1xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<3xf32>
  // HALO-NEXT:   %[[ID32:.*]] = stablehlo.convert %[[ID]] : (tensor<i64>) -> tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID32]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<3xf32>
  // HALO-NEXT:   %[[MASKED1:.*]] = stablehlo.select %[[PRED]], %[[CONCAT1]], %[[BCAST_PAD]] : tensor<3xi1>, tensor<3xf32>
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[MASKED1]], %arg5, low = [2147483648], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<3xf32>, tensor<f32>) -> tensor<2147483651xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2147483649> : tensor<i64>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i64>
  // HALO-NEXT:   %[[OP_SLICE:.*]] = stablehlo.dynamic_slice %[[PAD1]], %[[OP_OFFSET]], sizes = [2147483650] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2147483651xf32>, tensor<i64>) -> tensor<2147483650xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%arg3) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1xf32>) -> tensor<1xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1xf32>, tensor<1xf32>) -> tensor<2xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[ID]], %[[C_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i64>
  // HALO-NEXT:   %[[SRC_SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], sizes = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2xf32>, tensor<i64>) -> tensor<1xf32>
  // HALO-NEXT:   %[[SS_LOCAL:.*]] = "stablehlo.select_and_scatter"(%[[OP_SLICE]], %[[SRC_SLICE]], %arg4) <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 2147483650>, window_strides = array<i64: 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SEL_CMP:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[SEL_CMP]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SCAT_ADD:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[SCAT_ADD]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2147483650xf32>, tensor<1xf32>, tensor<f32>) -> tensor<2147483650xf32>
  // HALO-NEXT:   %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[SS_LOCAL]], %[[OUT_OFFSET]], sizes = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2147483650xf32>, tensor<i64>) -> tensor<1xf32>
  // HALO-NEXT:   sdy.return %[[OUT_SLICE]] : tensor<1xf32>
  // HALO-NEXT: } : (tensor<2xf32>, tensor<2xf32>, tensor<f32>, tensor<f32>) -> tensor<2xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 2147483650>,
    window_strides = array<i64: 1>,
    padding = dense<[[2147483648, 0]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<2xf32>, tensor<1xf32>, tensor<f32>) -> tensor<2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2xf32>
  return %0 : tensor<2xf32>
}

// Uses i64 offset arithmetic when all scalar constants fit in i32 but runtime
// intermediates (such as id * sIn + padLow - wdSize + stride = 2500000000)
// would overflow i32.
// CHECK-LABEL: func @select_and_scatter_64bit_offset_intermediate_overflow
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2000000000xf32> {{.*}}, %[[ARG1:.*]]: tensor<4xf32>)
func.func @select_and_scatter_64bit_offset_intermediate_overflow(
    %arg0: tensor<2000000000xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
    %arg1: tensor<4xf32>)
    -> (tensor<2000000000xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<2000000000xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}]> : tensor<2000000000xf32>

  // HALO-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}]> : tensor<4xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_SRC]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, [{"a"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%arg2: tensor<1000000000xf32>, %arg3: tensor<2xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<1000000000> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_WIN_OFF:.*]] = stablehlo.constant dense<1500000000> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFF]] : tensor<i64>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<900000000> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<900000000> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i64>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<1500000000> : tensor<i64>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i64>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i64>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [300000000:1000000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1000000000xf32>) -> tensor<700000000xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<700000000xf32>) -> tensor<700000000xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:200000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1000000000xf32>) -> tensor<200000000xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<200000000xf32>) -> tensor<200000000xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<700000000xf32>, tensor<1000000000xf32>, tensor<200000000xf32>) -> tensor<1900000000xf32>
  // HALO-NEXT:   %[[C_SIN_M:.*]] = stablehlo.constant dense<1000000000> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_M:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN_M]] : tensor<i64>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<700000000> : tensor<i64>
  // HALO-NEXT:   %[[VSTART64:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL_M]] : tensor<i64>
  // HALO-NEXT:   %[[C_CLAMP_LO:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[C_CLAMP_HI:.*]] = stablehlo.constant dense<1900000000> : tensor<i64>
  // HALO-NEXT:   %[[CLAMP_START:.*]] = stablehlo.clamp %[[C_CLAMP_LO]], %[[VSTART64]], %[[C_CLAMP_HI]] : tensor<i64>
  // HALO-NEXT:   %[[VSTART:.*]] = stablehlo.convert %[[CLAMP_START]] : (tensor<i64>) -> tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<2700000000> : tensor<i64>
  // HALO-NEXT:   %[[VEND64:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL_M]] : tensor<i64>
  // HALO-NEXT:   %[[CLAMP_END:.*]] = stablehlo.clamp %[[C_CLAMP_LO]], %[[VEND64]], %[[C_CLAMP_HI]] : tensor<i64>
  // HALO-NEXT:   %[[VEND:.*]] = stablehlo.convert %[[CLAMP_END]] : (tensor<i64>) -> tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<1900000000xi32>
  // HALO-NEXT:   %[[BSTART:.*]] = stablehlo.broadcast_in_dim %[[VSTART]], dims = [] : (tensor<i32>) -> tensor<1900000000xi32>
  // HALO-NEXT:   %[[PL:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BSTART]] : (tensor<1900000000xi32>, tensor<1900000000xi32>) -> tensor<1900000000xi1>
  // HALO-NEXT:   %[[BEND:.*]] = stablehlo.broadcast_in_dim %[[VEND]], dims = [] : (tensor<i32>) -> tensor<1900000000xi32>
  // HALO-NEXT:   %[[PR:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BEND]] : (tensor<1900000000xi32>, tensor<1900000000xi32>) -> tensor<1900000000xi1>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.and %[[PL]], %[[PR]] : tensor<1900000000xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<1900000000xf32>
  // HALO-NEXT:   %[[MASKED1:.*]] = stablehlo.select %[[PRED]], %[[CONCAT1]], %[[BCAST_PAD]] : tensor<1900000000xi1>, tensor<1900000000xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<700000000> : tensor<i64>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i64>
  // HALO-NEXT:   %[[OP_SLICE:.*]] = stablehlo.dynamic_slice %[[MASKED1]], %[[OP_OFFSET]], sizes = [1800000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1900000000xf32>, tensor<i64>) -> tensor<1800000000xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2xf32>) -> tensor<1xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1xf32>) -> tensor<1xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %arg3, %[[CP3]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2xf32>, tensor<1xf32>) -> tensor<3xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<2> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[ID]], %[[C_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i64>
  // HALO-NEXT:   %[[SRC_SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], sizes = [2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<3xf32>, tensor<i64>) -> tensor<2xf32>
  // HALO-NEXT:   %[[SS_LOCAL:.*]] = "stablehlo.select_and_scatter"(%[[OP_SLICE]], %[[SRC_SLICE]], %arg4) <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 900000000>, window_strides = array<i64: 900000000>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SEL_CMP:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[SEL_CMP]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SCAT_ADD:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[SCAT_ADD]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1800000000xf32>, tensor<2xf32>, tensor<f32>) -> tensor<1800000000xf32>
  // HALO-NEXT:   %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[SS_LOCAL]], %[[OUT_OFFSET]], sizes = [1000000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1800000000xf32>, tensor<i64>) -> tensor<1000000000xf32>
  // HALO-NEXT:   sdy.return %[[OUT_SLICE]] : tensor<1000000000xf32>
  // HALO-NEXT: } : (tensor<2000000000xf32>, tensor<4xf32>, tensor<f32>, tensor<f32>) -> tensor<2000000000xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 900000000>,
    window_strides = array<i64: 900000000>,
    padding = dense<[[1500000000, 100000000]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<2000000000xf32>, tensor<4xf32>, tensor<f32>) -> tensor<2000000000xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2000000000xf32>
  return %0 : tensor<2000000000xf32>
}

// Promotes the shared offset type to i64 when one dimension has small dynamic
// output offsets and another dimension has a static output offset exceeding
// signed 32-bit range.
// CHECK-LABEL: func @select_and_scatter_64bit_mixed_static_dynamic_output_offsets
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x2xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x2xf32>)
func.func @select_and_scatter_64bit_mixed_static_dynamic_output_offsets(
    %arg0: tensor<8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
    %arg1: tensor<6x2xf32>)
    -> (tensor<8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x2xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {"b"}]> : tensor<8x2xf32>

  // HALO-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {"b"}]> : tensor<6x2xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_SRC]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {"b"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<4x1xf32>, %arg3: tensor<3x1xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID0:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[ID0]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_WIN_OFF:.*]] = stablehlo.constant dense<-2> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFF]] : tensor<i64>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i64>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i64>
  // HALO-NEXT:   %[[OUT_OFFSET0:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i64>
  // HALO-NEXT:   %[[SLICE_L0:.*]] = stablehlo.slice %arg2 [2:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x1xf32>) -> tensor<2x1xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x1xf32>) -> tensor<2x1xf32>
  // HALO-NEXT:   %[[SLICE_R0:.*]] = stablehlo.slice %arg2 [0:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x1xf32>) -> tensor<2x1xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x1xf32>) -> tensor<2x1xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x1xf32>, tensor<4x1xf32>, tensor<2x1xf32>) -> tensor<8x1xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i64>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET0]] : tensor<i64>
  // HALO-NEXT:   %[[OP_SLICE0:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO]], sizes = [6, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x1xf32>, tensor<i64>, tensor<i64>) -> tensor<6x1xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:3, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x1xf32>) -> tensor<1x1xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1xf32>) -> tensor<1x1xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %arg3 [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x1xf32>) -> tensor<1x1xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1xf32>) -> tensor<1x1xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x1xf32>, tensor<3x1xf32>, tensor<1x1xf32>) -> tensor<5x1xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[ID0]], %[[C_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i64>
  // HALO-NEXT:   %[[SRC_SLICE0:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO]], sizes = [4, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x1xf32>, tensor<i64>, tensor<i64>) -> tensor<4x1xf32>
  // HALO-NEXT:   %[[CP5:.*]] = "stablehlo.collective_permute"(%[[OP_SLICE0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<6x1xf32>) -> tensor<6x1xf32>
  // HALO-NEXT:   %[[CP6:.*]] = "stablehlo.collective_permute"(%[[OP_SLICE0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<6x1xf32>) -> tensor<6x1xf32>
  // HALO-NEXT:   %[[CONCAT3:.*]] = stablehlo.concatenate %[[CP5]], %[[OP_SLICE0]], %[[CP6]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x1xf32>, tensor<6x1xf32>, tensor<6x1xf32>) -> tensor<6x3xf32>
  // HALO-NEXT:   %[[C_REM:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[PID]], %[[C_REM]] : tensor<ui32>
  // HALO-NEXT:   %[[ID1:.*]] = stablehlo.convert %[[REM]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[ID1_32:.*]] = stablehlo.convert %[[ID1]] : (tensor<i64>) -> tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VSTART:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID1_32]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[VEND:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID1_32]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 1 : tensor<6x3xi32>
  // HALO-NEXT:   %[[BSTART:.*]] = stablehlo.broadcast_in_dim %[[VSTART]], dims = [] : (tensor<i32>) -> tensor<6x3xi32>
  // HALO-NEXT:   %[[PL:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BSTART]] : (tensor<6x3xi32>, tensor<6x3xi32>) -> tensor<6x3xi1>
  // HALO-NEXT:   %[[BEND:.*]] = stablehlo.broadcast_in_dim %[[VEND]], dims = [] : (tensor<i32>) -> tensor<6x3xi32>
  // HALO-NEXT:   %[[PR:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BEND]] : (tensor<6x3xi32>, tensor<6x3xi32>) -> tensor<6x3xi1>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.and %[[PL]], %[[PR]] : tensor<6x3xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<6x3xf32>
  // HALO-NEXT:   %[[MASKED3:.*]] = stablehlo.select %[[PRED]], %[[CONCAT3]], %[[BCAST_PAD]] : tensor<6x3xi1>, tensor<6x3xf32>
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[MASKED3]], %arg5, low = [0, 2147483647], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x3xf32>, tensor<f32>) -> tensor<6x2147483650xf32>
  // HALO-NEXT:   %[[CP7:.*]] = "stablehlo.collective_permute"(%[[SRC_SLICE0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<4x1xf32>) -> tensor<4x1xf32>
  // HALO-NEXT:   %[[CONCAT4:.*]] = stablehlo.concatenate %[[SRC_SLICE0]], %[[CP7]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x2xf32>
  // HALO-NEXT:   %[[STATIC_OFF:.*]] = stablehlo.constant dense<2147483648> : tensor<i64>
  // HALO-NEXT:   %[[SS_LOCAL:.*]] = "stablehlo.select_and_scatter"(%[[PAD1]], %[[CONCAT4]], %arg4) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 2147483649>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SEL_CMP:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[SEL_CMP]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SCAT_ADD:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[SCAT_ADD]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x2147483650xf32>, tensor<4x2xf32>, tensor<f32>) -> tensor<6x2147483650xf32>
  // HALO-NEXT:   %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[SS_LOCAL]], %[[OUT_OFFSET0]], %[[STATIC_OFF]], sizes = [4, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x2147483650xf32>, tensor<i64>, tensor<i64>) -> tensor<4x1xf32>
  // HALO-NEXT:   sdy.return %[[OUT_SLICE]] : tensor<4x1xf32>
  // HALO-NEXT: } : (tensor<8x2xf32>, tensor<6x2xf32>, tensor<f32>, tensor<f32>) -> tensor<8x2xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 2147483649>,
    window_strides = array<i64: 1, 1>,
    padding = dense<[[0, 0], [2147483648, 0]]> : tensor<2x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x2xf32>, tensor<6x2xf32>, tensor<f32>) -> tensor<8x2xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x2xf32>
  return %0 : tensor<8x2xf32>
}

// Promotes offset arithmetic to i64 when firstWin and output offsets fit in
// i32, but the dynamic source slice offset (sSource and srcBaseOffset) exceeds
// signed 32-bit range due to large high padding.
// CHECK-LABEL: func @select_and_scatter_64bit_source_offset
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {{.*}}, %[[ARG1:.*]]: tensor<4294967302xf32>)
func.func @select_and_scatter_64bit_source_offset(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
    %arg1: tensor<4294967302xf32>)
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL:      %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}]> : tensor<8xf32>

  // HALO-NEXT: %[[RESHARD_SRC:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}]> : tensor<4294967302xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_SRC]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, [{"a"}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%arg2: tensor<4xf32>, %arg3: tensor<2147483651xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_WIN_OFF:.*]] = stablehlo.constant dense<-2> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFF]] : tensor<i64>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i64>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i64>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i64>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i64>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i64>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [2:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4xf32>) -> tensor<2xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2xf32>) -> tensor<2xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4xf32>) -> tensor<2xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2xf32>) -> tensor<2xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2xf32>, tensor<4xf32>, tensor<2xf32>) -> tensor<8xf32>
  // HALO-NEXT:   %[[ID32:.*]] = stablehlo.convert %[[ID]] : (tensor<i64>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN_M:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_M:.*]] = stablehlo.multiply %[[ID32]], %[[C_SIN_M]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<10> : tensor<i32>
  // HALO-NEXT:   %[[VEND:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL_M]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<8xi32>
  // HALO-NEXT:   %[[BEND:.*]] = stablehlo.broadcast_in_dim %[[VEND]], dims = [] : (tensor<i32>) -> tensor<8xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BEND]] : (tensor<8xi32>, tensor<8xi32>) -> tensor<8xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg5, dims = [] : (tensor<f32>) -> tensor<8xf32>
  // HALO-NEXT:   %[[MASKED1:.*]] = stablehlo.select %[[PRED]], %[[CONCAT1]], %[[BCAST_PAD]] : tensor<8xi1>, tensor<8xf32>
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[MASKED1]], %arg5, low = [0], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<8xf32>, tensor<f32>) -> tensor<10xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i64>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i64>
  // HALO-NEXT:   %[[OP_SLICE:.*]] = stablehlo.dynamic_slice %[[PAD1]], %[[OP_OFFSET]], sizes = [8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<10xf32>, tensor<i64>) -> tensor<8xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %arg3 [2:2147483651] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2147483651xf32>) -> tensor<2147483649xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2147483649xf32>) -> tensor<2147483649xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %arg3, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2147483649xf32>, tensor<2147483651xf32>) -> tensor<4294967300xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<2147483651> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[ID]], %[[C_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i64>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<2147483649> : tensor<i64>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i64>
  // HALO-NEXT:   %[[SRC_SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], sizes = [6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4294967300xf32>, tensor<i64>) -> tensor<6xf32>
  // HALO-NEXT:   %[[SS_LOCAL:.*]] = "stablehlo.select_and_scatter"(%[[OP_SLICE]], %[[SRC_SLICE]], %arg4) <{padding = dense<0> : tensor<1x2xi64>, window_dimensions = array<i64: 3>, window_strides = array<i64: 1>}> ({
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SEL_CMP:.*]] = stablehlo.compare GT, %arg6, %arg7 : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[SEL_CMP]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%arg6: tensor<f32>, %arg7: tensor<f32>):
  // HALO-NEXT:     %[[SCAT_ADD:.*]] = stablehlo.add %arg6, %arg7 : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[SCAT_ADD]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<8xf32>, tensor<6xf32>, tensor<f32>) -> tensor<8xf32>
  // HALO-NEXT:   %[[OUT_SLICE:.*]] = stablehlo.dynamic_slice %[[SS_LOCAL]], %[[OUT_OFFSET]], sizes = [4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<8xf32>, tensor<i64>) -> tensor<4xf32>
  // HALO-NEXT:   sdy.return %[[OUT_SLICE]] : tensor<4xf32>
  // HALO-NEXT: } : (tensor<8xf32>, tensor<4294967302xf32>, tensor<f32>, tensor<f32>) -> tensor<8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.compare GT, %arg2, %arg3 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg2: tensor<f32>, %arg3: tensor<f32>):
      %2 = stablehlo.add %arg2, %arg3 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3>,
    window_strides = array<i64: 1>,
    padding = dense<[[0, 4294967296]]> : tensor<1x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<8xf32>, tensor<4294967302xf32>, tensor<f32>) -> tensor<8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8xf32>
  return %0 : tensor<8xf32>
}

// CHECK-LABEL: func @select_and_scatter_empty_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {{.*}}, %[[ARG1:.*]]: tensor<6x8xf32>)
func.func @select_and_scatter_empty_padding(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
    %arg1: tensor<6x8xf32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xf32>
  // REPL-NEXT: %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[RESHARD_IN]], %[[ARG1]], %[[CST]])
  // REPL-SAME{LITERAL}: <{padding = dense<> : tensor<0x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_CMP:.*]] = stablehlo.compare GT, %[[R_ARG2]], %[[R_ARG3]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // REPL-NEXT:   stablehlo.return %[[R_CMP]] : tensor<i1>
  // REPL-NEXT: }, {
  // REPL-NEXT: ^bb0(%[[R_ARG2:.*]]: tensor<f32>, %[[R_ARG3:.*]]: tensor<f32>):
  // REPL-NEXT:   %[[R_ADD:.*]] = stablehlo.add %[[R_ARG2]], %[[R_ARG3]] : tensor<f32>
  // REPL-NEXT:   stablehlo.return %[[R_ADD]] : tensor<f32>
  // REPL-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SS]] <@mesh, [{"a"}, {}]> : tensor<8x8xf32>

  // HALO-NEXT: %[[RESHARD_OP:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{"a"}, {}]> : tensor<6x8xf32>
  // HALO-NEXT: %[[RESHARD_INIT:.*]] = sdy.reshard %[[CST]] <@mesh, []> : tensor<f32>
  // HALO-NEXT: %[[NEG_INF:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[RESHARD_OP]], %[[RESHARD_INIT]], %[[NEG_INF]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, [{"a"}, {}]>, <@mesh, []>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[H_ARG2:.*]]: tensor<4x8xf32>, %[[H_ARG3:.*]]: tensor<3x8xf32>, %[[H_ARG4:.*]]: tensor<f32>, %{{.*}}: tensor<f32>) {
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SIN:.*]] = stablehlo.multiply %[[REM]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_WIN_OFFSET:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_NUM:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_WIN_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_CLAMP:.*]] = stablehlo.maximum %[[FIRST_WIN_NUM]], %[[C_ZERO1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN:.*]] = stablehlo.divide %[[FIRST_WIN_CLAMP]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE2:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[FIRST_WIN_MUL_STRIDE:.*]] = stablehlo.multiply %[[FIRST_WIN]], %[[C_STRIDE2]] : tensor<i32>
  // HALO-NEXT:   %[[C_PAD_LOW:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[ID_PLUS_PAD:.*]] = stablehlo.add %[[ID_MUL_SIN]], %[[C_PAD_LOW]] : tensor<i32>
  // HALO-NEXT:   %[[OUT_OFFSET:.*]] = stablehlo.subtract %[[ID_PLUS_PAD]], %[[FIRST_WIN_MUL_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[H_ARG2]] [2:4, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x8xf32>) -> tensor<2x8xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<2x8xf32>) -> tensor<2x8xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[H_ARG2]] [0:2, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x8xf32>) -> tensor<2x8xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x8xf32>) -> tensor<2x8xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %[[H_ARG2]], %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x8xf32>, tensor<4x8xf32>, tensor<2x8xf32>) -> tensor<8x8xf32>
  // HALO-NEXT:   %[[C_OP_BASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OP_OFFSET:.*]] = stablehlo.subtract %[[C_OP_BASE]], %[[OUT_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[OP_OFFSET]], %[[C_ZERO1]], sizes = [6, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x8xf32>, tensor<i32>, tensor<i32>) -> tensor<6x8xf32>
  // HALO-NEXT:   %[[SLICE_L_SRC:.*]] = stablehlo.slice %[[H_ARG3]] [2:3, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x8xf32>) -> tensor<1x8xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x8xf32>) -> tensor<1x8xf32>
  // HALO-NEXT:   %[[SLICE_R_SRC:.*]] = stablehlo.slice %[[H_ARG3]] [0:1, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x8xf32>) -> tensor<1x8xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R_SRC]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x8xf32>) -> tensor<1x8xf32>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[H_ARG3]], %[[CP4]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x8xf32>, tensor<3x8xf32>, tensor<1x8xf32>) -> tensor<5x8xf32>
  // HALO-NEXT:   %[[C_SSRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL_SSRC:.*]] = stablehlo.multiply %[[REM]], %[[C_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[REL_FIRST_WIN:.*]] = stablehlo.subtract %[[FIRST_WIN]], %[[ID_MUL_SSRC]] : tensor<i32>
  // HALO-NEXT:   %[[C_SRC_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[SRC_OFFSET:.*]] = stablehlo.add %[[C_SRC_BASE]], %[[REL_FIRST_WIN]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[CONCAT2]], %[[SRC_OFFSET]], %[[C_ZERO1]], sizes = [4, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<5x8xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
  // HALO-NEXT:   %[[SS:.*]] = "stablehlo.select_and_scatter"(%[[SLICE1]], %[[SLICE2]], %[[H_ARG4]]) <{padding = dense<0> : tensor<2x2xi64>, window_dimensions = array<i64: 3, 1>, window_strides = array<i64: 1, 1>}> ({
  // HALO-NEXT:   ^bb0(%[[H_ARG6:.*]]: tensor<f32>, %[[H_ARG7:.*]]: tensor<f32>):
  // HALO-NEXT:     %[[COMP3:.*]] = stablehlo.compare GT, %[[H_ARG6]], %[[H_ARG7]] : (tensor<f32>, tensor<f32>) -> tensor<i1>
  // HALO-NEXT:     stablehlo.return %[[COMP3]] : tensor<i1>
  // HALO-NEXT:   }, {
  // HALO-NEXT:   ^bb0(%[[H_ARG6:.*]]: tensor<f32>, %[[H_ARG7:.*]]: tensor<f32>):
  // HALO-NEXT:     %[[ADD5:.*]] = stablehlo.add %[[H_ARG6]], %[[H_ARG7]] : tensor<f32>
  // HALO-NEXT:     stablehlo.return %[[ADD5]] : tensor<f32>
  // HALO-NEXT:   }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x8xf32>, tensor<4x8xf32>, tensor<f32>) -> tensor<6x8xf32>
  // HALO-NEXT:   %[[DS2:.*]] = stablehlo.dynamic_slice %[[SS]], %[[OUT_OFFSET]], %[[C_ZERO1]], sizes = [4, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x8xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
  // HALO-NEXT:   sdy.return %[[DS2]] : tensor<4x8xf32>
  // HALO-NEXT: } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>, tensor<f32>) -> tensor<8x8xf32>
  %0 = "stablehlo.select_and_scatter"(%arg0, %arg1, %cst) ({
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.compare GT, %arg3, %arg4 : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %2 : tensor<i1>
  }, {
    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
  }) {
    window_dimensions = array<i64: 3, 1>,
    window_strides = array<i64: 1, 1>,
    padding = dense<> : tensor<0x2xi64>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<8x8xf32>, tensor<6x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}
