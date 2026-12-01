// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=false rng-bit-generator-unsafe=false" | FileCheck %s --check-prefixes=CHECK,REPL
// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=true rng-bit-generator-unsafe=true" | FileCheck %s --check-prefixes=CHECK,HALO

// CHECK: sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @mesh = <["a"=2, "b"=2]>
// CHECK: @mesh_a4 = <["a"=4, "b"=2]>
sdy.mesh @mesh_a4 = <["a"=4, "b"=2]>

// CHECK-LABEL: func @pad_comm_free
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @pad_comm_free(
  %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<16x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NOT: sdy.manual_computation
  // CHECK:      %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]]
  %0 = stablehlo.pad %arg0, %c, low = [4, 0], high = [4, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xi32>, tensor<i32>) -> tensor<16x8xi32>

  // CHECK-NEXT: return %[[PAD]]
  return %0 : tensor<16x8xi32>
}

// CHECK-LABEL: func @pad_single_left_hop
// CHECK-SAME: (%[[ARG0:.*]]: {{.*}}) -> {{.*}}
func.func @pad_single_left_hop(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>})
  -> tensor<7x8xi32> {
   %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // REPL: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<4x8xi32>
  // REPL: %[[PAD:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low ={{.*}}
  // REPL: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh_a4, [{"a":(2)2}, {"b"}]> : tensor<7x8xi32>

  // HALO: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a":(2)2}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a":(2)2}, {"b"}]>] manual_axes={"a":(2)2, "b"} (%[[ARG1:.*]]: tensor<2x4xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT: %[[HALO_SLICE:.*]] = stablehlo.slice %[[ARG1]] [1:2, 0:4]
  // HALO-NEXT: %[[CP:.*]] = "stablehlo.collective_permute"(%[[HALO_SLICE]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>, source_target_pairs ={{.*}}
  // HALO-NEXT: %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %[[ARG1]], dim = 0 {sdy.sharding ={{.*}}
  // HALO-NEXT: %[[PAD_1:.*]] = stablehlo.pad %[[CONCAT]], %[[ARG2]], low = [2, 0], high = [1, 0]
  // HALO-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT: %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT: %[[DIV:.*]] = stablehlo.divide %[[PART_ID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT: %[[C_REM:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT: %[[REM:.*]] = stablehlo.remainder %[[DIV]], %[[C_REM]] : tensor<ui32>
  // HALO-NEXT: %[[CONVERT:.*]] = stablehlo.convert %[[REM]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT: %[[CST_3:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT: %[[CST_4:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MUL:.*]] = stablehlo.multiply %[[CONVERT]], %[[CST_3]] : tensor<i32>
  // HALO-NEXT: %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[CST_4]] : tensor<i32>
  // HALO-NEXT: %[[CST_5:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[V_RES:.*]] = stablehlo.dynamic_slice %[[PAD_1]], %[[ADD]], %[[CST_5]], sizes = [4, 4] {sdy.sharding ={{.*}}
  // HALO: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:8] {sdy.sharding ={{.*}}
  %0 = stablehlo.pad %arg0, %c, low = [3, 0], high = [0, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a":(2)2}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<7x8xi32>

  // CHECK: %[[RSD:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}, {}]> : tensor<7x8xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}, {}]> : tensor<7x8xi32>

  // CHECK: return %[[RSD]] : {{.*}}
  return %1 : tensor<7x8xi32>
}

// CHECK-LABEL: func @pad_multiple_left_hops
// CHECK-SAME: (%[[ARG0:.*]]: {{.*}}) -> {{.*}}
func.func @pad_multiple_left_hops(
  %arg0: tensor<4x8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}, {"b"}]>})
  -> tensor<13x8x3xi32> {
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // REPL: %[[SLICE:.*]] = stablehlo.slice {{.*}} [0:4, 0:8, 0:3] {sdy.sharding ={{.*}}
  // REPL: %[[RESHARD:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{}, {}, {"b"}]> : tensor<4x8x3xi32>
  // REPL: %[[PAD_1:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low ={{.*}}
  // REPL: %[[RES:.*]] = sdy.reshard %[[PAD_1]] <@mesh_a4, [{"a"}, {}, {"b"}]> : tensor<13x8x3xi32>

  // HALO: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO: %[[SLICE:.*]] = stablehlo.slice {{.*}} [0:4, 0:8, 0:3] {sdy.sharding ={{.*}}
  // HALO: %[[PAD:.*]] = stablehlo.pad %[[SLICE]], %[[CST]], low ={{.*}}
  // HALO: %[[MC:.*]] = sdy.manual_computation(%[[PAD]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<1x8x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO: %[[CP:.*]] = "stablehlo.collective_permute"(%[[ARG1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>, source_target_pairs ={{.*}}
  // HALO: %[[CP_1:.*]] = "stablehlo.collective_permute"(%[[ARG1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>, source_target_pairs ={{.*}}
  // HALO: %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %[[CP_1]], %[[ARG1]], dim = 0 {sdy.sharding ={{.*}}
  // HALO: %[[PAD_2:.*]] = stablehlo.pad %[[CONCAT]], %[[ARG2]], low ={{.*}}
  // HALO: %[[V_RES:.*]] = stablehlo.dynamic_slice %[[PAD_2]], {{.*}}, sizes = [4, 8, 2] {sdy.sharding ={{.*}}
  // HALO: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:13, 0:8, 0:3] {sdy.sharding ={{.*}}
  %0 = stablehlo.slice %arg0 [0:4, 0:8, 0:3]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {}, {"b"}]>]>}
    : (tensor<4x8x4xi32>) -> tensor<4x8x3xi32>
  %1 = stablehlo.pad %0, %c, low = [9, 0, 0], high = [0, 0, 0], interior = [0, 0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {}, {"b"}]>]>}
    : (tensor<4x8x3xi32>, tensor<i32>) -> tensor<13x8x3xi32>

  // CHECK: %[[RSD:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{"a"}, {}, {"b"}]> : tensor<13x8x3xi32>
  %2 = sdy.reshard %1 <@mesh_a4, [{"a"}, {}, {"b"}]> : tensor<13x8x3xi32>

  // CHECK: return %[[RSD]] : {{.*}}
  return %2 : tensor<13x8x3xi32>
}

// CHECK-LABEL: func @pad_single_right_hop
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @pad_single_right_hop(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<7x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT:     %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8xi32>
  // REPL-NEXT:     %[[PAD:.*]] = stablehlo.pad %[[RESHARD1]], %[[CST]], low = [-1, 0], high = [4, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>}
  // REPL-NEXT:     %[[MC_SLICE:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {"b"}]>

  // HALO-NEXT:     %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:       %[[TRIM:.*]] = stablehlo.slice %arg1 [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:       %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:       %[[CONCAT:.*]] = stablehlo.concatenate %[[TRIM]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<2x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:       %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %arg2, low = [0, 0], high = [3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO:            %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], {{.*}}, sizes = [4, 4]
  // HALO-NEXT:       sdy.return %[[SLICE]] : tensor<4x4xi32>
  // HALO-NEXT:     }
  // HALO-NEXT:     %[[MC_SLICE:.*]] = stablehlo.slice %[[RES]] [0:7, 0:8]
  %0 = stablehlo.pad %arg0, %c, low = [-1, 0], high = [4, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<7x8xi32>

  // CHECK-NEXT:     %[[RSD:.*]] = sdy.reshard %[[MC_SLICE]] <@mesh, [{}, {}]> : tensor<7x8xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<7x8xi32>

  // CHECK-NEXT:   return %[[RSD]] : tensor<7x8xi32>
  return %1 : tensor<7x8xi32>
}

// CHECK-LABEL: func @pad_multiple_right_hops_beyond_halo_limit
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @pad_multiple_right_hops_beyond_halo_limit(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
  -> (tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<4x8xi32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low = [-3, 0], high = [7, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<8x8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [-3, 0], high = [7, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<8x8xi32>

  // CHECK-NEXT:   return %[[RES]] : tensor<8x8xi32>
  return %0 : tensor<8x8xi32>
}

// CHECK-LABEL: func @pad_two_direction_hops
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12x8xi32>
func.func @pad_two_direction_hops(
  %arg0: tensor<12x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
  -> tensor<13x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
   %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice {{.*}} [0:11, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<12x8xi32>) -> tensor<11x8xi32>
  %slice = stablehlo.slice %arg0 [0:11, 0:8]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>]>}
    : (tensor<12x8xi32>) -> tensor<11x8xi32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{}, {"b"}]> : tensor<11x8xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD1]], %[[CST]], low = [2, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh_a4, [{"a"}, {"b"}]>

  // HALO-NEXT: %[[PAD_HIGH:.*]] = stablehlo.pad %[[SLICE]], %[[CST]], low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<11x8xi32>, tensor<i32>) -> tensor<12x8xi32>
  // HALO-NEXT:   %[[MC:.*]] = sdy.manual_computation(%[[PAD_HIGH]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<3x4xi32>, %arg2: tensor<i32>) {
  // HALO:        %[[SLICE1:.*]] = stablehlo.slice %arg1 [2:3, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.slice %arg1 [0:1, 0:4]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg1, %[[CP2]], dim = 0
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %arg2, low = [1, 0], high = [1, 0], interior = [0, 0]
  // HALO:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], {{.*}}, sizes = [4, 4]
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<4x4xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:13, 0:8]
  %0 = stablehlo.pad %slice, %c, low = [2, 0], high = [0, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<11x8xi32>, tensor<i32>) -> tensor<13x8xi32>

  // CHECK-NEXT: %[[RSD:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}, {}]> : tensor<13x8xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}, {}]> : tensor<13x8xi32>

  // CHECK-NEXT: return %[[RSD]] : tensor<13x8xi32>
  return %1 : tensor<13x8xi32>
}

// CHECK-LABEL: func @pad_multidim_with_hops
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4x2xi32>
func.func @pad_multidim_with_hops(
  %arg0: tensor<4x4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>})
  -> tensor<7x6x4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}]> : tensor<4x4x2xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD1]], %[[CST]], low = [-1, 2, 1], high = [4, 0, 1], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {"b"}, {}]>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<2x2x2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[TRIM1:.*]] = stablehlo.slice %arg1 [1:2, 0:2, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<2x2x2xi32>) -> tensor<1x2x2xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[TRIM1]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x2x2xi32>, tensor<2x2x2xi32>) -> tensor<3x2x2xi32>
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [0, 0, 0], high = [3, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<3x2x2xi32>, tensor<i32>) -> tensor<6x2x2xi32>
  // HALO:        %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], {{.*}}, sizes = [4, 2, 2]
  // HALO-NEXT:   %[[SLICE_DIM1:.*]] = stablehlo.slice %[[SLICE1]] [0:4, 1:2, 0:2]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_DIM1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[SLICE1]], dim = 1
  // HALO-NEXT:   %[[PAD2:.*]] = stablehlo.pad %[[CONCAT2]], %arg2, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0]
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_MOD2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM2:.*]] = stablehlo.remainder %[[PID2]], %[[C_MOD2]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV2:.*]] = stablehlo.convert %[[REM2]] : (tensor<ui32>) -> tensor<i32>
  // HALO:        %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[PAD2]], {{.*}}, sizes = [4, 3, 2]
  // HALO-NEXT:   %[[PAD3:.*]] = stablehlo.pad %[[SLICE2]], %arg2, low = [0, 0, 1], high = [0, 0, 1], interior = [0, 0, 0]
  // HALO-NEXT:   sdy.return %[[PAD3]] : tensor<4x3x4xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:6, 0:4]

  %0 = stablehlo.pad %arg0, %c, low = [-1, 2, 1], high = [4, 0, 1], interior = [0, 0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}, {}]>]>} : (tensor<4x4x2xi32>, tensor<i32>) -> tensor<7x6x4xi32>

  // CHECK-NEXT: %[[RSD:.*]] = sdy.reshard %[[RES]] <@mesh, [{}, {}, {}]> : tensor<7x6x4xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}, {}]> : tensor<7x6x4xi32>

  // CHECK-NEXT:  return %[[RSD]] : tensor<7x6x4xi32>
  return %1 : tensor<7x6x4xi32>
}

// CHECK-LABEL: func @pad_replicated_negative_low_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8x3xi32>
func.func @pad_replicated_negative_low_padding(
  %arg0: tensor<8x8x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>})
  -> tensor<11x8x2xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}, {}]> : tensor<8x8x3xi32>
  // REPL: %[[PAD:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low ={{.*}}
  // REPL: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {"b"}, {}]> : tensor<11x8x2xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4x3xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [3:4, 0:4, 0:3]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, dim = 0
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [2, 0, 0], high = [1, 0, 0], interior = [0, 0, 0]
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV1:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[CONV1]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFFSET1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], %[[ADD1]], %[[C_ZERO1]], %[[C_ZERO1]], sizes = [6, 4, 3]
  // HALO-NEXT:   %[[PAD_OUT:.*]] = stablehlo.pad %[[SLICE1]], %arg2, low = [0, 0, -1], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<6x4x3xi32>, tensor<i32>) -> tensor<6x4x2xi32>
  // HALO-NEXT:   sdy.return %[[PAD_OUT]] : tensor<6x4x2xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:11, 0:8, 0:2]
  %0 = stablehlo.pad %arg0, %c, low = [3, 0, -1], high = [0, 0, 0], interior = [0, 0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}, {}]>]>} : (tensor<8x8x3xi32>, tensor<i32>) -> tensor<11x8x2xi32>

  // CHECK: %[[RSD:.*]] = sdy.reshard %[[RES]] <@mesh, [{}, {}, {}]> : tensor<11x8x2xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}, {}]> : tensor<11x8x2xi32>

  // CHECK: return %[[RSD]] : {{.*}}
  return %1 : tensor<11x8x2xi32>
}

// CHECK-LABEL: func @pad_large_low_pad_within_one_hop
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @pad_large_low_pad_within_one_hop(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
  -> (tensor<16x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD_IN]], %[[CST]], low = [12, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {}]>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%arg1: tensor<2x8xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, dim = 0
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [10, 0], high = [0, 0], interior = [0, 0]
  // HALO:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], {{.*}}, sizes = [8, 8]
  // HALO-NEXT:   sdy.return %[[SLICE1]] : tensor<8x8xi32>
  // HALO-NEXT: }
  %0 = stablehlo.pad %arg0, %c, low = [12, 0], high = [0, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<16x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<16x8xi32>
  return %0 : tensor<16x8xi32>
}

// CHECK-LABEL: func @pad_replicated_negative_low_and_positive_high
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8x3xi32>
func.func @pad_replicated_negative_low_and_positive_high(
  %arg0: tensor<8x8x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>})
  -> tensor<11x8x4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}, {}]> : tensor<8x8x3xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD1]], %[[CST]], low = [3, 0, -1], high = [0, 0, 2], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {"b"}, {}]>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<4x4x3xi32>, %arg2: tensor<i32>) {
  // HALO:        %[[SLICE_L:.*]] = stablehlo.slice %arg1 [3:4, 0:4, 0:3]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %arg1, dim = 0
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [2, 0, 0], high = [1, 0, 0], interior = [0, 0, 0]
  // HALO:   %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], {{.*}}, sizes = [6, 4, 3]
  // HALO-NEXT:   %[[PAD2:.*]] = stablehlo.pad %[[SLICE1]], %arg2, low = [0, 0, -1], high = [0, 0, 2], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<6x4x3xi32>, tensor<i32>) -> tensor<6x4x4xi32>
  // HALO-NEXT:   sdy.return %[[PAD2]] : tensor<6x4x4xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:11, 0:8, 0:4]
  %0 = stablehlo.pad %arg0, %c, low = [3, 0, -1], high = [0, 0, 2], interior = [0, 0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}, {}]>]>} : (tensor<8x8x3xi32>, tensor<i32>) -> tensor<11x8x4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<11x8x4xi32>
  return %0 : tensor<11x8x4xi32>
}

// CHECK-LABEL: func @pad_sharded_indivisible_interior_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x8xi32>
func.func @pad_sharded_indivisible_interior_pad(
  %arg0: tensor<3x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<7x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NOT: sdy.manual_computation
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [0, 0], interior = [2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<3x8xi32>, tensor<i32>) -> tensor<7x8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [0, 0], high = [0, 0], interior = [2, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<3x8xi32>, tensor<i32>) -> tensor<7x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<7x8xi32>
  return %0 : tensor<7x8xi32>
}

// CHECK-LABEL: func @pad_replicated_negative_high_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @pad_replicated_negative_high_padding(
  %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}]>})
  -> tensor<6x9xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[PAD1:.*]] = stablehlo.pad %[[RESHARD1]], %[[CST]], low = [0, 0], high = [-2, 1], interior = [0, 0]
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD1]] <@mesh, [{}, {"b"}]>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {"b"}]>] manual_axes={"b"} (%[[ARG1:.*]]: tensor<8x4xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[HALO_SLICE:.*]] = stablehlo.slice %[[ARG1]] [0:8, 0:1]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[HALO_SLICE]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[ARG1]], %[[CP]], dim = 1
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[ARG2]], low = [0, 0], high = [0, 1], interior = [0, 0]
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_MOD:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[PID]], %[[C_MOD]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[REM]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE_D:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C_ZERO]], %[[ADD]], sizes = [8, 5]
  // HALO-NEXT:   %[[SLICE_H:.*]] = stablehlo.pad %[[SLICE_D]], %[[ARG2]], low = [0, 0], high = [-2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x5xi32>, tensor<i32>) -> tensor<6x5xi32>
  // HALO-NEXT:   sdy.return %[[SLICE_H]] : tensor<6x5xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:6, 0:9]
  %0 = stablehlo.pad %arg0, %c, low = [0, 0], high = [-2, 1], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<8x8xi32>, tensor<i32>) -> tensor<6x9xi32>

  // CHECK: return %[[RES]] : tensor<6x9xi32>
  return %0 : tensor<6x9xi32>
}

// CHECK-LABEL: func @pad_sharded_indivisible_interior_low_and_high
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @pad_sharded_indivisible_interior_low_and_high(
  %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}]>})
  -> tensor<15x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[PRE_SLICE:.*]] = stablehlo.slice {{.*}} [0:7, 0:8]
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {}]>]>} : (tensor<8x8xi32>) -> tensor<7x8xi32>

  // CHECK-NOT: sdy.manual_computation
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.pad %[[PRE_SLICE]], %[[CST]], low = [1, 0], high = [1, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {}]>]>} : (tensor<7x8xi32>, tensor<i32>) -> tensor<15x8xi32>
  %1 = stablehlo.pad %0, %c, low = [1, 0], high = [1, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {}]>]>} : (tensor<7x8xi32>, tensor<i32>) -> tensor<15x8xi32>

  // CHECK-NEXT: %[[RSD:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}, {}]> : tensor<15x8xi32>
  %2 = sdy.reshard %1 <@mesh_a4, [{}, {}]> : tensor<15x8xi32>

  // CHECK: return %[[RSD]] : tensor<15x8xi32>
  return %2 : tensor<15x8xi32>
}
// CHECK-LABEL: func @pad_large_high_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @pad_large_high_padding(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
  -> tensor<14x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD_IN]], %[[CST]], low = [0, 0], high = [10, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {}]>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%arg1: tensor<2x8xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %arg1, %[[CP1]], dim = 0
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [0, 0], high = [8, 0], interior = [0, 0]
  // HALO:        %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], {{.*}}, sizes = [7, 8]
  // HALO-NEXT:   sdy.return %[[SLICE1]] : tensor<7x8xi32>
  // HALO-NEXT: }
  %0 = stablehlo.pad %arg0, %c, low = [0, 0], high = [10, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<14x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<14x8xi32>
  return %0 : tensor<14x8xi32>
}

// CHECK-LABEL: func @pad_sharded_negative_low_with_interior_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x4xi32>
func.func @pad_sharded_negative_low_with_interior_pad(
  %arg0: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<2x4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  %c = stablehlo.constant dense<-1> : tensor<i32>

  // CHECK-NOT: sdy.manual_computation
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [-1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<2x4xi32>, tensor<i32>) -> tensor<2x4xi32>
  %0 = stablehlo.pad %arg0, %c, low = [-1, 0], high = [0, 0], interior = [1, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<2x4xi32>, tensor<i32>) -> tensor<2x4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<2x4xi32>
  return %0 : tensor<2x4xi32>
}

// CHECK-LABEL: func @pad_interior_single_left_hop
// CHECK-SAME: (%[[ARG0:.*]]: tensor<6x8xi32>
func.func @pad_interior_single_left_hop(
  %arg0: tensor<6x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
  -> (tensor<11x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<6x8xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low = [0, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>} : (tensor<6x8xi32>, tensor<i32>) -> tensor<11x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<11x8xi32>

  // HALO-NEXT: %[[PRE_PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<6x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[PRE_PAD]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<2x4xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_SEND:.*]] = stablehlo.slice %[[ARG1]] [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE_SEND]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NOT:    stablehlo.collective_permute
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %[[ARG1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<2x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PAD_INNER:.*]] = stablehlo.pad %[[CONCAT]], %[[ARG2]], low = [1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO:        %[[SLICE_INNER:.*]] = stablehlo.dynamic_slice %[[PAD_INNER]], {{.*}}, sizes = [3, 4]
  // HALO-NEXT:   sdy.return %[[SLICE_INNER]] : tensor<3x4xi32>
  // HALO-NEXT: } : (tensor<8x8xi32>, tensor<i32>) -> tensor<12x8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:11, 0:8]
  %0 = stablehlo.pad %arg0, %c, low = [0, 0], high = [0, 0], interior = [1, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<6x8xi32>, tensor<i32>) -> tensor<11x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<11x8xi32>
  return %0 : tensor<11x8xi32>
}

// CHECK-LABEL: func @pad_comm_free_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32>
func.func @pad_comm_free_and_comm(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<7x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x4xi32>
  // REPL-NEXT: %[[PAD:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low = [3, 1], high = [0, 1], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD]] <@mesh, [{"a"}, {"b"}]> : tensor<7x6xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<2x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO:        %[[SLICE0:.*]] = stablehlo.dynamic_slice {{.*}}, sizes = [4, 2]
  // HALO:        %[[PAD1:.*]] = stablehlo.pad %[[SLICE0]], %[[ARG2]], low = [0, 1], high = [0, 1], interior = [0, 0]
  // HALO:        %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], {{.*}}, sizes = [4, 3]
  // HALO-NEXT:   sdy.return %[[SLICE1]] : tensor<4x3xi32>
  // HALO-NEXT: } : (tensor<4x4xi32>, tensor<i32>) -> tensor<8x6xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:6]
  %0 = stablehlo.pad %arg0, %c, low = [3, 1], high = [0, 1], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x4xi32>, tensor<i32>) -> tensor<7x6xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<7x6xi32>
  return %0 : tensor<7x6xi32>
}

// CHECK-LABEL: func @pad_merged_with_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4x2xi32>
func.func @pad_merged_with_slice(
  %arg0: tensor<4x4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>})
  -> tensor<7x6x4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}]> : tensor<4x4x2xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [0, 2, 1], high = [4, 0, 1], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {"b"}, {}]> : tensor<8x6x4xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh, [{}, {"b"}, {}]> : tensor<8x6x4xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [1:8, 0:6, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh, [{"a"}, {"b"}, {}]> : tensor<7x6x4xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<2x2x2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[TRIM1:.*]] = stablehlo.slice %arg1 [1:2, 0:2, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<2x2x2xi32>) -> tensor<1x2x2xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[TRIM1]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x2x2xi32>, tensor<2x2x2xi32>) -> tensor<3x2x2xi32>
  // HALO-NEXT:   %[[PAD1:.*]] = stablehlo.pad %[[CONCAT1]], %arg2, low = [0, 0, 0], high = [3, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<3x2x2xi32>, tensor<i32>) -> tensor<6x2x2xi32>
  // HALO:        %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[PAD1]], {{.*}}, sizes = [4, 2, 2]
  // HALO-NEXT:   %[[SLICE_DIM1:.*]] = stablehlo.slice %[[SLICE1]] [0:4, 1:2, 0:2]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_DIM1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[CP3]], %[[SLICE1]], dim = 1
  // HALO-NEXT:   %[[PAD2:.*]] = stablehlo.pad %[[CONCAT2]], %arg2, low = [0, 1, 0], high = [0, 0, 0], interior = [0, 0, 0]
  // HALO:        %[[SLICE2:.*]] = stablehlo.dynamic_slice %[[PAD2]], {{.*}}, sizes = [4, 3, 2]
  // HALO-NEXT:   %[[PAD3:.*]] = stablehlo.pad %[[SLICE2]], %arg2, low = [0, 0, 1], high = [0, 0, 1], interior = [0, 0, 0]
  // HALO-NEXT:   sdy.return %[[PAD3]] : tensor<4x3x4xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:6, 0:4]
  %0 = stablehlo.pad %arg0, %c, low = [0, 2, 1], high = [4, 0, 1], interior = [0, 0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}, {}]>]>} : (tensor<4x4x2xi32>, tensor<i32>) -> tensor<8x6x4xi32>
  %1 = stablehlo.slice %0 [1:8, 0:6, 0:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}, {}]>]>} : (tensor<8x6x4xi32>) -> tensor<7x6x4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<7x6x4xi32>
  return %1 : tensor<7x6x4xi32>
}

// CHECK-LABEL: func @pad_merged_with_slice_fallback_to_replication
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32>
func.func @pad_merged_with_slice_fallback_to_replication(
  %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<4xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [3], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<7xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<7xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<4xi32>

  // HALO-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<4xi32>
  // HALO-NEXT: %[[MERGED_PAD:.*]] = stablehlo.pad %[[RESHARD]], %[[CST]], low = [3], high = [-3], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.reshard %[[MERGED_PAD]] <@mesh_a4, [{"a"}]> : tensor<4xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3], high = [0], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<7xi32>
  %1 = stablehlo.slice %0 [0:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<7xi32>) -> tensor<4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<4xi32>
  return %1 : tensor<4xi32>
}

// CHECK-LABEL: func @pad_slice_right_shift
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_right_shift(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [3], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [1:9] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1:.*]]: tensor<2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[ARG1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %[[ARG1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>, tensor<2xi32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[CONCAT]] [0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>) -> tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3], high = [1], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>
  %1 = stablehlo.slice %0 [1:9]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<12xi32>) -> tensor<8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<8xi32>
  return %1 : tensor<8xi32>
}

// CHECK-LABEL: func @pad_slice_left_shift
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_left_shift(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [1], high = [3], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [2:10] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1:.*]]: tensor<2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[OWN_SLICE:.*]] = stablehlo.slice %[[ARG1]] [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[HALO_SLICE:.*]] = stablehlo.slice %[[ARG1]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[HALO_SLICE]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[OWN_SLICE]], %[[CP]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [1], high = [3], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>
  %1 = stablehlo.slice %0 [2:10]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<12xi32>) -> tensor<8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<8xi32>
  return %1 : tensor<8xi32>
}

// CHECK-LABEL: func @pad_slice_noop_cancel
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_noop_cancel(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [2], high = [3], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<13xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<13xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [2:10] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [2], high = [3], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<13xi32>
  %1 = stablehlo.slice %0 [2:10]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<13xi32>) -> tensor<8xi32>

  // REPL-NEXT: return %[[RES]] : tensor<8xi32>
  // HALO-NEXT: return %[[ARG0]] : tensor<8xi32>
  return %1 : tensor<8xi32>
}

// CHECK-LABEL: func @pad_slice_all_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_all_padding(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<3xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<-7> : tensor<i32>
  %c = stablehlo.constant dense<-7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [3], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<13xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<13xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[RES:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<i32>) -> tensor<3xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<13xi32>
  %1 = stablehlo.slice %0 [0:3]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<13xi32>) -> tensor<3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// CHECK-LABEL: func @pad_slice_interior_on_other_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x3xi32>
func.func @pad_slice_interior_on_other_dim(
  %arg0: tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
  -> tensor<4x7xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [2, 1], high = [2, 1], interior = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>}
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{}, {}]> : tensor<8x7xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD0]] [3:7, 0:7] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh, [{"a"}, {}]> : tensor<4x7xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[ARG1:.*]]: tensor<2x3xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[OWN_SLICE:.*]] = stablehlo.slice %[[ARG1]] [1:2, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x3xi32>) -> tensor<1x3xi32>
  // HALO-NEXT:   %[[HALO_SLICE:.*]] = stablehlo.slice %[[ARG1]] [0:1, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x3xi32>) -> tensor<1x3xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[HALO_SLICE]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[OWN_SLICE]], %[[CP]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x3xi32>, tensor<1x3xi32>) -> tensor<2x3xi32>
  // HALO-NEXT:   %[[PAD_INNER:.*]] = stablehlo.pad %[[CONCAT]], %[[ARG2]], low = [0, 1], high = [0, 1], interior = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x3xi32>, tensor<i32>) -> tensor<2x7xi32>
  // HALO-NEXT:   sdy.return %[[PAD_INNER]] : tensor<2x7xi32>
  // HALO-NEXT: } : (tensor<4x3xi32>, tensor<i32>) -> tensor<4x7xi32>
  %0 = stablehlo.pad %arg0, %c, low = [2, 1], high = [2, 1], interior = [0, 1]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x3xi32>, tensor<i32>) -> tensor<8x7xi32>
  %1 = stablehlo.slice %0 [3:7, 0:7]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x7xi32>) -> tensor<4x7xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<4x7xi32>
  return %1 : tensor<4x7xi32>
}

// CHECK-LABEL: func @pad_slice_multiple_uses_not_merged
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_multiple_uses_not_merged(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> (tensor<8xi32>, tensor<12xi32>) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [1], high = [3], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES_PAD:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>

  // HALO-NEXT: %[[RES_PAD:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1:.*]]: tensor<2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP0:.*]] = "stablehlo.collective_permute"(%[[ARG1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CONCAT0:.*]] = stablehlo.concatenate %[[ARG1]], %[[CP0]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>, tensor<2xi32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[PAD_INNER:.*]] = stablehlo.pad %[[CONCAT0]], %[[ARG2]], low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<6xi32>
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV0:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV0:.*]] = stablehlo.divide %[[PID0]], %[[C_DIV0]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV0:.*]] = stablehlo.convert %[[DIV0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE0:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFF0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL0:.*]] = stablehlo.multiply %[[CONV0]], %[[C_STRIDE0]] : tensor<i32>
  // HALO-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[MUL0]], %[[C_OFF0]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE0:.*]] = stablehlo.dynamic_slice %[[PAD_INNER]], %[[ADD0]], sizes = [3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<6xi32>, tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE0]] : tensor<3xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>
  %0 = stablehlo.pad %arg0, %c, low = [1], high = [3], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[RES_PAD]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD1]] [2:10] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES_SLICE:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<8xi32>

  // HALO-NEXT: %[[CST_SLICE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[RES_SLICE:.*]] = sdy.manual_computation(%[[RES_PAD]], %[[CST_SLICE]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1_1:.*]]: tensor<3xi32>, %[[ARG2_1:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[HALO_L:.*]] = stablehlo.slice %[[ARG1_1]] [2:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[HALO_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[HALO_R:.*]] = stablehlo.slice %[[ARG1_1]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[HALO_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP1]], %[[ARG1_1]], %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<1xi32>, tensor<3xi32>, tensor<1xi32>) -> tensor<5xi32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV1:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFF1:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[CONV1]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFF1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[ADD1]], sizes = [2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<5xi32>, tensor<i32>) -> tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE1]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<12xi32>, tensor<i32>) -> tensor<8xi32>
  %1 = stablehlo.slice %0 [2:10]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<12xi32>) -> tensor<8xi32>

  // CHECK-NEXT: return %[[RES_SLICE]], %[[RES_PAD]] : tensor<8xi32>, tensor<12xi32>
  return %1, %0 : tensor<8xi32>, tensor<12xi32>
}

// CHECK-LABEL: func @pad_slice_strided_not_merged
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_strided_not_merged(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [2], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>

  // HALO-NEXT: %[[MC0:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1:.*]]: tensor<2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[HALO_L0:.*]] = stablehlo.slice %[[ARG1]] [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP0:.*]] = "stablehlo.collective_permute"(%[[HALO_L0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[HALO_R0:.*]] = stablehlo.slice %[[ARG1]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[HALO_R0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CONCAT0:.*]] = stablehlo.concatenate %[[CP0]], %[[ARG1]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<1xi32>, tensor<2xi32>, tensor<1xi32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[PAD_INNER:.*]] = stablehlo.pad %[[CONCAT0]], %[[ARG2]], low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<6xi32>
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV0:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV0:.*]] = stablehlo.divide %[[PID0]], %[[C_DIV0]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV0:.*]] = stablehlo.convert %[[DIV0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE0:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFF0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL0:.*]] = stablehlo.multiply %[[CONV0]], %[[C_STRIDE0]] : tensor<i32>
  // HALO-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[MUL0]], %[[C_OFF0]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE0:.*]] = stablehlo.dynamic_slice %[[PAD_INNER]], %[[ADD0]], sizes = [3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<6xi32>, tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE0]] : tensor<3xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>
  %0 = stablehlo.pad %arg0, %c, low = [2], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<12xi32>

  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [0:8:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<4xi32>

  // HALO-NEXT: %[[CST_SLICE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[MC0]], %[[CST_SLICE]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1_1:.*]]: tensor<3xi32>, %[[ARG2_1:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[ARG1_1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[HALO_R1:.*]] = stablehlo.slice %[[ARG1_1]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP2]], %[[HALO_R1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>, tensor<1xi32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV1:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE1:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFF1:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[MUL1:.*]] = stablehlo.multiply %[[CONV1]], %[[C_STRIDE1]] : tensor<i32>
  // HALO-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[C_OFF1]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT1]], %[[ADD1]], sizes = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE1]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<12xi32>, tensor<i32>) -> tensor<4xi32>
  %1 = stablehlo.slice %0 [0:8:2]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<12xi32>) -> tensor<4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<4xi32>
  return %1 : tensor<4xi32>
}

// CHECK-LABEL: func @pad_slice_all_padding_high
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_all_padding_high(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<3xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<-7> : tensor<i32>
  %c = stablehlo.constant dense<-7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [1], high = [4], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<13xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<13xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [9:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[RES:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<i32>) -> tensor<3xi32>
  %0 = stablehlo.pad %arg0, %c, low = [1], high = [4], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<13xi32>
  %1 = stablehlo.slice %0 [9:12]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<13xi32>) -> tensor<3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// CHECK-LABEL: func @pad_slice_zero_input_all_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<0xi32>
func.func @pad_slice_zero_input_all_padding(
  %arg0: tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<2xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<-7> : tensor<i32>
  %c = stablehlo.constant dense<-7> : tensor<i32>

  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [3], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<0xi32>, tensor<i32>) -> tensor<5xi32>
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{}]> : tensor<5xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD0]] [2:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<2xi32>

  // HALO-NEXT: %[[RES:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<i32>) -> tensor<2xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<0xi32>, tensor<i32>) -> tensor<5xi32>
  %1 = stablehlo.slice %0 [2:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<5xi32>) -> tensor<2xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %1 : tensor<2xi32>
}

// CHECK-LABEL: func @pad_slice_chained
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @pad_slice_chained(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [3], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<13xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<13xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [1:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD3:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<11xi32>
  // REPL-NEXT: %[[RESHARD4:.*]] = sdy.reshard %[[RESHARD3]] <@mesh_a4, [{}]> : tensor<11xi32>
  // REPL-NEXT: %[[SLICE1:.*]] = stablehlo.slice %[[RESHARD4]] [1:9] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE1]] <@mesh_a4, [{"a"}]> : tensor<8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[ARG1:.*]]: tensor<2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[HALO_L:.*]] = stablehlo.slice %[[ARG1]] [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[HALO_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[OWN_SLICE:.*]] = stablehlo.slice %[[ARG1]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %[[OWN_SLICE]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<13xi32>
  %1 = stablehlo.slice %0 [1:12]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<13xi32>) -> tensor<11xi32>
  %2 = stablehlo.slice %1 [1:9]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<11xi32>) -> tensor<8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<8xi32>
  return %2 : tensor<8xi32>
}

// CHECK-LABEL: func @pad_slice_all_padding_unreduced_pad_value
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}, %[[ARG1:.*]]: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh_a4, [], unreduced={"a"}>})
func.func @pad_slice_all_padding_unreduced_pad_value(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>},
  %pad_val: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh_a4, [], unreduced={"a"}>})
  -> tensor<3xi32> {
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[ARG1]], low = [3], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<13xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}]> : tensor<13xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // HALO-NEXT: %[[MERGED_PAD:.*]] = stablehlo.pad %[[RESHARD0]], %[[ARG1]], low = [3], high = [-8], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.reshard %[[MERGED_PAD]] <@mesh_a4, [{"a"}]> : tensor<3xi32>
  %0 = stablehlo.pad %arg0, %pad_val, low = [3], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<13xi32>
  %1 = stablehlo.slice %0 [0:3]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<13xi32>) -> tensor<3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// CHECK-LABEL: func @pad_slice_all_padding_mismatched_mesh_pad_value
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}, %[[ARG1:.*]]: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh, []>})
func.func @pad_slice_all_padding_mismatched_mesh_pad_value(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>},
  %pad_val: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh, []>})
  -> tensor<3xi32> {
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[ARG1]], low = [3], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>}
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{}]> : tensor<13xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD0]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[RES:.*]] = stablehlo.pad %[[ARG0]], %[[ARG1]], low = [3], high = [-8], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<3xi32>
  %0 = stablehlo.pad %arg0, %pad_val, low = [3], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>, tensor<i32>) -> tensor<13xi32>
  %1 = stablehlo.slice %0 [0:3]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<13xi32>) -> tensor<3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// CHECK-LABEL: func @pad_slice_noop_cancel_interior_size_one
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4xi32>
func.func @pad_slice_noop_cancel_interior_size_one(
  %arg0: tensor<1x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}]>})
  -> tensor<1x4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}]> : tensor<1x4xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [0, 2], high = [0, 3], interior = [2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>}
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{}, {"a"}]> : tensor<1x9xi32>
  // REPL-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}, {}]> : tensor<1x9xi32>
  // REPL-NEXT: %[[SLICE0:.*]] = stablehlo.slice %[[RESHARD2]] [0:1, 2:6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE0]] <@mesh_a4, [{}, {"a"}]> : tensor<1x4xi32>
  %0 = stablehlo.pad %arg0, %c, low = [0, 2], high = [0, 3], interior = [2, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}]>]>} : (tensor<1x4xi32>, tensor<i32>) -> tensor<1x9xi32>
  %1 = stablehlo.slice %0 [0:1, 2:6]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}]>]>} : (tensor<1x9xi32>) -> tensor<1x4xi32>

  // REPL-NEXT: return %[[RES]] : tensor<1x4xi32>
  // HALO-NEXT: return %[[ARG0]] : tensor<1x4xi32>
  return %1 : tensor<1x4xi32>
}

// Negative float zero (-0.0) is NOT bit-identical to +0.0 filled by
// collective_permute on non-target shards, so neighbor masking must be kept.
// CHECK-LABEL: func @pad_negative_zero_keeps_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xf32>
func.func @pad_negative_zero_keeps_mask(
  %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<7x8xf32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  %c = stablehlo.constant dense<-0.000000e+00> : tensor<f32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8xf32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [-1, 0], high = [4, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<4x8xf32>, tensor<f32>) -> tensor<7x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {"b"}]> : tensor<7x8xf32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4xf32>, %arg2: tensor<f32>) {
  // HALO-NEXT:   %[[TRIM:.*]] = stablehlo.slice %arg1 [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[TRIM]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<3x4xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[VALID_END:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3x4xi32>
  // HALO-NEXT:   %[[BCAST_END:.*]] = stablehlo.broadcast_in_dim %[[VALID_END]], dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_END]] : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f32>) -> tensor<3x4xf32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3x4xi1>, tensor<3x4xf32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %arg2, low = [0, 0], high = [3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF0:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF0]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %0 = stablehlo.pad %arg0, %c, low = [-1, 0], high = [4, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8xf32>, tensor<f32>) -> tensor<7x8xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<7x8xf32>
  return %0 : tensor<7x8xf32>
}

// Dynamic (non-constant) padding value must still emit neighbor masking.
// CHECK-LABEL: func @pad_dynamic_value_keeps_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xf32>{{.*}}, %[[PAD_VAL:.*]]: tensor<f32>)
func.func @pad_dynamic_value_keeps_mask(
  %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
  %pad_val: tensor<f32>)
  -> tensor<7x8xf32> {
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8xf32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[PAD_VAL]], low = [-1, 0], high = [4, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<4x8xf32>, tensor<f32>) -> tensor<7x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {"b"}]> : tensor<7x8xf32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[PAD_VAL]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<2x4xf32>, %arg3: tensor<f32>) {
  // HALO-NEXT:   %[[TRIM:.*]] = stablehlo.slice %arg2 [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xf32>) -> tensor<1x4xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg2) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[TRIM]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<3x4xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[VALID_END:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3x4xi32>
  // HALO-NEXT:   %[[BCAST_END:.*]] = stablehlo.broadcast_in_dim %[[VALID_END]], dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_END]] : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg3, dims = [] : (tensor<f32>) -> tensor<3x4xf32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3x4xi1>, tensor<3x4xf32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %arg3, low = [0, 0], high = [3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF0:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF0]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<4x4xf32>
  // HALO-NEXT: } : (tensor<4x8xf32>, tensor<f32>) -> tensor<8x8xf32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %0 = stablehlo.pad %arg0, %pad_val, low = [-1, 0], high = [4, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8xf32>, tensor<f32>) -> tensor<7x8xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<7x8xf32>
  return %0 : tensor<7x8xf32>
}

// Non-zero padding value with tight asymmetric lowPad reduced by leftHaloSize
// must still mask the left halo segment on shard 0.
// CHECK-LABEL: func @pad_nonzero_value_tight_low_pad_keeps_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @pad_nonzero_value_tight_low_pad_keeps_mask(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<7x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [3, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<7x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {"b"}]> : tensor<7x8xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg1 [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg1, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<2x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3x4xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3x4xi1>, tensor<3x4xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %arg2, low = [2, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF0:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF0]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<4x4xi32>
  // HALO-NEXT: } : (tensor<4x8xi32>, tensor<i32>) -> tensor<8x8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8xi32>) -> tensor<7x8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3, 0], high = [0, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<7x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<7x8xi32>
  return %0 : tensor<7x8xi32>
}

// Quantized constant with raw storage 0 and non-zero zero_point does not
// represent dequantized 0.0, so neighbor masking must be kept.
// CHECK-LABEL: func @pad_quantized_raw_zero_keeps_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
func.func @pad_quantized_raw_zero_keeps_mask(
  %arg0: tensor<4x8x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant() <{value = dense<0> : tensor<i8>}> : () -> tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>
  %c = stablehlo.constant() <{value = dense<0> : tensor<i8>}> : () -> tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [-1, 0], high = [4, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<4x8x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {"b"}]> : tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4x!quant.uniform<i8:f32, 1.000000e+00:17>>, %arg2: tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>) {
  // HALO-NEXT:   %[[TRIM:.*]] = stablehlo.slice %arg1 [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4x!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<1x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<2x4x!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<2x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[TRIM]], %[[CP1]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<2x4x!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<3x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[VALID_END:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3x4xi32>
  // HALO-NEXT:   %[[BCAST_END:.*]] = stablehlo.broadcast_in_dim %[[VALID_END]], dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_END]] : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<3x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3x4xi1>, tensor<3x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %arg2, low = [0, 0], high = [3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<6x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF0:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF0]], %[[C_ZERO]], sizes = [4, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<i32>, tensor<i32>) -> tensor<4x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<4x4x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT: } : (tensor<4x8x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<8x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<8x8x!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
  %0 = stablehlo.pad %arg0, %c, low = [-1, 0], high = [4, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<!quant.uniform<i8:f32, 1.000000e+00:17>>) -> tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>>

  // CHECK-NEXT: return %[[RES]] : tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
  return %0 : tensor<7x8x!quant.uniform<i8:f32, 1.000000e+00:17>>
}

// Multi-hop non-zero padding with trimmed first and last segments (leftHops=2,
// trimStart=1, lastSegSize=1).
// CHECK-LABEL: func @pad_nonzero_multihop_trimmed_post_concat_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x8xi32>
func.func @pad_nonzero_multihop_trimmed_post_concat_mask(
  %arg0: tensor<16x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
  -> tensor<20x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<16x8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [7, 0], high = [-3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>} : (tensor<16x8xi32>, tensor<i32>) -> tensor<20x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<20x8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<4x4xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[TRIM_L2:.*]] = stablehlo.slice %[[MC_IN]] [1:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[TRIM_L2]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 4], [1, 5], [2, 6], [3, 7]]> : tensor<4x2xi64>}> : (tensor<3x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<4x4xi32>) -> tensor<4x4xi32>
  // HALO-NEXT:   %[[TRIM_SELF:.*]] = stablehlo.slice %[[MC_IN]] [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<4x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP2]], %[[CP1]], %[[TRIM_SELF]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<4x4xi32>, tensor<1x4xi32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<8x4xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<8x4xi32>, tensor<8x4xi32>) -> tensor<8x4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<8x4xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<8x4xi1>, tensor<8x4xi32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL_OFF:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL_OFF]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[MASKED]], %[[OFF]], %[[C_ZERO]], sizes = [5, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<8x4xi32>, tensor<i32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE]] : tensor<5x4xi32>
  // HALO-NEXT: } : (tensor<16x8xi32>, tensor<i32>) -> tensor<20x8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [7, 0], high = [-3, 0], interior = [0, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<16x8xi32>, tensor<i32>) -> tensor<20x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<20x8xi32>
  return %0 : tensor<20x8xi32>
}

// Multi-hop non-zero padding with sIn == 1 skips multiplying id by 1.
// CHECK-LABEL: func @pad_nonzero_multihop_sin_one_skips_mul
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi32>
func.func @pad_nonzero_multihop_sin_one_skips_mul(
  %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<4xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<4xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [2], high = [-2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<4xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<1xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 4], [1, 5], [2, 6], [3, 7]]> : tensor<4x2xi64>}> : (tensor<1xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<1xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP2]], %[[CP1]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<1xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<3xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3xi1>, tensor<3xi32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MASKED]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>) -> tensor<1xi32>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
  %0 = stablehlo.pad %arg0, %c, low = [2], high = [-2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Non-zero padding with interior > 0 masks the undilated concatenated buffer
// before stablehlo.pad inserts interior and edge padding.
// CHECK-LABEL: func @pad_nonzero_interior_masks_before_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi32>
func.func @pad_nonzero_interior_masks_before_pad(
  %arg0: tensor<4x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<10x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}]> : tensor<4x8xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [3, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {"b"}]> : tensor<10x8xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<2x4xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [1:2, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x4xi32>) -> tensor<1x4xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>, tensor<2x4xi32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3x4xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3x4xi1>, tensor<3x4xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %[[MC_PAD]], low = [1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], %[[C_ZERO]], sizes = [5, 4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x4xi32>, tensor<i32>, tensor<i32>) -> tensor<5x4xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE]] : tensor<5x4xi32>
  // HALO-NEXT: } : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [3, 0], high = [0, 0], interior = [1, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x8xi32>, tensor<i32>) -> tensor<10x8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<10x8xi32>
  return %0 : tensor<10x8xi32>
}

// Promotes post-concat mask iota and bounds to i64 when concatDimSize exceeds
// signed 32-bit range.
// CHECK-LABEL: func @pad_nonzero_64bit_concat_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3000000000xi32>
func.func @pad_nonzero_64bit_concat_mask(
  %arg0: tensor<3000000000xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
  -> tensor<4500000000xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<3000000000xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [1500000000], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<3000000000xi32>, tensor<i32>) -> tensor<4500000000xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}]> : tensor<4500000000xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<1500000000xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [750000000:1500000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1500000000xi32>) -> tensor<750000000xi32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<750000000xi32>) -> tensor<750000000xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<750000000xi32>, tensor<1500000000xi32>) -> tensor<2250000000xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[ID64:.*]] = stablehlo.convert %[[ID]] : (tensor<i32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<1500000000> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID64]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<750000000> : tensor<i64>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i64>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<2250000000xi64>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i64>) -> tensor<2250000000xi64>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<2250000000xi64>, tensor<2250000000xi64>) -> tensor<2250000000xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<2250000000xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<2250000000xi1>, tensor<2250000000xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %[[MC_PAD]], low = [750000000], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2250000000xi32>, tensor<i32>) -> tensor<3000000000xi32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<750000000> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [2250000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<3000000000xi32>, tensor<i32>) -> tensor<2250000000xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE]] : tensor<2250000000xi32>
  // HALO-NEXT: } : (tensor<3000000000xi32>, tensor<i32>) -> tensor<4500000000xi32>
  %0 = stablehlo.pad %arg0, %c, low = [1500000000], high = [0], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<3000000000xi32>, tensor<i32>) -> tensor<4500000000xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<4500000000xi32>
  return %0 : tensor<4500000000xi32>
}

// Non-zero right-side multi-hop padding where concatDimSize and maxIdMulSIn
// fit in i32 while rightBase (2400000000) exceeds INT32_MAX. The mask converts
// the partition ID from i32 to i64, computes validEnd in i64, clamps and
// converts the scalar bound to i32 so iota stays i32, and omits stablehlo.and
// because only the right side is masked.
// CHECK-LABEL: func @pad_nonzero_multihop_right_64bit_bound_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2400000000xi32>
func.func @pad_nonzero_multihop_right_64bit_bound_mask(
  %arg0: tensor<2400000000xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<2400000000xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<2400000000xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [-1200000000], high = [1200000000], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2400000000xi32>, tensor<i32>) -> tensor<2400000000xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<2400000000xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<600000000xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<600000000xi32>) -> tensor<600000000xi32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[4, 0], [5, 1], [6, 2], [7, 3]]> : tensor<4x2xi64>}> : (tensor<600000000xi32>) -> tensor<600000000xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[MC_IN]], %[[CP1]], %[[CP2]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<600000000xi32>, tensor<600000000xi32>, tensor<600000000xi32>) -> tensor<1800000000xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[ID64:.*]] = stablehlo.convert %[[ID]] : (tensor<i32>) -> tensor<i64>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<600000000> : tensor<i64>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID64]], %[[C_SIN]] : tensor<i64>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<2400000000> : tensor<i64>
  // HALO-NEXT:   %[[VALID_END64:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL]] : tensor<i64>
  // HALO-NEXT:   %[[C_CLAMP_LO:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[C_CLAMP_HI:.*]] = stablehlo.constant dense<1800000000> : tensor<i64>
  // HALO-NEXT:   %[[CLAMP_END:.*]] = stablehlo.clamp %[[C_CLAMP_LO]], %[[VALID_END64]], %[[C_CLAMP_HI]] : tensor<i64>
  // HALO-NEXT:   %[[VALID_END:.*]] = stablehlo.convert %[[CLAMP_END]] : (tensor<i64>) -> tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<1800000000xi32>
  // HALO-NEXT:   %[[BCAST_END:.*]] = stablehlo.broadcast_in_dim %[[VALID_END]], dims = [] : (tensor<i32>) -> tensor<1800000000xi32>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_END]] : (tensor<1800000000xi32>, tensor<1800000000xi32>) -> tensor<1800000000xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<1800000000xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<1800000000xi1>, tensor<1800000000xi32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[MASKED]] [1200000000:1800000000] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<1800000000xi32>) -> tensor<600000000xi32>
  // HALO-NEXT:   sdy.return %[[SLICE]] : tensor<600000000xi32>
  // HALO-NEXT: } : (tensor<2400000000xi32>, tensor<i32>) -> tensor<2400000000xi32>
  %0 = stablehlo.pad %arg0, %c, low = [-1200000000], high = [1200000000], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<2400000000xi32>, tensor<i32>) -> tensor<2400000000xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<2400000000xi32>
  return %0 : tensor<2400000000xi32>
}

// Non-zero two-sided multi-hop padding (leftHops=1, rightHops=3) masks both
// boundaries after concatenate using validStart, validEnd, and stablehlo.and
// before applying edge padding.
// CHECK-LABEL: func @pad_nonzero_multihop_both_sides_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi32>
func.func @pad_nonzero_multihop_both_sides_mask(
  %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a", "b"}]>})
  -> tensor<32xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<16xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [5], high = [11], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<16xi32>, tensor<i32>) -> tensor<32xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a", "b"}]> : tensor<32xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a", "b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a", "b"}]>] manual_axes={"a", "b"} (%[[MC_IN:.*]]: tensor<2xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]]> : tensor<7x2xi64>}> : (tensor<2xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[CP_R1:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [2, 1], [3, 2], [4, 3], [5, 4], [6, 5], [7, 6]]> : tensor<7x2xi64>}> : (tensor<2xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[CP_R2:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<2xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[CP_R3:.*]] = "stablehlo.collective_permute"(%[[MC_IN]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[3, 0], [4, 1], [5, 2], [6, 3], [7, 4]]> : tensor<5x2xi64>}> : (tensor<2xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], %[[CP_R1]], %[[CP_R2]], %[[CP_R3]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) -> tensor<10xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[C_REM:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[PID]], %[[C_REM]] : tensor<ui32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[ID_HI:.*]] = stablehlo.multiply %[[DIV]], %[[C_MUL]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_U32:.*]] = stablehlo.add %[[ID_HI]], %[[REM]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[ID_U32]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_LBASE:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[C_RBASE:.*]] = stablehlo.constant dense<18> : tensor<i32>
  // HALO-NEXT:   %[[VALID_END:.*]] = stablehlo.subtract %[[C_RBASE]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<10xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<10xi32>
  // HALO-NEXT:   %[[CMP_GE:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<10xi32>, tensor<10xi32>) -> tensor<10xi1>
  // HALO-NEXT:   %[[BCAST_END:.*]] = stablehlo.broadcast_in_dim %[[VALID_END]], dims = [] : (tensor<i32>) -> tensor<10xi32>
  // HALO-NEXT:   %[[CMP_LT:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_END]] : (tensor<10xi32>, tensor<10xi32>) -> tensor<10xi1>
  // HALO-NEXT:   %[[PRED:.*]] = stablehlo.and %[[CMP_GE]], %[[CMP_LT]] : tensor<10xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<10xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[PRED]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<10xi1>, tensor<10xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %[[MC_PAD]], low = [3], high = [5], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<10xi32>, tensor<i32>) -> tensor<18xi32>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<18xi32>, tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE]] : tensor<4xi32>
  // HALO-NEXT: } : (tensor<16xi32>, tensor<i32>) -> tensor<32xi32>
  %0 = stablehlo.pad %arg0, %c, low = [5], high = [11], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a", "b"}]>]>} : (tensor<16xi32>, tensor<i32>) -> tensor<32xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<32xi32>
  return %0 : tensor<32xi32>
}

// Zero-sized sharded dimension with interior > 0 is communication-free and
// computes dilated size 0 cleanly via getDilatedDimSize.
// CHECK-LABEL: func @pad_zero_size_sharded_with_interior
// CHECK-SAME: (%[[ARG0:.*]]: tensor<0x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<4x8xi32>
func.func @pad_zero_size_sharded_with_interior(
  %arg0: tensor<0x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<4x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [4, 0], high = [0, 0], interior = [2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<0x8xi32>, tensor<i32>) -> tensor<4x8xi32>
  %0 = stablehlo.pad %arg0, %c, low = [4, 0], high = [0, 0], interior = [2, 0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<0x8xi32>, tensor<i32>) -> tensor<4x8xi32>

  // CHECK-NEXT: return %[[PAD]] : tensor<4x8xi32>
  return %0 : tensor<4x8xi32>
}

// Zero-sized replicated dimension with interior > 0 inside a HALO pad
// manual_computation exercises handleReplicatedPadDims with getDilatedDimSize.
// CHECK-LABEL: func @pad_zero_size_replicated_dim_with_interior
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<6x3xi32>
func.func @pad_zero_size_replicated_dim_with_interior(
  %arg0: tensor<4x0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
  -> tensor<6x3xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<4x0xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [2, 2], high = [0, 1], interior = [0, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x0xi32>, tensor<i32>) -> tensor<6x3xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}, {}]> : tensor<6x3xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<2x0xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [1:2, 0:0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x0xi32>) -> tensor<1x0xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x0xi32>) -> tensor<1x0xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x0xi32>, tensor<2x0xi32>) -> tensor<3x0xi32>
  // HALO-NEXT:   %[[PAD0:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_PAD]], low = [1, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x0xi32>, tensor<i32>) -> tensor<4x0xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[PAD0]], %[[ADD]], %[[C_ZERO]], sizes = [3, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x0xi32>, tensor<i32>, tensor<i32>) -> tensor<3x0xi32>
  // HALO-NEXT:   %[[REP_PAD:.*]] = stablehlo.pad %[[DSLICE]], %[[MC_PAD]], low = [0, 2], high = [0, 1], interior = [0, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x0xi32>, tensor<i32>) -> tensor<3x3xi32>
  // HALO-NEXT:   sdy.return %[[REP_PAD]] : tensor<3x3xi32>
  // HALO-NEXT: } : (tensor<4x0xi32>, tensor<i32>) -> tensor<6x3xi32>
  %0 = stablehlo.pad %arg0, %c, low = [2, 2], high = [0, 1], interior = [0, 2]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x0xi32>, tensor<i32>) -> tensor<6x3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<6x3xi32>
  return %0 : tensor<6x3xi32>
}

// Trimmed local shard at segment 0 (firstSegSize = 2 < sIn = 4) with non-zero
// pad value 7 exercises localZeroOffset = -2 < 0 and rightBase = 14 in
// maskHaloConcatBuffer.
// CHECK-LABEL: func @pad_nonzero_trimmed_local_negative_zero_offset
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) -> (tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
func.func @pad_nonzero_trimmed_local_negative_zero_offset(
    %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
    -> (tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<7> : tensor<i32>
  %c = stablehlo.constant dense<7> : tensor<i32>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<16xi32>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [-2], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<16xi32>, tensor<i32>) -> tensor<16xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh_a4, [{"a"}]> : tensor<16xi32>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<4xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[LOCAL_SLICE:.*]] = stablehlo.slice %[[MC_IN]] [2:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[RIGHT_SLICE:.*]] = stablehlo.slice %[[MC_IN]] [0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[RIGHT_SLICE]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<2xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[LOCAL_SLICE]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>, tensor<2xi32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_RIGHT:.*]] = stablehlo.constant dense<14> : tensor<i32>
  // HALO-NEXT:   %[[VALID_END:.*]] = stablehlo.subtract %[[C_RIGHT]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<4xi32>
  // HALO-NEXT:   %[[BCAST_END:.*]] = stablehlo.broadcast_in_dim %[[VALID_END]], dims = [] : (tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[CMP_LT:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_END]] : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[CMP_LT]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<4xi1>, tensor<4xi32>
  // HALO-NEXT:   sdy.return %[[MASKED]] : tensor<4xi32>
  // HALO-NEXT: } : (tensor<16xi32>, tensor<i32>) -> tensor<16xi32>
  %0 = stablehlo.pad %arg0, %c, low = [-2], high = [2], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<16xi32>, tensor<i32>) -> tensor<16xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<16xi32>
  return %0 : tensor<16xi32>
}

// Zeroless float f8E8M0FNU has no representable zero (Builder::getZeroAttr
// produces NaN 0xFF), so NaN padding must keep post-concat masking rather than
// relying on collective_permute's all-zero-bit fill (2^-127).
// CHECK-LABEL: func @pad_f8e8m0fnu_nan_keeps_mask
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> (tensor<6xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
func.func @pad_f8e8m0fnu_nan_keeps_mask(
    %arg0: tensor<4xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<6xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0xFF> : tensor<f8E8M0FNU>
  %c = stablehlo.constant dense<0xFF> : tensor<f8E8M0FNU>

  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<4xf8E8M0FNU>
  // REPL-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[RESHARD0]], %[[CST]], low = [2], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4xf8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<6xf8E8M0FNU>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[PAD0]] <@mesh, [{"a"}]> : tensor<6xf8E8M0FNU>

  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<2xf8E8M0FNU>, %[[MC_PAD:.*]]: tensor<f8E8M0FNU>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_IN]] [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2xf8E8M0FNU>) -> tensor<1xf8E8M0FNU>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1xf8E8M0FNU>) -> tensor<1xf8E8M0FNU>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_IN]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<1xf8E8M0FNU>, tensor<2xf8E8M0FNU>) -> tensor<3xf8E8M0FNU>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SIN:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[ID_MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_SIN]] : tensor<i32>
  // HALO-NEXT:   %[[C_LEFT:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[VALID_START:.*]] = stablehlo.subtract %[[C_LEFT]], %[[ID_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[IOTA:.*]] = stablehlo.iota dim = 0 : tensor<3xi32>
  // HALO-NEXT:   %[[BCAST_START:.*]] = stablehlo.broadcast_in_dim %[[VALID_START]], dims = [] : (tensor<i32>) -> tensor<3xi32>
  // HALO-NEXT:   %[[CMP_GE:.*]] = stablehlo.compare GE, %[[IOTA]], %[[BCAST_START]] : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi1>
  // HALO-NEXT:   %[[BCAST_PAD:.*]] = stablehlo.broadcast_in_dim %[[MC_PAD]], dims = [] : (tensor<f8E8M0FNU>) -> tensor<3xf8E8M0FNU>
  // HALO-NEXT:   %[[MASKED:.*]] = stablehlo.select %[[CMP_GE]], %[[CONCAT]], %[[BCAST_PAD]] : tensor<3xi1>, tensor<3xf8E8M0FNU>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[MASKED]], %[[MC_PAD]], low = [1], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<3xf8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<4xf8E8M0FNU>
  // HALO-NEXT:   %[[C_STEP:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_STEP]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[OFF]], sizes = [3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4xf8E8M0FNU>, tensor<i32>) -> tensor<3xf8E8M0FNU>
  // HALO-NEXT:   sdy.return %[[DSLICE]] : tensor<3xf8E8M0FNU>
  // HALO-NEXT: } : (tensor<4xf8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<6xf8E8M0FNU>
  %0 = stablehlo.pad %arg0, %c, low = [2], high = [0], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<4xf8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<6xf8E8M0FNU>

  // CHECK-NEXT: return %[[RES]] : tensor<6xf8E8M0FNU>
  return %0 : tensor<6xf8E8M0FNU>
}
