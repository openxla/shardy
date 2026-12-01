// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=false rng-bit-generator-unsafe=false" | FileCheck %s --check-prefixes=CHECK,REPL
// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=true rng-bit-generator-unsafe=true" | FileCheck %s --check-prefixes=CHECK,HALO

// CHECK: sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @mesh = <["a"=2, "b"=2]>
// CHECK: @mesh_a4 = <["a"=4, "b"=2]>
sdy.mesh @mesh_a4 = <["a"=4, "b"=2]>
// CHECK: @mesh_a8 = <["a"=8]>
sdy.mesh @mesh_a8 = <["a"=8]>
// CHECK: @mesh_a3_b4 = <["a"=3, "b"=4]>
sdy.mesh @mesh_a3_b4 = <["a"=3, "b"=4]>

// CHECK-LABEL: func @strided_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12x8xi32>
func.func @strided_slice(
  %arg0: tensor<12x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
  -> tensor<5x8xi32> {
  // REPL: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<12x8xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD0]] [0:10:2, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>} : (tensor<12x8xi32>) -> tensor<5x8xi32>
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<5x8xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[RESHARD1]] <@mesh_a4, [{}, {}]> : tensor<5x8xi32>

  // HALO: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<3x4xi32>, %arg2: tensor<i32>) {
  // HALO:      %[[HOP_SLICE:.*]] = stablehlo.slice %arg1 [0:2, 0:4]
  // HALO-NEXT: %[[CP:.*]] = "stablehlo.collective_permute"(%[[HOP_SLICE]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT: %[[CONCAT:.*]] = stablehlo.concatenate %arg1, %[[CP]], dim = 0
  // HALO-NEXT: %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %arg2, low = [0, 0], high = [1, 0], interior = [0, 0]
  // HALO:      %[[DYN_SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], {{.*}}, sizes = [3, 4]
  // HALO-NEXT: %[[STRIDED:.*]] = stablehlo.slice %[[DYN_SLICE]] [0:3:2, 0:4]
  // HALO-NEXT: sdy.return %[[STRIDED]] : tensor<2x4xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[MC]] [0:5, 0:8]
  // HALO-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{}, {}]> : tensor<5x8xi32>
  %slice = stablehlo.slice %arg0 [0:10:2, 0:8]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>]>}
    : (tensor<12x8xi32>) -> tensor<5x8xi32>

  %0 = sdy.reshard %slice <@mesh_a4, [{}, {}]> : tensor<5x8xi32>

  // CHECK: return %[[RES]] : tensor<5x8xi32>
  return %0 : tensor<5x8xi32>
}

// CHECK-LABEL: func @slice_comm_free
// CHECK-SAME:  (%[[ARG0:.*]]: tensor<4xi32>
func.func @slice_comm_free(
  %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
  -> tensor<3xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:3]
  %0 = stablehlo.slice %arg0 [0:3] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<4xi32>) -> tensor<3xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.all_gather [{"a"}] %[[SLICE]]
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh, [{}]> : tensor<3xi32>
  // CHECK-NEXT: return %[[RES]]
  return %1 : tensor<3xi32>
}

// CHECK-LABEL: func @slice_comm_free_to_one
// CHECK-SAME:  (%[[ARG0:.*]]: tensor<8xi32>
func.func @slice_comm_free_to_one(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
  -> tensor<1xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:1]
  %0 = stablehlo.slice %arg0 [0:1] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<8xi32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.all_gather [{"a"}] %[[SLICE]]
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh, [{}]> : tensor<1xi32>
  // CHECK-NEXT: return %[[RES]]
  return %1 : tensor<1xi32>
}

// CHECK-LABEL: func @slice_partition_partial_dim_with_communication
// CHECK-SAME:  (%[[ARG0:.*]]: tensor<8xi32>
func.func @slice_partition_partial_dim_with_communication(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
  -> tensor<3xi32> {
  // REPL-NEXT:  %[[RESHARD_0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]>
  // REPL-NEXT:  %[[SLICE:.*]] = stablehlo.slice {{.*}} [0:3]
  // REPL-NEXT:  %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}]>

  // HALO-NEXT:  %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:  %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:    %[[S_HOP:.*]] = stablehlo.slice %arg1 [2:4]
  // HALO-NEXT:    %[[CP1:.*]] = "stablehlo.collective_permute"(%[[S_HOP]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:    %[[S_SELF:.*]] = stablehlo.slice %arg1 [0:2]
  // HALO-NEXT:    %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %[[S_SELF]], dim = 0
  // HALO-NEXT:    %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:    %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:    %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:    %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:    %[[C_STRIDE:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:    %[[C_OFFSET:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:    %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:    %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:    %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:    %[[SLICE1:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[ADD]], sizes = [2]
  // HALO-NEXT:    sdy.return %[[SLICE1]] : tensor<2xi32>
  // HALO-NEXT:  }
  // HALO-NEXT:  %[[RES:.*]] = stablehlo.slice %[[MC]] [0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<4xi32>) -> tensor<3xi32>
  %0 = stablehlo.slice %arg0 [0:3] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<8xi32>) -> tensor<3xi32>

 // CHECK-NEXT:  %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh, [{}]> : tensor<3xi32>
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh, [{}]> : tensor<3xi32>
  // CHECK-NEXT:  return %[[AG]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// CHECK-LABEL: func @slice_multidim_mixed
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4x4xi32>
func.func @slice_multidim_mixed(
  %arg0: tensor<4x4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>})
  -> tensor<3x3x2xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}, {}]> : tensor<4x4x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [0:3, 1:4, 1:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}, {}]> : tensor<3x3x2xi32>

  // HALO-NEXT: %[[CST_0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST_0]]) in_shardings=[<@mesh, [{"a"}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%arg1: tensor<2x2x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SELF:.*]] = stablehlo.slice %arg1 [0:2, 1:2, 0:4]
  // HALO-NEXT:   %[[S_HOP:.*]] = stablehlo.slice %arg1 [0:2, 0:1, 0:4]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[S_HOP]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT2:.*]] = stablehlo.concatenate %[[S_SELF]], %[[CP3]], dim = 1
  // HALO-NEXT:   %[[REP_SLICE:.*]] = stablehlo.slice %[[CONCAT2]] [0:2, 0:2, 1:3]
  // HALO-NEXT:   sdy.return %[[REP_SLICE]] : tensor<2x2x2xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:3, 0:3, 0:2]

  %0 = stablehlo.slice %arg0 [0:3, 1:4, 1:3] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>]>
  } : (tensor<4x4x4xi32>) -> tensor<3x3x2xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh, [{}, {}, {}]> : tensor<3x3x2xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}, {}]> : tensor<3x3x2xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<3x3x2xi32>
  return %1 : tensor<3x3x2xi32>
}

// CHECK-LABEL: func @slice_multiple_hops_shift
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x8xi32>
func.func @slice_multiple_hops_shift(
  %arg0: tensor<8x8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
  -> tensor<1x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  %c = stablehlo.constant dense<0> : tensor<i32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {"b"}]> : tensor<8x8xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [5:6, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"b"}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<1x8xi32>

  // HALO-NEXT: %[[CST_0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST_0]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<2x4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [1:2, 0:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[S_SRC]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[4, 0], [5, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   sdy.return %[[CP1]] : tensor<1x4xi32>
  // HALO-NEXT: }
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1, 0:8]

  %0 = stablehlo.slice %arg0 [5:6, 0:8] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>]>
  } : (tensor<8x8xi32>) -> tensor<1x8xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}, {"b"}] %[[RES]] out_sharding=<@mesh_a4, [{}, {}]> : tensor<1x8xi32>
  %1 = sdy.all_gather [{"a"}, {"b"}] %0 out_sharding=<@mesh_a4, [{}, {}]> : tensor<1x8xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<1x8xi32>
  return %1 : tensor<1x8xi32>
}

// The data is on the last shard and only shard 0 holds output, so one
// collective-permute sends the sliced element from shard 7 to shard 0.
// CHECK-LABEL: func @slice_single_source_far_end
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi32>
func.func @slice_single_source_far_end(
  %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a8, [{"a"}]>})
  -> tensor<1xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a8, [{}]> : tensor<16xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [15:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a8, [{"a"}]> : tensor<1xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a8, [{"a"}]>, <@mesh_a8, []>] out_shardings=[<@mesh_a8, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [1:2]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[S_SRC]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[7, 0]]> : tensor<1x2xi64>
  // HALO-NEXT:   sdy.return %[[CP]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<16xi32>, tensor<i32>) -> tensor<8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1]
  %0 = stablehlo.slice %arg0 [15:16] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a8, [{"a"}]>]>
  } : (tensor<16xi32>) -> tensor<1xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh_a8, [{}]> : tensor<1xi32>
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh_a8, [{}]> : tensor<1xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// Same slice, but the operand is a reshard from a replicated tensor. With HALO
// enabled, the replicated single-source slice bypasses the operand reshard and
// slices %arg0 directly with zero communication.
// CHECK-LABEL: func @slice_single_source_far_end_of_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi32>
func.func @slice_single_source_far_end_of_reshard(
  %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a8, [{}]>})
  -> tensor<1xi32> {
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a8, [{"a"}]> : tensor<16xi32>
  %0 = sdy.reshard %arg0 <@mesh_a8, [{"a"}]> : tensor<16xi32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[RESHARD0]] <@mesh_a8, [{}]> : tensor<16xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [15:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>} : (tensor<16xi32>) -> tensor<1xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a8, [{"a"}]> : tensor<1xi32>

  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[ARG0]] [15:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>} : (tensor<16xi32>) -> tensor<1xi32>
  %1 = stablehlo.slice %0 [15:16] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a8, [{"a"}]>]>
  } : (tensor<16xi32>) -> tensor<1xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh_a8, [{}]> : tensor<1xi32>
  %2 = sdy.reshard %1 <@mesh_a8, [{}]> : tensor<1xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<1xi32>
  return %2 : tensor<1xi32>
}

// The operand is a reshard, but the data is on shard 6, only 6 hops from shard
// 0. Such a slice exchanges whole shards hop by hop rather than replicating
// its operand, so it takes the single-source lowering.
// CHECK-LABEL: func @slice_single_source_multi_hop_of_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi32>
func.func @slice_single_source_multi_hop_of_reshard(
  %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a8, [{}]>})
  -> tensor<1xi32> {
  // CHECK-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a8, [{"a"}]> : tensor<16xi32>
  %0 = sdy.reshard %arg0 <@mesh_a8, [{"a"}]> : tensor<16xi32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[RESHARD0]] <@mesh_a8, [{}]> : tensor<16xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [13:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a8, [{"a"}]> : tensor<1xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[RESHARD0]], %[[CST]]) in_shardings=[<@mesh_a8, [{"a"}]>, <@mesh_a8, []>] out_shardings=[<@mesh_a8, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [1:2]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[S_SRC]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[6, 0]]> : tensor<1x2xi64>
  // HALO-NEXT:   sdy.return %[[CP]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<16xi32>, tensor<i32>) -> tensor<8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1]
  %1 = stablehlo.slice %0 [13:14] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a8, [{"a"}]>]>
  } : (tensor<16xi32>) -> tensor<1xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh_a8, [{}]> : tensor<1xi32>
  %2 = sdy.all_gather [{"a"}] %1 out_sharding=<@mesh_a8, [{}]> : tensor<1xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<1xi32>
  return %2 : tensor<1xi32>
}

// The 5 sliced elements are on shard 2. They are padded to 6 and split into
// pieces of 2 for shards 0, 1 and 2: shard 2 keeps its piece and sends the
// other two.
// CHECK-LABEL: func @slice_single_source_among_targets
// CHECK-SAME: (%[[ARG0:.*]]: tensor<24xi32>
func.func @slice_single_source_among_targets(
  %arg0: tensor<24xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<5xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<24xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [12:17] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<5xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<6xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [0:5]
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[S_SRC]], %arg2, low = [0], high = [1], interior = [0]
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[PIECE0:.*]] = stablehlo.slice %[[PAD]] [0:2]
  // HALO-NEXT:   %[[CP0:.*]] = "stablehlo.collective_permute"(%[[PIECE0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[4, 0], [5, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[PIECE1:.*]] = stablehlo.slice %[[PAD]] [2:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[PIECE1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[4, 2], [5, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[C_TARGET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET1:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED1:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET1]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL1:.*]] = stablehlo.select %[[BCAST_PRED1]], %[[CP1]], %[[CP0]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   %[[PIECE2:.*]] = stablehlo.slice %[[PAD]] [4:6]
  // HALO-NEXT:   %[[C_TARGET2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET2:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET2]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED2:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET2]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL2:.*]] = stablehlo.select %[[BCAST_PRED2]], %[[PIECE2]], %[[SEL1]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[SEL2]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<24xi32>, tensor<i32>) -> tensor<8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:5]
  %0 = stablehlo.slice %arg0 [12:17] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<24xi32>) -> tensor<5xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh_a4, [{}]> : tensor<5xi32>
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh_a4, [{}]> : tensor<5xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<5xi32>
  return %1 : tensor<5xi32>
}

// The sliced element is already on shard 0, the only shard that holds output,
// so the slice is communication-free in both REPL and HALO modes.
// CHECK-LABEL: func @slice_single_source_already_on_target
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi32>
func.func @slice_single_source_already_on_target(
  %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<1xi32> {
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.slice %[[ARG0]] [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<16xi32>) -> tensor<1xi32>
  %0 = stablehlo.slice %arg0 [1:2] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<16xi32>) -> tensor<1xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh_a4, [{}]> : tensor<1xi32>
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh_a4, [{}]> : tensor<1xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// Indivisible input (15 on 8 shards) is padded to 16 first, then the single
// element on partially padded shard 7 is sliced and sent to shard 0.
// CHECK-LABEL: func @slice_single_source_indivisible_input
// CHECK-SAME: (%[[ARG0:.*]]: tensor<15xi32>
func.func @slice_single_source_indivisible_input(
  %arg0: tensor<15xi32> {sdy.sharding = #sdy.sharding<@mesh_a8, [{"a"}]>})
  -> tensor<1xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a8, [{}]> : tensor<15xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [14:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a8, [{"a"}]> : tensor<1xi32>

  // HALO-NEXT: %[[CST0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[PAD_IN:.*]] = stablehlo.pad %[[ARG0]], %[[CST0]], low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{"a"}]>]>} : (tensor<15xi32>, tensor<i32>) -> tensor<16xi32>
  // HALO-NEXT: %[[CST1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[PAD_IN]], %[[CST1]]) in_shardings=[<@mesh_a8, [{"a"}]>, <@mesh_a8, []>] out_shardings=[<@mesh_a8, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [0:1]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[S_SRC]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[7, 0]]> : tensor<1x2xi64>
  // HALO-NEXT:   sdy.return %[[CP]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<16xi32>, tensor<i32>) -> tensor<8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1]
  %0 = stablehlo.slice %arg0 [14:15] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a8, [{"a"}]>]>
  } : (tensor<15xi32>) -> tensor<1xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh_a8, [{}]> : tensor<1xi32>
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh_a8, [{}]> : tensor<1xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<1xi32>
  return %1 : tensor<1xi32>
}

// All 8 elements on shard 3 split evenly across all 4 output shards (pieces of
// 2), so neither local padding nor post-manual_computation trimming is needed.
// CHECK-LABEL: func @slice_single_source_all_targets_no_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<32xi32>
func.func @slice_single_source_all_targets_no_pad(
  %arg0: tensor<32xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<32xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [24:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<8xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<8xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[PIECE0:.*]] = stablehlo.slice %arg1 [0:2]
  // HALO-NEXT:   %[[CP0:.*]] = "stablehlo.collective_permute"(%[[PIECE0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[6, 0], [7, 1]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[PIECE1:.*]] = stablehlo.slice %arg1 [2:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[PIECE1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[6, 2], [7, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[C_TARGET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET1:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED1:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET1]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL1:.*]] = stablehlo.select %[[BCAST_PRED1]], %[[CP1]], %[[CP0]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   %[[PIECE2:.*]] = stablehlo.slice %arg1 [4:6]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[PIECE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[6, 4], [7, 5]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[C_TARGET2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET2:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET2]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED2:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET2]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL2:.*]] = stablehlo.select %[[BCAST_PRED2]], %[[CP2]], %[[SEL1]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   %[[PIECE3:.*]] = stablehlo.slice %arg1 [6:8]
  // HALO-NEXT:   %[[C_TARGET3:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET3:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET3]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED3:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET3]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL3:.*]] = stablehlo.select %[[BCAST_PRED3]], %[[PIECE3]], %[[SEL2]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[SEL3]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<32xi32>, tensor<i32>) -> tensor<8xi32>
  %0 = stablehlo.slice %arg0 [24:32] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<32xi32>) -> tensor<8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<8xi32>
  return %0 : tensor<8xi32>
}

// All 8 elements on shard 0 split evenly across all 4 output shards (pieces of
// 2). Target 0 keeps its local slice directly without zero-masking because
// targets 1, 2, and 3 overwrite every non-zero shard.
// CHECK-LABEL: func @slice_single_source_zero_all_targets
// CHECK-SAME: (%[[ARG0:.*]]: tensor<32xi32>
func.func @slice_single_source_zero_all_targets(
  %arg0: tensor<32xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<32xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<8xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<8xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[PIECE0:.*]] = stablehlo.slice %arg1 [0:2]
  // HALO-NEXT:   %[[PIECE1:.*]] = stablehlo.slice %arg1 [2:4]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[PIECE1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[C_TARGET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET1:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED1:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET1]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL1:.*]] = stablehlo.select %[[BCAST_PRED1]], %[[CP1]], %[[PIECE0]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   %[[PIECE2:.*]] = stablehlo.slice %arg1 [4:6]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[PIECE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 4], [1, 5]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[C_TARGET2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET2:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET2]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED2:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET2]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL2:.*]] = stablehlo.select %[[BCAST_PRED2]], %[[CP2]], %[[SEL1]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   %[[PIECE3:.*]] = stablehlo.slice %arg1 [6:8]
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[PIECE3]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 6], [1, 7]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[C_TARGET3:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET3:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET3]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED3:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET3]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL3:.*]] = stablehlo.select %[[BCAST_PRED3]], %[[CP3]], %[[SEL2]] : tensor<2xi1>, tensor<2xi32>
  // HALO-NEXT:   sdy.return %[[SEL3]] : tensor<2xi32>
  // HALO-NEXT: } : (tensor<32xi32>, tensor<i32>) -> tensor<8xi32>
  %0 = stablehlo.slice %arg0 [0:8] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<32xi32>) -> tensor<8xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<8xi32>
  return %0 : tensor<8xi32>
}

// The 3 sliced elements are on shard 7 while output lands on shards 0, 1, and 2
// (sourceShard >= numTargets), so every target requires a collective-permute.
// CHECK-LABEL: func @slice_single_source_all_targets_remote
// CHECK-SAME: (%[[ARG0:.*]]: tensor<32xi32>
func.func @slice_single_source_all_targets_remote(
  %arg0: tensor<32xi32> {sdy.sharding = #sdy.sharding<@mesh_a8, [{"a"}]>})
  -> tensor<3xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a8, [{}]> : tensor<32xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [28:31] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a8, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a8, [{"a"}]>, <@mesh_a8, []>] out_shardings=[<@mesh_a8, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<4xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [0:3]
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[PIECE0:.*]] = stablehlo.slice %[[S_SRC]] [0:1]
  // HALO-NEXT:   %[[CP0:.*]] = "stablehlo.collective_permute"(%[[PIECE0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[7, 0]]> : tensor<1x2xi64>
  // HALO-NEXT:   %[[PIECE1:.*]] = stablehlo.slice %[[S_SRC]] [1:2]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[PIECE1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[7, 1]]> : tensor<1x2xi64>
  // HALO-NEXT:   %[[C_TARGET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET1:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED1:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET1]], dims = [] : (tensor<i1>) -> tensor<1xi1>
  // HALO-NEXT:   %[[SEL1:.*]] = stablehlo.select %[[BCAST_PRED1]], %[[CP1]], %[[CP0]] : tensor<1xi1>, tensor<1xi32>
  // HALO-NEXT:   %[[PIECE2:.*]] = stablehlo.slice %[[S_SRC]] [2:3]
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[PIECE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[7, 2]]> : tensor<1x2xi64>
  // HALO-NEXT:   %[[C_TARGET2:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET2:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET2]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED2:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET2]], dims = [] : (tensor<i1>) -> tensor<1xi1>
  // HALO-NEXT:   %[[SEL2:.*]] = stablehlo.select %[[BCAST_PRED2]], %[[CP2]], %[[SEL1]] : tensor<1xi1>, tensor<1xi32>
  // HALO-NEXT:   sdy.return %[[SEL2]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<32xi32>, tensor<i32>) -> tensor<8xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:3]
  %0 = stablehlo.slice %arg0 [28:31] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a8, [{"a"}]>]>
  } : (tensor<32xi32>) -> tensor<3xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}] %[[RES]] out_sharding=<@mesh_a8, [{}]> : tensor<3xi32>
  %1 = sdy.all_gather [{"a"}] %0 out_sharding=<@mesh_a8, [{}]> : tensor<3xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// 2D slice where both sharded dims take the single-source multi-hop lowering
// back-to-back inside manual_computation.
// CHECK-LABEL: func @slice_single_source_2d_both_dims
// CHECK-SAME: (%[[ARG0:.*]]: tensor<9x20xi32>
func.func @slice_single_source_2d_both_dims(
  %arg0: tensor<9x20xi32> {sdy.sharding = #sdy.sharding<@mesh_a3_b4, [{"a"}, {"b"}]>})
  -> tensor<2x1xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a3_b4, [{}, {}]> : tensor<9x20xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [6:8, 16:17] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a3_b4, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a3_b4, [{"a"}, {"b"}]> : tensor<2x1xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a3_b4, [{"a"}, {"b"}]>, <@mesh_a3_b4, []>] out_shardings=[<@mesh_a3_b4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg1: tensor<3x5xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[S_DIM0:.*]] = stablehlo.slice %arg1 [0:2, 0:5]
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV0:.*]] = stablehlo.constant dense<4> : tensor<ui32>
  // HALO-NEXT:   %[[DIV0:.*]] = stablehlo.divide %[[PID0]], %[[C_DIV0]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD0:.*]] = stablehlo.convert %[[DIV0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[P0_0:.*]] = stablehlo.slice %[[S_DIM0]] [0:1, 0:5]
  // HALO-NEXT:   %[[CP0_0:.*]] = "stablehlo.collective_permute"(%[[P0_0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[8, 0], [9, 1], [10, 2], [11, 3]]> : tensor<4x2xi64>
  // HALO-NEXT:   %[[P0_1:.*]] = stablehlo.slice %[[S_DIM0]] [1:2, 0:5]
  // HALO-NEXT:   %[[CP0_1:.*]] = "stablehlo.collective_permute"(%[[P0_1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[8, 4], [9, 5], [10, 6], [11, 7]]> : tensor<4x2xi64>
  // HALO-NEXT:   %[[C_T0_1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_T0_1:.*]] = stablehlo.compare EQ, %[[SHARD0]], %[[C_T0_1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BP0_1:.*]] = stablehlo.broadcast_in_dim %[[IS_T0_1]], dims = [] : (tensor<i1>) -> tensor<1x5xi1>
  // HALO-NEXT:   %[[SEL0_1:.*]] = stablehlo.select %[[BP0_1]], %[[CP0_1]], %[[CP0_0]] : tensor<1x5xi1>, tensor<1x5xi32>
  // HALO-NEXT:   %[[S_DIM1:.*]] = stablehlo.slice %[[SEL0_1]] [0:1, 1:2]
  // HALO-NEXT:   %[[CP1_0:.*]] = "stablehlo.collective_permute"(%[[S_DIM1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[3, 0], [7, 4], [11, 8]]> : tensor<3x2xi64>
  // HALO-NEXT:   sdy.return %[[CP1_0]] : tensor<1x1xi32>
  // HALO-NEXT: } : (tensor<9x20xi32>, tensor<i32>) -> tensor<3x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:2, 0:1]
  %0 = stablehlo.slice %arg0 [6:8, 16:17] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a3_b4, [{"a"}, {"b"}]>]>
  } : (tensor<9x20xi32>) -> tensor<2x1xi32>

  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}, {"b"}] %[[RES]] out_sharding=<@mesh_a3_b4, [{}, {}]> : tensor<2x1xi32>
  %1 = sdy.all_gather [{"a"}, {"b"}] %0 out_sharding=<@mesh_a3_b4, [{}, {}]> : tensor<2x1xi32>

  // CHECK-NEXT: return %[[AG]] : tensor<2x1xi32>
  return %1 : tensor<2x1xi32>
}

// 1-hop single-source slice from shard 0: sending 1 row to shard 1 is strictly
// cheaper than a 31-row sliced-halo exchange.
// CHECK-LABEL: func @slice_single_source_one_hop_source_zero
// CHECK-SAME: (%[[ARG0:.*]]: tensor<64x256xf32>
func.func @slice_single_source_one_hop_source_zero(
  %arg0: tensor<64x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
  -> (tensor<2x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<64x256xf32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [0:2, 0:256] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {}]> : tensor<2x256xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {}]>] manual_axes={"a"} (%arg1: tensor<32x256xf32>, %arg2: tensor<f32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [0:2, 0:256]
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[PIECE0:.*]] = stablehlo.slice %[[S_SRC]] [0:1, 0:256]
  // HALO-NEXT:   %[[PIECE1:.*]] = stablehlo.slice %[[S_SRC]] [1:2, 0:256]
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[PIECE1]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>
  // HALO-SAME:     : (tensor<1x256xf32>) -> tensor<1x256xf32>
  // HALO-NEXT:   %[[C_TARGET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET1:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED1:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET1]], dims = [] : (tensor<i1>) -> tensor<1x256xi1>
  // HALO-NEXT:   %[[SEL1:.*]] = stablehlo.select %[[BCAST_PRED1]], %[[CP1]], %[[PIECE0]] : tensor<1x256xi1>, tensor<1x256xf32>
  // HALO-NEXT:   sdy.return %[[SEL1]] : tensor<1x256xf32>
  // HALO-NEXT: } : (tensor<64x256xf32>, tensor<f32>) -> tensor<2x256xf32>
  %0 = stablehlo.slice %arg0 [0:2, 0:256] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<64x256xf32>) -> tensor<2x256xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<2x256xf32>
  return %0 : tensor<2x256xf32>
}

// 1-hop single-source slice from non-zero shard 1 (sourceShard < numTargets <
// shardCount, leftHops == 1 and rightHops == 1): sends 2 elements to shard 0
// instead of 28 left-halo + 2 right-halo elements.
// CHECK-LABEL: func @slice_single_source_one_hop_nonzero_source
// CHECK-SAME: (%[[ARG0:.*]]: tensor<96xf32>
func.func @slice_single_source_one_hop_nonzero_source(
  %arg0: tensor<96xf32> {sdy.sharding = #sdy.sharding<@mesh_a3_b4, [{"a"}]>})
  -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh_a3_b4, [{"a"}]>}) {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a3_b4, [{}]> : tensor<96xf32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [32:36] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a3_b4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a3_b4, [{"a"}]> : tensor<4xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a3_b4, [{"a"}]>, <@mesh_a3_b4, []>] out_shardings=[<@mesh_a3_b4, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<32xf32>, %arg2: tensor<f32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [0:4]
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<4> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[PIECE0:.*]] = stablehlo.slice %[[S_SRC]] [0:2]
  // HALO-NEXT:   %[[CP0:.*]] = "stablehlo.collective_permute"(%[[PIECE0]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[4, 0], [5, 1], [6, 2], [7, 3]]> : tensor<4x2xi64>
  // HALO-SAME:     : (tensor<2xf32>) -> tensor<2xf32>
  // HALO-NEXT:   %[[PIECE1:.*]] = stablehlo.slice %[[S_SRC]] [2:4]
  // HALO-NEXT:   %[[C_TARGET1:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_TARGET1:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_TARGET1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[BCAST_PRED1:.*]] = stablehlo.broadcast_in_dim %[[IS_TARGET1]], dims = [] : (tensor<i1>) -> tensor<2xi1>
  // HALO-NEXT:   %[[SEL1:.*]] = stablehlo.select %[[BCAST_PRED1]], %[[PIECE1]], %[[CP0]] : tensor<2xi1>, tensor<2xf32>
  // HALO-NEXT:   sdy.return %[[SEL1]] : tensor<2xf32>
  // HALO-NEXT: } : (tensor<96xf32>, tensor<f32>) -> tensor<6xf32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:4]
  %0 = stablehlo.slice %arg0 [32:36] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a3_b4, [{"a"}]>]>
  } : (tensor<96xf32>) -> tensor<4xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// 1-hop single-source slice where sourceShard >= numTargets (shard 1 -> shard
// 0): sends 1 element instead of a 32-element right halo, without masking.
// CHECK-LABEL: func @slice_single_source_one_hop_all_targets_remote
// CHECK-SAME: (%[[ARG0:.*]]: tensor<64xf32>
func.func @slice_single_source_one_hop_all_targets_remote(
  %arg0: tensor<64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
  -> (tensor<1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<64xf32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [63:64] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}]> : tensor<1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<32xf32>, %arg2: tensor<f32>) {
  // HALO-NEXT:   %[[S_SRC:.*]] = stablehlo.slice %arg1 [31:32]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[S_SRC]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>
  // HALO-SAME:     : (tensor<1xf32>) -> tensor<1xf32>
  // HALO-NEXT:   sdy.return %[[CP]] : tensor<1xf32>
  // HALO-NEXT: } : (tensor<64xf32>, tensor<f32>) -> tensor<2xf32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1]
  %0 = stablehlo.slice %arg0 [63:64] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<64xf32>) -> tensor<1xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<1xf32>
  return %0 : tensor<1xf32>
}

// The single output element is already on shard 0 and shard 1 holds only
// padding, so the slice is communication-free in both REPL and HALO modes.
// CHECK-LABEL: func @slice_single_source_one_hop_no_remote_targets
// CHECK-SAME: (%[[ARG0:.*]]: tensor<64xf32>
func.func @slice_single_source_one_hop_no_remote_targets(
  %arg0: tensor<64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
  -> (tensor<1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.slice %[[ARG0]] [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<64xf32>) -> tensor<1xf32>
  %0 = stablehlo.slice %arg0 [1:2] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<64xf32>) -> tensor<1xf32>

  // CHECK-NEXT: return %[[RES]] : tensor<1xf32>
  return %0 : tensor<1xf32>
}

// The slice reads shards 2 and 3 and shard 0 is 2 hops from its data, so whole
// shards are exchanged one hop at a time.
// CHECK-LABEL: func @slice_two_sources_multiple_hops
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>
func.func @slice_two_sources_multiple_hops(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<3xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<8xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [5:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%arg1: tensor<2xi32>, %arg2: tensor<i32>) {
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%arg1)
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[4, 0], [5, 1], [6, 2], [7, 3]]> : tensor<4x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %arg1, %[[CP1]], %[[CP2]], dim = 0
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<5> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[SHARD]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DYN_SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[ADD]], sizes = [1]
  // HALO-NEXT:   sdy.return %[[DYN_SLICE]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<8xi32>, tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:3]
  %0 = stablehlo.slice %arg0 [5:8] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<8xi32>) -> tensor<3xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}]> : tensor<3xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<3xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// The 2 sliced elements are on the last shard, 7 hops from shard 0, but the
// slice is strided, so its operand is still replicated.
// CHECK-LABEL: func @strided_slice_single_source_far_end
// CHECK-SAME: (%[[ARG0:.*]]: tensor<32xi32>
func.func @strided_slice_single_source_far_end(
  %arg0: tensor<32xi32> {sdy.sharding = #sdy.sharding<@mesh_a8, [{"a"}]>})
  -> tensor<2xi32> {
  // CHECK-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a8, [{}]> : tensor<32xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [28:32:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a8, [{}]>]>} : (tensor<32xi32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a8, [{"a"}]> : tensor<2xi32>
  %0 = stablehlo.slice %arg0 [28:32:2] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a8, [{"a"}]>]>
  } : (tensor<32xi32>) -> tensor<2xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh_a8, [{}]> : tensor<2xi32>
  %1 = sdy.reshard %0 <@mesh_a8, [{}]> : tensor<2xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<2xi32>
  return %1 : tensor<2xi32>
}

// Shard 0 reads [1..3] and shard 1 reads [4..6], so the slice is
// communication-free and bypasses both replication and manual_computation.
// CHECK-LABEL: func @slice_comm_free_non_uniform_zero_hops
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
// CHECK-SAME: -> (tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
func.func @slice_comm_free_non_uniform_zero_hops(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>})
    -> (tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [1:7, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x4xi32>) -> tensor<6x4xi32>
  %0 = stablehlo.slice %arg0 [1:7, 0:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {}]>]>
  } : (tensor<8x4xi32>) -> tensor<6x4xi32>

  // CHECK-NEXT: return %[[SLICE]] : tensor<6x4xi32>
  return %0 : tensor<6x4xi32>
}

// CHECK-LABEL: func @slice_comm_free_to_one_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32>
func.func @slice_comm_free_to_one_and_comm(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<1x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<4x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD]] [0:1, 1:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}]> : tensor<1x3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<2x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE0:.*]] = stablehlo.slice %[[ARG1]] [0:1, 0:2]
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.slice %[[SLICE0]] [0:1, 1:2]
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.slice %[[SLICE0]] [0:1, 0:1]
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[SLICE1]], %[[CP]], dim = 1
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<1x2xi32>
  // HALO-NEXT: } : (tensor<4x4xi32>, tensor<i32>) -> tensor<2x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1, 0:3]
  %0 = stablehlo.slice %arg0 [0:1, 1:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4x4xi32>) -> tensor<1x3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<1x3xi32>
  return %0 : tensor<1x3xi32>
}

// The sliced shard is replicated right after the slice, so shard 1 keeps its
// data, every other shard sends zeros, and one all-reduce replicates it. The
// operand is never all-gathered.
// CHECK-LABEL: func @slice_single_source_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32>
func.func @slice_single_source_replicated(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<3xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [3:6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@mesh_a4, [{"a"}]>] out_shardings=[<@mesh_a4, [{}], unreduced={"a"}>] manual_axes={"a", "b"} (%arg1: tensor<3xi32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SRC:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_SRC:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_SRC]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0> : tensor<3xi32>
  // HALO-NEXT:   %[[SEL:.*]] = stablehlo.select %[[IS_SRC]], %arg1, %[[ZEROS]] : tensor<i1>, tensor<3xi32>
  // HALO-NEXT:   sdy.return %[[SEL]] : tensor<3xi32>
  // HALO-NEXT: } : (tensor<12xi32>) -> tensor<3xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.all_reduce {"a"} %[[MC]] out_sharding=<@mesh_a4, [{}]> : tensor<3xi32>
  %0 = stablehlo.slice %arg0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}]> : tensor<3xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<3xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// Only part of shard 1 is sliced along dim 0, dim 1 keeps its sharding, and
// dim 2 is unsharded and sliced locally in the same local slice op.
// CHECK-LABEL: func @slice_single_source_replicated_partial_shard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<6x10x7xi32>
func.func @slice_single_source_replicated_partial_shard(
  %arg0: tensor<6x10x7xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>})
  -> (tensor<2x10x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}, {}]> : tensor<6x10x7xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [4:6, 0:10, 2:5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}, {}]> : tensor<2x10x3xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@mesh, [{"a"}, {"b"}, {}]>] out_shardings=[<@mesh, [{}, {"b"}, {}], unreduced={"a"}>] manual_axes={"a", "b"} (%arg1: tensor<3x5x7xi32>) {
  // HALO-NEXT:   %[[S_LOCAL:.*]] = stablehlo.slice %arg1 [1:3, 0:5, 2:5] : (tensor<3x5x7xi32>) -> tensor<2x5x3xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SRC:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_SRC:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_SRC]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0> : tensor<2x5x3xi32>
  // HALO-NEXT:   %[[SEL:.*]] = stablehlo.select %[[IS_SRC]], %[[S_LOCAL]], %[[ZEROS]] : tensor<i1>, tensor<2x5x3xi32>
  // HALO-NEXT:   sdy.return %[[SEL]] : tensor<2x5x3xi32>
  // HALO-NEXT: } : (tensor<6x10x7xi32>) -> tensor<2x10x3xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.all_reduce {"a"} %[[MC]] out_sharding=<@mesh, [{}, {"b"}, {}]> : tensor<2x10x3xi32>
  %0 = stablehlo.slice %arg0 [4:6, 0:10, 2:5] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>]>
  } : (tensor<6x10x7xi32>) -> tensor<2x10x3xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh, [{}, {"b"}, {}]> : tensor<2x10x3xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {"b"}, {}]> : tensor<2x10x3xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<2x10x3xi32>
  return %1 : tensor<2x10x3xi32>
}

// Both dims read a single shard and are replicated, so the mask covers both
// and the all-reduce runs over both axes.
// CHECK-LABEL: func @slice_single_source_replicated_both_dims
// CHECK-SAME: (%[[ARG0:.*]]: tensor<6x10xi32>
func.func @slice_single_source_replicated_both_dims(
  %arg0: tensor<6x10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> tensor<3x5xi32> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<6x10xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [3:6, 0:5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}]> : tensor<3x5xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>] out_shardings=[<@mesh, [{}, {}], unreduced={"a", "b"}>] manual_axes={"a", "b"} (%arg1: tensor<3x5xi32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD0:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SRC0:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_SRC0:.*]] = stablehlo.compare EQ, %[[SHARD0]], %[[C_SRC0]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[C_REM:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[PID]], %[[C_REM]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD1:.*]] = stablehlo.convert %[[REM]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SRC1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[IS_SRC1:.*]] = stablehlo.compare EQ, %[[SHARD1]], %[[C_SRC1]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[IS_SRC:.*]] = stablehlo.and %[[IS_SRC0]], %[[IS_SRC1]] : tensor<i1>
  // HALO-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0> : tensor<3x5xi32>
  // HALO-NEXT:   %[[SEL:.*]] = stablehlo.select %[[IS_SRC]], %arg1, %[[ZEROS]] : tensor<i1>, tensor<3x5xi32>
  // HALO-NEXT:   sdy.return %[[SEL]] : tensor<3x5xi32>
  // HALO-NEXT: } : (tensor<6x10xi32>) -> tensor<3x5xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.all_reduce {"a", "b"} %[[MC]] out_sharding=<@mesh, [{}, {}]> : tensor<3x5xi32>
  %0 = stablehlo.slice %arg0 [3:6, 0:5] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<6x10xi32>) -> tensor<3x5xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh, [{}, {}]> : tensor<3x5xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<3x5xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<3x5xi32>
  return %1 : tensor<3x5xi32>
}

// The operand is a reshard from a sharded tensor and the slice is 3 hops away
// (max distance on 4 shards). It still lowers directly via all-reduce instead
// of replicating the operand into an all-gather of %arg0.
// CHECK-LABEL: func @slice_single_source_replicated_of_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32>
func.func @slice_single_source_replicated_of_reshard(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(1)2}]>})
  -> tensor<3xi32> {
  // CHECK-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>
  %0 = sdy.reshard %arg0 <@mesh_a4, [{"a"}]> : tensor<12xi32>

  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[RESHARD0]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [9:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<3xi32>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[RESHARD0]]) in_shardings=[<@mesh_a4, [{"a"}]>] out_shardings=[<@mesh_a4, [{}], unreduced={"a"}>] manual_axes={"a", "b"} (%arg1: tensor<3xi32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SRC:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[IS_SRC:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_SRC]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0> : tensor<3xi32>
  // HALO-NEXT:   %[[SEL:.*]] = stablehlo.select %[[IS_SRC]], %arg1, %[[ZEROS]] : tensor<i1>, tensor<3xi32>
  // HALO-NEXT:   sdy.return %[[SEL]] : tensor<3xi32>
  // HALO-NEXT: } : (tensor<12xi32>) -> tensor<3xi32>
  // HALO-NEXT: %[[RES:.*]] = sdy.all_reduce {"a"} %[[MC]] out_sharding=<@mesh_a4, [{}]> : tensor<3xi32>
  %1 = stablehlo.slice %0 [9:12] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}]> : tensor<3xi32>
  %2 = sdy.reshard %1 <@mesh_a4, [{}]> : tensor<3xi32>

  // CHECK-NEXT: return %[[RS]] : tensor<3xi32>
  return %2 : tensor<3xi32>
}

// Two slices of the same tensor each get their own all-reduce. There is no
// shared replication of %arg0 for a later pass to merge.
// CHECK-LABEL: func @slice_single_source_replicated_two_slices
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32>
func.func @slice_single_source_replicated_two_slices(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> (tensor<3xi32>, tensor<3xi32>) {
  // HALO-NEXT: %[[MC0:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@mesh_a4, [{"a"}]>] out_shardings=[<@mesh_a4, [{}], unreduced={"a"}>] manual_axes={"a", "b"}
  // HALO:      %[[AR0:.*]] = sdy.all_reduce {"a"} %[[MC0]] out_sharding=<@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: %[[RS0:.*]] = sdy.reshard %[[AR0]] <@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: %[[MC1:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@mesh_a4, [{"a"}]>] out_shardings=[<@mesh_a4, [{}], unreduced={"a"}>] manual_axes={"a", "b"}
  // HALO:      %[[AR1:.*]] = sdy.all_reduce {"a"} %[[MC1]] out_sharding=<@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: %[[RS1:.*]] = sdy.reshard %[[AR1]] <@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: return %[[RS0]], %[[RS1]] : tensor<3xi32>, tensor<3xi32>
  %0 = stablehlo.slice %arg0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<3xi32>
  %2 = stablehlo.slice %arg0 [9:12] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>
  %3 = sdy.reshard %2 <@mesh_a4, [{}]> : tensor<3xi32>
  return %1, %3 : tensor<3xi32>, tensor<3xi32>
}

// CHECK-LABEL: func @slice_single_source_replicated_complex
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xcomplex<f32>>
func.func @slice_single_source_replicated_complex(
  %arg0: tensor<12xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<3xcomplex<f32>> {
  // REPL-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<12xcomplex<f32>>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD1]] [3:6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>}
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<3xcomplex<f32>>

  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@mesh_a4, [{"a"}]>] out_shardings=[<@mesh_a4, [{}], unreduced={"a"}>] manual_axes={"a", "b"} (%arg1: tensor<3xcomplex<f32>>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[SHARD:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_SRC:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[IS_SRC:.*]] = stablehlo.compare EQ, %[[SHARD]], %[[C_SRC]] : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // HALO-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<3xcomplex<f32>>
  // HALO-NEXT:   %[[SEL:.*]] = stablehlo.select %[[IS_SRC]], %arg1, %[[ZEROS]] : tensor<i1>, tensor<3xcomplex<f32>>
  // HALO-NEXT:   sdy.return %[[SEL]] : tensor<3xcomplex<f32>>
  // HALO-NEXT: } : (tensor<12xcomplex<f32>>) -> tensor<3xcomplex<f32>>
  // HALO-NEXT: %[[RES:.*]] = sdy.all_reduce {"a"} %[[MC]] out_sharding=<@mesh_a4, [{}]> : tensor<3xcomplex<f32>>
  %0 = stablehlo.slice %arg0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xcomplex<f32>>) -> tensor<3xcomplex<f32>>

  // CHECK-NEXT: %[[RS:.*]] = sdy.reshard %[[RES]] <@mesh_a4, [{}]> : tensor<3xcomplex<f32>>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<3xcomplex<f32>>

  // CHECK-NEXT: return %[[RS]] : tensor<3xcomplex<f32>>
  return %1 : tensor<3xcomplex<f32>>
}

// i1 has no SUM all-reduce, so the slice keeps using HALO exchange.
// CHECK-LABEL: func @slice_single_source_replicated_bool
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi1>
func.func @slice_single_source_replicated_bool(
  %arg0: tensor<12xi1> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
  -> tensor<3xi1> {
  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<false> : tensor<i1>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"}
  // HALO:      stablehlo.collective_permute
  // HALO-NOT:  sdy.all_reduce
  %0 = stablehlo.slice %arg0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi1>) -> tensor<3xi1>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<3xi1>
  return %1 : tensor<3xi1>
}

// When the operand is a reshard from a tensor already equivalent to the
// replicated output sharding on the same mesh, slice that input directly with
// zero communication (even for 1-hop slices) and erase the dead reshard.
// CHECK-LABEL: func @slice_single_source_replicated_bypass_operand_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32>
func.func @slice_single_source_replicated_bypass_operand_reshard(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}]>})
  -> tensor<3xi32> {
  // HALO-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [3:6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<12xi32>) -> tensor<3xi32>
  // HALO-NEXT: %[[RS:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: return %[[RS]] : tensor<3xi32>
  %0 = sdy.reshard %arg0 <@mesh_a4, [{"a"}]> : tensor<12xi32>
  %1 = stablehlo.slice %0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>
  %2 = sdy.reshard %1 <@mesh_a4, [{}]> : tensor<3xi32>
  return %2 : tensor<3xi32>
}

// Multi-use operand reshard: bypasses the reshard for the replicated slice
// while keeping the reshard alive for its other user.
// CHECK-LABEL: func @slice_single_source_replicated_bypass_multi_use_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32>
func.func @slice_single_source_replicated_bypass_multi_use_reshard(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}]>})
  -> (tensor<3xi32>, tensor<12xi32>) {
  // HALO-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>
  // HALO-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [3:6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<12xi32>) -> tensor<3xi32>
  // HALO-NEXT: %[[RS:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: return %[[RS]], %[[RESHARD0]] : tensor<3xi32>, tensor<12xi32>
  %0 = sdy.reshard %arg0 <@mesh_a4, [{"a"}]> : tensor<12xi32>
  %1 = stablehlo.slice %0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>
  %2 = sdy.reshard %1 <@mesh_a4, [{}]> : tensor<3xi32>
  return %2, %0 : tensor<3xi32>, tensor<12xi32>
}

// Cross-mesh operand reshard (different mesh on source vs slice): do not
// bypass; lower via manual_computation + all_reduce.
// CHECK-LABEL: func @slice_single_source_replicated_cross_mesh_operand_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32>
func.func @slice_single_source_replicated_cross_mesh_operand_reshard(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
  -> tensor<3xi32> {
  // HALO-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"a"}]> : tensor<12xi32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[RESHARD0]]) in_shardings=[<@mesh_a4, [{"a"}]>] out_shardings=[<@mesh_a4, [{}], unreduced={"a"}>] manual_axes={"a", "b"}
  // HALO:      %[[AR:.*]] = sdy.all_reduce {"a"} %[[MC]] out_sharding=<@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: %[[RS:.*]] = sdy.reshard %[[AR]] <@mesh_a4, [{}]> : tensor<3xi32>
  // HALO-NEXT: return %[[RS]] : tensor<3xi32>
  %0 = sdy.reshard %arg0 <@mesh_a4, [{"a"}]> : tensor<12xi32>
  %1 = stablehlo.slice %0 [3:6] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<3xi32>
  %2 = sdy.reshard %1 <@mesh_a4, [{}]> : tensor<3xi32>
  return %2 : tensor<3xi32>
}

// Strided indivisible slice [1:7:2] on 4 shards (sIn=2, sOut=1): shards 0, 1,
// and 2 read local index 1, and shard 3 is inactive. Communication-free.
// CHECK-LABEL: func @slice_comm_free_strided_indivisible
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) -> tensor<3xi32>
func.func @slice_comm_free_strided_indivisible(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
    -> tensor<3xi32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [1:7:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>) -> tensor<3xi32>
  %0 = stablehlo.slice %arg0 [1:7:2] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<8xi32>) -> tensor<3xi32>

  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{}]> : tensor<3xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<3xi32>
  return %1 : tensor<3xi32>
}

// Non-uniform strided slice [0:10:3] on 2 shards (sIn=5, sOut=2): shard 0 reads
// {0, 3} and shard 1 reads {6, 9}. Communication-free.
// CHECK-LABEL: func @slice_comm_free_strided_non_uniform
// CHECK-SAME: (%[[ARG0:.*]]: tensor<10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
// CHECK-SAME: -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
func.func @slice_comm_free_strided_non_uniform(
    %arg0: tensor<10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:10:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : (tensor<10xi32>) -> tensor<4xi32>
  %0 = stablehlo.slice %arg0 [0:10:3] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}]>]>
  } : (tensor<10xi32>) -> tensor<4xi32>

  // CHECK-NEXT: return %[[SLICE]] : tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Empty slice on a sharded dimension is communication-free regardless of start
// and stride.
// CHECK-LABEL: func @slice_comm_free_empty
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
// CHECK-SAME: -> (tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
func.func @slice_comm_free_empty(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
    -> (tensor<0xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [5:5:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<8xi32>) -> tensor<0xi32>
  %0 = stablehlo.slice %arg0 [5:5:2] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<8xi32>) -> tensor<0xi32>

  // CHECK-NEXT: return %[[SLICE]] : tensor<0xi32>
  return %0 : tensor<0xi32>
}

// Mixed 2D slice: dim 0 is communication-free [1:2] (static local slice at
// offset 1) while dim 1 requires HALO exchange.
// CHECK-LABEL: func @slice_comm_free_nonzero_start_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<1x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @slice_comm_free_nonzero_start_and_comm(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<1x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<4x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD]] [1:2, 1:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<4x4xi32>) -> tensor<1x3xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}]> : tensor<1x3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<2x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE0:.*]] = stablehlo.slice %[[ARG1]] [1:2, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x2xi32>) -> tensor<1x2xi32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.slice %[[SLICE0]] [0:1, 1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x2xi32>) -> tensor<1x1xi32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.slice %[[SLICE0]] [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x2xi32>) -> tensor<1x1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<1x1xi32>) -> tensor<1x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[SLICE1]], %[[CP]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x1xi32>, tensor<1x1xi32>) -> tensor<1x2xi32>
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<1x2xi32>
  // HALO-NEXT: } : (tensor<4x4xi32>, tensor<i32>) -> tensor<2x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<2x4xi32>) -> tensor<1x3xi32>
  %0 = stablehlo.slice %arg0 [1:2, 1:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<4x4xi32>) -> tensor<1x3xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x3xi32>
  return %0 : tensor<1x3xi32>
}

// Mixed 2D slice: dim 0 is non-uniform communication-free [1:7] (zero-hop
// dynamic_slice) while dim 1 requires HALO exchange.
// CHECK-LABEL: func @slice_comm_free_non_uniform_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<6x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @slice_comm_free_non_uniform_and_comm(
  %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<6x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<8x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD]] [1:7, 1:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x4xi32>) -> tensor<6x3xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}]> : tensor<6x3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<4x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DYN:.*]] = stablehlo.dynamic_slice %[[ARG1]], %[[ADD]], %[[C_ZERO]], sizes = [3, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x2xi32>, tensor<i32>, tensor<i32>) -> tensor<3x2xi32>
  // HALO-NEXT:   %[[S_SELF:.*]] = stablehlo.slice %[[DYN]] [0:3, 1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x2xi32>) -> tensor<3x1xi32>
  // HALO-NEXT:   %[[S_HOP:.*]] = stablehlo.slice %[[DYN]] [0:3, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x2xi32>) -> tensor<3x1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[S_HOP]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<3x1xi32>) -> tensor<3x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[S_SELF]], %[[CP]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x1xi32>, tensor<3x1xi32>) -> tensor<3x2xi32>
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<3x2xi32>
  // HALO-NEXT: } : (tensor<8x4xi32>, tensor<i32>) -> tensor<6x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:6, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<6x4xi32>) -> tensor<6x3xi32>
  %0 = stablehlo.slice %arg0 [1:7, 1:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x4xi32>) -> tensor<6x3xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<6x3xi32>
  return %0 : tensor<6x3xi32>
}

// Mixed 2D slice where dim 0 is strided communication-free [0:8:2] and dim 1
// requires communication [1:4]: REPL keeps dim 0 sharded and replicates only
// dim 1, while HALO slices dim 0 locally inside manual_computation and runs
// HALO exchange on dim 1.
// CHECK-LABEL: func @slice_comm_free_strided_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @slice_comm_free_strided_and_comm(
  %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<8x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD]] [0:8:2, 1:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x4xi32>) -> tensor<4x3xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}]> : tensor<4x3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<4x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE0:.*]] = stablehlo.slice %[[ARG1]] [0:3, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x2xi32>) -> tensor<3x2xi32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.slice %[[SLICE0]] [0:3, 1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x2xi32>) -> tensor<3x1xi32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.slice %[[SLICE0]] [0:3, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x2xi32>) -> tensor<3x1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<3x1xi32>) -> tensor<3x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[SLICE1]], %[[CP]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x1xi32>, tensor<3x1xi32>) -> tensor<3x2xi32>
  // HALO-NEXT:   %[[STRIDED:.*]] = stablehlo.slice %[[CONCAT]] [0:3:2, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<3x2xi32>) -> tensor<2x2xi32>
  // HALO-NEXT:   sdy.return %[[STRIDED]] : tensor<2x2xi32>
  // HALO-NEXT: } : (tensor<8x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:4, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x4xi32>) -> tensor<4x3xi32>
  %0 = stablehlo.slice %arg0 [0:8:2, 1:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x4xi32>) -> tensor<4x3xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<4x3xi32>
  return %0 : tensor<4x3xi32>
}

// Indivisible strided slice [1:6:4] on tensor<12xi32> with 4 shards (out=2,
// paddedOut=4) cannot expand its global limit (1 + 3*4 + 1 = 14 > 12), so it is
// not treated as communication-free.
// CHECK-LABEL: func @slice_indivisible_large_stride_not_comm_free
// CHECK-SAME: (%[[ARG0:.*]]: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>}) -> tensor<2xi32>
func.func @slice_indivisible_large_stride_not_comm_free(
    %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}]>})
    -> tensor<2xi32> {
  // REPL-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}]> : tensor<12xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD0]] [1:6:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<12xi32>) -> tensor<2xi32>
  // REPL-NEXT: %[[SLICE_OUT:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}]> : tensor<2xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}]>] manual_axes={"a"} (%[[MC_IN:.*]]: tensor<3xi32>, %[[MC_PAD:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[TRIM_L:.*]] = stablehlo.slice %[[MC_IN]] [1:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>) -> tensor<2xi32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_IN]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<1xi32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[TRIM_L]], %[[CP_R]], dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<2xi32>, tensor<1xi32>) -> tensor<3xi32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_PAD]], low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<3xi32>, tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[DSLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[ADD]], sizes = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<1xi32>
  // HALO-NEXT:   sdy.return %[[DSLICE]] : tensor<1xi32>
  // HALO-NEXT: } : (tensor<12xi32>, tensor<i32>) -> tensor<4xi32>
  // HALO-NEXT: %[[SLICE_OUT:.*]] = stablehlo.slice %[[MC]] [0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}]>]>} : (tensor<4xi32>) -> tensor<2xi32>
  %0 = stablehlo.slice %arg0 [1:6:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}]>]>
  } : (tensor<12xi32>) -> tensor<2xi32>

  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE_OUT]] <@mesh_a4, [{}]> : tensor<2xi32>
  %1 = sdy.reshard %0 <@mesh_a4, [{}]> : tensor<2xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<2xi32>
  return %1 : tensor<2xi32>
}

// Mixed 2D slice: dim 0 is an empty communication-free slice [5:5:2] (sOut=0,
// local static slice [0:0]) while dim 1 requires HALO exchange [1:4].
// CHECK-LABEL: func @slice_comm_free_empty_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<0x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
func.func @slice_comm_free_empty_and_comm(
    %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
    -> (tensor<0x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}]> : tensor<8x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD]] [5:5:2, 1:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}]>]>} : (tensor<8x4xi32>) -> tensor<0x3xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh, [{"a"}, {"b"}]> : tensor<0x3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh, [{"a"}, {"b"}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<4x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[SLICE0:.*]] = stablehlo.slice %[[ARG1]] [0:0, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x2xi32>) -> tensor<0x2xi32>
  // HALO-NEXT:   %[[SLICE1:.*]] = stablehlo.slice %[[SLICE0]] [0:0, 1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<0x2xi32>) -> tensor<0x1xi32>
  // HALO-NEXT:   %[[SLICE2:.*]] = stablehlo.slice %[[SLICE0]] [0:0, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<0x2xi32>) -> tensor<0x1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[SLICE2]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<0x1xi32>) -> tensor<0x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[SLICE1]], %[[CP]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<0x1xi32>, tensor<0x1xi32>) -> tensor<0x2xi32>
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<0x2xi32>
  // HALO-NEXT: } : (tensor<8x4xi32>, tensor<i32>) -> tensor<0x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:0, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : (tensor<0x4xi32>) -> tensor<0x3xi32>
  %0 = stablehlo.slice %arg0 [5:5:2, 1:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>
  } : (tensor<8x4xi32>) -> tensor<0x3xi32>

  // CHECK-NEXT: return %[[RES]] : tensor<0x3xi32>
  return %0 : tensor<0x3xi32>
}

// Mixed 2D slice: dim 0 is non-uniform communication-free [3:5] with inactive
// trailing shards 2 and 3, while dim 1 requires HALO exchange [1:4]. HALO
// clamps negative dim-0 offsets to 0 without emitting a stablehlo.pad.
// CHECK-LABEL: func @slice_comm_free_non_uniform_inactive_shard_and_comm
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
// CHECK-SAME: -> (tensor<2x3xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
func.func @slice_comm_free_non_uniform_inactive_shard_and_comm(
    %arg0: tensor<16x4xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>})
    -> (tensor<2x3xi32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"a"}, {}]> : tensor<16x4xi32>
  // REPL-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[RESHARD]] [3:5, 1:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {}]>]>} : (tensor<16x4xi32>) -> tensor<2x3xi32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[SLICE]] <@mesh_a4, [{"a"}, {"b"}]> : tensor<2x3xi32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a"}, {"b"}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a"}, {"b"}]>] manual_axes={"a", "b"} (%[[ARG1:.*]]: tensor<4x2xi32>, %[[ARG2:.*]]: tensor<i32>) {
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-3> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[ADD]], %[[C_ZERO]] : tensor<i32>
  // HALO-NEXT:   %[[DYN:.*]] = stablehlo.dynamic_slice %[[ARG1]], %[[MAX]], %[[C_ZERO]], sizes = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<4x2xi32>, tensor<i32>, tensor<i32>) -> tensor<1x2xi32>
  // HALO-NEXT:   %[[S_SELF:.*]] = stablehlo.slice %[[DYN]] [0:1, 1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1x2xi32>) -> tensor<1x1xi32>
  // HALO-NEXT:   %[[S_HOP:.*]] = stablehlo.slice %[[DYN]] [0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1x2xi32>) -> tensor<1x1xi32>
  // HALO-NEXT:   %[[CP:.*]] = "stablehlo.collective_permute"(%[[S_HOP]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2], [5, 4], [7, 6]]> : tensor<4x2xi64>}> : (tensor<1x1xi32>) -> tensor<1x1xi32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[S_SELF]], %[[CP]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}]>]>} : (tensor<1x1xi32>, tensor<1x1xi32>) -> tensor<1x2xi32>
  // HALO-NEXT:   sdy.return %[[CONCAT]] : tensor<1x2xi32>
  // HALO-NEXT: } : (tensor<16x4xi32>, tensor<i32>) -> tensor<4x4xi32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:2, 0:3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a"}, {"b"}]>]>} : (tensor<4x4xi32>) -> tensor<2x3xi32>
  %0 = stablehlo.slice %arg0 [3:5, 1:4] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_a4, [{"a"}, {"b"}]>]>
  } : (tensor<16x4xi32>) -> tensor<2x3xi32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x3xi32>
  return %0 : tensor<2x3xi32>
}
