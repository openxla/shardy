// RUN: sdy_opt %s -canonicalize | FileCheck %s

sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @mesh_4 = <["a"=4]>
sdy.mesh @single_device_mesh_0 = <[], device_ids=[0]>

// CHECK-LABEL: func @reshard_of_reshard_no_other_uses
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]>
// CHECK-NEXT: return %0
func.func @reshard_of_reshard_no_other_uses(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_with_other_uses
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {"b"}]>
// CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{"a", ?}, {?}]>
// CHECK-NEXT: return %0, %1
func.func @reshard_of_reshard_with_other_uses(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>)  {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_chain_of_three_no_other_uses
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{?}, {"a", ?}]>
// CHECK-NEXT: return %0
func.func @reshard_chain_of_three_no_other_uses(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  %2 = sdy.reshard %1 <@mesh, [{?}, {"a", ?}]> : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_cse_two_same_reshards
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]>
// CHECK-NEXT: return %0, %0
func.func @reshard_cse_two_same_reshards(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  %1 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_cse_two_different_reshards
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]>
// CHECK-NEXT: %1 = sdy.reshard %arg0 <@mesh, [{?}, {"a", ?}]>
// CHECK-NEXT: return %0, %1
func.func @reshard_cse_two_different_reshards(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  %1 = sdy.reshard %arg0 <@mesh, [{?}, {"a", ?}]> : tensor<8x8xf32>
  return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_cse_three_same_reshards
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]>
// CHECK-NEXT: %1 = stablehlo.sine %0 : tensor<8x8xf32>
// CHECK-NEXT: %2 = stablehlo.cosine %0 : tensor<8x8xf32>
// CHECK-NEXT: %3 = stablehlo.abs %0 : tensor<8x8xf32>
// CHECK-NEXT: return %1, %2, %3 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
func.func @reshard_cse_three_same_reshards(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  %1 = stablehlo.sine %0 : tensor<8x8xf32>
  %2 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  %3 = stablehlo.cosine %2 : tensor<8x8xf32>
  %4 = sdy.reshard %arg0 <@mesh, [{"a", ?}, {?}]> : tensor<8x8xf32>
  %5 = stablehlo.abs %4 : tensor<8x8xf32>
  return %1, %3, %5 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_chains_and_cse
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"b"}, {"a"}]> : tensor<8x8xf32>
// CHECK-NEXT: return %0, %0 : tensor<8x8xf32>, tensor<8x8xf32>
func.func @reshard_chains_and_cse(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %arg0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  %2 = sdy.reshard %0 <@mesh, [{"b"}, {"a"}]> : tensor<8x8xf32>
  %3 = sdy.reshard %1 <@mesh, [{"b"}, {"a"}]> : tensor<8x8xf32>
  return %2, %3 : tensor<8x8xf32>, tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_cse_with_shape
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[RS1]] <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
// CHECK-NEXT: %[[RS2:.*]] = stablehlo.reshape %[[R1]] : (tensor<8x4xf32>) -> tensor<2x4x4xf32>
// CHECK-NEXT: %[[RS3:.*]] = stablehlo.reshape %[[RS2]] : (tensor<2x4x4xf32>) -> tensor<2x16xf32>
// CHECK-NEXT: %[[RS4:.*]] = stablehlo.reshape %[[RS3]] : (tensor<2x16xf32>) -> tensor<32xf32>
// CHECK-NEXT: return %[[R1]], %[[RS4]] : tensor<8x4xf32>, tensor<32xf32>
func.func @reshard_cse_with_shape(%arg0: tensor<2x4x4xf32>)
  -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
      tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
  %2 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<2x16xf32>
  %3 = stablehlo.reshape %2 : (tensor<2x16xf32>) -> tensor<32xf32>
  %4 = sdy.reshard %3 <@mesh, [{"a"}]> : tensor<32xf32>
  return %1, %4 : tensor<8x4xf32>, tensor<32xf32>
}

// CHECK-LABEL: func @reshard_cse_with_shape_2
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %[[R0]] : (tensor<8x4xf32>) -> tensor<8x2x2xf32>
// CHECK-NEXT: %[[RS2:.*]] = stablehlo.reshape %[[RS1]] : (tensor<8x2x2xf32>) -> tensor<16x2xf32>
// CHECK-NEXT: return %[[R0]], %[[RS2]] : tensor<8x4xf32>, tensor<16x2xf32>
func.func @reshard_cse_with_shape_2(%arg0: tensor<8x4xf32>)
  -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
      tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
  %1 = stablehlo.reshape %arg0 : (tensor<8x4xf32>) -> tensor<8x2x2xf32>
  %2 = stablehlo.reshape %1 : (tensor<8x2x2xf32>) -> tensor<16x2xf32>
  %3 = sdy.reshard %2 <@mesh, [{"a"}, {}]> : tensor<16x2xf32>
  return %0, %3 : tensor<8x4xf32>, tensor<16x2xf32>
}

// CHECK-LABEL: func @reshard_cse_with_sub_axes
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh_4, [{"a":(1)2}, {"a":(2)2}]> : tensor<2x4xi32>
// CHECK-NEXT: %[[RS:.*]] = stablehlo.reshape %[[R0]] : (tensor<2x4xi32>) -> tensor<8xi32>
// CHECK-NEXT: return %[[R0]], %[[RS]] : tensor<2x4xi32>, tensor<8xi32>
func.func @reshard_cse_with_sub_axes(%arg0: tensor<2x4xi32>)
  -> (tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"a":(1)2}, {"a":(2)2}]>},
      tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"a"}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_4, [{"a":(1)2}, {"a":(2)2}]> : tensor<2x4xi32>
  %1 = stablehlo.reshape %arg0 : (tensor<2x4xi32>) -> tensor<8xi32>
  %2 = sdy.reshard %1 <@mesh_4, [{"a"}]> : tensor<8xi32>
  return %0, %2 : tensor<2x4xi32>, tensor<8xi32>
}

// CHECK-LABEL: func @reshard_cse_with_reshape_not_redundant_reshard
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{"a"}]> : tensor<16xf32>
// CHECK-NEXT: %[[RS:.*]] = stablehlo.reshape %arg0 : (tensor<16xf32>) -> tensor<4x4xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[RS]] <@mesh, [{}, {"a"}]> : tensor<4x4xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<16xf32>, tensor<4x4xf32>
func.func @reshard_cse_with_reshape_not_redundant_reshard(%arg0: tensor<16xf32>)
  -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
      tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}]> : tensor<16xf32>
  %1 = stablehlo.reshape %arg0 : (tensor<16xf32>) -> tensor<4x4xf32>
  %2 = sdy.reshard %1 <@mesh, [{}, {"a"}]> : tensor<4x4xf32>
  return %0, %2 : tensor<16xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func @reshard_cse_transpose_non_sharded_dims
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}, {}]> : tensor<8x4x16xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[R0]], dims = [1, 0, 2] : (tensor<8x4x16xf32>) -> tensor<4x8x16xf32>
// CHECK-NEXT: return %[[R0]], %[[T]] : tensor<8x4x16xf32>, tensor<4x8x16xf32>
func.func @reshard_cse_transpose_non_sharded_dims(
  %arg0: tensor<8x4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {"b"}]>})
  -> (tensor<8x4x16xf32>, tensor<4x8x16xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}, {}]> : tensor<8x4x16xf32>
  %1 = stablehlo.transpose %arg0, dims = [1, 0, 2] : (tensor<8x4x16xf32>) -> tensor<4x8x16xf32>
  %2 = sdy.reshard %1 <@mesh, [{}, {}, {}]> : tensor<4x8x16xf32>
  return %0, %2 : tensor<8x4x16xf32>, tensor<4x8x16xf32>
}

// CHECK-LABEL: func @reshard_cse_with_transpose_sharded_dims(
// CHECK-SAME: %[[ARG0:.*]]: tensor<8x4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {"b"}]>})
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"a"}, {}, {}]> : tensor<8x4x16xf32>
// CHECK-NEXT: %[[T1:.*]] = stablehlo.transpose %[[R0]], dims = [1, 0, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {"b"}]>]>} : (tensor<8x4x16xf32>) -> tensor<4x8x16xf32>
// CHECK-NEXT: %[[T2:.*]] = stablehlo.transpose %[[T1]], dims = [0, 2, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {"a"}]>]>} : (tensor<4x8x16xf32>) -> tensor<4x16x8xf32>
// CHECK-NEXT: return %[[R0]], %[[T2]] : tensor<8x4x16xf32>, tensor<4x16x8xf32>
func.func @reshard_cse_with_transpose_sharded_dims(
  %arg0: tensor<8x4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {"b"}]>})
  -> (tensor<8x4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}]>},
      tensor<4x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {}, {}]> : tensor<8x4x16xf32>
  %1 = stablehlo.transpose %arg0, dims = [1, 0, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {"b"}]>]>}
    : (tensor<8x4x16xf32>) -> tensor<4x8x16xf32>
  %2 = stablehlo.transpose %1, dims = [0, 2, 1]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {"a"}]>]>}
    : (tensor<4x8x16xf32>) -> tensor<4x16x8xf32>
  %3 = sdy.reshard %2 <@mesh, [{}, {}, {"a"}]> : tensor<4x16x8xf32>
  return %0, %3 : tensor<8x4x16xf32>, tensor<4x16x8xf32>
}

// CHECK-LABEL: func @reshard_cse_with_shape_and_transpose
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[RS1]] <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
// CHECK-NEXT: %[[RS2:.*]] = stablehlo.reshape %[[R1]] : (tensor<8x4xf32>) -> tensor<2x4x4xf32>
// CHECK-NEXT: %[[RS3:.*]] = stablehlo.reshape %[[RS2]] : (tensor<2x4x4xf32>) -> tensor<2x4x2x2xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS3]], dims = [0, 1, 3, 2] : (tensor<2x4x2x2xf32>) -> tensor<2x4x2x2xf32>
// CHECK-NEXT: %[[RS4:.*]] = stablehlo.reshape %[[T]] : (tensor<2x4x2x2xf32>) -> tensor<2x4x4xf32>
// CHECK-NEXT: %[[RS5:.*]] = stablehlo.reshape %[[RS4]] : (tensor<2x4x4xf32>) -> tensor<32xf32>
// CHECK-NEXT: return %[[R1]], %[[RS5]] : tensor<8x4xf32>, tensor<32xf32>
func.func @reshard_cse_with_shape_and_transpose(%arg0: tensor<2x4x4xf32>)
  -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
      tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
  %2 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<2x4x2x2xf32>
  %3 = stablehlo.transpose %2, dims = [0, 1, 3, 2] : (tensor<2x4x2x2xf32>) -> tensor<2x4x2x2xf32>
  %4 = stablehlo.reshape %3 : (tensor<2x4x2x2xf32>) -> tensor<2x4x4xf32>
  %5 = stablehlo.reshape %4 : (tensor<2x4x4xf32>) -> tensor<32xf32>
  %6 = sdy.reshard %5 <@mesh, [{"a"}]> : tensor<32xf32>
  return %1, %6 : tensor<8x4xf32>, tensor<32xf32>
}

// This test swap the order of the two reshard in test
// @reshard_cse_with_shape_and_transpose, but the current implementation
// only accepts a reshard as a cache hit if the path from the root to that
// reshard contains no transposes.
//
// CHECK-LABEL: func @reshard_cse_with_shape_and_transpose_reshard_not_reused
// CHECK-NEXT: %[[R0:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<2x4x2x2xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[R0]], dims = [0, 1, 3, 2] : (tensor<2x4x2x2xf32>) -> tensor<2x4x2x2xf32>
// CHECK-NEXT: %[[R1:.*]] = stablehlo.reshape %[[T]] : (tensor<2x4x2x2xf32>) -> tensor<2x4x4xf32>
// CHECK-NEXT: %[[R2:.*]] = stablehlo.reshape %[[R1]] : (tensor<2x4x4xf32>) -> tensor<32xf32>
// CHECK-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[R2]] <@mesh, [{"a"}]> : tensor<32xf32>
// CHECK-NEXT: %[[R3:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[R3]] <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
// CHECK-NEXT: return %[[RESHARD1]], %[[RESHARD2]] : tensor<32xf32>, tensor<8x4xf32>
func.func @reshard_cse_with_shape_and_transpose_reshard_not_reused(%arg0: tensor<2x4x4xf32>)
  -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
      tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<2x4x2x2xf32>
  %1 = stablehlo.transpose %0, dims = [0, 1, 3, 2] : (tensor<2x4x2x2xf32>) -> tensor<2x4x2x2xf32>
  %2 = stablehlo.reshape %1 : (tensor<2x4x2x2xf32>) -> tensor<2x4x4xf32>
  %3 = stablehlo.reshape %2 : (tensor<2x4x4xf32>) -> tensor<32xf32>
  %4 = sdy.reshard %3 <@mesh, [{"a"}]> : tensor<32xf32>

  %5 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
  %6 = sdy.reshard %5 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>

  return %4, %6 : tensor<32xf32>, tensor<8x4xf32>
}

// CHECK-LABEL: func @reshard_cse_with_reshape_and_transpose_not_redundant_reshard
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[RS1]] <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<2x4x4xf32>) -> tensor<4x4x2xf32>
// CHECK-NEXT: %[[RS2:.*]] = stablehlo.reshape %[[T]] : (tensor<4x4x2xf32>) -> tensor<4x8xf32>
// CHECK-NEXT: %[[R2:.*]] = sdy.reshard %[[RS2]] <@mesh, [{}, {"a"}]> : tensor<4x8xf32>
// CHECK-NEXT: return %[[R1]], %[[R2]] : tensor<8x4xf32>, tensor<4x8xf32>
func.func @reshard_cse_with_reshape_and_transpose_not_redundant_reshard(%arg0: tensor<2x4x4xf32>)
  -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>},
      tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}]>}) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
  %2 = stablehlo.transpose %arg0, dims = [2, 1, 0] : (tensor<2x4x4xf32>) -> tensor<4x4x2xf32>
  %3 = stablehlo.reshape %2 : (tensor<4x4x2xf32>) -> tensor<4x8xf32>
  %4 = sdy.reshard %3 <@mesh, [{}, {"a"}]> : tensor<4x8xf32>
  return %1, %4 : tensor<8x4xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func @reshard_cse_different_blocks
func.func @reshard_cse_different_blocks(%arg0: tensor<8xf32>, %pred: tensor<i1>) -> (tensor<8xf32>, tensor<8xf32>) {
  // CHECK: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{"a"}]>
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}]> : tensor<8xf32>
  %1 = "stablehlo.if"(%pred) ({
    // CHECK: %[[R_INNER:.*]] = sdy.reshard %arg0 <@mesh, [{"a"}]>
    // CHECK: stablehlo.return %[[R_INNER]]
    %2 = sdy.reshard %arg0 <@mesh, [{"a"}]> : tensor<8xf32>
    stablehlo.return %2 : tensor<8xf32>
  }, {
    // CHECK: stablehlo.return %arg0
    stablehlo.return %arg0 : tensor<8xf32>
  }) : (tensor<i1>) -> tensor<8xf32>
  return %0, %1 : tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_tiled_to_replicated_to_single_device_not_folded
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{}, {}]>
// CHECK-NEXT: %1 = sdy.reshard %0 <@single_device_mesh_0, []>
// CHECK-NEXT: return %1
func.func @reshard_of_reshard_tiled_to_replicated_to_single_device_not_folded(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@single_device_mesh_0, []> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_unreduced_to_replicated_to_single_device_not_folded
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{}, {}]>
// CHECK-NEXT: %1 = sdy.reshard %0 <@single_device_mesh_0, []>
// CHECK-NEXT: return %1
func.func @reshard_of_reshard_unreduced_to_replicated_to_single_device_not_folded(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"a"}>}) -> tensor<8x8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@single_device_mesh_0, []> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_single_device_to_replicated_to_tiled_not_folded
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{}, {}]>
// CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{"a"}, {}]>
// CHECK-NEXT: return %1
func.func @reshard_of_reshard_single_device_to_replicated_to_tiled_not_folded(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_device_mesh_0, []>}) -> tensor<8x8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_single_device_op_to_replicated_to_tiled_not_folded
// CHECK-NEXT: %0 = stablehlo.custom_call @foo(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@single_device_mesh_0, []>]>}
// CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {}]>
// CHECK-NEXT: %2 = sdy.reshard %1 <@mesh, [{"a"}, {}]>
// CHECK-NEXT: return %2
func.func @reshard_of_reshard_single_device_op_to_replicated_to_tiled_not_folded(
    %arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = stablehlo.custom_call @foo(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@single_device_mesh_0, []>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<8x8xf32>
  %2 = sdy.reshard %1 <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_replicated_to_replicated_to_single_device_folded
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@single_device_mesh_0, []>
// CHECK-NEXT: return %0
func.func @reshard_of_reshard_replicated_to_replicated_to_single_device_folded(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> tensor<8x8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@single_device_mesh_0, []> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_single_device_to_replicated_to_replicated_folded
// CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh_4, [{}]>
// CHECK-NEXT: return %0
func.func @reshard_of_reshard_single_device_to_replicated_to_replicated_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@single_device_mesh_0, []>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh_4, [{}]> : tensor<8xf32>
  return %1 : tensor<8xf32>
}

// CHECK-LABEL: func @reshard_cse_with_transpose_unreduced_max
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{"a"}, {}], unreduced=max{"b"}> : tensor<8x4xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[R0]], dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
// CHECK-NEXT: return %[[R0]], %[[T]] : tensor<8x4xf32>, tensor<4x8xf32>
func.func @reshard_cse_with_transpose_unreduced_max(%arg0: tensor<8x4xf32>)
    -> (tensor<8x4xf32>, tensor<4x8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {}], unreduced=max{"b"}> : tensor<8x4xf32>
  %1 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
  %2 = sdy.reshard %1 <@mesh, [{}, {"a"}], unreduced=max{"b"}> : tensor<4x8xf32>
  return %0, %2 : tensor<8x4xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func @reshard_cse_with_transpose_different_reduction_op_not_reused
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{"a"}, {}], unreduced={"b"}> : tensor<8x4xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[T]] <@mesh, [{}, {"a"}], unreduced=max{"b"}> : tensor<4x8xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<8x4xf32>, tensor<4x8xf32>
func.func @reshard_cse_with_transpose_different_reduction_op_not_reused(%arg0: tensor<8x4xf32>)
    -> (tensor<8x4xf32>, tensor<4x8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{"a"}, {}], unreduced={"b"}> : tensor<8x4xf32>
  %1 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
  %2 = sdy.reshard %1 <@mesh, [{}, {"a"}], unreduced=max{"b"}> : tensor<4x8xf32>
  return %0, %2 : tensor<8x4xf32>, tensor<4x8xf32>
}

// CHECK-LABEL: func @reshard_cse_transpose_mismatch_with_reshape_not_reused
// CHECK-NEXT: %[[RS:.*]] = stablehlo.reshape %arg0 : (tensor<2x8xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[RS]] <@mesh, [{}, {"a"}]> : tensor<8x2xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x8xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[T]] <@mesh, [{"a"}, {}]> : tensor<8x2xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<8x2xf32>, tensor<8x2xf32>
func.func @reshard_cse_transpose_mismatch_with_reshape_not_reused(%arg0: tensor<2x8xf32>)
    -> (tensor<8x2xf32>, tensor<8x2xf32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x8xf32>) -> tensor<8x2xf32>
  %1 = sdy.reshard %0 <@mesh, [{}, {"a"}]> : tensor<8x2xf32>
  %2 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x8xf32>) -> tensor<8x2xf32>
  %3 = sdy.reshard %2 <@mesh, [{"a"}, {}]> : tensor<8x2xf32>
  return %1, %3 : tensor<8x2xf32>, tensor<8x2xf32>
}

// CHECK-LABEL: func @reshard_cse_same_rank_reshape_and_transpose_not_reused
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %arg0 <@mesh, [{}, {"a"}]> : tensor<2x4xf32>
// CHECK-NEXT: %[[RS:.*]] = stablehlo.reshape %arg0 : (tensor<2x4xf32>) -> tensor<4x2xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS]], dims = [1, 0] : (tensor<4x2xf32>) -> tensor<2x4xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[T]] <@mesh, [{"a"}, {}]> : tensor<2x4xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<2x4xf32>, tensor<2x4xf32>
func.func @reshard_cse_same_rank_reshape_and_transpose_not_reused(%arg0: tensor<2x4xf32>)
    -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{}, {"a"}]> : tensor<2x4xf32>
  %1 = stablehlo.reshape %arg0 : (tensor<2x4xf32>) -> tensor<4x2xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<4x2xf32>) -> tensor<2x4xf32>
  %3 = sdy.reshard %2 <@mesh, [{"a"}, {}]> : tensor<2x4xf32>
  return %0, %3 : tensor<2x4xf32>, tensor<2x4xf32>
}

// CHECK-LABEL: func @reshard_cse_rank_changing_reshape_and_transpose_not_reused
// CHECK-NEXT: %[[RS0:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[RS0]] <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<2x4x2x2xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS1]], dims = [3, 1, 2, 0] : (tensor<2x4x2x2xf32>) -> tensor<2x4x2x2xf32>
// CHECK-NEXT: %[[RS2:.*]] = stablehlo.reshape %[[T]] : (tensor<2x4x2x2xf32>) -> tensor<2x4x4xf32>
// CHECK-NEXT: %[[RS3:.*]] = stablehlo.reshape %[[RS2]] : (tensor<2x4x4xf32>) -> tensor<32xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[RS3]] <@mesh, [{"a"}]> : tensor<32xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<8x4xf32>, tensor<32xf32>
func.func @reshard_cse_rank_changing_reshape_and_transpose_not_reused(%arg0: tensor<2x4x4xf32>)
    -> (tensor<8x4xf32>, tensor<32xf32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<8x4xf32>
  %1 = sdy.reshard %0 <@mesh, [{"a"}, {}]> : tensor<8x4xf32>
  %2 = stablehlo.reshape %arg0 : (tensor<2x4x4xf32>) -> tensor<2x4x2x2xf32>
  %3 = stablehlo.transpose %2, dims = [3, 1, 2, 0] : (tensor<2x4x2x2xf32>) -> tensor<2x4x2x2xf32>
  %4 = stablehlo.reshape %3 : (tensor<2x4x2x2xf32>) -> tensor<2x4x4xf32>
  %5 = stablehlo.reshape %4 : (tensor<2x4x4xf32>) -> tensor<32xf32>
  %6 = sdy.reshard %5 <@mesh, [{"a"}]> : tensor<32xf32>
  return %1, %6 : tensor<8x4xf32>, tensor<32xf32>
}

// CHECK-LABEL: func @reshard_cse_unmappable_reshape_with_transpose_above_not_reused
// CHECK-NEXT: %[[RS0:.*]] = stablehlo.reshape %arg0 : (tensor<2x2x4xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[RS0]] <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<2x2x4xf32>) -> tensor<2x4x2xf32>
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %[[T]] : (tensor<2x4x2xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[RS1]] <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<8x2xf32>, tensor<8x2xf32>
func.func @reshard_cse_unmappable_reshape_with_transpose_above_not_reused(%arg0: tensor<2x2x4xf32>)
    -> (tensor<8x2xf32>, tensor<8x2xf32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x2x4xf32>) -> tensor<8x2xf32>
  %1 = sdy.reshard %0 <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
  %2 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<2x2x4xf32>) -> tensor<2x4x2xf32>
  %3 = stablehlo.reshape %2 : (tensor<2x4x2xf32>) -> tensor<8x2xf32>
  %4 = sdy.reshard %3 <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
  return %1, %4 : tensor<8x2xf32>, tensor<8x2xf32>
}

// CHECK-LABEL: func @reshard_cse_reuses_below_unmappable_reshape_with_transpose_above
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<2x2x4xf32>) -> tensor<2x4x2xf32>
// CHECK-NEXT: %[[RS0:.*]] = stablehlo.reshape %[[T]] : (tensor<2x4x2xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[RS0]] <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %[[R0]] : (tensor<8x2xf32>) -> tensor<16xf32>
// CHECK-NEXT: return %[[R0]], %[[RS1]] : tensor<8x2xf32>, tensor<16xf32>
func.func @reshard_cse_reuses_below_unmappable_reshape_with_transpose_above(%arg0: tensor<2x2x4xf32>)
    -> (tensor<8x2xf32>, tensor<16xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<2x2x4xf32>) -> tensor<2x4x2xf32>
  %1 = stablehlo.reshape %0 : (tensor<2x4x2xf32>) -> tensor<8x2xf32>
  %2 = sdy.reshard %1 <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
  %3 = stablehlo.reshape %1 : (tensor<8x2xf32>) -> tensor<16xf32>
  %4 = sdy.reshard %3 <@mesh_4, [{"a"}]> : tensor<16xf32>
  return %2, %4 : tensor<8x2xf32>, tensor<16xf32>
}

// CHECK-LABEL: func @reshard_cse_single_device_after_reshape_and_transpose
// CHECK-NEXT: %[[RS0:.*]] = stablehlo.reshape %arg0 : (tensor<4x2xf32>) -> tensor<8xf32>
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[RS0]] <@single_device_mesh_0, []> : tensor<8xf32>
// CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<4x2xf32>) -> tensor<2x4xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[T]] <@single_device_mesh_0, []> : tensor<2x4xf32>
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %arg1 : (tensor<1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[R2:.*]] = sdy.reshard %[[RS1]] <@single_device_mesh_0, []> : tensor<f32>
// CHECK-NEXT: return %[[R0]], %[[R1]], %[[R2]] : tensor<8xf32>, tensor<2x4xf32>, tensor<f32>
func.func @reshard_cse_single_device_after_reshape_and_transpose(
    %arg0: tensor<4x2xf32>, %arg1: tensor<1xf32>)
    -> (tensor<8xf32>, tensor<2x4xf32>, tensor<f32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<4x2xf32>) -> tensor<8xf32>
  %1 = sdy.reshard %0 <@single_device_mesh_0, []> : tensor<8xf32>
  %2 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<4x2xf32>) -> tensor<2x4xf32>
  %3 = sdy.reshard %2 <@single_device_mesh_0, []> : tensor<2x4xf32>
  %4 = stablehlo.reshape %arg1 : (tensor<1xf32>) -> tensor<f32>
  %5 = sdy.reshard %4 <@single_device_mesh_0, []> : tensor<f32>
  return %1, %3, %5 : tensor<8xf32>, tensor<2x4xf32>, tensor<f32>
}

// CHECK-LABEL: func @reshard_cse_unmappable_reshape_chain_above_non_metadata_op
// CHECK-NEXT: %[[NEG:.*]] = stablehlo.negate %arg0 : tensor<2x2x4xf32>
// CHECK-NEXT: %[[RS0:.*]] = stablehlo.reshape %[[NEG]] : (tensor<2x2x4xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[RS0]] <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
// CHECK-NEXT: %[[RS1:.*]] = stablehlo.reshape %[[R0]] : (tensor<8x2xf32>) -> tensor<2x2x4xf32>
// CHECK-NEXT: %[[RS2:.*]] = stablehlo.reshape %[[RS1]] : (tensor<2x2x4xf32>) -> tensor<2x8xf32>
// CHECK-NEXT: %[[RS3:.*]] = stablehlo.reshape %[[RS2]] : (tensor<2x8xf32>) -> tensor<16xf32>
// CHECK-NEXT: return %[[R0]], %[[RS3]] : tensor<8x2xf32>, tensor<16xf32>
func.func @reshard_cse_unmappable_reshape_chain_above_non_metadata_op(%arg0: tensor<2x2x4xf32>)
    -> (tensor<8x2xf32>, tensor<16xf32>) {
  %0 = stablehlo.negate %arg0 : tensor<2x2x4xf32>
  %1 = stablehlo.reshape %0 : (tensor<2x2x4xf32>) -> tensor<8x2xf32>
  %2 = sdy.reshard %1 <@mesh_4, [{"a"}, {}]> : tensor<8x2xf32>
  %3 = stablehlo.reshape %0 : (tensor<2x2x4xf32>) -> tensor<2x8xf32>
  %4 = stablehlo.reshape %3 : (tensor<2x8xf32>) -> tensor<16xf32>
  %5 = sdy.reshard %4 <@mesh_4, [{"a"}]> : tensor<16xf32>
  return %2, %5 : tensor<8x2xf32>, tensor<16xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_cross_mesh_pivot_not_folded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
// CHECK-NEXT: %[[V0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]>
// CHECK-NEXT: %[[V1:.*]] = sdy.reshard %[[V0]] <@mesh_4, [{}]>
// CHECK-NEXT: %[[V2:.*]] = sdy.reshard %[[V1]] <@mesh_4, [{"a"}]>
// CHECK-NEXT: return %[[V2]]
func.func @reshard_of_reshard_cross_mesh_pivot_not_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh_4, [{}]> : tensor<8xf32>
  %2 = sdy.reshard %1 <@mesh_4, [{"a"}]> : tensor<8xf32>
  return %2 : tensor<8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_cross_mesh_in_unreduced_axes_not_folded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"a"}>})
// CHECK-NEXT: %[[V0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]>
// CHECK-NEXT: %[[V1:.*]] = sdy.reshard %[[V0]] <@mesh_4, [{}]>
// CHECK-NEXT: return %[[V1]]
func.func @reshard_of_reshard_cross_mesh_in_unreduced_axes_not_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"a"}>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh_4, [{}]> : tensor<8xf32>
  return %1 : tensor<8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_cross_mesh_out_unreduced_axes_not_folded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
// CHECK-NEXT: %[[V0:.*]] = sdy.reshard %[[ARG0]] <@mesh_4, [{}]>
// CHECK-NEXT: %[[V1:.*]] = sdy.reshard %[[V0]] <@mesh_4, [{}], unreduced={"a"}>
// CHECK-NEXT: return %[[V1]]
func.func @reshard_of_reshard_cross_mesh_out_unreduced_axes_not_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@mesh_4, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh_4, [{}], unreduced={"a"}> : tensor<8xf32>
  return %1 : tensor<8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_cross_mesh_replicated_chain_folded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
// CHECK-NEXT: %[[V0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]>
// CHECK-NEXT: return %[[V0]]
func.func @reshard_of_reshard_cross_mesh_replicated_chain_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@mesh_4, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh, [{}]> : tensor<8xf32>
  return %1 : tensor<8xf32>
}

// CHECK-LABEL: func @reshard_cse_different_meshes_replicated_not_reused
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<8xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[ARG0]] <@mesh_4, [{}]> : tensor<8xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<8xf32>, tensor<8xf32>
func.func @reshard_cse_different_meshes_replicated_not_reused(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<8xf32>, tensor<8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %arg0 <@mesh_4, [{}]> : tensor<8xf32>
  return %0, %1 : tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func @reshard_cross_mesh_replicated_multi_use_preserved
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[ARG0]] <@mesh_4, [{}]> : tensor<8xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[R0]] <@mesh, [{}]> : tensor<8xf32>
// CHECK-NEXT: return %[[R0]], %[[R1]] : tensor<8xf32>, tensor<8xf32>
func.func @reshard_cross_mesh_replicated_multi_use_preserved(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<8xf32>, tensor<8xf32>) {
  %0 = sdy.reshard %arg0 <@mesh_4, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh, [{}]> : tensor<8xf32>
  return %0, %1 : tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_single_device_to_replicated_to_other_single_device_not_folded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@single_device_mesh_0, []>})
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}]> : tensor<8xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[R0]] <@single_device_mesh_1, []> : tensor<8xf32>
// CHECK-NEXT: return %[[R1]] : tensor<8xf32>
sdy.mesh @single_device_mesh_1 = <[], device_ids=[1]>
func.func @reshard_of_reshard_single_device_to_replicated_to_other_single_device_not_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@single_device_mesh_0, []>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf32>
  %1 = sdy.reshard %0 <@single_device_mesh_1, []> : tensor<8xf32>
  return %1 : tensor<8xf32>
}

// CHECK-LABEL: func @reshard_of_reshard_replicated_to_single_device_to_cross_mesh_tiled_not_folded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
// CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[ARG0]] <@single_device_mesh_0, []> : tensor<8xf32>
// CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[R0]] <@mesh_4, [{"a"}]> : tensor<8xf32>
// CHECK-NEXT: return %[[R1]] : tensor<8xf32>
func.func @reshard_of_reshard_replicated_to_single_device_to_cross_mesh_tiled_not_folded(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> tensor<8xf32> {
  %0 = sdy.reshard %arg0 <@single_device_mesh_0, []> : tensor<8xf32>
  %1 = sdy.reshard %0 <@mesh_4, [{"a"}]> : tensor<8xf32>
  return %1 : tensor<8xf32>
}
