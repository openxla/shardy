// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=false' | FileCheck %s

sdy.mesh @mesh = <["x"=4, "y"=2]>
sdy.mesh @mesh_xt = <["x"=2, "t"=4]>

// CHECK-LABEL: func @reshard_cross_mesh_tiled_preserved_when_false
// CHECK-SAME: (%[[ARG0:.*]]: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
func.func @reshard_cross_mesh_tiled_preserved_when_false(
    %arg0: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh_xt, [{"t"}]>}) {
  // CHECK-NEXT: %[[R:.*]] = sdy.reshard %[[ARG0]] <@mesh_xt, [{"t"}]> : tensor<24xf32>
  // CHECK-NEXT: return %[[R]] : tensor<24xf32>
  %0 = sdy.reshard %arg0 <@mesh_xt, [{"t"}]> : tensor<24xf32>
  return %0 : tensor<24xf32>
}

// CHECK-LABEL: func @reshard_cross_mesh_replicated_preserved_when_false
// CHECK-SAME: (%[[ARG0:.*]]: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
func.func @reshard_cross_mesh_replicated_preserved_when_false(
    %arg0: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
    -> (tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh_xt, [{}]>}) {
  // CHECK-NEXT: %[[R:.*]] = sdy.reshard %[[ARG0]] <@mesh_xt, [{}]> : tensor<24xf32>
  // CHECK-NEXT: return %[[R]] : tensor<24xf32>
  %0 = sdy.reshard %arg0 <@mesh_xt, [{}]> : tensor<24xf32>
  return %0 : tensor<24xf32>
}

// CHECK-LABEL: func @add_cross_mesh_replicated_not_pivoted_when_false
// CHECK-SAME: (%[[ARG0:.*]]: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh_xt, [{}]>})
func.func @add_cross_mesh_replicated_not_pivoted_when_false(
    %arg0: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %arg1: tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh_xt, [{}]>})
    -> (tensor<24xf32> {sdy.sharding = #sdy.sharding<@mesh_xt, [{}]>}) {
  // CHECK-NOT: sdy.reshard
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %[[ARG0]], %[[ARG1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xt, [{}]>]>} : tensor<24xf32>
  // CHECK-NEXT: return %[[ADD]] : tensor<24xf32>
  %0 = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xt, [{}]>]>} : tensor<24xf32>
  return %0 : tensor<24xf32>
}

sdy.mesh @mesh_ab = <["a"=6, "b"=2]>

// CHECK-LABEL: func @dot_non_coexisting_sub_axes_when_false
func.func @dot_non_coexisting_sub_axes_when_false(%arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_ab, [{"a":(1)2}, {"b"}]>}, %arg1: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_ab, [{"b"}, {"a":(3)2}]>}) -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_ab, [{"b"}, {"a":(3)2}]>}) {
  // CHECK-NEXT: %[[DOT:.*]] = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_ab, [{"a":(1)2}, {"a":(3)2}]>]>}
  // CHECK-NEXT: %[[R:.*]] = sdy.reshard %[[DOT]] <@mesh_ab, [{"b"}, {"a":(3)2}]>
  // CHECK-NEXT: return %[[R]]
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_ab, [{"b"}, {"a":(3)2}]>]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
