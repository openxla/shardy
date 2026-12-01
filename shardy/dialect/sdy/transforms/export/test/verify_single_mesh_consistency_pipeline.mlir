// RUN: split-file %s %t
// RUN: sdy_opt %t/full_version.mlir -sdy-export-pipeline='enable-insert-explicit-collectives=true verify-single-mesh-consistency=true' | FileCheck %s --check-prefix=CHECK-FULL
// RUN: sdy_opt %t/full_version.mlir -sdy-export-pipeline='enable-insert-explicit-collectives=true verify-single-mesh-consistency=false' | FileCheck %s --check-prefix=CHECK-FULL
// RUN: sdy_opt %t/full_version.mlir -sdy-export-pipeline='partitioner-stage=convert-global-to-local partition-count=4 verify-single-mesh-consistency=true' | FileCheck %s --check-prefix=CHECK-CG2L
// RUN: sdy_opt %t/non_full_version.mlir -sdy-export-pipeline='enable-insert-explicit-collectives=false verify-single-mesh-consistency=true' | FileCheck %s --check-prefix=CHECK-NO-FULL

//--- full_version.mlir
sdy.mesh @meshA = <["a"=2, "b"=2]>
sdy.mesh @meshB = <["x"=2, "y"=2]>

// CHECK-FULL-LABEL: func @cross_mesh_add_verified
// CHECK-FULL-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {}]>},
// CHECK-FULL-SAME:  %[[ARG1:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=2, "y"=2]>, [{"x"}, {}]>})
// CHECK-CG2L-LABEL: func @cross_mesh_add_verified
// CHECK-CG2L-SAME: (%[[ARG0:.*]]: tensor<4x8xf32>,
// CHECK-CG2L-SAME:  %[[ARG1:.*]]: tensor<4x8xf32>)
func.func @cross_mesh_add_verified(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{"a"}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{"x"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{"x"}, {}]>}) {
  // CHECK-FULL-NEXT: %[[AG:.*]] = sdy.all_gather [{"a"}, {}] %[[ARG0]] out_sharding=<mesh<["a"=2, "b"=2]>, [{}, {}]> : tensor<8x8xf32>
  // CHECK-FULL-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[AG]] <mesh<["x"=2, "y"=2]>, [{}, {}]> : tensor<8x8xf32>
  // CHECK-FULL-NEXT: %[[AS:.*]] = sdy.all_slice [{"x"}, {}] %[[RESHARD]] out_sharding=<mesh<["x"=2, "y"=2]>, [{"x"}, {}]> : tensor<8x8xf32>
  // CHECK-FULL-NEXT: %[[ADD:.*]] = stablehlo.add %[[AS]], %[[ARG1]] {sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2, "y"=2]>, [{"x"}, {}]>]>} : tensor<8x8xf32>
  // CHECK-FULL-NEXT: return %[[ADD]] : tensor<8x8xf32>
  //
  // CHECK-CG2L-NEXT: %[[AG:.*]] = "stablehlo.all_gather"(%[[ARG0]])
  // CHECK-CG2L-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-CG2L-NEXT: %[[OFFSETS:.*]] = stablehlo.constant dense<[0, 0, 4, 4]> : tensor<4xi32>
  // CHECK-CG2L-NEXT: %[[SLICE_OFF:.*]] = stablehlo.dynamic_slice %[[OFFSETS]], %[[PID]], sizes = [1] : (tensor<4xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-CG2L-NEXT: %[[IDX:.*]] = stablehlo.reshape %[[SLICE_OFF]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-CG2L-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-CG2L-NEXT: %[[DS:.*]] = stablehlo.dynamic_slice %[[AG]], %[[IDX]], %[[C0]], sizes = [4, 8] : (tensor<8x8xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
  // CHECK-CG2L-NEXT: %[[ADD:.*]] = stablehlo.add %[[DS]], %[[ARG1]] : tensor<4x8xf32>
  // CHECK-CG2L-NEXT: return %[[ADD]] : tensor<4x8xf32>
  %0 = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{"x"}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

//--- non_full_version.mlir
sdy.mesh @meshA = <["a"=2, "b"=2]>
sdy.mesh @meshB = <["x"=2, "y"=2]>

// verify-single-mesh-consistency=true must remain a no-op when full explicit
// resharding is disabled (enable-insert-explicit-collectives=false).
// CHECK-NO-FULL-LABEL: func @mixed_mesh_replicated_allowed_when_not_full_version
// CHECK-NO-FULL-SAME: (%[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{}, {}]>},
// CHECK-NO-FULL-SAME:  %[[ARG1:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=2, "y"=2]>, [{}, {}]>})
func.func @mixed_mesh_replicated_allowed_when_not_full_version(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // CHECK-NO-FULL-NOT: sdy.reshard
  // CHECK-NO-FULL-NEXT: %[[ADD:.*]] = stablehlo.add %[[ARG0]], %[[ARG1]] {sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2, "y"=2]>, [{}, {}]>]>} : tensor<8x8xf32>
  // CHECK-NO-FULL-NEXT: return %[[ADD]] : tensor<8x8xf32>
  %0 = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}
