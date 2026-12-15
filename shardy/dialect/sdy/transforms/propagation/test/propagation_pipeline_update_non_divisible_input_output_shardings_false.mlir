// RUN: sdy_opt %s -split-input-file -sdy-propagation-pipeline='update-non-divisible-input-output-shardings=false' | FileCheck %s --check-prefixes=CHECK,KEEP
// RUN: sdy_opt %s -split-input-file -sdy-propagation-pipeline | FileCheck %s --check-prefixes=CHECK,DEFAULT

sdy.mesh @mesh = <["x"=16, "y"=8]>

// CHECK-LABEL: func @non_divisible_halo_grid(
// KEEP-SAME:    %arg0: tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>})
// KEEP-SAME:  -> (tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>})
// DEFAULT-SAME:    %arg0: tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x":(1)8}, {"y"}]>})
// DEFAULT-SAME:  -> (tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x":(1)8}, {"y"}]>})
func.func @non_divisible_halo_grid(
    %arg0: tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>})
    -> (tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>}) {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : tensor<64x1928x3848xf32>
  // CHECK-NEXT: return %[[ADD]] : tensor<64x1928x3848xf32>
  %0 = stablehlo.add %arg0, %arg0 : tensor<64x1928x3848xf32>
  return %0 : tensor<64x1928x3848xf32>
}
