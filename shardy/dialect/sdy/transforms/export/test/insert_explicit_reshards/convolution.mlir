// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=true' | FileCheck %s

sdy.mesh @mesh = <["x"=4, "y"=2]>
sdy.mesh @mesh_xyz = <["x"=4, "y"=2, "z"=4]>

// CHECK-LABEL: func @convolution
func.func @convolution(%arg0 : tensor<2x224x224x192xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}, {}]>}, %arg1 : tensor<3x3x192x64xf32>) -> tensor<2x112x112x64xf32> {
  // CHECK: %[[CONVOLUTION:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {}, {}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[CONVOLUTION]] <@mesh, [{}, {}, {}, {}]> : tensor<2x112x112x64xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<2x112x112x64xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      lhs_dilations = dense<1> : tensor<2xi64>,
      rhs_dilations = dense<1> : tensor<2xi64>
    } : (tensor<2x224x224x192xf32>, tensor<3x3x192x64xf32>) -> tensor<2x112x112x64xf32>
  return %0 : tensor<2x112x112x64xf32>
}

// CHECK-LABEL: func @convolution_non_minor_most_window_factor_indivisible
func.func @convolution_non_minor_most_window_factor_indivisible(%arg0: tensor<1x6x1xf32>, %arg1: tensor<3x1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"y"}]>}) -> tensor<1x2x8xf32> {
  // CHECK: %[[RESHARD_RHS:.*]] = sdy.reshard %arg1 <@mesh, [{}, {}, {"y"}]> : tensor<3x1x8xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%arg0, %[[RESHARD_RHS]])
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"y"}]>]>}
  // CHECK-NEXT: %[[RESHARD_OUT:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {}]> : tensor<1x2x8xf32>
  // CHECK-NEXT: return %[[RESHARD_OUT]] : tensor<1x2x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x6x1xf32>, tensor<3x1x8xf32>) -> tensor<1x2x8xf32>
  return %0 : tensor<1x2x8xf32>
}

// CHECK-LABEL: func @convolution_batch_group_count
func.func @convolution_batch_group_count(%arg0: tensor<8x224x224x192xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"z"}, {}, {}]>}, %arg1: tensor<3x3x192x256xf32>) -> (tensor<2x112x112x256xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"y"}, {"z"}, {}, {}]>}) {
  // NOTE: sdy.sharding_rule = ([ij, kl, mn, o], [l, n, o, ip])->([j, k, m, ip]) {i=4, j=2, k=112, l=2, m=112, n=2, o=192, p=64} reduction={l, n, o} permutation={k, m}
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh_xyz, [{"x", "y"}, {"z"}, {}, {}]> : tensor<8x224x224x192xf32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %arg1 <@mesh_xyz, [{}, {}, {}, {"x"}]> : tensor<3x3x192x256xf32>
  // CHECK-NEXT: %[[CONVOLUTION:.*]] = stablehlo.convolution(%[[RESHARD1]], %[[RESHARD2]])
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"y"}, {"z"}, {}, {"x"}]>]>
  // CHECK-NEXT: %[[RESHARD3:.*]] = sdy.reshard %[[CONVOLUTION]] <@mesh_xyz, [{"y"}, {"z"}, {}, {}]> : tensor<2x112x112x256xf32>
  // CHECK-NEXT: return %[[RESHARD3]]
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]} {
      batch_group_count = 4 : i64,
      feature_group_count = 1 : i64,
      lhs_dilations = dense<1> : tensor<2xi64>,
      rhs_dilations = dense<1> : tensor<2xi64>,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"y"}, {"z"}, {}, {}]>]>} : (tensor<8x224x224x192xf32>, tensor<3x3x192x256xf32>) -> tensor<2x112x112x256xf32>
  return %0 : tensor<2x112x112x256xf32>
}

// CHECK-LABEL: func @convolution_batch_group_count_factor_is_not_fully_sharded
func.func @convolution_batch_group_count_factor_is_not_fully_sharded(%arg0: tensor<8x224x224x192xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x":(1)2}, {"z"}, {}, {}]>}, %arg1: tensor<3x3x192x256xf32>) -> (tensor<2x112x112x256xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"y"}, {"z"}, {}, {}]>}) {
  // NOTE: sdy.sharding_rule = ([ij, kl, mn, o], [l, n, o, ip])->([j, k, m, ip]) {i=4, j=2, k=112, l=2, m=112, n=2, o=192, p=64} reduction={l, n, o} permutation={k, m}
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg1 <@mesh_xyz, [{}, {}, {}, {"x":(1)2}]> : tensor<3x3x192x256xf32>
  // CHECK-NEXT: %[[CONVOLUTION:.*]] = stablehlo.convolution(%arg0, %[[RESHARD1]])
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{}, {"z"}, {}, {"x":(1)2}]>]>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[CONVOLUTION]] <@mesh_xyz, [{"y"}, {"z"}, {}, {}]>
  // CHECK-NEXT: return %[[RESHARD2]]
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]} {
      batch_group_count = 4 : i64,
      feature_group_count = 1 : i64,
      lhs_dilations = dense<1> : tensor<2xi64>,
      rhs_dilations = dense<1> : tensor<2xi64>,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"y"}, {"z"}, {}, {}]>]>} : (tensor<8x224x224x192xf32>, tensor<3x3x192x256xf32>) -> tensor<2x112x112x256xf32>
  return %0 : tensor<2x112x112x256xf32>
}

// CHECK-LABEL: func @convolution_size_one_spatial_dim
func.func @convolution_size_one_spatial_dim(%arg0: tensor<2x4x1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}, {}]>}, %arg1: tensor<1x1x8x4xf32>) -> (tensor<2x4x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {}, {}]>}) {
  // CHECK: %[[CONVOLUTION:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}, {}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[CONVOLUTION]] <@mesh, [{}, {"y"}, {}, {}]> : tensor<2x4x1x4xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<2x4x1x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {}, {}]>]>
    } : (tensor<2x4x1x8xf32>, tensor<1x1x8x4xf32>) -> tensor<2x4x1x4xf32>
  return %0 : tensor<2x4x1x4xf32>
}

// CHECK-LABEL: func @convolution_batch_group_count_per_group_batch_size_one
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x224x224x192xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x3x192x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"x"}]>})
func.func @convolution_batch_group_count_per_group_batch_size_one(
    %arg0: tensor<4x224x224x192xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}, {}]>},
    %arg1: tensor<3x3x192x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"x"}]>})
    -> (tensor<1x112x112x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}, {}, {"x"}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"x"}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[CONV]] <@mesh, [{"y"}, {}, {}, {"x"}]> : tensor<1x112x112x256xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<1x112x112x256xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]} {
      batch_group_count = 4 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}, {}, {"x"}]>]>
    } : (tensor<4x224x224x192xf32>, tensor<3x3x192x256xf32>) -> tensor<1x112x112x256xf32>
  return %0 : tensor<1x112x112x256xf32>
}

// CHECK-LABEL: func @convolution_feature_group_count_per_group_input_feature_size_one
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x224x224x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x3x1x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"y"}, {"x"}]>})
func.func @convolution_feature_group_count_per_group_input_feature_size_one(
    %arg0: tensor<8x224x224x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"x"}]>},
    %arg1: tensor<3x3x1x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"y"}, {"x"}]>})
    -> (tensor<8x112x112x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"x"}]>}) {
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}, {"x"}]> : tensor<3x3x1x256xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[RESHARD]])
  // CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"x"}]>]>}
  // CHECK-NEXT: return %[[CONV]] : tensor<8x112x112x256xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 16 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"x"}]>]>
    } : (tensor<8x224x224x16xf32>, tensor<3x3x1x256xf32>) -> tensor<8x112x112x256xf32>
  return %0 : tensor<8x112x112x256xf32>
}
