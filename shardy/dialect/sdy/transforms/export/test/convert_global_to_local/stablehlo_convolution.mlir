// RUN: sdy_opt %s -sdy-convert-global-to-local -split-input-file -verify-diagnostics | FileCheck %s

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

// ([i, jk, mn, o], [k, n, o, p])->([i, j, m, p])
// {i=2, j=112, k=2, m=112, n=2, o=3, p=64}
// reduction={k, n, o} permutation={j, m}>
//
// CHECK-LABEL: func @shard_batch
// CHECK-SAME: (%arg0: tensor<1x224x224x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>},
// CHECK-SAME: %arg1: tensor<3x3x3x64xf32>)
// CHECK-SAME: -> (tensor<1x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>})
func.func @shard_batch(
  %arg0: tensor<2x224x224x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>},
  %arg1: tensor<3x3x3x64xf32>)
  -> (tensor<2x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>}) {

  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME{LITERAL}: window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME: : (tensor<1x224x224x3xf32>, tensor<3x3x3x64xf32>) -> tensor<1x112x112x64xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{"x"}, {}, {}, {}]>]>
    } : (tensor<2x224x224x3xf32>, tensor<3x3x3x64xf32>) -> tensor<2x112x112x64xf32>

  // CHECK: return %[[CONV]] : tensor<1x112x112x64xf32>
  return %0 : tensor<2x112x112x64xf32>
}

// ([ij, kl, mn, o], [l, n, o, ip])->([j, k, m, ip])
// {i=2, j=1, k=112, l=2, m=112, n=2, o=3, p=32}
// reduction={l, n, o} permutation={k, m}
//
// CHECK-LABEL: func @shard_batch_group
// CHECK-SAME: (%arg0: tensor<1x224x224x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>},
// CHECK-SAME:  %arg1: tensor<3x3x3x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
// CHECK-SAME:  -> (tensor<1x112x112x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
func.func @shard_batch_group(
  %arg0: tensor<2x224x224x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>},
  %arg1: tensor<3x3x3x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
  -> (tensor<1x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>}) {

  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME{LITERAL}: window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME: : (tensor<1x224x224x3xf32>, tensor<3x3x3x32xf32>) -> tensor<1x112x112x32xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 2 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>]>
    } : (tensor<2x224x224x3xf32>, tensor<3x3x3x64xf32>) -> tensor<1x112x112x64xf32>

  // CHECK: return %[[CONV]] : tensor<1x112x112x32xf32>
  return %0 : tensor<1x112x112x64xf32>
}

// ([i, jk, lm, n], [k, m, n, o])->([i, j, l, o])
// {i=2, j=112, k=2, l=112, m=2, n=4, o=64}
// reduction={k, m, n} permutation={j, l}

// CHECK-LABEL: func @shard_feature
// CHECK-SAME: (%arg0: tensor<2x224x224x4xf32>,
// CHECK-SAME:  %arg1: tensor<3x3x4x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
// CHECK-SAME: -> (tensor<2x112x112x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
func.func @shard_feature(
  %arg0: tensor<2x224x224x4xf32>,
  %arg1: tensor<3x3x4x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
  -> (tensor<2x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>}) {

  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME{LITERAL}: window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME: : (tensor<2x224x224x4xf32>, tensor<3x3x4x32xf32>) -> tensor<2x112x112x32xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}, {}, {"x"}]>]>
    } : (tensor<2x224x224x4xf32>, tensor<3x3x4x64xf32>) -> tensor<2x112x112x64xf32>

  // CHECK: return %[[CONV]] : tensor<2x112x112x32xf32>
  return %0 : tensor<2x112x112x64xf32>
}

// ([i, jk, lm, no], [k, m, o, np])->([i, j, l, np])
// {i=2, j=112, k=2, l=112, m=2, n=2, o=2, p=32}
// reduction={k, m, o} permutation={j, l}
//
// CHECK-LABEL: func @shard_feature_group
// CHECK-SAME: (%arg0: tensor<2x224x224x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>},
// CHECK-SAME:  %arg1: tensor<3x3x2x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
// CHECK-SAME: -> (tensor<2x112x112x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
func.func @shard_feature_group(
  %arg0: tensor<2x224x224x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>},
  %arg1: tensor<3x3x2x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
  -> (tensor<2x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>}) {

  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME{LITERAL}: window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME: : (tensor<2x224x224x2xf32>, tensor<3x3x2x32xf32>) -> tensor<2x112x112x32xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
    {
      feature_group_count = 2 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>]>
    } : (tensor<2x224x224x4xf32>, tensor<3x3x2x64xf32>) -> tensor<2x112x112x64xf32>

  // CHECK: return %[[CONV]] : tensor<2x112x112x32xf32>
  return %0 : tensor<2x112x112x64xf32>
}

// ([ij, kl, mn, o], [l, n, o, ip])->([j, k, m, ip])
// {i=2, j=1, k=112, l=2, m=112, n=2, o=4, p=32}
// reduction={l, n, o} permutation={k, m}>

// CHECK-LABEL: func @shard__reduction_factors
// CHECK-SAME: (%arg0: tensor<2x224x224x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"y":(2)2}]>},
// CHECK-SAME:  %arg1: tensor<1x1x2x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {"y":(2)2}, {}]>})
// CHECK-SAME: -> (tensor<1x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {}]>})
func.func @shard__reduction_factors(
  %arg0: tensor<2x224x224x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"y":(2)2}]>},
  %arg1: tensor<2x2x4x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {"y":(2)2}, {}]>})
    -> (tensor<1x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {}]>}) {

  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME{LITERAL}: window = {stride = [2, 2], pad = [[0, 0], [0, 0]]}
  // CHECK-SAME: {batch_group_count = 2 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME: : (tensor<2x224x224x2xf32>, tensor<1x1x2x64xf32>) -> tensor<1x112x112x64xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 0], [0, 0]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 2 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {}, {}], unreduced={"x", "y"}>]>
    } : (tensor<2x224x224x4xf32>, tensor<2x2x4x64xf32>) -> tensor<1x112x112x64xf32>

  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[CONV]])
  // CHECK-SAME: replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">, #stablehlo.axis_ref<name = "y">]>
  // CHECK: (tensor<1x112x112x64xf32>) -> tensor<1x112x112x64xf32>
  %1 = sdy.all_reduce {"x", "y"} %0 out_sharding=<@mesh_2_4, [{}, {}, {}, {}]> : tensor<1x112x112x64xf32>

  // CHECK: return %[[RES]] : tensor<1x112x112x64xf32>
  return %1 : tensor<1x112x112x64xf32>
}

// CHECK-LABEL: func @shard_reduction_factors_unreduced_result
// CHECK-SAME: (%arg0: tensor<2x224x224x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"y":(2)2}]>},
// CHECK-SAME:  %arg1: tensor<1x1x2x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {"y":(2)2}, {}]>})
// CHECK-SAME: -> (tensor<1x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {}], unreduced={"x", "y"}>})
func.func @shard_reduction_factors_unreduced_result(
  %arg0: tensor<2x224x224x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"y":(2)2}]>},
  %arg1: tensor<2x2x4x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {"y":(2)2}, {}]>})
    -> (tensor<1x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {}], unreduced={"x", "y"}>}) {

  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%arg0, %arg1)
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME{LITERAL}: window = {stride = [2, 2], pad = [[0, 0], [0, 0]]}
  // CHECK-SAME: {batch_group_count = 2 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME: : (tensor<2x224x224x2xf32>, tensor<1x1x2x64xf32>) -> tensor<1x112x112x64xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 0], [0, 0]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 2 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {}, {}], unreduced={"x", "y"}>]>
    } : (tensor<2x224x224x4xf32>, tensor<2x2x4x64xf32>) -> tensor<1x112x112x64xf32>

  // CHECK: return %[[CONV]] : tensor<1x112x112x64xf32>
  return %0 : tensor<1x112x112x64xf32>
}

// CHECK-LABEL: func @shard_batch_as_spatial_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x12x12x24x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x6x6x64x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<8x7x7x24x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>}) {
func.func @shard_batch_as_spatial_dim(
  %arg0: tensor<16x12x12x24x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>},
  %arg1: tensor<16x6x6x64x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>})
    -> (tensor<16x7x7x24x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>}) {
  // CHECK-NEXT:   %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME:   dim_numbers = [0, 1, 2, b, f]x[0, 1, 2, o, i]->[0, 1, 2, b, f]
  // CHECK-SAME{LITERAL}: window = {stride = [7, 1, 1], lhs_dilate = [8, 1, 1]}
  // CHECK-SAME:   {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
  // CHECK-SAME:   : (tensor<8x12x12x24x32xf32>, tensor<8x6x6x64x32xf32>) -> tensor<8x7x7x24x64xf32>
  // CHECK-NOT:    stablehlo.all_reduce
  // CHECK-NEXT:   return %[[CONV]] : tensor<8x7x7x24x64xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [0, 1, 2, b, f]x[0, 1, 2, o, i]->[0, 1, 2, b, f],
    window = {stride = [15, 1, 1], lhs_dilate = [16, 1, 1]}
    {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{"x"}, {}, {}, {}, {}]>]>
    } : (tensor<16x12x12x24x32xf32>, tensor<16x6x6x64x32xf32>) -> tensor<16x7x7x24x64xf32>
  return %0 : tensor<16x7x7x24x64xf32>
}

// -----

sdy.mesh @empty = <[]>
sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

// CHECK-LABEL: func @empty_mesh_lhs_with_sharded_rhs_and_out
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x224x224x3xf32> {sdy.sharding = #sdy.sharding<@empty, [{}, {}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x3x3x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
// CHECK-SAME: -> (tensor<2x112x112x32xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
func.func @empty_mesh_lhs_with_sharded_rhs_and_out(
  %arg0: tensor<2x224x224x3xf32> {sdy.sharding = #sdy.sharding<@empty, [{}, {}, {}, {}]>},
  %arg1: tensor<3x3x3x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>})
    -> (tensor<2x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}, {"x"}]>}) {
  // CHECK: stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME: : (tensor<2x224x224x3xf32>, tensor<3x3x3x32xf32>) -> tensor<2x112x112x32xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
    {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}, {}, {"x"}]>]>
    } : (tensor<2x224x224x3xf32>, tensor<3x3x3x64xf32>) -> tensor<2x112x112x64xf32>
  return %0 : tensor<2x112x112x64xf32>
}

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>

func.func @mismatched_mesh_convolution(
  %arg0: tensor<2x224x224x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>},
  %arg1: tensor<3x3x3x64xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {}]>})
    -> (tensor<2x112x112x64xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>}) {
  // expected-error @+2 {{'stablehlo.convolution' op failed to resolve mesh}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.convolution' that was explicitly marked illegal}}
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [2, 2], pad = [[0, 1], [0, 1]]}
    {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{"x"}, {}, {}, {}]>]>
    } : (tensor<2x224x224x3xf32>, tensor<3x3x3x64xf32>) -> tensor<2x112x112x64xf32>
  return %0 : tensor<2x112x112x64xf32>
}
