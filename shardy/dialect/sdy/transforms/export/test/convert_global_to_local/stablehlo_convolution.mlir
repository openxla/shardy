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

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_2_1 = <["x"=2, "one"=1]>

// Communication-free convolution with lhs_dilate = 3 and stride = 2 where
// (sIn * lhsDil) % stride == 0 uses local padding [[2, 1]] and post-op
// dynamic_slice with per-device offsets.
// CHECK-LABEL: func @conv_comm_free_post_op_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}, {}]>})
func.func @conv_comm_free_post_op_slice(
    %arg0: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}, {}]>},
    %arg1: tensor<3x1x1x1xf32>)
    -> (tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[2, 1], [0, 0]], lhs_dilate = [3, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x1x2x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x3x8xf32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[1, 1, 1, 1, 0, 0, 0, 0]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[CONV]], %[[C0]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 1, 2, 8] : (tensor<1x1x3x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x2x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1],
    window = {stride = [2, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [3, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}, {"x"}, {}]>]>
    } : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x4x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x2x8xf32>
  return %0 : tensor<1x1x4x8xf32>
}

// Communication-free convolution with (sIn * lhsDil) % stride != 0 pads and
// dynamically slices the local LHS before running local convolution.
// CHECK-LABEL: func @conv_comm_free_pre_op_slice
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>})
func.func @conv_comm_free_pre_op_slice(
    %arg0: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 2, 2, 2, 2]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[ZERO]], low = [0, 0, 0], high = [0, 2, 0], interior = [0, 0, 0] : (tensor<1x4x1xf32>, tensor<f32>) -> tensor<1x6x1xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 4, 1] : (tensor<1x6x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x2x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 2]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {"x"}, {}]>]>
    } : (tensor<1x8x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x2x1xf32>
  return %0 : tensor<1x4x1xf32>
}

// Communication-free convolution with lhs_dilate > 1 and (sIn * lhsDil) %
// stride != 0 moves base dilation into pre-op interior padding and resets
// local lhs_dilate to 1.
// CHECK-LABEL: func @conv_comm_free_pre_op_base_dilation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>})
func.func @conv_comm_free_pre_op_base_dilation(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 2, 2, 2, 2]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[ZERO]], low = [0, 0, 0], high = [0, 3, 0], interior = [0, 1, 0] : (tensor<1x2x1xf32>, tensor<f32>) -> tensor<1x6x1xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 4, 1] : (tensor<1x6x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]], lhs_dilate = [1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x2x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 3]], lhs_dilate = [2]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {"x"}, {}]>]>
    } : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x2x1xf32>
  return %0 : tensor<1x4x1xf32>
}

// Communication-free stride-2 1x1 convolution with diff == 0 preserves
// padding [[0, 0]] without emitting negative high padding.
// CHECK-LABEL: func @conv_comm_free_diff_zero_stride2_no_neg_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>})
func.func @conv_comm_free_diff_zero_stride2_no_neg_pad(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x1xf32>, tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [2], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {"x"}, {}]>]>
    } : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x2x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1xf32>
  return %0 : tensor<1x2x1xf32>
}

// Communication-free pre-op slice where kLow == kHigh == interior == 0 skips
// stablehlo.pad and slices the local LHS directly.
// CHECK-LABEL: func @conv_comm_free_pre_op_no_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x5x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>})
func.func @conv_comm_free_pre_op_no_pad(
    %arg0: tensor<1x10x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 1, 1, 1, 1]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[ARG0]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 4, 1] : (tensor<1x5x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x2x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {"x"}, {}]>]>
    } : (tensor<1x10x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x2x1xf32>
  return %0 : tensor<1x4x1xf32>
}

// Communication-free convolution with a post-op slice and sharded contracting
// feature dimension slices the local convolution output before all_reduce.
// CHECK-LABEL: func @conv_comm_free_post_op_slice_with_reduction_axes
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"y"}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y"}, {}]>})
// CHECK-SAME: -> (tensor<1x1x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}, {}]>})
func.func @conv_comm_free_post_op_slice_with_reduction_axes(
    %arg0: tensor<1x4x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"y"}, {"x"}, {}]>},
    %arg1: tensor<3x1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y"}, {}]>})
    -> (tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[2, 1], [0, 0]], lhs_dilate = [3, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x1x2x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x3x8xf32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[1, 1, 1, 1, 0, 0, 0, 0]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONV]], %[[C0]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 1, 2, 8] : (tensor<1x1x3x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x2x8xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[SLICE]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "y">]>, use_global_device_ids}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<f32>, %[[RARG1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<1x1x2x8xf32>) -> tensor<1x1x2x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1],
    window = {stride = [2, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [3, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}, {"x"}, {}]>]>
    } : (tensor<1x4x4x8xf32>, tensor<3x1x4x1xf32>) -> tensor<1x1x4x8xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x1x2x8xf32>
  return %0 : tensor<1x1x4x8xf32>
}

// Combines a batch-as-spatial dimension (dim 0, updating stride 3 -> 1 and
// lhs_dilate 4 -> 2) with a pre-op dilated communication-free dimension
// (dim 1, moving lhs_dilate = 2 into pre-op interior padding and resetting
// local lhs_dilate[1] to 1).
// CHECK-LABEL: func @conv_batch_as_spatial_with_pre_op_base_dilation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<2x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<2x2x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {}, {}]>})
func.func @conv_batch_as_spatial_with_pre_op_base_dilation(
    %arg0: tensor<4x4x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {}, {}]>},
    %arg1: tensor<4x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}, {}]>})
    -> (tensor<4x4x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {"y":(1)2}, {}, {}]>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 2, 2, 0, 0, 2, 2]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[ZERO]], low = [0, 0, 0, 0], high = [0, 3, 0, 0], interior = [0, 1, 0, 0] : (tensor<2x2x1x1xf32>, tensor<f32>) -> tensor<2x6x1x1xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C0]], %[[OFF]], %[[C0]], %[[C0]], sizes = [2, 4, 1, 1] : (tensor<2x6x1x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x4x1x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [0, 1, b, f]x[0, 1, o, i]->[0, 1, b, f], window = {stride = [1, 3], pad = [[0, 0], [0, 0]], lhs_dilate = [2, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<2x4x1x1xf32>, tensor<2x1x1x1xf32>) -> tensor<2x2x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [0, 1, b, f]x[0, 1, o, i]->[0, 1, b, f],
    window = {stride = [3, 3], pad = [[0, 0], [0, 3]], lhs_dilate = [4, 2]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{"x"}, {"y":(1)2}, {}, {}]>]>
    } : (tensor<4x4x1x1xf32>, tensor<4x1x1x1xf32>) -> tensor<4x4x1x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<2x2x1x1xf32>
  return %0 : tensor<4x4x1x1xf32>
}

// A size-1 axis on an RHS kernel spatial dimension does not cause
// buildLocalWindowLoweringPlan to skip the communication-free spatial dim.
// CHECK-LABEL: func @conv_comm_free_rhs_size_one_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{"one"}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>})
func.func @conv_comm_free_rhs_size_one_axis(
    %arg0: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{"one"}, {}, {}]>})
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 2]> : tensor<2xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<2xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[ZERO]], low = [0, 0, 0], high = [0, 2, 0], interior = [0, 0, 0] : (tensor<1x4x1xf32>, tensor<f32>) -> tensor<1x6x1xf32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 4, 1] : (tensor<1x6x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x2x1xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[CONV]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_1, axes = [#stablehlo.axis_ref<name = "one">]>, use_global_device_ids}> ({
  // CHECK-NEXT: ^bb0(%[[RARG0:.*]]: tensor<f32>, %[[RARG1:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[RARG0]], %[[RARG1]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<1x2x1xf32>) -> tensor<1x2x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 2]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_1, [{}, {"x"}, {}]>]>
    } : (tensor<1x8x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x2x1xf32>
  return %0 : tensor<1x4x1xf32>
}

// Trailing all-padding shards in a communication-free convolution
// (post-divisibility-padding from origIn = 1) clamp local low padding to
// -sInDilated (-1) instead of growing the local output with the shard count.
// CHECK-LABEL: func @conv_comm_free_post_op_clamp_trailing_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"y"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x10x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"y"}, {}]>})
func.func @conv_comm_free_post_op_clamp_trailing_padding(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"y"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> (tensor<1x40x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"y"}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[0, 10]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x1x1xf32>, tensor<1x1x1xf32>) -> tensor<1x11x1xf32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 1, 1, 1, 0, 1, 1, 1]> : tensor<8xi32>
  // CHECK-NEXT: %[[OFF_1D:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF:.*]] = stablehlo.reshape %[[OFF_1D]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[RES:.*]] = stablehlo.dynamic_slice %[[CONV]], %[[C0]], %[[OFF]], %[[C0]], sizes = [1, 10, 1] : (tensor<1x11x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x10x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [1], pad = [[0, 36]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {"y"}, {}]>]>
    } : (tensor<1x4x1xf32>, tensor<1x1x1xf32>) -> tensor<1x40x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x10x1xf32>
  return %0 : tensor<1x40x1xf32>
}

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

// Quantized convolution requiring pre-op zero padding fails conversion cleanly
// instead of aborting in createZeroConstant.
func.func @conv_comm_free_pre_op_quantized_unsupported(
    %arg0: tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1x!quant.uniform<i8:f32, 1.000000e+00:0>>)
    -> (tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
  // expected-error @+1 {{failed to legalize operation 'stablehlo.convolution' that was explicitly marked illegal}}
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 2]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {"x"}, {}]>]>
    } : (tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<1x1x1x!quant.uniform<i8:f32, 1.000000e+00:0>>) -> tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
  return %0 : tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
}
