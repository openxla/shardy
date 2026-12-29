// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=false rng-bit-generator-unsafe=false" | FileCheck %s --check-prefixes=CHECK,REPL
// RUN: sdy_opt %s -sdy-resolve-permutation-factors="enable-halo-exchange=true rng-bit-generator-unsafe=true" | FileCheck %s --check-prefixes=CHECK,HALO

// CHECK: sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @mesh = <["a"=2, "b"=2]>
// CHECK: @mesh_a4 = <["a"=4, "b"=2]>
sdy.mesh @mesh_a4 = <["a"=4, "b"=2]>
// CHECK: sdy.mesh @mesh_2_1 = <["x"=2, "one"=1]>
sdy.mesh @mesh_2_1 = <["x"=2, "one"=1]>

// CHECK-LABEL: func @convolution_spatial_permutation
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_spatial_permutation(
    %arg0: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<1x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x16x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x14x14xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x14x14xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {}, {"a"}, {}]>, <@mesh, [{?}, {?}, {?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {}]>] manual_axes={"a"} (%arg2: tensor<1x1x8x16xf32>, %arg3: tensor<3x3x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 7:8, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x1x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 0:1, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1x1x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x1x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x1x16xf32>) -> tensor<1x1x10x16xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_IN_GRP:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID_IN_GRP]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[C_ZERO]], %[[ADD]], %[[C_ZERO]], sizes = [1, 1, 9, 16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x9x16xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x9x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x7x14xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x1x7x14xf32>
  // HALO-NEXT: } : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>, tensor<f32>) -> tensor<1x1x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x14x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x14x14xf32>
  return %0 : tensor<1x1x14x14xf32>
}

// CHECK-LABEL: func @convolution_rhs_spatial_permutation_lhs_size_one
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16x1xf32>, %[[ARG1:.*]]: tensor<16x10x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<8x10x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}]>})
func.func @convolution_rhs_spatial_permutation_lhs_size_one(
    %arg0: tensor<8x16x1xf32>,
    %arg1: tensor<16x10x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}]>})
    -> (tensor<8x10x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[RESHARD_RHS:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}]> : tensor<16x10x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[RESHARD_RHS]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0]x[i, o, 0]->[b, f, 0], window = {stride = [1], pad = [[3, 3]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<8x16x1xf32>, tensor<16x10x4xf32>) -> tensor<8x10x4xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}]> : tensor<8x10x4xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<8x10x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0] x [i, o, 0] -> [b, f, 0],
    window = {stride = [1], pad = [[3, 3]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}]>]>
    }
    : (tensor<8x16x1xf32>, tensor<16x10x4xf32>) -> tensor<8x10x4xf32>
  return %0 : tensor<8x10x4xf32>
}

// CHECK-LABEL: func @convolution_batch_group_count_per_group_size_one_kept
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}, {}, {}]>}, %[[ARG1:.*]]: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
func.func @convolution_batch_group_count_per_group_size_one_kept(
    %arg0: tensor<3x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}, {}, {}]>},
    %arg1: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
    -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 3 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}]>]>} : (tensor<3x1x1x2xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x3xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 3 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}]>]>
    }
    : (tensor<3x1x1x2xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  return %0 : tensor<1x1x1x3xf32>
}

// CHECK-LABEL: func @convolution_feature_group_count_per_group_size_one_kept
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}, %[[ARG1:.*]]: tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
func.func @convolution_feature_group_count_per_group_size_one_kept(
    %arg0: tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>},
    %arg1: tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
    -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 3 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}]>]>} : (tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x3xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 3 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}]>]>
    }
    : (tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32>
  return %0 : tensor<1x1x1x3xf32>
}

// CHECK-LABEL: func @convolution_batch_group_count_per_group_batch_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<6x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}, {}, {}]>}, %[[ARG1:.*]]: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<2x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
func.func @convolution_batch_group_count_per_group_batch_replicated(
    %arg0: tensor<6x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a"}, {}, {}, {}]>},
    %arg1: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
    -> (tensor<2x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[RESHARD_LHS:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}, {}]> : tensor<6x1x1x2xf32>
  // CHECK-NEXT: %[[RESHARD_RHS:.*]] = sdy.reshard %[[ARG1]] <@mesh_a4, [{}, {}, {}, {}]> : tensor<1x1x2x3xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_LHS]], %[[RESHARD_RHS]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 3 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {}]>]>} : (tensor<6x1x1x2xf32>, tensor<1x1x2x3xf32>) -> tensor<2x1x1x3xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {}, {}, {"a"}]> : tensor<2x1x1x3xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x1x1x3xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 3 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}]>]>
    }
    : (tensor<6x1x1x2xf32>, tensor<1x1x2x3xf32>) -> tensor<2x1x1x3xf32>
  return %0 : tensor<2x1x1x3xf32>
}

// CHECK-LABEL: func @convolution_feature_group_count_per_group_feature_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1x6xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}, %[[ARG1:.*]]: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
func.func @convolution_feature_group_count_per_group_feature_replicated(
    %arg0: tensor<1x1x1x6xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>},
    %arg1: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
    -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[RESHARD_LHS:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}, {}]> : tensor<1x1x1x6xf32>
  // CHECK-NEXT: %[[RESHARD_RHS:.*]] = sdy.reshard %[[ARG1]] <@mesh_a4, [{}, {}, {}, {}]> : tensor<1x1x2x3xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_LHS]], %[[RESHARD_RHS]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 3 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {}]>]>} : (tensor<1x1x1x6xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {}, {}, {"a"}]> : tensor<1x1x1x3xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x1x3xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 3 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}]>]>
    }
    : (tensor<1x1x1x6xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  return %0 : tensor<1x1x1x3xf32>
}

// CHECK-LABEL: func @convolution_feature_group_count_per_group_reduction_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a", "b"}]>}, %[[ARG1:.*]]: tensor<1x1x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"b"}, {"a"}]>})
// CHECK-SAME: -> (tensor<1x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
func.func @convolution_feature_group_count_per_group_reduction_replicated(
    %arg0: tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a", "b"}]>},
    %arg1: tensor<1x1x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"b"}, {"a"}]>})
    -> (tensor<1x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[RESHARD_LHS:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {"a"}]> : tensor<1x1x1x4xf32>
  // CHECK-NEXT: %[[RESHARD_RHS:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}, {"a"}]> : tensor<1x1x2x2xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_LHS]], %[[RESHARD_RHS]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"a"}]>]>} : (tensor<1x1x1x4xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x2xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 2 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"a"}], unreduced={"b"}>]>
    }
    : (tensor<1x1x1x4xf32>, tensor<1x1x2x2xf32>) -> tensor<1x1x1x2xf32>
  %1 = sdy.all_reduce {"b"} %0 out_sharding=<@mesh, [{}, {}, {}, {"a"}]> : tensor<1x1x1x2xf32>
  return %1 : tensor<1x1x1x2xf32>
}

// CHECK-LABEL: func @convolution_batch_group_count_divisible_per_group_kept
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>}, %[[ARG1:.*]]: tensor<1x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<2x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
func.func @convolution_batch_group_count_divisible_per_group_kept(
    %arg0: tensor<4x1x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>},
    %arg1: tensor<1x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
    -> (tensor<2x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 2 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"a"}]>]>} : (tensor<4x1x1x2xf32>, tensor<1x1x2x4xf32>) -> tensor<2x1x1x4xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<2x1x1x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 2 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"a"}]>]>
    }
    : (tensor<4x1x1x2xf32>, tensor<1x1x2x4xf32>) -> tensor<2x1x1x4xf32>
  return %0 : tensor<2x1x1x4xf32>
}

// CHECK-LABEL: func @convolution_feature_group_count_divisible_per_group_kept
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>}, %[[ARG1:.*]]: tensor<1x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
// CHECK-SAME: -> (tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
func.func @convolution_feature_group_count_divisible_per_group_kept(
    %arg0: tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>},
    %arg1: tensor<1x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>})
    -> (tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 2 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"a"}]>]>} : (tensor<1x1x1x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x1x4xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 2 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {"a"}]>]>
    }
    : (tensor<1x1x1x4xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x1x4xf32>
  return %0 : tensor<1x1x1x4xf32>
}

// CHECK-LABEL: func @convolution_batch_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<2x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
func.func @convolution_batch_sharded(
    %arg0: tensor<2x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<2x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}, {}, {}]>]>} : (tensor<2x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<2x1x14x14xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {}, {}]> : tensor<2x1x14x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x1x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}, {}, {}]>]>
    }
    : (tensor<2x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<2x1x14x14xf32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}, {}, {}]> : tensor<2x1x14x14xf32>
  return %1 : tensor<2x1x14x14xf32>
}

// CHECK-LABEL: func @convolution_features_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x2x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>}, %[[ARG1:.*]]: tensor<3x3x2x2xf32>)
// CHECK-SAME: -> (tensor<1x2x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
func.func @convolution_features_sharded(
    %arg0: tensor<1x2x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
    %arg1: tensor<3x3x2x2xf32>)
    -> (tensor<1x2x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}, {}]>]>} : (tensor<1x2x16x16xf32>, tensor<3x3x2x2xf32>) -> tensor<1x2x14x14xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {}, {}]> : tensor<1x2x14x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x2x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}, {}]>]>
    }
    : (tensor<1x2x16x16xf32>, tensor<3x3x2x2xf32>) -> tensor<1x2x14x14xf32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}, {}, {}]> : tensor<1x2x14x14xf32>
  return %1 : tensor<1x2x14x14xf32>
}

// CHECK-LABEL: func @convolution_spatial_stride_padding
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x8x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_spatial_stride_padding(
    %arg0: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<1x1x8x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x16x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[1, 1], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x8x14xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x8x14xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {}, {"a"}, {}]>, <@mesh, [{?}, {?}, {?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {}]>] manual_axes={"a"} (%arg2: tensor<1x1x8x16xf32>, %arg3: tensor<3x3x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 7:8, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x1x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg2, dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x1x16xf32>, tensor<1x1x8x16xf32>) -> tensor<1x1x9x16xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[CONCAT]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x9x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x4x14xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x1x4x14xf32>
  // HALO-NEXT: } : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>, tensor<f32>) -> tensor<1x1x8x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [2, 1], pad = [[1, 1], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x8x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x8x14xf32>
  return %0 : tensor<1x1x8x14xf32>
}

// CHECK-LABEL: func @convolution_dilations
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x12x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_dilations(
    %arg0: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<1x1x12x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x16x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [2, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x12x14xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x12x14xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {}, {"a"}, {}]>, <@mesh, [{?}, {?}, {?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {}]>] manual_axes={"a"} (%arg2: tensor<1x1x8x16xf32>, %arg3: tensor<3x3x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 6:8, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x2x16xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x2x16xf32>) -> tensor<1x1x2x16xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 0:2, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x2x16xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1x2x16xf32>) -> tensor<1x1x2x16xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x2x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x2x16xf32>) -> tensor<1x1x12x16xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_IN_GRP:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID_IN_GRP]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[C_ZERO]], %[[ADD]], %[[C_ZERO]], sizes = [1, 1, 10, 16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x12x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x10x16xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [2, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x6x14xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x1x6x14xf32>
  // HALO-NEXT: } : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>, tensor<f32>) -> tensor<1x1x12x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [2, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x12x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x12x14xf32>
  return %0 : tensor<1x1x12x14xf32>
}

// CHECK-LABEL: func @convolution_2d_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {"b"}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {"b"}]>})
func.func @convolution_2d_sharded(
    %arg0: tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {"b"}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<1x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {"b"}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x16x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[1, 1], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x16x16xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {"b"}]> : tensor<1x1x16x16xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {}, {"a"}, {"b"}]>, <@mesh, [{?}, {?}, {?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {"b"}]>] manual_axes={"a", "b"} (%arg2: tensor<1x1x8x8xf32>, %arg3: tensor<3x3x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L0:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 7:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x8xf32>) -> tensor<1x1x1x8xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x1x8xf32>) -> tensor<1x1x1x8xf32>
  // HALO-NEXT:   %[[SLICE_R0:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 0:1, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x8xf32>) -> tensor<1x1x1x8xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R0]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1x1x8xf32>) -> tensor<1x1x1x8xf32>
  // HALO-NEXT:   %[[CONCAT0:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x1x8xf32>, tensor<1x1x8x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x10x8xf32>
  // HALO-NEXT:   %[[SLICE_L1:.*]] = stablehlo.slice %[[CONCAT0]] [0:1, 0:1, 0:10, 7:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x8xf32>) -> tensor<1x1x10x1xf32>
  // HALO-NEXT:   %[[CP3:.*]] = "stablehlo.collective_permute"(%[[SLICE_L1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x10x1xf32>) -> tensor<1x1x10x1xf32>
  // HALO-NEXT:   %[[SLICE_R1:.*]] = stablehlo.slice %[[CONCAT0]] [0:1, 0:1, 0:10, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x8xf32>) -> tensor<1x1x10x1xf32>
  // HALO-NEXT:   %[[CP4:.*]] = "stablehlo.collective_permute"(%[[SLICE_R1]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<1x1x10x1xf32>) -> tensor<1x1x10x1xf32>
  // HALO-NEXT:   %[[CONCAT1:.*]] = stablehlo.concatenate %[[CP3]], %[[CONCAT0]], %[[CP4]], dim = 3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x1xf32>, tensor<1x1x10x8xf32>, tensor<1x1x10x1xf32>) -> tensor<1x1x10x10xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[CONCAT1]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x10xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x8x8xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x1x8x8xf32>
  // HALO-NEXT: } : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>, tensor<f32>) -> tensor<1x1x16x16xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[1, 1], [1, 1]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {"b"}]>]>
    }
    : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x16x16xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x16x16xf32>
  return %0 : tensor<1x1x16x16xf32>
}

// CHECK-LABEL: func @convolution_subaxis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<2x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>})
func.func @convolution_subaxis(
    %arg0: tensor<2x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<2x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"a":(1)2}, {}, {}, {}]> : tensor<2x1x16x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<2x1x14x14xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]> : tensor<2x1x14x14xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>, <@mesh_a4, [{?}, {?}, {?}, {?}]>, <@mesh_a4, []>] out_shardings=[<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>] manual_axes={"a":(2)2} (%arg2: tensor<2x1x8x16xf32>, %arg3: tensor<3x3x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [0:2, 0:1, 7:8, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x8x16xf32>) -> tensor<2x1x1x16xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [4, 6], [5, 7]]> : tensor<4x2xi64>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x1x16xf32>) -> tensor<2x1x1x16xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:2, 0:1, 0:1, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x8x16xf32>) -> tensor<2x1x1x16xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [6, 4], [7, 5]]> : tensor<4x2xi64>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x1x16xf32>) -> tensor<2x1x1x16xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x1x16xf32>, tensor<2x1x8x16xf32>, tensor<2x1x1x16xf32>) -> tensor<2x1x10x16xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[C_REM:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[REM:.*]] = stablehlo.remainder %[[DIV]], %[[C_REM]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_IN_GRP:.*]] = stablehlo.convert %[[REM]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID_IN_GRP]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[C_ZERO]], %[[ADD]], %[[C_ZERO]], sizes = [2, 1, 9, 16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x10x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<2x1x9x16xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {}, {}]>]>} : (tensor<2x1x9x16xf32>, tensor<3x3x1x1xf32>) -> tensor<2x1x7x14xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<2x1x7x14xf32>
  // HALO-NEXT: } : (tensor<2x1x16x16xf32>, tensor<3x3x1x1xf32>, tensor<f32>) -> tensor<2x1x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"a":(1)2}, {}, {"a":(2)2}, {}]>]>
    }
    : (tensor<2x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<2x1x14x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x1x14x14xf32>
  return %0 : tensor<2x1x14x14xf32>
}

// CHECK-LABEL: func @convolution_lhs_and_rhs_dilations_low_pad
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_lhs_and_rhs_dilations_low_pad(
    %arg0: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x1x1x1xf32>)
    -> (tensor<1x1x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x4x8xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[4, 6], [0, 0]], lhs_dilate = [3, 1], rhs_dilate = [2, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x16x8xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x16x8xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {}, {"a"}, {}]>, <@mesh, [{?}, {?}, {?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {}]>] manual_axes={"a"} (%arg2: tensor<1x1x2x8xf32>, %arg3: tensor<3x1x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 0:1, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x2x8xf32>) -> tensor<1x1x1x8xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1x1x8xf32>) -> tensor<1x1x1x8xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %arg2, %[[CP1]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x2x8xf32>, tensor<1x1x1x8xf32>) -> tensor<1x1x3x8xf32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %arg4, low = [0, 0, 1, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x3x8xf32>, tensor<f32>) -> tensor<1x1x5x8xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_IN_GRP:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_DIFF:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID_IN_GRP]], %[[C_DIFF]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_BASE]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[UNDIL:.*]] = stablehlo.divide %[[ADD]], %[[C_DIL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C_ZERO]], %[[C_ZERO]], %[[UNDIL]], %[[C_ZERO]], sizes = [1, 1, 4, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x5x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x4x8xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[2, 1], [0, 0]], lhs_dilate = [3, 1], rhs_dilate = [2, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x9x8xf32>
  // HALO-NEXT:   %[[C_POST_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[POST_PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_POST_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[POST_DIV:.*]] = stablehlo.divide %[[POST_PID]], %[[C_POST_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[POST_ID:.*]] = stablehlo.convert %[[POST_DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_POST_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[POST_OFF:.*]] = stablehlo.subtract %[[C_POST_BASE]], %[[POST_ID]] : tensor<i32>
  // HALO-NEXT:   %[[POST_SLICE:.*]] = stablehlo.dynamic_slice %[[LOCAL_CONV]], %[[C_POST_ZERO]], %[[C_POST_ZERO]], %[[POST_OFF]], %[[C_POST_ZERO]], sizes = [1, 1, 8, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x9x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x8x8xf32>
  // HALO-NEXT:   sdy.return %[[POST_SLICE]] : tensor<1x1x8x8xf32>
  // HALO-NEXT: } : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>, tensor<f32>) -> tensor<1x1x16x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[4, 6], [0, 0]], lhs_dilate = [3, 1], rhs_dilate = [2, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x16x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x16x8xf32>
  return %0 : tensor<1x1x16x8xf32>
}

// CHECK-LABEL: func @convolution_spatial_reduction_window_reversal_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<8x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
func.func @convolution_spatial_reduction_window_reversal_replicated(
    %arg0: tensor<1x1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<8x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
    -> (tensor<1x1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_LHS:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x8x1xf32>
  // CHECK-NEXT: %[[RESHARD_RHS:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}, {}]> : tensor<8x1x1x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_LHS]], %[[RESHARD_RHS]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]], reverse = [true, false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x1xf32>, tensor<8x1x1x1xf32>) -> tensor<1x1x1x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]], reverse = [1, 0]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"a"}>]>
    }
    : (tensor<1x1x8x1xf32>, tensor<8x1x1x1xf32>) -> tensor<1x1x1x1xf32>
  %1 = sdy.all_reduce {"a"} %0 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x1x1xf32>
  return %1 : tensor<1x1x1x1xf32>
}

// CHECK-LABEL: func @convolution_indivisible_group_and_per_group_reduction_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1x6xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a", "b"}]>}, %[[ARG1:.*]]: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {"b"}, {"a"}]>})
// CHECK-SAME: -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>})
func.func @convolution_indivisible_group_and_per_group_reduction_replicated(
    %arg0: tensor<1x1x1x6xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a", "b"}]>},
    %arg1: tensor<1x1x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {"b"}, {"a"}]>})
    -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {"a"}]>}) {
  // CHECK-NEXT: %[[RESHARD_LHS:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}, {}]> : tensor<1x1x1x6xf32>
  // CHECK-NEXT: %[[RESHARD_RHS:.*]] = sdy.reshard %[[ARG1]] <@mesh_a4, [{}, {}, {}, {}]> : tensor<1x1x2x3xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_LHS]], %[[RESHARD_RHS]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 3 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {}]>]>} : (tensor<1x1x1x6xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {}, {}, {"a"}]> : tensor<1x1x1x3xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x1x3xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 3 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}, {"a"}], unreduced={"b"}>]>
    }
    : (tensor<1x1x1x6xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  %1 = sdy.all_reduce {"b"} %0 out_sharding=<@mesh_a4, [{}, {}, {}, {"a"}]> : tensor<1x1x1x3xf32>
  return %1 : tensor<1x1x1x3xf32>
}

// CHECK-LABEL: func @convolution_spatial_halo_with_indivisible_non_spatial_dim_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<3x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {}, {"a"}, {}]>})
func.func @convolution_spatial_halo_with_indivisible_non_spatial_dim_replicated(
    %arg0: tensor<3x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<3x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{"b"}, {}, {}, {}]> : tensor<3x1x16x16xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b"}, {}, {}, {}]>]>} : (tensor<3x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<3x1x14x14xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{"b"}, {}, {"a"}, {}]> : tensor<3x1x14x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<3x1x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b"}, {}, {"a"}, {}]>]>
    }
    : (tensor<3x1x16x16xf32>, tensor<3x3x1x1xf32>) -> tensor<3x1x14x14xf32>
  return %0 : tensor<3x1x14x14xf32>
}

// CHECK-LABEL: func @convolution_spatial_halo_with_batch_group_per_group_out_sharded_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x2xf32>)
// CHECK-SAME: -> (tensor<2x2x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {}, {"a"}, {}]>})
func.func @convolution_spatial_halo_with_batch_group_per_group_out_sharded_replicated(
    %arg0: tensor<4x1x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x1x2xf32>)
    -> (tensor<2x2x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<4x1x16x16xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 2 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<4x1x16x16xf32>, tensor<3x3x1x2xf32>) -> tensor<2x2x14x14xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{"b"}, {}, {"a"}, {}]> : tensor<2x2x14x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x2x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 2 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b"}, {}, {"a"}, {}]>]>
    }
    : (tensor<4x1x16x16xf32>, tensor<3x3x1x2xf32>) -> tensor<2x2x14x14xf32>
  return %0 : tensor<2x2x14x14xf32>
}

// CHECK-LABEL: func @convolution_indivisible_spatial
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x15x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x13x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_indivisible_spatial(
    %arg0: tensor<1x1x15x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<1x1x13x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x15x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x15x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x13x14xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x13x14xf32>

  // HALO-NEXT: %[[PAD_ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[PAD_IN:.*]] = stablehlo.pad %[[ARG0]], %[[PAD_ZERO]], low = [0, 0, 0, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>} : (tensor<1x1x15x16xf32>, tensor<f32>) -> tensor<1x1x16x16xf32>
  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[PAD_IN]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {}, {"a"}, {}]>, <@mesh, [{?}, {?}, {?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {}]>] manual_axes={"a"} (%arg2: tensor<1x1x8x16xf32>, %arg3: tensor<3x3x1x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 7:8, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x1x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:1, 0:1, 0:1, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x8x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1x1x16xf32>) -> tensor<1x1x1x16xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x1x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x1x16xf32>) -> tensor<1x1x10x16xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_IN_GRP:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID_IN_GRP]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[C_ZERO]], %[[ADD]], %[[C_ZERO]], sizes = [1, 1, 9, 16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x10x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x9x16xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x9x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x7x14xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x1x7x14xf32>
  // HALO-NEXT: } : (tensor<1x1x16x16xf32>, tensor<3x3x1x1xf32>, tensor<f32>) -> tensor<1x1x14x14xf32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:1, 0:1, 0:13, 0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>} : (tensor<1x1x14x14xf32>) -> tensor<1x1x13x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x15x16xf32>, tensor<3x3x1x1xf32>) -> tensor<1x1x13x14xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x13x14xf32>
  return %0 : tensor<1x1x13x14xf32>
}

// CHECK-LABEL: func @convolution_spatial_halo_and_reduction_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x2x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}, {"a"}, {}]>}, %[[ARG1:.*]]: tensor<3x3x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"b"}, {}]>})
// CHECK-SAME: -> (tensor<1x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_spatial_halo_and_reduction_sharded(
    %arg0: tensor<1x2x16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"b"}, {"a"}, {}]>},
    %arg1: tensor<3x3x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"b"}, {}]>})
    -> (tensor<1x1x14x14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"b"}, {}, {}]> : tensor<1x2x16x16xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"b"}>]>} : (tensor<1x2x16x16xf32>, tensor<3x3x2x1xf32>) -> tensor<1x1x14x14xf32>
  // REPL-NEXT: %[[RESHARD_OUT:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}], unreduced={"b"}> : tensor<1x1x14x14xf32>
  // REPL-NEXT: %[[AR:.*]] = sdy.all_reduce {"b"} %[[RESHARD_OUT]] out_sharding=<@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x14x14xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {"b"}, {"a"}, {}]>, <@mesh, [{}, {}, {"b"}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {}, {"a"}, {}], unreduced={"b"}>] manual_axes={"a"} (%arg2: tensor<1x2x8x16xf32>, %arg3: tensor<3x3x2x1xf32>, %arg4: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %arg2 [0:1, 0:2, 7:8, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}, {}]>]>} : (tensor<1x2x8x16xf32>) -> tensor<1x2x1x16xf32>
  // HALO-NEXT:   %[[CP1:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}, {}]>]>} : (tensor<1x2x1x16xf32>) -> tensor<1x2x1x16xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %arg2 [0:1, 0:2, 0:1, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}, {}]>]>} : (tensor<1x2x8x16xf32>) -> tensor<1x2x1x16xf32>
  // HALO-NEXT:   %[[CP2:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]]) <{channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>,
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}, {}]>]>} : (tensor<1x2x1x16xf32>) -> tensor<1x2x1x16xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP1]], %arg2, %[[CP2]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}, {}]>]>} : (tensor<1x2x1x16xf32>, tensor<1x2x8x16xf32>, tensor<1x2x1x16xf32>) -> tensor<1x2x10x16xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID_IN_GRP:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_STRIDE:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_OFFSET:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID_IN_GRP]], %[[C_STRIDE]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_OFFSET]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[C_ZERO]], %[[ADD]], %[[C_ZERO]], sizes = [1, 2, 9, 16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}, {}, {}]>]>} : (tensor<1x2x10x16xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x2x9x16xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %arg3)
  // HALO-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"b"}>]>} : (tensor<1x2x9x16xf32>, tensor<3x3x2x1xf32>) -> tensor<1x1x7x14xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x1x7x14xf32>
  // HALO-NEXT: } : (tensor<1x2x16x16xf32>, tensor<3x3x2x1xf32>, tensor<f32>) -> tensor<1x1x14x14xf32>
  // HALO-NEXT: %[[AR:.*]] = sdy.all_reduce {"b"} %[[MC]] out_sharding=<@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x14x14xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}], unreduced={"b"}>]>
    }
    : (tensor<1x2x16x16xf32>, tensor<3x3x2x1xf32>) -> tensor<1x1x14x14xf32>
  %1 = sdy.all_reduce {"b"} %0 out_sharding=<@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x14x14xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x1x14x14xf32>
  return %1 : tensor<1x1x14x14xf32>
}

// CHECK-LABEL: func @convolution_spatial_halo_skipped_when_lhs_resharded_from_other_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x16x16x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>}, %[[ARG1:.*]]: tensor<3x3x1x1xf32>)
// CHECK-SAME: -> (tensor<2x14x14x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>})
func.func @convolution_spatial_halo_skipped_when_lhs_resharded_from_other_dim(
    %arg0: tensor<2x16x16x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>},
    %arg1: tensor<3x3x1x1xf32>)
    -> (tensor<2x14x14x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"a"}, {}, {}]> : tensor<2x16x16x1xf32>
  // CHECK-NEXT: %[[RESHARD1:.*]] = sdy.reshard %[[RESHARD0]] <@mesh, [{}, {}, {}, {}]> : tensor<2x16x16x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD1]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<2x16x16x1xf32>, tensor<3x3x1x1xf32>) -> tensor<2x14x14x1xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {}, {}]> : tensor<2x14x14x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<2x14x14x1xf32>
  %0 = sdy.reshard %arg0 <@mesh, [{}, {"a"}, {}, {}]> : tensor<2x16x16x1xf32>
  %1 = stablehlo.convolution(%0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}, {}]>]>
    }
    : (tensor<2x16x16x1xf32>, tensor<3x3x1x1xf32>) -> tensor<2x14x14x1xf32>
  return %1 : tensor<2x14x14x1xf32>
}

// CHECK-LABEL: func @conv_dual_semantics_only_spatial_reduction
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
func.func @conv_dual_semantics_only_spatial_reduction(
  %arg0: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
  %arg1: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
    -> (tensor<1x3x8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x8x8x2xf32>
  // CHECK-NEXT: %[[RHS_REPL:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}, {}]> : tensor<8x1x2x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS_REPL]], %[[RHS_REPL]])
  // CHECK-SAME:   {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>}
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: return %[[CONV]] : tensor<1x3x8x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[1, 1], [0, 0]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}, {}, {}], unreduced={"a"}>]>
    } : (tensor<1x8x8x2xf32>, tensor<8x1x2x4xf32>) -> tensor<1x3x8x4xf32>
  %1 = sdy.all_reduce {"a"} %0 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x3x8x4xf32>
  return %1 : tensor<1x3x8x4xf32>
}

// CHECK-LABEL: func @conv_dual_semantics_with_other_reduction_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {"b"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {"b"}, {}]>})
func.func @conv_dual_semantics_with_other_reduction_axis(
  %arg0: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {"b"}]>},
  %arg1: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {"b"}, {}]>})
    -> (tensor<1x3x8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {"b"}]> : tensor<1x8x8x2xf32>
  // CHECK-NEXT: %[[RHS_REPL:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {"b"}, {}]> : tensor<8x1x2x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS_REPL]], %[[RHS_REPL]])
  // CHECK-SAME:   {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"b"}>]>}
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"b"} %[[CONV]] out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x3x8x4xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x3x8x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[1, 1], [0, 0]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}, {}, {}], unreduced={"a", "b"}>]>
    } : (tensor<1x8x8x2xf32>, tensor<8x1x2x4xf32>) -> tensor<1x3x8x4xf32>
  %1 = sdy.all_reduce {"a", "b"} %0 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x3x8x4xf32>
  return %1 : tensor<1x3x8x4xf32>
}

// CHECK-LABEL: func @conv_pure_reduction_1x1_unpadded_unchanged
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
func.func @conv_pure_reduction_1x1_unpadded_unchanged(
  %arg0: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
  %arg1: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
    -> (tensor<1x1x8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NOT:  sdy.reshard
  // CHECK:      %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME:   {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}], unreduced={"a"}>]>}
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"a"} %[[CONV]] out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x8x4xf32>
  // CHECK-NEXT: return %[[AR]] : tensor<1x1x8x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}, {}, {}], unreduced={"a"}>]>
    } : (tensor<1x8x8x2xf32>, tensor<8x1x2x4xf32>) -> tensor<1x1x8x4xf32>
  %1 = sdy.all_reduce {"a"} %0 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x8x4xf32>
  return %1 : tensor<1x1x8x4xf32>
}

// CHECK-LABEL: func @conv_spatial_reduction_window_reversal_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
func.func @conv_spatial_reduction_window_reversal_replicated(
  %arg0: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}, {}]>},
  %arg1: tensor<8x1x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
    -> (tensor<1x1x8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>}) {
  // CHECK-NEXT: %[[LHS_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x8x8x2xf32>
  // CHECK-NEXT: %[[RHS_REPL:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}, {}]> : tensor<8x1x2x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS_REPL]], %[[RHS_REPL]])
  // CHECK-SAME:   {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>}
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x8x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]], reverse = [1, 0]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}, {}, {}], unreduced={"a"}>]>
    } : (tensor<1x8x8x2xf32>, tensor<8x1x2x4xf32>) -> tensor<1x1x8x4xf32>
  %1 = sdy.all_reduce {"a"} %0 out_sharding=<@mesh, [{}, {}, {}, {}]> : tensor<1x1x8x4xf32>
  return %1 : tensor<1x1x8x4xf32>
}

// CHECK-LABEL: func @conv_dual_semantics_with_partitioned_output_spatial_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x3x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
func.func @conv_dual_semantics_with_partitioned_output_spatial_dim(
  %arg0: tensor<1x8x8x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
  %arg1: tensor<8x3x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}, {}, {}]>})
    -> (tensor<1x3x8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"b"}, {}]>}) {
  // CHECK-NEXT: %[[LHS_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x8x8x2xf32>
  // CHECK-NEXT: %[[RHS_REPL:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}, {}, {}]> : tensor<8x3x2x4xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS_REPL]], %[[RHS_REPL]])
  // CHECK-SAME:   {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>}
  // CHECK-NEXT: %[[OUT_RESHARD:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"b"}, {}]> : tensor<1x3x8x4xf32>
  // CHECK-NEXT: return %[[OUT_RESHARD]] : tensor<1x3x8x4xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {stride = [1, 1], pad = [[1, 1], [1, 1]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}, {"b"}, {}], unreduced={"a"}>]>
    } : (tensor<1x8x8x2xf32>, tensor<8x3x2x4xf32>) -> tensor<1x3x8x4xf32>
  %1 = sdy.all_reduce {"a"} %0 out_sharding=<@mesh, [{}, {}, {"b"}, {}]> : tensor<1x3x8x4xf32>
  return %1 : tensor<1x3x8x4xf32>
}

// CHECK-LABEL: func @convolution_padded_spatial_sharded_all_gather
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x64x64x8xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"b"}, {}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x3x8x12xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<4x64x64x12xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"b"}, {}, {"a"}, {}]>})
func.func @convolution_padded_spatial_sharded_all_gather(
    %arg0: tensor<4x64x64x8xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"b"}, {}, {"a"}, {}]>},
    %arg1: tensor<3x3x8x12xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}, {}]>})
    -> (tensor<4x64x64x12xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"b"}, {}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"b"}, {}, {}, {}]> : tensor<4x64x64x8xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME:   pad = {{\[\[}}32, 32], [32, 32{{\]\]}}, rhs_dilate = [32, 32]
  // REPL-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {}, {}]>]>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{"b"}, {}, {"a"}, {}]> : tensor<4x64x64x12xf32>
  // REPL-NEXT: return %[[RES]] : tensor<4x64x64x12xf32>

  // HALO-NEXT: %[[GATHERED:.*]] = sdy.all_gather [{}, {}, {"a"}, {}] %[[ARG0]] out_sharding=<@mesh_a4, [{"b"}, {}, {}, {}]> : tensor<4x64x64x8xf32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[GATHERED]], %[[ARG1]])
  // HALO-SAME:   in_shardings=[<@mesh_a4, [{"b"}, {}, {}, {}]>, <@mesh_a4, [{}, {}, {}, {}]>]
  // HALO-SAME:   out_shardings=[<@mesh_a4, [{"b"}, {}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<4x64x64x8xf32>, %[[MC_RHS:.*]]: tensor<3x3x8x12xf32>) {
  // HALO-NEXT:   %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT:   %[[PADDED:.*]] = stablehlo.pad %[[MC_LHS]], %[[ZERO]], low = [0, 0, 32, 0], high = [0, 0, 32, 0], interior = [0, 0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {}, {}]>]>} : (tensor<4x64x64x8xf32>, tensor<f32>) -> tensor<4x64x128x8xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[OFFSETS:.*]] = stablehlo.constant dense<[0, 0, 16, 16, 32, 32, 48, 48]> : tensor<8xi32>
  // HALO-NEXT:   %[[OFFSET_SLICE:.*]] = stablehlo.dynamic_slice %[[OFFSETS]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // HALO-NEXT:   %[[OFFSET:.*]] = stablehlo.reshape %[[OFFSET_SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // HALO-NEXT:   %[[SLICED:.*]] = stablehlo.dynamic_slice %[[PADDED]], %[[C0]], %[[C0]], %[[OFFSET]], %[[C0]], sizes = [4, 64, 80, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {}, {}]>]>} : (tensor<4x64x128x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x64x80x8xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICED]], %[[MC_RHS]])
  // HALO-SAME:     pad = {{\[\[}}32, 32], [0, 0{{\]\]}}, rhs_dilate = [32, 32]
  // HALO-SAME:     sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {}, {}]>]>
  // HALO-SAME:     : (tensor<4x64x80x8xf32>, tensor<3x3x8x12xf32>) -> tensor<4x64x16x12xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<4x64x16x12xf32>
  // HALO-NEXT: } : (tensor<4x64x64x8xf32>, tensor<3x3x8x12xf32>) -> tensor<4x64x64x12xf32>
  // HALO-NEXT: return %[[MC]] : tensor<4x64x64x12xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[32, 32], [32, 32]], rhs_dilate = [32, 32]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {"a"}, {}]>]>
    }
    : (tensor<4x64x64x8xf32>, tensor<3x3x8x12xf32>) -> tensor<4x64x64x12xf32>
  return %0 : tensor<4x64x64x12xf32>
}

// Even when (sOut * stride) % lhsDilation != 0 and stride != 1, if every shard
// only reads its own local LHS elements (shard 0 reads [0..1], shard 1 reads
// [2..2]), convolution is communication-free in both REPL and HALO modes.
// CHECK-LABEL: func @convolution_lhs_dilation_unaligned_stride_comm_free
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_unaligned_stride_comm_free(
    %arg0: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<3x1x1x1xf32>)
    -> (tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [3, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>} : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x4x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [2, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [3, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x4x8xf32>, tensor<3x1x1x1xf32>) -> tensor<1x1x4x8xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x1x4x8xf32>
  return %0 : tensor<1x1x4x8xf32>
}

// When (sOut * stride) % lhsDilation = 4 % 3 != 0, the per-shard phases
// deltas = {1, 0} are not congruent mod stride = 2, and shard 1 reads LHS
// element 1 from shard 0 (not communication-free), HALO exchange is not
// supported and convolution falls back to replication.
// CHECK-LABEL: func @convolution_lhs_dilation_unaligned_stride_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<4x1x1x1xf32>)
// CHECK-SAME: -> (tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_unaligned_stride_replicated(
    %arg0: tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<4x1x1x1xf32>)
    -> (tensor<1x1x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}, {}]> : tensor<1x1x4x8xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, f, 0, 1]x[0, 1, i, o]->[b, f, 0, 1], window = {stride = [2, 1], pad = [[1, 0], [0, 0]], lhs_dilate = [3, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x1x4x8xf32>, tensor<4x1x1x1xf32>) -> tensor<1x1x4x8xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {}, {"a"}, {}]> : tensor<1x1x4x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [2, 1], pad = [[1, 0], [0, 0]], lhs_dilate = [3, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x4x8xf32>, tensor<4x1x1x1xf32>) -> tensor<1x1x4x8xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x1x4x8xf32>
  return %0 : tensor<1x1x4x8xf32>
}

// Non-trivial stride producing an indivisible output spatial dimension falls
// back to replication in REPL mode, and pads high-side output + slices in HALO
// mode.
// CHECK-LABEL: func @convolution_spatial_sharded_stride_indivisible_output_replicated
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x16x8xf32>
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x8x12xf32>
func.func @convolution_spatial_sharded_stride_indivisible_output_replicated(
    %arg0: tensor<4x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"b"}, {"a"}, {}]>},
    %arg1: tensor<3x8x12xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
    -> (tensor<4x6x12xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{"b"}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{"b"}, {}, {}]> : tensor<4x16x8xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME:   stride = [3]
  // REPL-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {}]>]>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{"b"}, {"a"}, {}]> : tensor<4x6x12xf32>
  // REPL-NEXT: return %[[RES]] : tensor<4x6x12xf32>

  // HALO:      %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]])
  // HALO-SAME:   in_shardings=[<@mesh_a4, [{"b"}, {"a"}, {}]>, <@mesh_a4, [{}, {}, {}]>, <@mesh_a4, []>]
  // HALO-SAME:   out_shardings=[<@mesh_a4, [{"b"}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<4x4x8xf32>, %[[MC_RHS:.*]]: tensor<3x8x12xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO:        %[[SLICED:.*]] = stablehlo.dynamic_slice {{.*}}, sizes = [4, 6, 8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {}, {}]>]>} : (tensor<4x12x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x6x8xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICED]], %[[MC_RHS]])
  // HALO-SAME:     stride = [3], pad = {{\[\[}}0, 0{{\]\]}}
  // HALO-SAME:     : (tensor<4x6x8xf32>, tensor<3x8x12xf32>) -> tensor<4x2x12xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<4x2x12xf32>
  // HALO-NEXT: } : (tensor<4x16x8xf32>, tensor<3x8x12xf32>, tensor<f32>) -> tensor<4x8x12xf32>
  // HALO-NEXT: %[[RES:.*]] = stablehlo.slice %[[MC]] [0:4, 0:6, 0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {"a"}, {}]>]>} : (tensor<4x8x12xf32>) -> tensor<4x6x12xf32>
  // HALO-NEXT: return %[[RES]] : tensor<4x6x12xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [3], pad = [[1, 1]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{"b"}, {"a"}, {}]>]>
    }
    : (tensor<4x16x8xf32>, tensor<3x8x12xf32>) -> tensor<4x6x12xf32>
  return %0 : tensor<4x6x12xf32>
}

// All-gather fallback (exceeds HALO max hops) on a large spatial dimension uses
// i64 offset tables and dynamic-slice indices.
// CHECK-LABEL: func @convolution_spatial_sharded_large_dim_all_gather
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8589934592x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<2x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x8589934592x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>})
func.func @convolution_spatial_sharded_large_dim_all_gather(
    %arg0: tensor<1x8589934592x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
    %arg1: tensor<2x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
    -> (tensor<1x8589934592x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}]> : tensor<1x8589934592x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME:   stride = [1], pad = {{\[\[}}6442450944, 0{{\]\]}}, rhs_dilate = [6442450944]
  // REPL-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {"a"}, {}]> : tensor<1x8589934592x1xf32>
  // REPL-NEXT: return %[[RES]] : tensor<1x8589934592x1xf32>

  // HALO-NEXT: %[[GATHERED:.*]] = sdy.all_gather [{}, {"a"}, {}] %[[ARG0]] out_sharding=<@mesh_a4, [{}, {}, {}]> : tensor<1x8589934592x1xf32>
  // HALO-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[GATHERED]], %[[ARG1]])
  // HALO-SAME:   in_shardings=[<@mesh_a4, [{}, {}, {}]>, <@mesh_a4, [{}, {}, {}]>]
  // HALO-SAME:   out_shardings=[<@mesh_a4, [{}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<1x8589934592x1xf32>, %[[MC_RHS:.*]]: tensor<2x1x1xf32>) {
  // HALO-NEXT:   %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT:   %[[PADDED:.*]] = stablehlo.pad %[[MC_LHS]], %[[ZERO]], low = [0, 6442450944, 0], high = [0, 0, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x8589934592x1xf32>, tensor<f32>) -> tensor<1x15032385536x1xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT:   %[[OFFSETS:.*]] = stablehlo.constant dense<[0, 0, 2147483648, 2147483648, 4294967296, 4294967296, 6442450944, 6442450944]> : tensor<8xi64>
  // HALO-NEXT:   %[[OFFSET_SLICE:.*]] = stablehlo.dynamic_slice %[[OFFSETS]], %[[PID]], sizes = [1] : (tensor<8xi64>, tensor<ui32>) -> tensor<1xi64>
  // HALO-NEXT:   %[[OFFSET:.*]] = stablehlo.reshape %[[OFFSET_SLICE]] : (tensor<1xi64>) -> tensor<i64>
  // HALO-NEXT:   %[[SLICED:.*]] = stablehlo.dynamic_slice %[[PADDED]], %[[C0]], %[[OFFSET]], %[[C0]], sizes = [1, 8589934592, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x15032385536x1xf32>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x8589934592x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICED]], %[[MC_RHS]])
  // HALO-SAME:     stride = [1], pad = {{\[\[}}0, 0{{\]\]}}, rhs_dilate = [6442450944]
  // HALO-SAME:     sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>
  // HALO-SAME:     : (tensor<1x8589934592x1xf32>, tensor<2x1x1xf32>) -> tensor<1x2147483648x1xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x2147483648x1xf32>
  // HALO-NEXT: } : (tensor<1x8589934592x1xf32>, tensor<2x1x1xf32>) -> tensor<1x8589934592x1xf32>
  // HALO-NEXT: return %[[MC]] : tensor<1x8589934592x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [1], pad = [[6442450944, 0]], rhs_dilate = [6442450944]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x8589934592x1xf32>, tensor<2x1x1xf32>) -> tensor<1x8589934592x1xf32>
  return %0 : tensor<1x8589934592x1xf32>
}

// Large sharded spatial convolution with lhs_dilate=3 exercising 64-bit
// offsets in computeHaloSliceOffset (pre-op slice), while modular post-op slice
// offsets simplify to 1 - id in i32.
// CHECK-LABEL: func @convolution_lhs_dilation_large_dim_i64_offsets
func.func @convolution_lhs_dilation_large_dim_i64_offsets(
    %arg0: tensor<1x1x4294967298x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
    %arg1: tensor<4294967299x1x1x1xf32>)
    -> (tensor<1x1x8589934594x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>}) {
  // HALO:      %[[ID1_64:.*]] = stablehlo.convert %{{.*}} : (tensor<i32>) -> tensor<i64>
  // HALO-NEXT: %[[DIFF1:.*]] = stablehlo.constant dense<-2147483650> : tensor<i64>
  // HALO-NEXT: %[[BASE1:.*]] = stablehlo.constant dense<2147483651> : tensor<i64>
  // HALO-NEXT: %[[MUL1:.*]] = stablehlo.multiply %[[ID1_64]], %[[DIFF1]] : tensor<i64>
  // HALO-NEXT: %[[ADD1:.*]] = stablehlo.add %[[MUL1]], %[[BASE1]] : tensor<i64>
  // HALO-NEXT: %[[ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // HALO-NEXT: %[[DIL1:.*]] = stablehlo.constant dense<3> : tensor<i64>
  // HALO-NEXT: %[[UNDIL1:.*]] = stablehlo.divide %[[ADD1]], %[[DIL1]] : tensor<i64>
  // HALO-NEXT: stablehlo.dynamic_slice %{{.*}}, %[[ZERO1]], %[[ZERO1]], %[[UNDIL1]], %[[ZERO1]], sizes = [1, 1, 2863311532, 8]
  // HALO:      stablehlo.convolution
  // HALO:      %[[POST_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO:      %[[ID2:.*]] = stablehlo.convert %{{.*}} : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT: %[[C_ONE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT: %[[OFF2:.*]] = stablehlo.subtract %[[C_ONE]], %[[ID2]] : tensor<i32>
  // HALO-NEXT: stablehlo.dynamic_slice %{{.*}}, %[[POST_ZERO]], %[[POST_ZERO]], %[[OFF2]], %[[POST_ZERO]], sizes = [1, 1, 4294967297, 8] {{.*}} : (tensor<1x1x4294967298x8xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x1x4294967297x8xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, f, 0, 1] x [0, 1, i, o] -> [b, f, 0, 1],
    window = {stride = [1, 1], pad = [[0, 0], [0, 0]], lhs_dilate = [3, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"a"}, {}]>]>
    }
    : (tensor<1x1x4294967298x8xf32>, tensor<4294967299x1x1x1xf32>) -> tensor<1x1x8589934594x8xf32>
  return %0 : tensor<1x1x8589934594x8xf32>
}

// Transposed convolution (lhs_dilate = 2, stride = 1, pad = [1, 2]) on
// tensor<1x7x1xf32> -> tensor<1x14x1xf32> sharded across 2 devices (sIn = 4,
// sOut = 7): exact undilated shard bounds yield 1 left halo element, 0 right
// halos, sFootprint = 5, and local pad = [1, 0].
// CHECK-LABEL: func @convolution_lhs_dilation_no_right_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x7x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x14x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_no_right_halo(
    %arg0: tensor<1x7x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
    %arg1: tensor<3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
    -> (tensor<1x14x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}]> : tensor<1x7x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[1, 2]], lhs_dilate = [2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x7x1xf32>, tensor<3x1x1xf32>) -> tensor<1x14x1xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {}]> : tensor<1x14x1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[IN_PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0, 0], high = [0, 1, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>} : (tensor<1x7x1xf32>, tensor<f32>) -> tensor<1x8x1xf32>
  // HALO-NEXT: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[IN_PAD]], %[[ARG1]], %[[CST0]])
  // HALO-SAME:   in_shardings=[<@mesh, [{}, {"a"}, {}]>, <@mesh, [{}, {}, {}]>, <@mesh, []>]
  // HALO-SAME:   out_shardings=[<@mesh, [{}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<1x4x1xf32>, %[[MC_RHS:.*]]: tensor<3x1x1xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 3:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_LHS]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x1x1xf32>, tensor<1x4x1xf32>) -> tensor<1x5x1xf32>
  // HALO-NEXT:   %[[PAD:.*]] = stablehlo.pad %[[CONCAT]], %[[MC_PAD]], low = [0, 0, 0], high = [0, 1, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x5x1xf32>, tensor<f32>) -> tensor<1x6x1xf32>
  // HALO-NEXT:   %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV0:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV0:.*]] = stablehlo.divide %[[PID0]], %[[C_DIV0]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV0:.*]] = stablehlo.convert %[[DIV0]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL0:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD0:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[MUL0:.*]] = stablehlo.multiply %[[CONV0]], %[[C_MUL0]] : tensor<i32>
  // HALO-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[MUL0]], %[[C_ADD0]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL0:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD0]], %[[C_DIL0]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[PAD]], %[[C_ZERO0]], %[[OFF_IN]], %[[C_ZERO0]], sizes = [1, 5, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x6x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x5x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[MC_RHS]])
  // HALO-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[1, 0]], lhs_dilate = [2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x5x1xf32>, tensor<3x1x1xf32>) -> tensor<1x8x1xf32>
  // HALO-NEXT:   %[[C_ZERO1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV1:.*]] = stablehlo.divide %[[PID1]], %[[C_DIV1]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV1:.*]] = stablehlo.convert %[[DIV1]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[POST_SLICE:.*]] = stablehlo.dynamic_slice %[[LOCAL_CONV]], %[[C_ZERO1]], %[[CONV1]], %[[C_ZERO1]], sizes = [1, 7, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x8x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x7x1xf32>
  // HALO-NEXT:   sdy.return %[[POST_SLICE]] : tensor<1x7x1xf32>
  // HALO-NEXT: } : (tensor<1x8x1xf32>, tensor<3x1x1xf32>, tensor<f32>) -> tensor<1x14x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [1], pad = [[1, 2]], lhs_dilate = [2]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x7x1xf32>, tensor<3x1x1xf32>) -> tensor<1x14x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x14x1xf32>
  return %0 : tensor<1x14x1xf32>
}

// Strided convolution with lhs_dilate = 2 on indivisible tensor<1x13x1xf32> ->
// tensor<1x12x1xf32> across 4 shards (sIn = 4, sOut = 3, sFootprint = 3,
// leftHops = 1, leftHaloSize = 3, rightHops = 0): canTrimSegments trims the
// local shard from 4 to 3 elements before concatenating (size 6 instead of 7).
// CHECK-LABEL: func @convolution_lhs_dilation_trim_segments
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x13x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<2x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x12x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_trim_segments(
    %arg0: tensor<1x13x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
    %arg1: tensor<2x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
    -> (tensor<1x12x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}]> : tensor<1x13x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[0, 0]], lhs_dilate = [2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x13x1xf32>, tensor<2x1x1xf32>) -> tensor<1x12x1xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {"a"}, {}]> : tensor<1x12x1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[IN_PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0, 0], high = [0, 3, 0], interior = [0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}, {}]>]>} : (tensor<1x13x1xf32>, tensor<f32>) -> tensor<1x16x1xf32>
  // HALO-NEXT: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[IN_PAD]], %[[ARG1]], %[[CST0]])
  // HALO-SAME:   in_shardings=[<@mesh_a4, [{}, {"a"}, {}]>, <@mesh_a4, [{}, {}, {}]>, <@mesh_a4, []>]
  // HALO-SAME:   out_shardings=[<@mesh_a4, [{}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<1x4x1xf32>, %[[MC_RHS:.*]]: tensor<2x1x1xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 1:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<1x3x1xf32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   %[[TRIM_LOCAL:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 0:3, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[TRIM_LOCAL]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x3x1xf32>, tensor<1x3x1xf32>) -> tensor<1x6x1xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-1> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[CONV]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[OFF_IN]], %[[C_ZERO]], sizes = [1, 3, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x6x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE]], %[[MC_RHS]])
  // HALO-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[0, 1]], lhs_dilate = [2]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x3x1xf32>, tensor<2x1x1xf32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x3x1xf32>
  // HALO-NEXT: } : (tensor<1x16x1xf32>, tensor<2x1x1xf32>, tensor<f32>) -> tensor<1x12x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [2], pad = [[0, 0]], lhs_dilate = [2]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x13x1xf32>, tensor<2x1x1xf32>) -> tensor<1x12x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x12x1xf32>
  return %0 : tensor<1x12x1xf32>
}

// Communication-free convolution where numWindows (2) < windowSize (3) creates
// composite spatial factors (kReduction on LHS/RHS + kPermutation on LHS/out).
// Both REPL and HALO modes must keep the spatial dimension sharded without
// replicating either factor.
// CHECK-LABEL: func @convolution_comm_free_composite_spatial_factors
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>})
func.func @convolution_comm_free_composite_spatial_factors(
    %arg0: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
    %arg1: tensor<3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
    -> (tensor<1x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [4], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>} : (tensor<1x8x1xf32>, tensor<3x1x1xf32>) -> tensor<1x2x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [4], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x8x1xf32>, tensor<3x1x1xf32>) -> tensor<1x2x1xf32>
  // CHECK-NEXT: return %[[CONV]] : tensor<1x2x1xf32>
  return %0 : tensor<1x2x1xf32>
}

// Mixed 2D convolution where spatial dim 0 has zero output size (comm-free,
// already marked canUseHalo = false by cannotUseHalo()) while spatial dim 1
// needs HALO exchange: HALO falls back to replication, keeping comm-free dim 0
// sharded and replicating only dim 1.
// CHECK-LABEL: func @convolution_2d_mixed_zero_out_comm_free_and_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<5x3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x0x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>})
func.func @convolution_2d_mixed_zero_out_comm_free_and_halo(
    %arg0: tensor<1x4x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
    %arg1: tensor<5x3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
    -> (tensor<1x0x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"a"}, {}, {}]> : tensor<1x4x8x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}, {}]>]>} : (tensor<1x4x8x1xf32>, tensor<5x3x1x1xf32>) -> tensor<1x0x8x1xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {"b"}, {}]> : tensor<1x0x8x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [1, 1]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {"b"}, {}]>]>
    }
    : (tensor<1x4x8x1xf32>, tensor<5x3x1x1xf32>) -> tensor<1x0x8x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x0x8x1xf32>
  return %0 : tensor<1x0x8x1xf32>
}

// Mixed 2D convolution where spatial dim 0 is communication-free
// (lhs_dilate = 3, window = 1, sFootprint = 2 > 0) while spatial dim 1 needs
// HALO exchange (window = 3, pad = [1, 1]):
// - REPL mode: Keeps comm-free dim 0 sharded and replicates only dim 1.
// - HALO mode: Promotes dim 0 inside manual_computation with zero dim-0 hops
//   and a post-op dynamic_slice, while dim 1 performs HALO exchange.
// CHECK-LABEL: func @convolution_2d_mixed_comm_free_and_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x10x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>})
func.func @convolution_2d_mixed_comm_free_and_halo(
    %arg0: tensor<1x4x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
    %arg1: tensor<1x3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
    -> (tensor<1x10x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"a"}, {}, {}]> : tensor<1x4x8x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[0, 0], [1, 1]], lhs_dilate = [3, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}, {}]>]>} : (tensor<1x4x8x1xf32>, tensor<1x3x1x1xf32>) -> tensor<1x10x8x1xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {"b"}, {}]> : tensor<1x10x8x1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {"a"}, {"b"}, {}]>, <@mesh, [{}, {}, {}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%[[MC_LHS:.*]]: tensor<1x2x4x1xf32>, %[[MC_RHS:.*]]: tensor<1x3x1x1xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 0:2, 3:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x2x4x1xf32>) -> tensor<1x2x1x1xf32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 0:2, 0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x2x4x1xf32>) -> tensor<1x2x1x1xf32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<1x2x1x1xf32>) -> tensor<1x2x1x1xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_LHS]], %[[CP_R]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x2x1x1xf32>, tensor<1x2x4x1xf32>, tensor<1x2x1x1xf32>) -> tensor<1x2x6x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[CONCAT]], %[[MC_RHS]])
  // HALO-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [1, 1], pad = [[1, 1], [0, 0]], lhs_dilate = [3, 1]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x2x6x1xf32>, tensor<1x3x1x1xf32>) -> tensor<1x6x4x1xf32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[CONV_ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_BASE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.subtract %[[C_BASE]], %[[CONV_ID]] : tensor<i32>
  // HALO-NEXT:   %[[POST:.*]] = stablehlo.dynamic_slice %[[LOCAL_CONV]], %[[C_ZERO]], %[[OFF]], %[[C_ZERO]], %[[C_ZERO]], sizes = [1, 5, 4, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x6x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x5x4x1xf32>
  // HALO-NEXT:   sdy.return %[[POST]] : tensor<1x5x4x1xf32>
  // HALO-NEXT: } : (tensor<1x4x8x1xf32>, tensor<1x3x1x1xf32>, tensor<f32>) -> tensor<1x10x8x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [1, 1], pad = [[0, 0], [1, 1]], lhs_dilate = [3, 1]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {"b"}, {}]>]>
    }
    : (tensor<1x4x8x1xf32>, tensor<1x3x1x1xf32>) -> tensor<1x10x8x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x10x8x1xf32>
  return %0 : tensor<1x10x8x1xf32>
}

// Mixed 2D convolution where spatial dim 0 is communication-free (in = 8,
// window = 1, stride = 3, pad = [0, 2] -> out = 4 across 2 shards) and requires
// exchangeDimWithDynamicOffset to pad and dynamically slice the local operand
// after promotion by promoteWindowDimsForManual, while spatial dim 1 requires
// HALO exchange (window = 3, pad = [1, 1]):
// - REPL mode: Keeps comm-free dim 0 sharded and replicates only dim 1.
// - HALO mode: Pads and dynamically slices dim 0 locally with zero dim-0 hops,
//   and exchanges boundary halos on dim 1.
// CHECK-LABEL: func @convolution_2d_mixed_comm_free_pre_op_and_halo
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x4x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>})
func.func @convolution_2d_mixed_comm_free_pre_op_and_halo(
    %arg0: tensor<1x8x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>},
    %arg1: tensor<1x3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}]>})
    -> (tensor<1x4x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {"b"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"a"}, {}, {}]> : tensor<1x8x8x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [3, 1], pad = [[0, 2], [1, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}, {}]>]>} : (tensor<1x8x8x1xf32>, tensor<1x3x1x1xf32>) -> tensor<1x4x8x1xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {"b"}, {}]> : tensor<1x4x8x1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]]) in_shardings=[<@mesh, [{}, {"a"}, {"b"}, {}]>, <@mesh, [{}, {}, {}, {}]>, <@mesh, []>] out_shardings=[<@mesh, [{}, {"a"}, {"b"}, {}]>] manual_axes={"a", "b"} (%[[MC_LHS:.*]]: tensor<1x4x4x1xf32>, %[[MC_RHS:.*]]: tensor<1x3x1x1xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO-NEXT:   %[[PAD0:.*]] = stablehlo.pad %[[MC_LHS]], %[[MC_PAD]], low = [0, 0, 0, 0], high = [0, 2, 0, 0], interior = [0, 0, 0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x4x4x1xf32>, tensor<f32>) -> tensor<1x6x4x1xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[OFF:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[SLICE0:.*]] = stablehlo.dynamic_slice %[[PAD0]], %[[C_ZERO]], %[[OFF]], %[[C_ZERO]], %[[C_ZERO]], sizes = [1, 4, 4, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x6x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x4x1xf32>
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[SLICE0]] [0:1, 0:4, 3:4, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x4x4x1xf32>) -> tensor<1x4x1x1xf32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}> : (tensor<1x4x1x1xf32>) -> tensor<1x4x1x1xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[SLICE0]] [0:1, 0:4, 0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x4x4x1xf32>) -> tensor<1x4x1x1xf32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[1, 0], [3, 2]]> : tensor<2x2xi64>}> : (tensor<1x4x1x1xf32>) -> tensor<1x4x1x1xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[SLICE0]], %[[CP_R]], dim = 2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x4x1x1xf32>, tensor<1x4x4x1xf32>, tensor<1x4x1x1xf32>) -> tensor<1x4x6x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[CONCAT]], %[[MC_RHS]])
  // HALO-SAME{LITERAL}: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f], window = {stride = [3, 1], pad = [[0, 0], [0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}, {}]>]>} : (tensor<1x4x6x1xf32>, tensor<1x3x1x1xf32>) -> tensor<1x2x4x1xf32>
  // HALO-NEXT:   sdy.return %[[LOCAL_CONV]] : tensor<1x2x4x1xf32>
  // HALO-NEXT: } : (tensor<1x8x8x1xf32>, tensor<1x3x1x1xf32>, tensor<f32>) -> tensor<1x4x8x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, 1, f] x [0, 1, i, o] -> [b, 0, 1, f],
    window = {stride = [3, 1], pad = [[0, 2], [1, 1]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {"b"}, {}]>]>
    }
    : (tensor<1x8x8x1xf32>, tensor<1x3x1x1xf32>) -> tensor<1x4x8x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x8x1xf32>
  return %0 : tensor<1x4x8x1xf32>
}

// Dynamic unsharded batch dimension with an otherwise communication-free
// sharded spatial dimension must fall back to replication in both REPL and HALO
// modes so downstream passes do not partition dynamic-shaped convolutions.
// CHECK-LABEL: func @convolution_comm_free_dynamic_unsharded_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<?x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<?x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>})
func.func @convolution_comm_free_dynamic_unsharded_dim(
    %arg0: tensor<?x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
    %arg1: tensor<3x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
    -> (tensor<?x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}]> : tensor<?x8x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [4], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<?x8x1xf32>, tensor<3x1x1xf32>) -> tensor<?x2x1xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {}]> : tensor<?x2x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [4], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>
    }
    : (tensor<?x8x1xf32>, tensor<3x1x1xf32>) -> tensor<?x2x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<?x2x1xf32>
  return %0 : tensor<?x2x1xf32>
}

// A size-1 axis on a kernel spatial dimension of RHS is rejected by
// isCommunicationFreeConvolutionSpatialDim, so both REPL and HALO modes must
// replicate the spatial dimension to match sdy-pad-for-divisibility.
// CHECK-LABEL: func @convolution_comm_free_rhs_size_one_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x7x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{"one"}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>})
func.func @convolution_comm_free_rhs_size_one_axis(
    %arg0: tensor<1x7x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{"one"}, {}, {}]>})
    -> (tensor<1x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_1, [{}, {"x"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_2_1, [{}, {}, {}]> : tensor<1x7x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_1, [{}, {}, {}]>]>} : (tensor<1x7x1xf32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_2_1, [{}, {"x"}, {}]> : tensor<1x3x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [3], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_1, [{}, {"x"}, {}]>]>
    }
    : (tensor<1x7x1xf32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x3x1xf32>
  return %0 : tensor<1x3x1xf32>
}

// Quantized convolution whose LHS element type has no zero attribute must fall
// back to replication in both REPL and HALO modes, even when the window is
// otherwise communication-free.
// CHECK-LABEL: func @convolution_comm_free_quantized_unsupported
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1x!quant.uniform<i8:f32, 1.000000e+00>>)
// CHECK-SAME: -> (tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>})
func.func @convolution_comm_free_quantized_unsupported(
    %arg0: tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
    %arg1: tensor<1x1x1x!quant.uniform<i8:f32, 1.000000e+00:0>>)
    -> (tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}]> : tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 2]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<1x1x1x!quant.uniform<i8:f32, 1.000000e+00>>) -> tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {}]> : tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [3], pad = [[0, 2]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x8x1x!quant.uniform<i8:f32, 1.000000e+00:17>>, tensor<1x1x1x!quant.uniform<i8:f32, 1.000000e+00:0>>) -> tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
  return %0 : tensor<1x4x1x!quant.uniform<i8:f32, 1.000000e+00:17>>
}

// Strided unaligned lhs_dilate = 4, stride = 2 across 4 shards (sOut = 3,
// deltas = {0, 2, 0, 2}): uses HALO with wrapping post-op slice offset folded
// to (id + 1) % 2 without stablehlo.divide.
// CHECK-LABEL: func @convolution_lhs_dilation_strided_wrapping
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<7x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x12x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_strided_wrapping(
    %arg0: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
    %arg1: tensor<7x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
    -> (tensor<1x12x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}]> : tensor<1x8x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[0, 0]], lhs_dilate = [4]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x8x1xf32>, tensor<7x1x1xf32>) -> tensor<1x12x1xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {"a"}, {}]> : tensor<1x12x1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]])
  // HALO-SAME:   in_shardings=[<@mesh_a4, [{}, {"a"}, {}]>, <@mesh_a4, [{}, {}, {}]>, <@mesh_a4, []>]
  // HALO-SAME:   out_shardings=[<@mesh_a4, [{}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<1x2x1xf32>, %[[MC_RHS:.*]]: tensor<7x1x1xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_L:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 1:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x2x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CP_L:.*]] = "stablehlo.collective_permute"(%[[SLICE_L]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[0, 2], [1, 3], [2, 4], [3, 5], [4, 6], [5, 7]]> : tensor<6x2xi64>}> : (tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x2x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1], [4, 2], [5, 3], [6, 4], [7, 5]]> : tensor<6x2xi64>}> : (tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[CP_L]], %[[MC_LHS]], %[[CP_R]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x1x1xf32>, tensor<1x2x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_MUL:.*]] = stablehlo.constant dense<-2> : tensor<i32>
  // HALO-NEXT:   %[[C_ADD:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // HALO-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[ID]], %[[C_MUL]] : tensor<i32>
  // HALO-NEXT:   %[[ADD:.*]] = stablehlo.add %[[MUL]], %[[C_ADD]] : tensor<i32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[C_DIL:.*]] = stablehlo.constant dense<4> : tensor<i32>
  // HALO-NEXT:   %[[OFF_IN:.*]] = stablehlo.divide %[[ADD]], %[[C_DIL]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_IN:.*]] = stablehlo.dynamic_slice %[[CONCAT]], %[[C_ZERO]], %[[OFF_IN]], %[[C_ZERO]], sizes = [1, 3, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[SLICE_IN]], %[[MC_RHS]])
  // HALO-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[2, 2]], lhs_dilate = [4]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x3x1xf32>, tensor<7x1x1xf32>) -> tensor<1x4x1xf32>
  // HALO-NEXT:   %[[C_ZERO2:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV2:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV2:.*]] = stablehlo.divide %[[PID2]], %[[C_DIV2]] : tensor<ui32>
  // HALO-NEXT:   %[[ID2:.*]] = stablehlo.convert %[[DIV2]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_ONE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[ADD2:.*]] = stablehlo.add %[[ID2]], %[[C_ONE]] : tensor<i32>
  // HALO-NEXT:   %[[C_MOD:.*]] = stablehlo.constant dense<2> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.remainder %[[ADD2]], %[[C_MOD]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[LOCAL_CONV]], %[[C_ZERO2]], %[[OFF_OUT]], %[[C_ZERO2]], sizes = [1, 3, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<1x3x1xf32>
  // HALO-NEXT: } : (tensor<1x8x1xf32>, tensor<7x1x1xf32>, tensor<f32>) -> tensor<1x12x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [2], pad = [[0, 0]], lhs_dilate = [4]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x8x1xf32>, tensor<7x1x1xf32>) -> tensor<1x12x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x12x1xf32>
  return %0 : tensor<1x12x1xf32>
}

// Strided unaligned lhs_dilate = 5, stride = 2, pad = [[0, 3]] across 2 shards
// (sOut = 4, deltas = {0, 2}, baseDilation % stride != 0): falling non-wrapping
// post-op slice offset simplifies to 1 - id without stablehlo.remainder or
// stablehlo.divide.
// CHECK-LABEL: func @convolution_lhs_dilation_strided_falling
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<5x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_strided_falling(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>},
    %arg1: tensor<5x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
    -> (tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}, {}]>}) {
  // REPL-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}, {}]> : tensor<1x4x1xf32>
  // REPL-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // REPL-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[0, 3]], lhs_dilate = [5]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>, tensor<5x1x1xf32>) -> tensor<1x8x1xf32>
  // REPL-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh, [{}, {"a"}, {}]> : tensor<1x8x1xf32>

  // HALO-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // HALO-NEXT: %[[RES:.*]] = sdy.manual_computation(%[[ARG0]], %[[ARG1]], %[[CST]])
  // HALO-SAME:   in_shardings=[<@mesh, [{}, {"a"}, {}]>, <@mesh, [{}, {}, {}]>, <@mesh, []>]
  // HALO-SAME:   out_shardings=[<@mesh, [{}, {"a"}, {}]>]
  // HALO-SAME:   manual_axes={"a"} (%[[MC_LHS:.*]]: tensor<1x2x1xf32>, %[[MC_RHS:.*]]: tensor<5x1x1xf32>, %[[MC_PAD:.*]]: tensor<f32>) {
  // HALO-NEXT:   %[[SLICE_R:.*]] = stablehlo.slice %[[MC_LHS]] [0:1, 0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x2x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CP_R:.*]] = "stablehlo.collective_permute"(%[[SLICE_R]])
  // HALO-SAME{LITERAL}: source_target_pairs = dense<[[2, 0], [3, 1]]> : tensor<2x2xi64>}> : (tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
  // HALO-NEXT:   %[[CONCAT:.*]] = stablehlo.concatenate %[[MC_LHS]], %[[CP_R]], dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x2x1xf32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
  // HALO-NEXT:   %[[LOCAL_CONV:.*]] = stablehlo.convolution(%[[CONCAT]], %[[MC_RHS]])
  // HALO-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[2, 0]], lhs_dilate = [5]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x3x1xf32>, tensor<5x1x1xf32>) -> tensor<1x5x1xf32>
  // HALO-NEXT:   %[[C_ZERO:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // HALO-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // HALO-NEXT:   %[[C_DIV:.*]] = stablehlo.constant dense<2> : tensor<ui32>
  // HALO-NEXT:   %[[DIV:.*]] = stablehlo.divide %[[PID]], %[[C_DIV]] : tensor<ui32>
  // HALO-NEXT:   %[[ID:.*]] = stablehlo.convert %[[DIV]] : (tensor<ui32>) -> tensor<i32>
  // HALO-NEXT:   %[[C_ONE:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // HALO-NEXT:   %[[OFF_OUT:.*]] = stablehlo.subtract %[[C_ONE]], %[[ID]] : tensor<i32>
  // HALO-NEXT:   %[[SLICE_OUT:.*]] = stablehlo.dynamic_slice %[[LOCAL_CONV]], %[[C_ZERO]], %[[OFF_OUT]], %[[C_ZERO]], sizes = [1, 4, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<1x5x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x4x1xf32>
  // HALO-NEXT:   sdy.return %[[SLICE_OUT]] : tensor<1x4x1xf32>
  // HALO-NEXT: } : (tensor<1x4x1xf32>, tensor<5x1x1xf32>, tensor<f32>) -> tensor<1x8x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [2], pad = [[0, 3]], lhs_dilate = [5]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x4x1xf32>, tensor<5x1x1xf32>) -> tensor<1x8x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x8x1xf32>
  return %0 : tensor<1x8x1xf32>
}

// Strided unaligned lhs_dilate = 5, stride = 2, pad = [[2, 0]] across 4 shards
// (sOut = 1, step = 2, deltas = {2, 0, 3, 1}): passes t = 1 (0 % 2 == 2 % 2)
// but fails at t = 2 when the phase wraps (3 % 2 != 0), so HALO safely falls
// back to replication.
// CHECK-LABEL: func @convolution_lhs_dilation_strided_incompatible_fallback
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<12x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
// CHECK-SAME: -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>})
func.func @convolution_lhs_dilation_strided_incompatible_fallback(
    %arg0: tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>},
    %arg1: tensor<12x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {}, {}]>})
    -> (tensor<1x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_a4, [{}, {"a"}, {}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_a4, [{}, {}, {}]> : tensor<1x4x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[RESHARD_IN]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[2, 0]], lhs_dilate = [5]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>, tensor<12x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[RES:.*]] = sdy.reshard %[[CONV]] <@mesh_a4, [{}, {"a"}, {}]> : tensor<1x4x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f] x [0, i, o] -> [b, 0, f],
    window = {stride = [2], pad = [[2, 0]], lhs_dilate = [5]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_a4, [{}, {"a"}, {}]>]>
    }
    : (tensor<1x4x1xf32>, tensor<12x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: return %[[RES]] : tensor<1x4x1xf32>
  return %0 : tensor<1x4x1xf32>
}
