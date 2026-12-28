// RUN: sdy_opt %s -sdy-pad-for-divisibility -split-input-file -verify-diagnostics | FileCheck %s

sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// CHECK-LABEL: func @padded_conv_dims
func.func @padded_conv_dims(%arg0: tensor<1x4x7x3xf32>, %arg1: tensor<3x3x3x2xf32>) -> tensor<1x2x5x2xf32> {
  // Pad LHS input feature (dim 3) and spatial2 (dim 2) with zero.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 0, 1, 1], interior = [0, 0, 0, 0] : (tensor<1x4x7x3xf32>, tensor<f32>) -> tensor<1x4x8x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {}, {"x"}, {"y"}] %[[PAD0]] out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x8x4xf32>

  // Pad RHS input feature (dim 2) with zero.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %arg1, %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<3x3x3x2xf32>, tensor<f32>) -> tensor<3x3x4x2xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {"y"}, {}] %[[PAD1]] out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x4x2xf32>

  // Perform convolution (result is padded on spatial2 due to input padding).
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME: window = {stride = [1, 1], pad = {{\[\[}}0, 0], [0, 0]], lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
  // CHECK-SAME: : (tensor<1x4x8x4xf32>, tensor<3x3x4x2xf32>) -> tensor<1x2x6x2xf32>

  // Trim the result back to original shape on spatial2 (dim 2).
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:2, 0:5, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>} : (tensor<1x2x6x2xf32>) -> tensor<1x2x5x2xf32>
  // CHECK: return %[[TRIM]] : tensor<1x2x5x2xf32>

  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x7x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x3x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x4x7x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x2x5x2xf32>
  return %conv_out : tensor<1x2x5x2xf32>
}

// CHECK-LABEL: func @no_op_conv
func.func @no_op_conv(%arg0: tensor<1x4x8x4xf32>, %arg1: tensor<3x3x4x2xf32>) -> tensor<1x2x6x2xf32> {
  // Verify no padding is added when sharding divides cleanly.
  // CHECK-NOT: stablehlo.pad
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%{{.*}}, %{{.*}})
  // CHECK-NOT: stablehlo.slice
  // CHECK: return %[[CONV]]

  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x8x4xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x4x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x4x8x4xf32>, tensor<3x3x4x2xf32>) -> tensor<1x2x6x2xf32>
  return %conv_out : tensor<1x2x6x2xf32>
}

// CHECK-LABEL: func @padded_conv_dilation
func.func @padded_conv_dilation(%arg0: tensor<1x6x7x3xf32>, %arg1: tensor<3x3x3x2xf32>) -> tensor<1x2x3x2xf32> {
  // Pad LHS input feature (dim 3) and spatial2 (dim 2) with zero.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 0, 1, 1], interior = [0, 0, 0, 0] : (tensor<1x6x7x3xf32>, tensor<f32>) -> tensor<1x6x8x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {}, {"x"}, {"y"}] %[[PAD0]] out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x6x8x4xf32>

  // Pad RHS input feature (dim 2) with zero.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %arg1, %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<3x3x3x2xf32>, tensor<f32>) -> tensor<3x3x4x2xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {"y"}, {}] %[[PAD1]] out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x4x2xf32>

  // Perform convolution with kernel dilation = [2, 2].
  // Padded input spatial2 (8) - dilated kernel spatial2 (5) + 1 = 4.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: rhs_dilate = [2, 2]
  // CHECK-SAME: : (tensor<1x6x8x4xf32>, tensor<3x3x4x2xf32>) -> tensor<1x2x4x2xf32>

  // Trim output from 4 back to original size 3.
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:2, 0:3, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>} : (tensor<1x2x4x2xf32>) -> tensor<1x2x3x2xf32>
  // CHECK: return %[[TRIM]] : tensor<1x2x3x2xf32>

  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x6x7x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x3x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [2, 2],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x6x7x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x2x3x2xf32>
  return %conv_out : tensor<1x2x3x2xf32>
}

sdy.mesh @mesh_4_4 = <["x"=4, "y"=4]>

// CHECK-LABEL: func @padded_conv_multi_spatial
func.func @padded_conv_multi_spatial(%arg0: tensor<1x5x7x3xf32>, %arg1: tensor<3x3x3x2xf32>) -> tensor<1x3x5x2xf32> {
  // Pad LHS spatial1 (dim 1) and spatial2 (dim 2) with zero.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 3, 1, 0], interior = [0, 0, 0, 0] : (tensor<1x5x7x3xf32>, tensor<f32>) -> tensor<1x8x8x3xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {"y"}, {"x"}, {}] %[[PAD0]] out_sharding=<@mesh_4_4, [{}, {"y"}, {"x"}, {}]> : tensor<1x8x8x3xf32>

  // RHS is replicated, no padding added.
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {}, {}] %arg1 out_sharding=<@mesh_4_4, [{}, {}, {}, {}]> : tensor<3x3x3x2xf32>

  // Perform convolution.
  // Output spatial1: 8 - 3 + 1 = 6 (original 5 - 3 + 1 = 3).
  // Output spatial2: 8 - 3 + 1 = 6 (original 7 - 3 + 1 = 5).
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: : (tensor<1x8x8x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x6x6x2xf32>

  // Trim both output spatial dimensions (dim 1 and dim 2) back to original
  // sizes.
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:3, 0:5, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_4, [{}, {}, {}, {}]>]>} : (tensor<1x6x6x2xf32>) -> tensor<1x3x5x2xf32>
  // CHECK: return %[[TRIM]] : tensor<1x3x5x2xf32>

  %sliced_lhs = sdy.all_slice [{}, {"y"}, {"x"}, {}] %arg0 out_sharding=<@mesh_4_4, [{}, {"y"}, {"x"}, {}]> : tensor<1x5x7x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {}, {}] %arg1 out_sharding=<@mesh_4_4, [{}, {}, {}, {}]> : tensor<3x3x3x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_4, [{}, {}, {}, {}]>]>}
    : (tensor<1x5x7x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x3x5x2xf32>
  return %conv_out : tensor<1x3x5x2xf32>
}

sdy.mesh @mesh_3_2 = <["x"=3, "y"=2]>

// CHECK-LABEL: func @padded_conv_stride
func.func @padded_conv_stride(%arg0: tensor<1x4x7x3xf32>, %arg1: tensor<3x3x3x2xf32>) -> tensor<1x2x3x2xf32> {
  // Pad LHS input feature (dim 3) with high = 1 (to 4), and spatial2 (dim 2)
  // with high = 2 (to 9).
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 0, 2, 1], interior = [0, 0, 0, 0] : (tensor<1x4x7x3xf32>, tensor<f32>) -> tensor<1x4x9x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {}, {"x"}, {"y"}] %[[PAD0]] out_sharding=<@mesh_3_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x9x4xf32>

  // Pad RHS input feature (dim 2) with high = 1 (to 4).
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %arg1, %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<3x3x3x2xf32>, tensor<f32>) -> tensor<3x3x4x2xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {"y"}, {}] %[[PAD1]] out_sharding=<@mesh_3_2, [{}, {}, {"y"}, {}]> : tensor<3x3x4x2xf32>

  // Perform convolution with stride [1, 2].
  // Padded input spatial2 (9) -> output spatial2 becomes (9-3)/2 + 1 = 4.
  // Original input spatial2 (7) -> output spatial2 was (7-3)/2 + 1 = 3.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: stride = [1, 2]
  // CHECK-SAME: : (tensor<1x4x9x4xf32>, tensor<3x3x4x2xf32>) -> tensor<1x2x4x2xf32>

  // Trim output spatial2 from 4 back to 3.
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:2, 0:3, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3_2, [{}, {}, {}, {}]>]>} : (tensor<1x2x4x2xf32>) -> tensor<1x2x3x2xf32>
  // CHECK: return %[[TRIM]] : tensor<1x2x3x2xf32>

  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_3_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x7x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_3_2, [{}, {}, {"y"}, {}]> : tensor<3x3x3x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 2],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_3_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x4x7x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x2x3x2xf32>
  return %conv_out : tensor<1x2x3x2xf32>
}

// CHECK-LABEL: func @padded_conv_with_pad
func.func @padded_conv_with_pad(%arg0: tensor<1x4x7x3xf32>, %arg1: tensor<3x3x3x2xf32>) -> tensor<1x2x7x2xf32> {
  // Pad LHS input feature (dim 3) and spatial2 (dim 2) with zero.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 0, 1, 1], interior = [0, 0, 0, 0] : (tensor<1x4x7x3xf32>, tensor<f32>) -> tensor<1x4x8x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {}, {"x"}, {"y"}] %[[PAD0]] out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x8x4xf32>

  // Pad RHS input feature (dim 2) with zero.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %arg1, %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<3x3x3x2xf32>, tensor<f32>) -> tensor<3x3x4x2xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {"y"}, {}] %[[PAD1]] out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x4x2xf32>

  // Perform convolution with its own padding [[0, 0], [1, 1]].
  // Padded input spatial2 (8) -> output spatial2 becomes (8+1+1-3)/1 + 1 = 8.
  // Original input spatial2 (7) -> output spatial2 was (7+1+1-3)/1 + 1 = 7.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: pad = {{\[\[}}0, 0], [1, 1]]
  // CHECK-SAME: : (tensor<1x4x8x4xf32>, tensor<3x3x4x2xf32>) -> tensor<1x2x8x2xf32>

  // Trim output spatial2 from 8 back to original 7.
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:2, 0:7, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>} : (tensor<1x2x8x2xf32>) -> tensor<1x2x7x2xf32>
  // CHECK: return %[[TRIM]] : tensor<1x2x7x2xf32>

  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x7x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x3x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [1, 1]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x4x7x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x2x7x2xf32>
  return %conv_out : tensor<1x2x7x2xf32>
}

// CHECK-LABEL: func @padded_conv_nchw_layout
func.func @padded_conv_nchw_layout(%arg0: tensor<1x3x7x4xf32>, %arg1: tensor<2x3x3x3xf32>) -> tensor<1x2x5x2xf32> {
  // dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]
  // LHS: Batch=0, Feature=1, Spatial1=2, Spatial2=3
  // RHS: OutputFeature=0, InputFeature=1, Spatial1=2, Spatial2=3

  // Pad LHS feature (dim 1) to 4, and Spatial1 (dim 2) to 8.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 1, 1, 0], interior = [0, 0, 0, 0] : (tensor<1x3x7x4xf32>, tensor<f32>) -> tensor<1x4x8x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {"y"}, {"x"}, {}] %[[PAD0]] out_sharding=<@mesh_4_2, [{}, {"y"}, {"x"}, {}]> : tensor<1x4x8x4xf32>

  // Pad RHS input feature (dim 1) to 4.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %arg1, %[[CST1]], low = [0, 0, 0, 0], high = [0, 1, 0, 0], interior = [0, 0, 0, 0] : (tensor<2x3x3x3xf32>, tensor<f32>) -> tensor<2x4x3x3xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {"y"}, {}, {}] %[[PAD1]] out_sharding=<@mesh_4_2, [{}, {"y"}, {}, {}]> : tensor<2x4x3x3xf32>

  // Perform convolution. Output spatial1 grows from 5 to 6.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1]
  // CHECK-SAME: : (tensor<1x4x8x4xf32>, tensor<2x4x3x3xf32>) -> tensor<1x2x6x2xf32>

  // Trim output spatial1 (dim 2) from 6 back to 5.
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:2, 0:5, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>} : (tensor<1x2x6x2xf32>) -> tensor<1x2x5x2xf32>
  // CHECK: return %[[TRIM]] : tensor<1x2x5x2xf32>

  %sliced_lhs = sdy.all_slice [{}, {"y"}, {"x"}, {}] %arg0 out_sharding=<@mesh_4_2, [{}, {"y"}, {"x"}, {}]> : tensor<1x3x7x4xf32>
  %sliced_rhs = sdy.all_slice [{}, {"y"}, {}, {}] %arg1 out_sharding=<@mesh_4_2, [{}, {"y"}, {}, {}]> : tensor<2x3x3x3xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x3x7x4xf32>, tensor<2x3x3x3xf32>) -> tensor<1x2x5x2xf32>
  return %conv_out : tensor<1x2x5x2xf32>
}

// CHECK-LABEL: func @padded_conv_divisible_sharded_output
func.func @padded_conv_divisible_sharded_output(%arg0: tensor<1x4x8x3xf32>, %arg1: tensor<3x3x3x2xf32>) -> tensor<1x2x6x2xf32> {
  // Pad LHS input feature (dim 3) with zero.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %arg0, %[[CST0]], low = [0, 0, 0, 0], high = [0, 0, 0, 1], interior = [0, 0, 0, 0] : (tensor<1x4x8x3xf32>, tensor<f32>) -> tensor<1x4x8x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {}, {"x"}, {"y"}] %[[PAD0]] out_sharding=<@mesh_2_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x8x4xf32>

  // Pad RHS input feature (dim 2) with zero.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %arg1, %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 1, 0], interior = [0, 0, 0, 0] : (tensor<3x3x3x2xf32>, tensor<f32>) -> tensor<3x3x4x2xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {"y"}, {}] %[[PAD1]] out_sharding=<@mesh_2_2, [{}, {}, {"y"}, {}]> : tensor<3x3x4x2xf32>

  // Perform convolution (result shape 6 is divisible by x=2).
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {}, {"x"}, {}]>]>} : (tensor<1x4x8x4xf32>, tensor<3x3x4x2xf32>) -> tensor<1x2x6x2xf32>
  // CHECK-NOT: stablehlo.slice
  // CHECK: return %[[CONV]]

  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_2_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x8x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_2_2, [{}, {}, {"y"}, {}]> : tensor<3x3x3x2xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {}, {"x"}, {}]>]>}
    : (tensor<1x4x8x3xf32>, tensor<3x3x3x2xf32>) -> tensor<1x2x6x2xf32>
  return %conv_out : tensor<1x2x6x2xf32>
}

// CHECK-LABEL: func.func private @padded_conv_batch_group_count
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x1x1x2xf32>, %[[ARG1:.*]]: tensor<1x1x2x3xf32>) -> (tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {"x"}]>})
func.func private @padded_conv_batch_group_count(%arg0: tensor<3x1x1x2xf32>, %arg1: tensor<1x1x2x3xf32>) -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {"x"}]>}) {
  // Pad LHS input batch (dim 0) with zero from 3 to 4.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST0]], low = [0, 0, 0, 0], high = [1, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<3x1x1x2xf32>, tensor<f32>) -> tensor<4x1x1x2xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{"x"}, {}, {}, {}] %[[PAD0]] out_sharding=<@mesh_4_2, [{"x"}, {}, {}, {}]> : tensor<4x1x1x2xf32>

  // Pad RHS kernel output feature (dim 3) with zero from 3 to 4.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %[[ARG1]], %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 0, 1], interior = [0, 0, 0, 0] : (tensor<1x1x2x3xf32>, tensor<f32>) -> tensor<1x1x2x4xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {}, {"x"}] %[[PAD1]] out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x2x4xf32>

  // Perform convolution with padded batch_group_count = 4.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME: {batch_group_count = 4 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {"x"}]>]>}
  // CHECK-SAME: : (tensor<4x1x1x2xf32>, tensor<1x1x2x4xf32>) -> tensor<1x1x1x4xf32>
  // CHECK: return %[[CONV]] : tensor<1x1x1x4xf32>

  %sliced_lhs = sdy.all_slice [{"x"}, {}, {}, {}] %arg0 out_sharding=<@mesh_4_2, [{"x"}, {}, {}, {}]> : tensor<3x1x1x2xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {}, {"x"}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x2x3xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 3 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {"x"}]>]>}
    : (tensor<3x1x1x2xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  return %conv_out : tensor<1x1x1x3xf32>
}

// CHECK-LABEL: func.func private @padded_conv_feature_group_count
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1x1x3xf32>, %[[ARG1:.*]]: tensor<1x1x1x3xf32>) -> (tensor<1x1x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {"x"}]>})
func.func private @padded_conv_feature_group_count(%arg0: tensor<1x1x1x3xf32>, %arg1: tensor<1x1x1x3xf32>) -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {"x"}]>}) {
  // Pad LHS input feature (dim 3) with zero from 3 to 4.
  // CHECK: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST0]], low = [0, 0, 0, 0], high = [0, 0, 0, 1], interior = [0, 0, 0, 0] : (tensor<1x1x1x3xf32>, tensor<f32>) -> tensor<1x1x1x4xf32>
  // CHECK: %[[SLICE0:.*]] = sdy.all_slice [{}, {}, {}, {"x"}] %[[PAD0]] out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x1x4xf32>

  // Pad RHS kernel output feature (dim 3) with zero from 3 to 4.
  // CHECK: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD1:.*]] = stablehlo.pad %[[ARG1]], %[[CST1]], low = [0, 0, 0, 0], high = [0, 0, 0, 1], interior = [0, 0, 0, 0] : (tensor<1x1x1x3xf32>, tensor<f32>) -> tensor<1x1x1x4xf32>
  // CHECK: %[[SLICE1:.*]] = sdy.all_slice [{}, {}, {}, {"x"}] %[[PAD1]] out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x1x4xf32>

  // Perform convolution with padded feature_group_count = 4.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[SLICE0]], %[[SLICE1]])
  // CHECK-SAME: dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f]
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 4 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {"x"}]>]>}
  // CHECK-SAME: : (tensor<1x1x1x4xf32>, tensor<1x1x1x4xf32>) -> tensor<1x1x1x4xf32>
  // CHECK: return %[[CONV]] : tensor<1x1x1x4xf32>

  %sliced_lhs = sdy.all_slice [{}, {}, {}, {"x"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x1x3xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {}, {"x"}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x1x3xf32>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 3 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {"x"}]>]>}
    : (tensor<1x1x1x3xf32>, tensor<1x1x1x3xf32>) -> tensor<1x1x1x3xf32>
  return %conv_out : tensor<1x1x1x3xf32>
}

// CHECK-LABEL: func @padded_conv_passthrough_spatial_dims_any
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x7x16xf32>, %[[ARG1:.*]]: tensor<1x16x32xf32>) -> tensor<1x7x32xf32>
func.func @padded_conv_passthrough_spatial_dims_any(%arg0: tensor<1x7x16xf32>, %arg1: tensor<1x16x32xf32>) -> tensor<1x7x32xf32> {
  // Prepare padded LHS with unknown padding.
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK: %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0, 0], high = [0, 1, 0], interior = [0, 0, 0] : (tensor<1x7x16xf32>, tensor<f32>) -> tensor<1x8x16xf32>
  // CHECK: %[[LHS_SLICE:.*]] = sdy.all_slice [{}, {"y"}, {}] %[[PAD]] out_sharding=<@mesh_4_2, [{}, {"y"}, {}]> : tensor<1x8x16xf32>
  // CHECK: %[[LHS_ABS:.*]] = stablehlo.abs %[[LHS_SLICE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {"y"}, {}]>]>} : tensor<1x8x16xf32>

  // Verify no select/compare is generated for window-passthrough spatial dim.
  // CHECK-NOT: stablehlo.select
  // CHECK-NOT: stablehlo.compare

  // Perform convolution and trim result.
  // CHECK: %[[CONV:.*]] = stablehlo.convolution(%[[LHS_ABS]], %[[ARG1]])
  // CHECK-SAME: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f]
  // CHECK-SAME: window = {stride = [1], pad = {{\[\[}}0, 0]]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}]>]>}
  // CHECK-SAME: : (tensor<1x8x16xf32>, tensor<1x16x32xf32>) -> tensor<1x8x32xf32>
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:7, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}]>]>} : (tensor<1x8x32xf32>) -> tensor<1x7x32xf32>
  // CHECK: return %[[TRIM]] : tensor<1x7x32xf32>

  %0 = sdy.all_slice [{}, {"y"}, {}] %arg0 out_sharding=<@mesh_4_2, [{}, {"y"}, {}]> : tensor<1x7x16xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {"y"}, {}]>]>} : tensor<1x7x16xf32>
  %conv_out = stablehlo.convolution(%1, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {
      stride = [1],
      pad = [[0, 0]]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}]>]>}
    : (tensor<1x7x16xf32>, tensor<1x16x32xf32>) -> tensor<1x7x32xf32>
  return %conv_out : tensor<1x7x32xf32>
}

// CHECK-LABEL: func @padded_conv_batch_as_spatial_dim
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x7x16xf32>, %[[ARG1:.*]]: tensor<7x16x32xf32>) -> tensor<1x7x32xf32>
func.func @padded_conv_batch_as_spatial_dim(%arg0: tensor<1x7x16xf32>, %arg1: tensor<7x16x32xf32>) -> tensor<1x7x32xf32> {
  // Pad LHS spatial0 (dim 1) from 7 to 8.
  // CHECK-NEXT: %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST0]], low = [0, 0, 0], high = [0, 1, 0], interior = [0, 0, 0] : (tensor<1x7x16xf32>, tensor<f32>) -> tensor<1x8x16xf32>
  // CHECK-NEXT: %[[LHS_SLICE:.*]] = sdy.all_slice [{}, {"y"}, {}] %[[PAD0]] out_sharding=<@mesh_4_2, [{}, {"y"}, {}]> : tensor<1x8x16xf32>
  // CHECK-NEXT: %[[LHS_ABS:.*]] = stablehlo.abs %[[LHS_SLICE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {"y"}, {}]>]>} : tensor<1x8x16xf32>

  // Pad RHS spatial0 (dim 0) from 7 to 8.
  // CHECK-NEXT: %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD1:.*]] = stablehlo.pad %[[ARG1]], %[[CST1]], low = [0, 0, 0], high = [1, 0, 0], interior = [0, 0, 0] : (tensor<7x16x32xf32>, tensor<f32>) -> tensor<8x16x32xf32>
  // CHECK-NEXT: %[[RHS_SLICE:.*]] = sdy.all_slice [{"y"}, {}, {}] %[[PAD1]] out_sharding=<@mesh_4_2, [{"y"}, {}, {}]> : tensor<8x16x32xf32>
  // CHECK-NEXT: %[[RHS_ABS:.*]] = stablehlo.abs %[[RHS_SLICE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : tensor<8x16x32xf32>

  // LHS padded lanes are never read by valid output windows, so LHS stays
  // unmasked; RHS padded lanes are multiplied by lhs-dilation zero in every
  // output window, so RHS must be zero-masked to prevent 0.0 * inf/NaN.
  // CHECK-NEXT: %[[CST2:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : tensor<8x16x32xi32>
  // CHECK-NEXT: %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // CHECK-NEXT: %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : (tensor<i32>) -> tensor<8x16x32xi32>
  // CHECK-NEXT: %[[MASK:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : (tensor<8x16x32xi32>, tensor<8x16x32xi32>) -> tensor<8x16x32xi1>
  // CHECK-NEXT: %[[BCAST_ZERO:.*]] = stablehlo.broadcast_in_dim %[[CST2]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : (tensor<f32>) -> tensor<8x16x32xf32>
  // CHECK-NEXT: %[[RHS_MASKED:.*]] = stablehlo.select %[[MASK]], %[[RHS_ABS]], %[[BCAST_ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : tensor<8x16x32xi1>, tensor<8x16x32xf32>

  // Verify convolution window strides and lhs dilation are updated:
  // stride = [7], lhs_dilate = [8].
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[LHS_ABS]], %[[RHS_MASKED]])
  // CHECK-SAME: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f]
  // CHECK-SAME{LITERAL}: window = {stride = [7], lhs_dilate = [8]}
  // CHECK-SAME: {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}]>]>}
  // CHECK-SAME: : (tensor<1x8x16xf32>, tensor<8x16x32xf32>) -> tensor<1x8x32xf32>

  // Trim result back to original size 7.
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:7, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}]>]>} : (tensor<1x8x32xf32>) -> tensor<1x7x32xf32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1x7x32xf32>

  %0 = sdy.all_slice [{}, {"y"}, {}] %arg0 out_sharding=<@mesh_4_2, [{}, {"y"}, {}]> : tensor<1x7x16xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {"y"}, {}]>]>} : tensor<1x7x16xf32>
  %2 = sdy.all_slice [{"y"}, {}, {}] %arg1 out_sharding=<@mesh_4_2, [{"y"}, {}, {}]> : tensor<7x16x32xf32>
  %3 = stablehlo.abs %2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"y"}, {}, {}]>]>} : tensor<7x16x32xf32>
  %conv_out = stablehlo.convolution(%1, %3)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {
      stride = [6],
      lhs_dilate = [7]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}]>]>}
    : (tensor<1x7x16xf32>, tensor<7x16x32xf32>) -> tensor<1x7x32xf32>
  return %conv_out : tensor<1x7x32xf32>
}

// CHECK-LABEL: func @padded_conv_non_zero_batch_padding_not_marked_zero
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x3x1xf32>, %[[ARG1:.*]]: tensor<2x1x1xf32>) -> tensor<2x1xf32> {
func.func @padded_conv_non_zero_batch_padding_not_marked_zero(%arg0: tensor<3x3x1xf32>, %arg1: tensor<2x1x1xf32>) -> tensor<2x1xf32> {
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[PAD_IN:.*]] = stablehlo.pad %[[ARG0]], %[[C0]], low = [0, 0, 0], high = [1, 1, 0], interior = [0, 0, 0] : (tensor<3x3x1xf32>, tensor<f32>) -> tensor<4x4x1xf32>
  // CHECK-NEXT: %[[SLICE_IN:.*]] = sdy.all_slice [{"x"}, {"y"}, {}] %[[PAD_IN]] out_sharding=<@mesh_4_2, [{"x"}, {"y"}, {}]> : tensor<4x4x1xf32>
  // CHECK-NEXT: %[[LHS:.*]] = stablehlo.cosine %[[SLICE_IN]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : tensor<4x4x1xf32>
  // CHECK-NEXT: %[[C0_LHS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[IOTA_LHS:.*]] = stablehlo.iota dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : tensor<4x4x1xi32>
  // CHECK-NEXT: %[[C3_LHS:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // CHECK-NEXT: %[[BOUND_LHS:.*]] = stablehlo.broadcast_in_dim %[[C3_LHS]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : (tensor<i32>) -> tensor<4x4x1xi32>
  // CHECK-NEXT: %[[CMP_LHS:.*]] = stablehlo.compare LT, %[[IOTA_LHS]], %[[BOUND_LHS]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : (tensor<4x4x1xi32>, tensor<4x4x1xi32>) -> tensor<4x4x1xi1>
  // CHECK-NEXT: %[[ZERO_LHS:.*]] = stablehlo.broadcast_in_dim %[[C0_LHS]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : (tensor<f32>) -> tensor<4x4x1xf32>
  // CHECK-NEXT: %[[SEL_LHS:.*]] = stablehlo.select %[[CMP_LHS]], %[[LHS]], %[[ZERO_LHS]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : tensor<4x4x1xi1>, tensor<4x4x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SEL_LHS]], %[[ARG1]]) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = {{\[\[}}0, 0]], lhs_dilate = [1], rhs_dilate = [1], reverse = [false]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : (tensor<4x4x1xf32>, tensor<2x1x1xf32>) -> tensor<4x3x1xf32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:4, 0:2, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : (tensor<4x3x1xf32>) -> tensor<4x2x1xf32>
  // CHECK-NEXT: %[[INIT:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[IOTA_OUT:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : tensor<4x2x1xi32>
  // CHECK-NEXT: %[[C3_OUT:.*]] = stablehlo.constant dense<3> : tensor<i32>
  // CHECK-NEXT: %[[BOUND_OUT:.*]] = stablehlo.broadcast_in_dim %[[C3_OUT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : (tensor<i32>) -> tensor<4x2x1xi32>
  // CHECK-NEXT: %[[CMP_OUT:.*]] = stablehlo.compare LT, %[[IOTA_OUT]], %[[BOUND_OUT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : (tensor<4x2x1xi32>, tensor<4x2x1xi32>) -> tensor<4x2x1xi1>
  // CHECK-NEXT: %[[ZERO_OUT:.*]] = stablehlo.broadcast_in_dim %[[INIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : (tensor<f32>) -> tensor<4x2x1xf32>
  // CHECK-NEXT: %[[SELECT:.*]] = stablehlo.select %[[CMP_OUT]], %[[TRIM]], %[[ZERO_OUT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>} : tensor<4x2x1xi1>, tensor<4x2x1xf32>
  // CHECK-NEXT: %[[RED:.*]] = stablehlo.reduce(%[[SELECT]] init: %[[INIT]]) applies stablehlo.add across dimensions = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}]>]>} : (tensor<4x2x1xf32>, tensor<f32>) -> tensor<2x1xf32>
  // CHECK-NEXT: return %[[RED]] : tensor<2x1xf32>
  %lhs0 = sdy.all_slice [{"x"}, {"y"}, {}] %arg0 out_sharding=<@mesh_4_2, [{"x"}, {"y"}, {}]> : tensor<3x3x1xf32>
  %lhs = stablehlo.cosine %lhs0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {"y"}, {}]>]>} : tensor<3x3x1xf32>
  %conv = stablehlo.convolution(%lhs, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {
      stride = [1],
      pad = [[0, 0]],
      lhs_dilate = [1],
      rhs_dilate = [1],
      reverse = [0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64,
       sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{"x"}, {}, {}]>]>}
    : (tensor<3x3x1xf32>, tensor<2x1x1xf32>) -> tensor<3x2x1xf32>
  %c0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %red = stablehlo.reduce(%conv init: %c0) applies stablehlo.add across dimensions = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}]>]>}
    : (tensor<3x2x1xf32>, tensor<f32>) -> tensor<2x1xf32>
  return %red : tensor<2x1xf32>
}

// CHECK-LABEL: func @padded_conv_mixed_precision_complex
func.func @padded_conv_mixed_precision_complex(%arg0: tensor<1x4x7x3xcomplex<f32>>, %arg1: tensor<3x3x3x2xcomplex<f32>>) -> tensor<1x2x5x2xcomplex<f64>> {
  // CHECK: %[[CONV:.*]] = stablehlo.convolution
  // CHECK-SAME: : (tensor<1x4x8x4xcomplex<f32>>, tensor<3x3x4x2xcomplex<f32>>) -> tensor<1x2x6x2xcomplex<f64>>
  // CHECK: %[[TRIM:.*]] = stablehlo.slice %[[CONV]] [0:1, 0:2, 0:5, 0:2] {{.*}} : (tensor<1x2x6x2xcomplex<f64>>) -> tensor<1x2x5x2xcomplex<f64>>
  // CHECK: return %[[TRIM]] : tensor<1x2x5x2xcomplex<f64>>
  %sliced_lhs = sdy.all_slice [{}, {}, {"x"}, {"y"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {"x"}, {"y"}]> : tensor<1x4x7x3xcomplex<f32>>
  %sliced_rhs = sdy.all_slice [{}, {}, {"y"}, {}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {"y"}, {}]> : tensor<3x3x3x2xcomplex<f32>>
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {}]>]>}
    : (tensor<1x4x7x3xcomplex<f32>>, tensor<3x3x3x2xcomplex<f32>>) -> tensor<1x2x5x2xcomplex<f64>>
  return %conv_out : tensor<1x2x5x2xcomplex<f64>>
}

// Communication-free sharded spatial dim whose output is indivisible adjusts
// high padding to produce the padded output shape directly.
// CHECK-LABEL: func @padded_conv_comm_free_indivisible_spatial_output
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x6x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
func.func @padded_conv_comm_free_indivisible_spatial_output(
    %arg0: tensor<1x6x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> tensor<1x3x1xf32> {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [2], pad = [[0, 1]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<1x6x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{}, {"x"}, {}] %[[CONV]] out_sharding=<@mesh_2_2, [{}, {}, {}]> : tensor<1x4x1xf32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1, 0:3, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>) -> tensor<1x3x1xf32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1x3x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [2], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>
    } : (tensor<1x6x1xf32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
  %1 = sdy.all_gather [{}, {"x"}, {}] %0 out_sharding=<@mesh_2_2, [{}, {}, {}]> : tensor<1x3x1xf32>
  return %1 : tensor<1x3x1xf32>
}

// Communication-free unit spatial output (origOut == 1) padded to 2 shards
// normalizes large stride to sIn * baseDil (3) to avoid unbounded high padding
// and keep the local offset shift zero.
// CHECK-LABEL: func @padded_conv_comm_free_unit_output_large_stride
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x6x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
func.func @padded_conv_comm_free_unit_output_large_stride(
    %arg0: tensor<1x6x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> tensor<1x1x1xf32> {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<1x6x1xf32>, tensor<1x1x1xf32>) -> tensor<1x2x1xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{}, {"x"}, {}] %[[CONV]] out_sharding=<@mesh_2_2, [{}, {}, {}]> : tensor<1x2x1xf32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1, 0:1, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {}, {}]>]>} : (tensor<1x2x1xf32>) -> tensor<1x1x1xf32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1x1x1xf32>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [1000000], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>
    } : (tensor<1x6x1xf32>, tensor<1x1x1xf32>) -> tensor<1x1x1xf32>
  %1 = sdy.all_gather [{}, {"x"}, {}] %0 out_sharding=<@mesh_2_2, [{}, {}, {}]> : tensor<1x1x1xf32>
  return %1 : tensor<1x1x1xf32>
}

// Communication-free sharded spatial dim with indivisible LHS input masks
// padded LHS slots with zero and adjusts high padding for the padded output.
// CHECK-LABEL: func @padded_conv_comm_free_indivisible_spatial_lhs
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"x"}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
func.func @padded_conv_comm_free_indivisible_spatial_lhs(
    %arg0: tensor<1x8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"x"}, {}]>},
    %arg1: tensor<1x1x1xf32>)
    -> tensor<1x3x1xf32> {
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:1, 0:8, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<1x8x1xf32>) -> tensor<1x8x1xf32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : tensor<1x8x1xi32>
  // CHECK-NEXT: %[[C7:.*]] = stablehlo.constant dense<7> : tensor<i32>
  // CHECK-NEXT: %[[BCAST7:.*]] = stablehlo.broadcast_in_dim %[[C7]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<i32>) -> tensor<1x8x1xi32>
  // CHECK-NEXT: %[[CMP:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST7]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<1x8x1xi32>, tensor<1x8x1xi32>) -> tensor<1x8x1xi1>
  // CHECK-NEXT: %[[BCAST0:.*]] = stablehlo.broadcast_in_dim %[[C0]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<f32>) -> tensor<1x8x1xf32>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[CMP]], %[[SLICE]], %[[BCAST0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : tensor<1x8x1xi1>, tensor<1x8x1xf32>
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[SEL]], %[[ARG1]])
  // CHECK-SAME{LITERAL}: dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [3], pad = [[0, 2]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<1x8x1xf32>, tensor<1x1x1xf32>) -> tensor<1x4x1xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{}, {"x"}, {}] %[[CONV]] out_sharding=<@mesh_2_2, [{}, {}, {}]> : tensor<1x4x1xf32>
  // CHECK-NEXT: %[[TRIM:.*]] = stablehlo.slice %[[AG]] [0:1, 0:3, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {}, {}]>]>} : (tensor<1x4x1xf32>) -> tensor<1x3x1xf32>
  // CHECK-NEXT: return %[[TRIM]] : tensor<1x3x1xf32>
  %in = stablehlo.slice %arg0 [0:1, 0:7, 0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>} : (tensor<1x8x1xf32>) -> tensor<1x7x1xf32>
  %0 = stablehlo.convolution(%in, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [3], pad = [[0, 0]]} {
      batch_group_count = 1 : i64,
      feature_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {}]>]>
    } : (tensor<1x7x1xf32>, tensor<1x1x1xf32>) -> tensor<1x3x1xf32>
  %1 = sdy.all_gather [{}, {"x"}, {}] %0 out_sharding=<@mesh_2_2, [{}, {}, {}]> : tensor<1x3x1xf32>
  return %1 : tensor<1x3x1xf32>
}

// -----

sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>

func.func private @padded_conv_batch_group_count_per_group_batch(%arg0: tensor<6x1x1x2xf32>, %arg1: tensor<1x1x2x3xf32>) -> (tensor<2x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {"x"}]>}) {
  %sliced_lhs = sdy.all_slice [{"x"}, {}, {}, {}] %arg0 out_sharding=<@mesh_4_2, [{"x"}, {}, {}, {}]> : tensor<6x1x1x2xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {}, {"x"}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x2x3xf32>
  // expected-error @+2 {{grouped convolution with per-group size > 1 is not supported when padded. Sharding should have been resolved by resolve-permutation-factors.}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.convolution'}}
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 3 : i64, feature_group_count = 1 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {"x"}]>]>}
    : (tensor<6x1x1x2xf32>, tensor<1x1x2x3xf32>) -> tensor<2x1x1x3xf32>
  return %conv_out : tensor<2x1x1x3xf32>
}

// -----

sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>

func.func private @padded_conv_feature_group_count_per_group_feature(%arg0: tensor<1x1x1x6xf32>, %arg1: tensor<1x1x2x3xf32>) -> (tensor<1x1x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{}, {}, {}, {"x"}]>}) {
  %sliced_lhs = sdy.all_slice [{}, {}, {}, {"x"}] %arg0 out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x1x6xf32>
  %sliced_rhs = sdy.all_slice [{}, {}, {}, {"x"}] %arg1 out_sharding=<@mesh_4_2, [{}, {}, {}, {"x"}]> : tensor<1x1x2x3xf32>
  // expected-error @+2 {{grouped convolution with per-group size > 1 is not supported when padded. Sharding should have been resolved by resolve-permutation-factors.}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.convolution'}}
  %conv_out = stablehlo.convolution(%sliced_lhs, %sliced_rhs)
    dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
    window = {
      stride = [1, 1],
      pad = [[0, 0], [0, 0]],
      lhs_dilate = [1, 1],
      rhs_dilate = [1, 1],
      reverse = [0, 0]
    } {batch_group_count = 1 : i64, feature_group_count = 3 : i64, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4_2, [{}, {}, {}, {"x"}]>]>}
    : (tensor<1x1x1x6xf32>, tensor<1x1x2x3xf32>) -> tensor<1x1x1x3xf32>
  return %conv_out : tensor<1x1x1x3xf32>
}
