// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=true' | FileCheck %s

sdy.mesh @mesh = <["x"=4, "y"=2]>
sdy.mesh @mesh_xyz = <["x"=4, "y"=2, "z"=4]>
sdy.mesh @mesh_6_4k = <["x"=6, "y"=4096]>
sdy.mesh @mesh_seq = <["seq"=128]>
sdy.mesh @mesh_y2_x8_z4 = <["y"=2, "x"=8, "z"=4]>

// CHECK-LABEL: func @reshape
func.func @reshape(%arg0: tensor<16x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}) -> (tensor<16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>}) {
  // CHECK: %[[RESHARD1:.*]] = sdy.reshard %arg0 <@mesh, [{"x"}, {"y"}, {}]> : tensor<16x2x4xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x2x4xf32>) -> tensor<16x8xf32>
  // CHECK-NEXT: %[[RESHARD2:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{}, {"y", "x"}]> : tensor<16x8xf32>
  // CHECK-NEXT: return %[[RESHARD2]] : tensor<16x8xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y", "x"}]>]>} : (tensor<16x2x4xf32>) -> tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_x_to_x_and_x_fits_exactly_to_first_dim
func.func @reshape_simple_merge_sharding_is_from_x_to_x_and_x_fits_exactly_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_x_to_y_and_x_fits_exactly_to_first_dim
func.func @reshape_simple_merge_sharding_is_from_x_to_y_and_x_fits_exactly_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
  // CHECK-NEXT: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{"y"}]> : tensor<32xf32>
  // CHECK-NEXT: return %1 : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_y_to_y_and_y_underfits_to_first_dim
func.func @reshape_simple_merge_sharding_is_from_y_to_y_and_y_underfits_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_y_to_x_and_y_underfits_to_first_dim
func.func @reshape_simple_merge_sharding_is_from_y_to_x_and_y_underfits_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK-NEXT: %0 = sdy.reshard %arg0 <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: return %1 : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_xy_to_xy_and_x_fits_exactly_to_first_dim
func.func @reshape_simple_merge_sharding_is_from_xy_to_xy_and_x_fits_exactly_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_xy_to_yx_and_x_fits_exactly_to_first_dim
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_simple_merge_sharding_is_from_xy_to_yx_and_x_fits_exactly_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}]>}) {
  // CHECK: %[[RESHARD:.*]] = sdy.reshard %arg0 <@mesh, [{"y", "x":(1)2}, {"x":(2)2}]> : tensor<4x8xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_xy_to_x_and_x_fits_exactly_to_first_dim
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_simple_merge_sharding_is_from_xy_to_x_and_x_fits_exactly_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{"x"}]> : tensor<32xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_yx_to_yx_and_y_underfits_to_first_dim
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_simple_merge_sharding_is_from_yx_to_yx_and_y_underfits_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"y", "x":(1)2}, {"x":(2)2}]> : tensor<4x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: return %1 : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_yx_to_y_and_y_underfits_to_first_dim
func.func @reshape_simple_merge_sharding_is_from_yx_to_y_and_y_underfits_to_first_dim(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"y"}, {}]> : tensor<4x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: return %1 : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_only_second_dim_is_sharded
func.func @reshape_simple_merge_sharding_is_from_only_second_dim_is_sharded(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<4x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: return %1 : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_only_second_dim_is_sharded_and_result_is_sharded
func.func @reshape_simple_merge_sharding_is_from_only_second_dim_is_sharded_and_result_is_sharded(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"x"}, {}]> : tensor<4x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  // CHECK-NEXT: return %1 : tensor<32xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf32>) -> tensor<32xf32>
  return %0 : tensor<32xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_of_subaxes
func.func @reshape_simple_merge_sharding_is_from_of_subaxes(%arg0: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2, "y"}]>}) -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}]>]>} : (tensor<2x8xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// CHECK-LABEL: func.func @reshape_simple_merge_sharding_is_from_of_subaxes_only_result_is_sharded
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_simple_merge_sharding_is_from_of_subaxes_only_result_is_sharded(%arg0: tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) {
  // CHECK: %[[RESHARD:.*]] = sdy.reshard %arg0 <@mesh, [{"x":(1)2}, {"x":(2)2, "y"}]> : tensor<2x8xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}]>]>} : (tensor<2x8xf32>) -> tensor<16xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<16xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}]>]>} : (tensor<2x8xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// CHECK-LABEL: func.func @reshape_simple_split_sharding_is_to_x_from_x_and_x_fits_exactly_to_first_dim
func.func @reshape_simple_split_sharding_is_to_x_from_x_and_x_fits_exactly_to_first_dim(%arg0: tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @reshape_simple_split_sharding_is_to_y_from_y_and_y_underfits_to_first_dim
func.func @reshape_simple_split_sharding_is_to_y_from_y_and_y_underfits_to_first_dim(%arg0: tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @reshape_simple_split_sharding_is_to_xy_from_xy_and_x_fits_exactly_to_first_dim
func.func @reshape_simple_split_sharding_is_to_xy_from_xy_and_x_fits_exactly_to_first_dim(%arg0: tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @reshape_simple_split_sharding_is_to_yx_from_yx_and_y_underfits_to_first_dim
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_simple_split_sharding_is_to_yx_from_yx_and_y_underfits_to_first_dim(%arg0: tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}]>}) -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x":(1)2}, {"x":(2)2}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{"y"}, {"x"}]> : tensor<4x8xf32>
  // CHECK-NEXT: return %1 : tensor<4x8xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @reshape_simple_split_sharding_is_to_only_second_dim_is_sharded
func.func @reshape_simple_split_sharding_is_to_only_second_dim_is_sharded(%arg0: tensor<32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x"}]> : tensor<4x8xf32>
  // CHECK-NEXT: return %1 : tensor<4x8xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<32xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// CHECK-LABEL: func.func @reshape_simple_split_sharding_is_to_subaxes
func.func @reshape_simple_split_sharding_is_to_subaxes(%arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) -> (tensor<2x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2, "y"}]>}) {
  // CHECK-NOT: sdy.reshard
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x":(1)2}, {"x":(2)2, "y"}]>]>} : (tensor<16xf32>) -> tensor<2x8xf32>
  return %0 : tensor<2x8xf32>
}

// CHECK-LABEL: func @reshape_strided_view_on_both_operand_and_result
func.func @reshape_strided_view_on_both_operand_and_result(%arg0: tensor<2x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {}]>}) -> (tensor<4x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"y"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{}, {}, {}]> : tensor<2x2x4xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}]>]>} : (tensor<2x2x4xf32>) -> tensor<4x2x2xf32>
  // CHECK-NEXT: %2 = sdy.reshard %1 <@mesh, [{}, {}, {"y"}]> : tensor<4x2x2xf32>
  // CHECK-NEXT: return %2 : tensor<4x2x2xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"y"}]>]>} : (tensor<2x2x4xf32>) -> tensor<4x2x2xf32>
  return %0 : tensor<4x2x2xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_x_to_x_merged_dimensions_are_sharded
func.func @reshape_ij_k_to_i_jk_and_x_to_x_merged_dimensions_are_sharded(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"x"}, {}]> : tensor<8x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_x_to_x_singleton_dimensions_are_sharded
func.func @reshape_ij_k_to_i_jk_and_x_to_x_singleton_dimensions_are_sharded(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{}, {"x"}]>
  // CHECK-NEXT: return %[[RESHARD]]
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_xy_to_xy
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_xy_to_xy(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x", "y"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x", "y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x", "y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_xy_to_yx
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_xy_to_yx(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"y", "x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y", "x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_yx_to_xy
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_yx_to_xy(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x", "y"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x":(1)2}, {"x":(2)2}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x", "y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x", "y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_yx_to_yx
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_yx_to_yx(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x":(1)2}, {"x":(2)2}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"y", "x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y", "x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_xy_to_x
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_xy_to_x(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{}, {"x"}]>
  // CHECK-NEXT: return %[[RESHARD]]
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_xy_to_y
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_xy_to_y(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) {
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{}, {"y"}]>
  // CHECK-NEXT: return %[[RESHARD]]
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_yx_to_x
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_yx_to_x(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x":(1)2}, {"x":(2)2}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_yx_to_y
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_yx_to_y(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>}) {
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x":(1)2}, {"x":(2)2}]>]>}
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{}, {"y"}]>
  // CHECK-NEXT: return %[[RESHARD]]
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_x_to_z_singleton_dims_are_sharded
func.func @reshape_ij_k_to_i_jk_and_x_to_z_singleton_dims_are_sharded(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{}, {"x"}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"z"}, {}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh_xyz, [{"z"}, {}]> : tensor<8x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_x_to_z_factor_j_is_sharded
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_x_to_z_factor_j_is_sharded(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{}, {"x"}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"z"}, {"y"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh_xyz, [{"z", "y"}, {"x"}]> : tensor<8x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}, {"y", "x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %2 = sdy.reshard %1 <@mesh_xyz, [{"z"}, {"y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %2 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}, {"y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_x_to_xy
func.func @reshape_ij_k_to_i_jk_and_x_to_xy(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x", "y"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x", "y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x", "y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_x_to_yx
// NOTE: It reshards this way because the dependencies are dropped as factors are fully-sharded.
func.func @reshape_ij_k_to_i_jk_and_x_to_yx(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"x", "y"}, {}]> : tensor<8x8xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %2 = sdy.reshard %1 <@mesh, [{}, {"y", "x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %2 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y", "x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_y_to_xy
func.func @reshape_ij_k_to_i_jk_and_y_to_xy(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x", "y"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x", "y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x", "y"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_ij_k_to_i_jk_and_y_to_yx
func.func @reshape_ij_k_to_i_jk_and_y_to_yx(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) -> (tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"y", "x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %1 : tensor<4x16xf32>
  %0 = stablehlo.reshape %arg0  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y", "x"}]>]>} : (tensor<8x8xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reshape_size_1_dimensions_1
func.func @reshape_size_1_dimensions_1(
    %arg0: tensor<1x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
    -> (tensor<4x1xi32>  {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<1x4xi32>) -> tensor<4x1xi32>
  // CHECK-NEXT: %1 = sdy.reshard %0 <@mesh, [{}, {"x"}]> : tensor<4x1xi32>
  // CHECK-NEXT: return %1 : tensor<4x1xi32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<1x4xi32>) -> tensor<4x1xi32>
  return %0 : tensor<4x1xi32>
}

// CHECK-LABEL: func @reshape_size_1_dimensions_2
func.func @reshape_size_1_dimensions_2(
    %arg0: tensor<1x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<4x1xi32>  {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<1x4xi32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<1x4xi32>) -> tensor<4x1xi32>
  // CHECK-NEXT: %2 = sdy.reshard %1 <@mesh, [{}, {"x"}]> : tensor<4x1xi32>
  // CHECK-NEXT: return %2 : tensor<4x1xi32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<1x4xi32>) -> tensor<4x1xi32>
  return %0 : tensor<4x1xi32>
}

// CHECK-LABEL: func @reshape_size_1_to_scalar
func.func @reshape_size_1_to_scalar(
    %arg0: tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<i32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{}]> : tensor<1xi32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: return %1 : tensor<i32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : (tensor<1xi32>) -> tensor<i32>
  return %0 : tensor<i32>
}

// CHECK-LABEL: func @reshape_overflow_axes_split_shape
func.func @reshape_overflow_axes_split_shape(
    %arg0: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>})
    -> (tensor<6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"x":(1)2}]> : tensor<12xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x":(1)2}, {}]>]>} : (tensor<12xf32>) -> tensor<6x2xf32>
  // CHECK-NEXT: %2 = sdy.reshard %1 <@mesh, [{}, {}]> : tensor<6x2xf32>
  // CHECK-NEXT: return %2 : tensor<6x2xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<12xf32>) -> tensor<6x2xf32>
  return %0 : tensor<6x2xf32>
}

// CHECK-LABEL: func @reshape_overflow_axes_merge_shape
func.func @reshape_overflow_axes_merge_shape(
    %arg0: tensor<6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>}) {
  // CHECK: %0 = sdy.reshard %arg0 <@mesh, [{"x":(1)2}, {}]> : tensor<6x2xf32>
  // CHECK-NEXT: %1 = stablehlo.reshape %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x":(1)2}]>]>} : (tensor<6x2xf32>) -> tensor<12xf32>
  // CHECK-NEXT: %2 = sdy.reshard %1 <@mesh, [{"x", "y"}]> : tensor<12xf32>
  // CHECK-NEXT: return %2 : tensor<12xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}]>]>} : (tensor<6x2xf32>) -> tensor<12xf32>
  return %0 : tensor<12xf32>
}

// CHECK-LABEL: func @reshape_overflow_axes_split_and_merge_shape
func.func @reshape_overflow_axes_split_and_merge_shape(
    %arg0: tensor<24576x8192x16384xbf16> {sdy.sharding = #sdy.sharding<@mesh_6_4k, [{"x", "y"}, {}, {}]>})
    -> (tensor<4x50331648x16384xbf16> {sdy.sharding = #sdy.sharding<@mesh_6_4k, [{}, {"x", "y"}, {}]>}) {
  // CHECK: %[[ALIGNED_IN:.*]] = sdy.reshard %arg0 <@mesh_6_4k, [{"x":(1)2, "y":(1)2, "x":(2)3, "y":(2)2048}, {}, {}]> : tensor<24576x8192x16384xbf16>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[ALIGNED_IN]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_4k, [{"x":(1)2, "y":(1)2}, {"x":(2)3, "y":(2)2048}, {}]>]>
  // CHECK-SAME:   sdy.sharding_rule = #sdy.op_sharding_rule<([ij, k, l])->([i, jk, l]) {i=4, j=6144, k=8192, l=16384}>
  // CHECK-SAME: } : (tensor<24576x8192x16384xbf16>) -> tensor<4x50331648x16384xbf16>
  // CHECK-NEXT: %[[ALIGNED_OUT:.*]] = sdy.reshard %[[RESHAPE]] <@mesh_6_4k, [{}, {"x", "y"}, {}]> : tensor<4x50331648x16384xbf16>
  // CHECK-NEXT: return %[[ALIGNED_OUT]] : tensor<4x50331648x16384xbf16>

  %0 = stablehlo.reshape %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_4k, [{}, {"x", "y"}, {}]>]>,
    sdy.sharding_rule = #sdy.op_sharding_rule<([ij, k, l])->([i, jk, l]) {i=4, j=6144, k=8192, l=16384}>
  } : (tensor<24576x8192x16384xbf16>) -> tensor<4x50331648x16384xbf16>
  return %0 : tensor<4x50331648x16384xbf16>
}

// CHECK-LABEL: func @reshape_overflow_axes_split_and_merge_2
func.func @reshape_overflow_axes_split_and_merge_2(
    %arg0: tensor<4x50331648x16384xbf16> {sdy.sharding = #sdy.sharding<@mesh_6_4k, [{}, {"x", "y"}, {}]>})
    -> (tensor<24576x8192x16384xbf16> {sdy.sharding = #sdy.sharding<@mesh_6_4k, [{"x", "y"}, {}, {}]>}) {
  // CHECK:      %[[ALIGNED_IN:.*]] = sdy.reshard %arg0 <@mesh_6_4k, [{"x":(1)2, "y":(1)2}, {"x":(2)3, "y":(2)2048}, {}]> : tensor<4x50331648x16384xbf16>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[ALIGNED_IN]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_4k, [{"x":(1)2, "y":(1)2, "x":(2)3, "y":(2)2048}, {}, {}]>]>
  // CHECK-SAME:   sdy.sharding_rule = #sdy.op_sharding_rule<([i, jk, l])->([ij, k, l]) {i=4, j=6144, k=8192, l=16384}>
  // CHECK-SAME: } : (tensor<4x50331648x16384xbf16>) -> tensor<24576x8192x16384xbf16>
  // CHECK-NEXT: %[[ALIGNED_OUT:.*]] = sdy.reshard %[[RESHAPE]] <@mesh_6_4k, [{"x", "y"}, {}, {}]> : tensor<24576x8192x16384xbf16>
  // CHECK-NEXT: return %[[ALIGNED_OUT]] : tensor<24576x8192x16384xbf16>
  %0 = stablehlo.reshape %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_6_4k, [{"x", "y"}, {}, {}]>]>,
    sdy.sharding_rule = #sdy.op_sharding_rule<([i, jk, l])->([ij, k, l]) {i=4, j=6144, k=8192, l=16384}>
  } : (tensor<4x50331648x16384xbf16>) -> tensor<24576x8192x16384xbf16>
  return %0 : tensor<24576x8192x16384xbf16>
}

// CHECK-LABEL: func @reshape_with_overflow_axes_split_with_unmapped_factor
// CHECK-SAME:    %[[ARG0:.*]]: tensor<24x45x80xi32>
func.func @reshape_with_overflow_axes_split_with_unmapped_factor(
  %arg0: tensor<24x45x80xi32> {sdy.sharding = #sdy.sharding<@mesh_seq, [{}, {}, {}]>})
  -> (tensor<86400xi32> {sdy.sharding = #sdy.sharding<@mesh_seq, [{"seq"}]>}) {
  // CHECK:      %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_seq, [{"seq":(1)8}, {}, {}]> : tensor<24x45x80xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD_IN]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_seq, [{"seq":(1)8}]>]>} : (tensor<24x45x80xi32>) -> tensor<86400xi32>
  // CHECK-NEXT: %[[RESHARD_OUT:.*]] = sdy.reshard %[[RESHAPE]] <@mesh_seq, [{"seq"}]> : tensor<86400xi32>
  %0 = stablehlo.reshape %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_seq, [{"seq"}]>]>
  } : (tensor<24x45x80xi32>) -> tensor<86400xi32>
   // CHECK-NEXT: return %[[RESHARD_OUT]] : tensor<86400xi32>
  return %0 : tensor<86400xi32>
}

// CHECK-LABEL: func @reshape_no_overflow_axes
func.func @reshape_no_overflow_axes(
    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) {
  // CHECK: %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16xf32>) -> tensor<4x4xf32>
  // CHECK-NEXT: return %0 : tensor<4x4xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// CHECK-LABEL: func @reshape_to_scalar_with_overflow
func.func @reshape_to_scalar_with_overflow(
    %arg0: tensor<1x1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>})
    -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK:      %[[RESHARD:.*]] = sdy.reshard %arg0 <@mesh, [{}, {}, {}]> : tensor<1x1x1xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([ij, k, l])->([]) {i=3, j=2, k=1, l=1}>} : (tensor<1x1x1xf32>) -> tensor<f32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<f32>
  %0 = stablehlo.reshape %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>,
    sdy.sharding_rule = #sdy.op_sharding_rule<([ij, k, l])->([]) {i=3, j=2, k=1, l=1}>
  } : (tensor<1x1x1xf32>) -> tensor<f32>
  return %0 : tensor<f32>
}

// CHECK-LABEL: func @reshape_structurally_aligned_overflow_axis
func.func @reshape_structurally_aligned_overflow_axis(
    %arg0: tensor<2x3x14x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"y"}, {}]>})
    -> (tensor<3x2x7x10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"y"}, {}]>}) {
  // CHECK-NOT: sdy.reshard
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"y"}, {}]>]>} : (tensor<2x3x14x5xi32>) -> tensor<3x2x7x10xi32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<3x2x7x10xi32>
  %0 = stablehlo.reshape %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"y"}, {}]>]>
  } : (tensor<2x3x14x5xi32>) -> tensor<3x2x7x10xi32>
  return %0 : tensor<3x2x7x10xi32>
}

// CHECK-LABEL: func @reshape_oversharded_dim_boundary_collision
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x2x6xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"y", "x":(1)2}, {}, {"z"}]>})
func.func @reshape_oversharded_dim_boundary_collision(
    %arg0: tensor<2x2x6xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"y", "x":(1)2}, {}, {"z"}]>})
    -> (tensor<2x1x2x3x2xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"y"}, {"x":(1)2}, {}, {"z"}, {}]>}) {
  // CHECK-NEXT: %[[IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_y2_x8_z4, [{"y"}, {"x":(1)2}, {}]> : tensor<2x2x6xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[IN]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2_x8_z4, [{"y"}, {}, {"x":(1)2}, {}, {}]>]>} : (tensor<2x2x6xf32>) -> tensor<2x1x2x3x2xf32>
  // CHECK-NEXT: %[[OUT:.*]] = sdy.reshard %[[RESHAPE]] <@mesh_y2_x8_z4, [{"y"}, {"x":(1)2}, {}, {"z"}, {}]> : tensor<2x1x2x3x2xf32>
  // CHECK-NEXT: return %[[OUT]] : tensor<2x1x2x3x2xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2_x8_z4, [{"y"}, {"x":(1)2}, {}, {"z"}, {}]>]>} : (tensor<2x2x6xf32>) -> tensor<2x1x2x3x2xf32>
  return %0 : tensor<2x1x2x3x2xf32>
}

// CHECK-LABEL: func @reshape_oversharded_minor_subaxis_interior_hole
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"x"}, {"z"}]>})
func.func @reshape_oversharded_minor_subaxis_interior_hole(
    %arg0: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"x"}, {"z"}]>})
    -> (tensor<2x2x3x2xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"x":(1)2}, {"x":(2)4}, {"z"}, {}]>}) {
  // CHECK-NEXT: %[[IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_y2_x8_z4, [{"x":(1)4}, {}]> : tensor<4x6xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[IN]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2_x8_z4, [{"x":(1)2}, {"x":(2)2}, {}, {}]>]>} : (tensor<4x6xf32>) -> tensor<2x2x3x2xf32>
  // CHECK-NEXT: %[[OUT:.*]] = sdy.reshard %[[RESHAPE]] <@mesh_y2_x8_z4, [{"x":(1)2}, {"x":(2)4}, {"z"}, {}]> : tensor<2x2x3x2xf32>
  // CHECK-NEXT: return %[[OUT]] : tensor<2x2x3x2xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2_x8_z4, [{"x":(1)2}, {"x":(2)4}, {"z"}, {}]>]>} : (tensor<4x6xf32>) -> tensor<2x2x3x2xf32>
  return %0 : tensor<2x2x3x2xf32>
}

// CHECK-LABEL: func @reshape_outer_padded_comm_free
// CHECK-SAME: (%[[ARG0:.*]]: tensor<3x2xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"x":(1)4}, {"x":(4)2}]>})
func.func @reshape_outer_padded_comm_free(
    %arg0: tensor<3x2xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"x":(1)4}, {"x":(4)2}]>})
    -> (tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh_y2_x8_z4, [{"x"}]>}) {
  // CHECK-NOT: sdy.reshard
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[ARG0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2_x8_z4, [{"x"}]>]>} : (tensor<3x2xf32>) -> tensor<6xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<6xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2_x8_z4, [{"x"}]>]>} : (tensor<3x2xf32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// CHECK-LABEL: func @reshape_squeeze_size_one_sharded_larger_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
func.func @reshape_squeeze_size_one_sharded_larger_axis(
    %arg0: tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"y"}]> : tensor<1x8xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<1x8xf32>) -> tensor<8xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<8xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<1x8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// CHECK-LABEL: func @reshape_squeeze_size_one_sharded_and_other_dim_sharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
func.func @reshape_squeeze_size_one_sharded_and_other_dim_sharded(
    %arg0: tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {"y"}]> : tensor<1x8xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<1x8xf32>) -> tensor<8xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<8xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<1x8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// CHECK-LABEL: func @reshape_unsqueeze_size_one_sharded_larger_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
func.func @reshape_unsqueeze_size_one_sharded_larger_axis(
    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>})
    -> (tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[ARG0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<8xf32>) -> tensor<1x8xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[RESHAPE]] <@mesh, [{"x"}, {}]> : tensor<1x8xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<1x8xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8xf32>) -> tensor<1x8xf32>
  return %0 : tensor<1x8xf32>
}

// CHECK-LABEL: func @reshape_both_sides_size_one_sharded_effective_sharding_size
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x", "z"}, {}]>})
func.func @reshape_both_sides_size_one_sharded_effective_sharding_size(
    %arg0: tensor<1x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x", "z"}, {}]>})
    -> (tensor<8x1xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"y"}, {"x"}]>}) {
  // CHECK-NEXT: %[[RESHARD_IN:.*]] = sdy.reshard %[[ARG0]] <@mesh_xyz, [{}, {"y"}]> : tensor<1x8xf32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[RESHARD_IN]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"y"}, {}]>]>} : (tensor<1x8xf32>) -> tensor<8x1xf32>
  // CHECK-NEXT: %[[RESHARD_OUT:.*]] = sdy.reshard %[[RESHAPE]] <@mesh_xyz, [{"y"}, {"x"}]> : tensor<8x1xf32>
  // CHECK-NEXT: return %[[RESHARD_OUT]] : tensor<8x1xf32>
  %0 = stablehlo.reshape %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"y"}, {"x"}]>]>} : (tensor<1x8xf32>) -> tensor<8x1xf32>
  return %0 : tensor<8x1xf32>
}


