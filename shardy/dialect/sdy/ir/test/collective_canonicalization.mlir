// RUN: sdy_opt %s -canonicalize | FileCheck %s

sdy.mesh @mesh = <["x"=2, "y"=2]>
sdy.mesh @mesh_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>
sdy.mesh @mesh2 = <["x"=2, "y"=2, "z"=2, "p"=2, "q"=8, "r"=8]>

// CHECK-LABEL: func @null_all_gather
func.func @null_all_gather(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.all_gather [{}, {}] %arg0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// CHECK-LABEL: func @null_all_slice
func.func @null_all_slice(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.all_slice [{}, {}] %arg0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// CHECK-LABEL: func @null_all_reduce
func.func @null_all_reduce(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.all_reduce {} %arg0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// CHECK-LABEL: func @null_collective_permute
func.func @null_collective_permute(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// CHECK-LABEL: func @collective_permute_reorder_device_ids
func.func @collective_permute_reorder_device_ids(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[COLLECTIVE_PERMUTE:.*]] = sdy.collective_permute %arg0 out_sharding=<@mesh_non_iota, [{"y"}, {"x"}]>
  // CHECK-NEXT: return %[[COLLECTIVE_PERMUTE]]
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_non_iota, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// CHECK-LABEL: func @null_collective_permute_with_diff_open_closed
func.func @null_collective_permute_with_diff_open_closed(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y", ?}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_slice_of_all_gather
func.func @all_slice_of_all_gather(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x2xf32> {
  // TODO(kostiantynl): orphaned all_gather should be removed.
  // CHECK: %0 = sdy.all_gather [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {}]> :  tensor<16x2xf32>
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.all_gather [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {}]> :  tensor<16x2xf32>
  %1 = sdy.all_slice [{}, {"x"}] %0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_slice_of_all_gather_mismatching_axes_per_dim
func.func @all_slice_of_all_gather_mismatching_axes_per_dim(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x4xf32> {
  // CHECK: %0 = sdy.all_gather [{"y"}, {}] %arg0 out_sharding=<@mesh, [{}, {"x"}]> :  tensor<16x4xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{}, {"y"}] %0 out_sharding=<@mesh, [{}, {"x", "y"}]> :  tensor<16x4xf32>
  // CHECK-NEXT: return %1 : tensor<16x4xf32>
  %0 = sdy.all_gather [{"y"}, {}] %arg0 out_sharding=<@mesh, [{}, {"x"}]> :  tensor<16x4xf32>
  %1 = sdy.all_slice [{}, {"y"}] %0 out_sharding=<@mesh, [{}, {"x", "y"}]> :  tensor<16x4xf32>
  return %1 : tensor<16x4xf32>
}

// CHECK-LABEL: func @all_slice_of_all_gather_many_uses
func.func @all_slice_of_all_gather_many_uses(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> (tensor<16x2xf32>, tensor<16x2xf32>) {
  // CHECK: %0 = sdy.all_gather [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {}]> :  tensor<16x2xf32>
  // CHECK-NEXT: return %arg0, %0 : tensor<16x2xf32>, tensor<16x2xf32>
  %0 = sdy.all_gather [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {}]> :  tensor<16x2xf32>
  %1 = sdy.all_slice [{}, {"x"}] %0 out_sharding=<@mesh, [{"y"}, {"x"}]> :  tensor<16x2xf32>
  return %arg0, %0 : tensor<16x2xf32>, tensor<16x2xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion
func.func @reduce_scatter_fusion(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %0 : tensor<16x2xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{"y"}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{}, {"x"}] %0 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion2
func.func @reduce_scatter_fusion2(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<16x8xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"x"}, {"y"}] %arg0 out_sharding=<@mesh2, [{"x"}, {"y"}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> :  tensor<16x8xf32>
  // CHECK-NEXT: return %1 : tensor<16x8xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion3
func.func @reduce_scatter_fusion3(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<16x8xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"y"}, {"x"}] %arg0 out_sharding=<@mesh2, [{"y"}, {"x"}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"p"}] %0 out_sharding=<@mesh2, [{"y", "z"}, {"x", "p"}]> :  tensor<16x8xf32>
  // CHECK-NEXT: return %1 : tensor<16x8xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{"y", "z"}, {"x", "p"}] %0 out_sharding=<@mesh2, [{"y", "z"}, {"x", "p"}]> : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion4
func.func @reduce_scatter_fusion4(%arg0 : tensor<64x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"r"}, {}]>}) -> tensor<64x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_reduce {"x", "y", "z"} %arg0 out_sharding=<@mesh2, [{"r"}, {}]> : tensor<64x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"y", "z", "p"}, {"x", "q"}] %0 out_sharding=<@mesh2, [{"r", "y", "z", "p"}, {"x", "q"}]> : tensor<64x8xf32>
  // CHECK-NEXT: return %1 : tensor<64x8xf32>
  %0 = sdy.all_reduce {"x", "y", "z"} %arg0 out_sharding=<@mesh2, [{"r"}, {}]> : tensor<64x8xf32>
  %1 = sdy.all_slice [{"y", "z", "p"}, {"x", "q"}] %0 out_sharding=<@mesh2, [{"r", "y", "z", "p"}, {"x", "q"}]> : tensor<64x8xf32>
  return %1 : tensor<64x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion4_divisible
func.func @reduce_scatter_fusion4_divisible(%arg0 : tensor<64x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"r"}, {}]>}) -> tensor<64x16xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"y", "z"}, {"x"}] %arg0 out_sharding=<@mesh2, [{"r", "y", "z"}, {"x"}]> : tensor<64x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"p"}, {"q"}] %0 out_sharding=<@mesh2, [{"r", "y", "z", "p"}, {"x", "q"}]> :  tensor<64x16xf32>
  // CHECK-NEXT: return %1 : tensor<64x16xf32>
  %0 = sdy.all_reduce {"x", "y", "z"} %arg0 out_sharding=<@mesh2, [{"r"}, {}]> : tensor<64x16xf32>
  %1 = sdy.all_slice [{"y", "z", "p"}, {"x", "q"}] %0 out_sharding=<@mesh2, [{"r", "y", "z", "p"}, {"x", "q"}]> : tensor<64x16xf32>
  return %1 : tensor<64x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_uneven_residual_all_slice_not_fused
func.func @reduce_scatter_fusion_uneven_residual_all_slice_not_fused(%arg0 : tensor<5x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) -> tensor<5x4xf32> {
  // CHECK-NEXT: %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<5x4xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<@mesh, [{"x", "y"}, {}]> : tensor<5x4xf32>
  // CHECK-NEXT: return %1 : tensor<5x4xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<5x4xf32>
  %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<@mesh, [{"x", "y"}, {}]> : tensor<5x4xf32>
  return %1 : tensor<5x4xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_uneven_residual_all_slice_same_padded_size
func.func @reduce_scatter_fusion_uneven_residual_all_slice_same_padded_size(%arg0 : tensor<5x4xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}], unreduced={"x", "y"}>}) -> tensor<5x4xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"x", "y"}, {}] %arg0 out_sharding=<@mesh2, [{"x", "y"}, {}]> : tensor<5x4xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {}] %0 out_sharding=<@mesh2, [{"x", "y", "z"}, {}]> :  tensor<5x4xf32>
  // CHECK-NEXT: return %1 : tensor<5x4xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<5x4xf32>
  %1 = sdy.all_slice [{"x", "y", "z"}, {}] %0 out_sharding=<@mesh2, [{"x", "y", "z"}, {}]> : tensor<5x4xf32>
  return %1 : tensor<5x4xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_non_divisible
func.func @reduce_scatter_fusion_non_divisible(%arg0 : tensor<2x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<2x4xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"y"}, {}] %arg0 out_sharding=<@mesh, [{"x", "y"}, {}]> : tensor<2x4xf32>
  // CHECK-NEXT: return %0 : tensor<2x4xf32>
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<2x4xf32>
  %1 = sdy.all_slice [{"y"}, {}] %0 out_sharding=<@mesh, [{"x", "y"}, {}]> : tensor<2x4xf32>
  return %1 : tensor<2x4xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_missing_in_sharding
func.func @reduce_scatter_fusion_missing_in_sharding(%arg0 : tensor<16x8xf32>) -> tensor<16x8xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"x"}, {"y"}] %arg0 out_sharding=<@mesh2, [{"x"}, {"y"}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> :  tensor<16x8xf32>
  // CHECK-NEXT: return %1 : tensor<16x8xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_multiple_same_uses
func.func @reduce_scatter_fusion_multiple_same_uses(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> (tensor<16x8xf32>, tensor<16x8xf32>, tensor<16x8xf32>) {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"x"}, {"y"}] %arg0 out_sharding=<@mesh2, [{"x"}, {"y"}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> :  tensor<16x8xf32>
  // CHECK-NEXT: %2 = stablehlo.sine %1 : tensor<16x8xf32>
  // CHECK-NEXT: %3 = stablehlo.cosine %1 : tensor<16x8xf32>
  // CHECK-NEXT: %4 = stablehlo.abs %1 : tensor<16x8xf32>
  // CHECK-NEXT: return %2, %3, %4 : tensor<16x8xf32>, tensor<16x8xf32>, tensor<16x8xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  %2 = stablehlo.sine %1 : tensor<16x8xf32>
  %3 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  %4 = stablehlo.cosine %3 : tensor<16x8xf32>
  %5 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  %6 = stablehlo.abs %5 : tensor<16x8xf32>
  return %2, %4, %6 : tensor<16x8xf32>, tensor<16x8xf32>, tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_merge_subaxis
func.func @reduce_scatter_fusion_merge_subaxis(%arg0 : tensor<16x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"r":(1)2}, {"q":(1)4}]>}) -> tensor<16x16xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"r":(2)2, "y"}, {"q":(4)2}] %arg0 out_sharding=<@mesh2, [{"r":(1)4, "y"}, {"q"}]> : tensor<16x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"x"}] %0 out_sharding=<@mesh2, [{"r":(1)4, "y", "z"}, {"q", "x"}]> :  tensor<16x16xf32>
  // CHECK-NEXT: return %1 : tensor<16x16xf32>
  %0 = sdy.all_reduce {"y", "q":(4)2, "r":(2)2} %arg0 out_sharding=<@mesh2, [{"r":(1)2}, {"q":(1)4}]> : tensor<16x16xf32>
  %1 = sdy.all_slice [{"r":(2)2, "y", "z"}, {"q":(4)2, "x"}] %0 out_sharding=<@mesh2, [{"r":(1)4, "y", "z"}, {"q", "x"}]> : tensor<16x16xf32>
  return %1 : tensor<16x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_not_merge_subaxis
func.func @reduce_scatter_fusion_not_merge_subaxis(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"r":(2)2}, {}]>}) -> tensor<16x8xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"r":(1)2, "y"}, {}] %arg0 out_sharding=<@mesh2, [{"r":(2)2, "r":(1)2, "y"}, {}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"x"}] %0 out_sharding=<@mesh2, [{"r":(2)2, "r":(1)2, "y", "z"}, {"x"}]> :  tensor<16x8xf32>
  // CHECK-NEXT: return %1 : tensor<16x8xf32>
  %0 = sdy.all_reduce {"y", "r":(1)2} %arg0 out_sharding=<@mesh2, [{"r":(2)2}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{"r":(1)2, "y", "z"}, {"x"}] %0 out_sharding=<@mesh2, [{"r":(2)2, "r":(1)2, "y", "z"}, {"x"}]> : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_with_replicated_axis
func.func @reduce_scatter_fusion_with_replicated_axis(%arg0 : tensor<16x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"y"}, {}], replicated={"z"}>}) -> tensor<16x16xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{}, {"x"}] %arg0 out_sharding=<@mesh2, [{"y"}, {"x"}], replicated={"z"}> : tensor<16x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"q"}, {"r"}] %0 out_sharding=<@mesh2, [{"y", "q"}, {"x", "r"}], replicated={"z"}> :  tensor<16x16xf32>
  // CHECK-NEXT: return %1 : tensor<16x16xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh2, [{"y"}, {}], replicated={"z"}> : tensor<16x16xf32>
  %1 = sdy.all_slice [{"q"}, {"x", "r"}] %0 out_sharding=<@mesh2, [{"y", "q"}, {"x", "r"}], replicated={"z"}> : tensor<16x16xf32>
  return %1 : tensor<16x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_subaxis_prefix_of_slicing_axis
func.func @reduce_scatter_fusion_subaxis_prefix_of_slicing_axis(%arg0 : tensor<64x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<64x16xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"x", "r":(1)2}, {"y"}] %arg0 out_sharding=<@mesh2, [{"x", "r":(1)2}, {"y"}]> : tensor<64x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"r":(2)4, "z"}, {"q"}] %0 out_sharding=<@mesh2, [{"x", "r", "z"}, {"y", "q"}]> : tensor<64x16xf32>
  // CHECK-NEXT: return %1 : tensor<64x16xf32>
  %0 = sdy.all_reduce {"x", "y", "r":(1)2} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<64x16xf32>
  %1 = sdy.all_slice [{"x", "r", "z"}, {"y", "q"}] %0 out_sharding=<@mesh2, [{"x", "r", "z"}, {"y", "q"}]> : tensor<64x16xf32>
  return %1 : tensor<64x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_full_reduction_axis_split_across_dims
func.func @reduce_scatter_fusion_full_reduction_axis_split_across_dims(%arg0 : tensor<64x64xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<64x64xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"r":(2)4, "x"}, {"r":(1)2, "q":(1)4}] %arg0 out_sharding=<@mesh2, [{"r":(2)4, "x"}, {"r":(1)2, "q":(1)4}]> : tensor<64x64xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"z"}, {"q":(4)2, "y"}] %0 out_sharding=<@mesh2, [{"r":(2)4, "x", "z"}, {"r":(1)2, "q", "y"}]> : tensor<64x64xf32>
  // CHECK-NEXT: return %1 : tensor<64x64xf32>
  %0 = sdy.all_reduce {"x", "q":(1)4, "r"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<64x64xf32>
  %1 = sdy.all_slice [{"r":(2)4, "x", "z"}, {"r":(1)2, "q", "y"}] %0 out_sharding=<@mesh2, [{"r":(2)4, "x", "z"}, {"r":(1)2, "q", "y"}]> : tensor<64x64xf32>
  return %1 : tensor<64x64xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_overlapping_subaxes
func.func @reduce_scatter_fusion_overlapping_subaxes(%arg0 : tensor<64x64xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<64x64xf32> {
  // CHECK-NEXT: %0 = sdy.reduce_scatter [{"r":(1)2}, {"r":(2)2}] %arg0 out_sharding=<@mesh2, [{"r":(1)2}, {"r":(2)2}]> : tensor<64x64xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{}, {"r":(4)2}] %0 out_sharding=<@mesh2, [{"r":(1)2}, {"r":(2)4}]> : tensor<64x64xf32>
  // CHECK-NEXT: return %1 : tensor<64x64xf32>
  %0 = sdy.all_reduce {"r":(1)4} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<64x64xf32>
  %1 = sdy.all_slice [{"r":(1)2}, {"r":(2)4}] %0 out_sharding=<@mesh2, [{"r":(1)2}, {"r":(2)4}]> : tensor<64x64xf32>
  return %1 : tensor<64x64xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_multiple_different_uses
func.func @reduce_scatter_fusion_multiple_different_uses(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<16x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  // CHECK-NEXT: %2 = sdy.all_reduce {"r"} %0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  // CHECK-NEXT: return %1 : tensor<16x8xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x8xf32>
  %2 = sdy.all_reduce {"r"} %0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_uses_cases_with_different_slicing_axes
func.func @reduce_scatter_fusion_uses_cases_with_different_slicing_axes(%arg0 : tensor<16x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<16x16xf32> {
  // CHECK-NEXT:%0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x16xf32>
  // CHECK-NEXT: %2 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x16xf32>
  // CHECK-NEXT: %3 = sdy.all_slice [{"x", "r"}, {"y", "q"}] %0 out_sharding=<@mesh2, [{"x", "r"}, {"y", "q"}]> : tensor<16x16xf32>
  // CHECK-NEXT: return %3 : tensor<16x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<16x16xf32>
  %1 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x16xf32>
  %2 = sdy.all_slice [{"x", "z"}, {"y", "p"}] %0 out_sharding=<@mesh2, [{"x", "z"}, {"y", "p"}]> : tensor<16x16xf32>
  %3 = sdy.all_slice [{"x", "r"}, {"y", "q"}] %0 out_sharding=<@mesh2, [{"x", "r"}, {"y", "q"}]> : tensor<16x16xf32>
  return %3 : tensor<16x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_reduction_axes_not_matched1
func.func @reduce_scatter_fusion_reduction_axes_not_matched1(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> tensor<16x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{}, {"y"}] %0 out_sharding=<@mesh, [{}, {"y"}]> : tensor<16x8xf32>
  // CHECK-NEXT: return %1 : tensor<16x8xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x8xf32>
  %1 = sdy.all_slice [{}, {"y"}] %0 out_sharding=<@mesh, [{}, {"y"}]> : tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_reduction_axes_not_matched2
func.func @reduce_scatter_fusion_reduction_axes_not_matched2(%arg0 : tensor<64x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"r"}, {}]>}) -> tensor<64x16xf32> {
  // CHECK-NEXT: %0 = sdy.all_reduce {"x", "y", "z"} %arg0 out_sharding=<@mesh2, [{"r"}, {}]> : tensor<64x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"y", "p", "z"}, {"x", "q"}] %0 out_sharding=<@mesh2, [{"r", "y", "p", "z"}, {"x", "q"}]> : tensor<64x16xf32>
  // CHECK-NEXT: return %1 : tensor<64x16xf32>
  %0 = sdy.all_reduce {"x", "y", "z"} %arg0 out_sharding=<@mesh2, [{"r"}, {}]> : tensor<64x16xf32>
  %1 = sdy.all_slice [{"y", "p", "z"}, {"x", "q"}] %0 out_sharding=<@mesh2, [{"r", "y", "p", "z"}, {"x", "q"}]> : tensor<64x16xf32>
  return %1 : tensor<64x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_no_subaxis_prefix_match
func.func @reduce_scatter_fusion_no_subaxis_prefix_match(%arg0 : tensor<64x16xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}]>}) -> tensor<64x16xf32> {
  // CHECK-NEXT: %0 = sdy.all_reduce {"x", "y", "r":(1)2} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<64x16xf32>
  // CHECK-NEXT: %1 = sdy.all_slice [{"r", "x", "z"}, {"y", "q"}] %0 out_sharding=<@mesh2, [{"r", "x", "z"}, {"y", "q"}]> : tensor<64x16xf32>
  // CHECK-NEXT: return %1 : tensor<64x16xf32>
  %0 = sdy.all_reduce {"x", "y", "r":(1)2} %arg0 out_sharding=<@mesh2, [{}, {}]> : tensor<64x16xf32>
  %1 = sdy.all_slice [{"r", "x", "z"}, {"y", "q"}] %0 out_sharding=<@mesh2, [{"r", "x", "z"}, {"y", "q"}]> : tensor<64x16xf32>
  return %1 : tensor<64x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_different_mesh_device_ids
func.func @reduce_scatter_fusion_different_mesh_device_ids(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}], unreduced={"x", "y"}>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"x", "y"}, {}] %[[AR]] out_sharding=<@mesh_non_iota, [{"x", "y"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<16x2xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<@mesh_non_iota, [{"x", "y"}, {}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_different_mesh_device_ids_residual_slice
func.func @reduce_scatter_fusion_different_mesh_device_ids_residual_slice(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"x", "y"}, {}] %[[AR]] out_sharding=<@mesh_non_iota, [{"x", "y"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<16x2xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<@mesh_non_iota, [{"x", "y"}, {}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_inlined_equal_mesh
func.func @reduce_scatter_fusion_inlined_equal_mesh(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}], unreduced={"x", "y"}>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter [{"x", "y"}, {}] %arg0 out_sharding=<@mesh, [{"x", "y"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[RS]] : tensor<16x2xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<mesh<["x"=2, "y"=2]>, [{"x", "y"}, {}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_to_all_no_use
func.func @all_to_all_no_use(%arg0 : tensor<64x16xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<64x16xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->1] %arg0 out_sharding=<@mesh, [{}, {"x"}]> : tensor<64x16xf32>
  // CHECK-NEXT: return %0 : tensor<64x16xf32>
  %0 = sdy.all_to_all [{"x"}: 0->1] %arg0 out_sharding=<@mesh, [{}, {"x"}]> : tensor<64x16xf32>
  %1 = sdy.all_to_all [{"x"}: 0->1] %arg0 out_sharding=<@mesh, [{}, {"x"}]> : tensor<64x16xf32>
  return %1 : tensor<64x16xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_two_ops
func.func @all_to_all_fusion_two_ops(%arg0 : tensor<64x16x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>}) -> tensor<64x16x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->2, {"y"}: 1->3] %arg0 out_sharding=<@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: return %0 : tensor<64x16x8x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->2] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  %1 = sdy.all_to_all [{"y"}: 1->3] %0 out_sharding=<@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<64x16x8x8xf32>
  return %1 : tensor<64x16x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_two_ops_need_sorting
func.func @all_to_all_fusion_two_ops_need_sorting(%arg0 : tensor<64x16x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>}) -> tensor<64x16x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->2, {"y"}: 1->3] %arg0 out_sharding=<@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: return %0 : tensor<64x16x8x8xf32>
  %0 = sdy.all_to_all [{"y"}: 1->3] %arg0 out_sharding=<@mesh, [{"x"}, {}, {}, {"y"}]> : tensor<64x16x8x8xf32>
  %1 = sdy.all_to_all [{"x"}: 0->2] %0 out_sharding=<@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<64x16x8x8xf32>
  return %1 : tensor<64x16x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_chained_ops
func.func @all_to_all_fusion_chained_ops(%arg0 : tensor<64x16x8x8x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"x"}, {"y"}, {"z"}, {}, {}, {}]>}) -> tensor<64x16x8x8x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->3, {"y"}: 1->4, {"z"}: 2->5] %arg0 out_sharding=<@mesh2, [{}, {}, {}, {"x"}, {"y"}, {"z"}]> : tensor<64x16x8x8x8x8xf32>
  // CHECK-NEXT: return %0 : tensor<64x16x8x8x8x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->3] %arg0 out_sharding=<@mesh2, [{}, {"y"}, {"z"}, {"x"}, {}, {}]> : tensor<64x16x8x8x8x8xf32>
  %1 = sdy.all_to_all [{"y"}: 1->4] %0 out_sharding=<@mesh2, [{}, {}, {"z"}, {"x"}, {"y"}, {}]> : tensor<64x16x8x8x8x8xf32>
  %2 = sdy.all_to_all [{"z"}: 2->5] %1 out_sharding=<@mesh2, [{}, {}, {}, {"x"}, {"y"}, {"z"}]> : tensor<64x16x8x8x8x8xf32>
  return %2 : tensor<64x16x8x8x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_ignore_no_use
func.func @all_to_all_fusion_ignore_no_use(%arg0 : tensor<64x16x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>}) -> tensor<64x16x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->2, {"y"}: 1->3] %arg0 out_sharding=<@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: return %0 : tensor<64x16x8x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->2] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  %1 = sdy.all_to_all [{"y"}: 1->0] %0 out_sharding=<@mesh, [{"y"}, {}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  %2 = sdy.all_to_all [{"y"}: 1->3] %0 out_sharding=<@mesh, [{}, {}, {"x"}, {"y"}]> : tensor<64x16x8x8xf32>
  return %2 : tensor<64x16x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_multiple_params
func.func @all_to_all_fusion_multiple_params(%arg0 : tensor<64x16x8x8x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"x"}, {"y"}, {"z"}, {}, {}, {}]>}) -> tensor<64x16x8x8x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->3, {"y"}: 1->4, {"z"}: 2->5] %arg0 out_sharding=<@mesh2, [{}, {}, {}, {"x"}, {"y"}, {"z"}]> : tensor<64x16x8x8x8x8xf32>
  // CHECK-NEXT: return %0 : tensor<64x16x8x8x8x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->3, {"z"}: 2->5] %arg0 out_sharding=<@mesh2, [{}, {"y"}, {}, {"x"}, {}, {"z"}]> : tensor<64x16x8x8x8x8xf32>
  %1 = sdy.all_to_all [{"y"}: 1->4] %0 out_sharding=<@mesh2, [{}, {}, {}, {"x"}, {"y"}, {"z"}]> : tensor<64x16x8x8x8x8xf32>
  return %1 : tensor<64x16x8x8x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_multiple_axes
func.func @all_to_all_fusion_multiple_axes(%arg0 : tensor<64x16x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"x", "y"}, {"z"}, {}, {}]>}) -> tensor<64x16x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x", "y"}: 0->3, {"z"}: 1->2] %arg0 out_sharding=<@mesh2, [{}, {}, {"z"}, {"x", "y"}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: return %0 : tensor<64x16x8x8xf32>
  %0 = sdy.all_to_all [{"x", "y"}: 0->3] %arg0 out_sharding=<@mesh2, [{}, {"z"}, {}, {"x", "y"}]> : tensor<64x16x8x8xf32>
  %1 = sdy.all_to_all [{"z"}: 1->2] %0 out_sharding=<@mesh2, [{}, {}, {"z"}, {"x", "y"}]> : tensor<64x16x8x8xf32>
  return %1 : tensor<64x16x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_src_overlaps_tgt
func.func @all_to_all_fusion_src_overlaps_tgt(%arg0 : tensor<64x16x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>}) -> tensor<64x16x8x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->2] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: %1 = sdy.all_to_all [{"y"}: 1->0] %0 out_sharding=<@mesh, [{"y"}, {}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: return %1 : tensor<64x16x8x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->2] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  %1 = sdy.all_to_all [{"y"}: 1->0] %0 out_sharding=<@mesh, [{"y"}, {}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  return %1 : tensor<64x16x8x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_tgt_overlaps_src
func.func @all_to_all_fusion_tgt_overlaps_src(%arg0 : tensor<64x16x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>}) -> tensor<64x16x8xf32> {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->1] %arg0 out_sharding=<@mesh, [{}, {"y", "x"}, {}]> : tensor<64x16x8xf32>
  // CHECK-NEXT: %1 = sdy.all_to_all [{"y", "x"}: 1->2] %0 out_sharding=<@mesh, [{}, {}, {"y", "x"}]> : tensor<64x16x8xf32>
  // CHECK-NEXT: return %1 : tensor<64x16x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->1] %arg0 out_sharding=<@mesh, [{}, {"y", "x"}, {}]> : tensor<64x16x8xf32>
  %1 = sdy.all_to_all [{"y", "x"}: 1->2] %0 out_sharding=<@mesh, [{}, {}, {"y", "x"}]> : tensor<64x16x8xf32>
  return %1 : tensor<64x16x8xf32>
}

// CHECK-LABEL: func @all_to_all_fusion_multiple_uses
func.func @all_to_all_fusion_multiple_uses(%arg0 : tensor<64x16x8x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>}) -> (tensor<64x16x8x8xf32>, tensor<64x16x8x8xf32>) {
  // CHECK-NEXT: %0 = sdy.all_to_all [{"x"}: 0->2] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: %1 = sdy.all_to_all [{"y"}: 1->0] %0 out_sharding=<@mesh, [{"y"}, {}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: %2 = sdy.all_to_all [{"x"}: 2->0] %0 out_sharding=<@mesh, [{"x"}, {"y"}, {}, {}]> : tensor<64x16x8x8xf32>
  // CHECK-NEXT: return %1, %2 : tensor<64x16x8x8xf32>, tensor<64x16x8x8xf32>
  %0 = sdy.all_to_all [{"x"}: 0->2] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  %1 = sdy.all_to_all [{"y"}: 1->0] %0 out_sharding=<@mesh, [{"y"}, {}, {"x"}, {}]> : tensor<64x16x8x8xf32>
  %2 = sdy.all_to_all [{"x"}: 2->0] %0 out_sharding=<@mesh, [{"x"}, {"y"}, {}, {}]> : tensor<64x16x8x8xf32>
  return %1, %2 : tensor<64x16x8x8xf32>, tensor<64x16x8x8xf32>
}

// CHECK-LABEL: func @null_reduce_scatter
func.func @null_reduce_scatter(%arg0 : tensor<16x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<16x8xf32> {
  // CHECK-NEXT: return %arg0 : tensor<16x8xf32>
  %0 = sdy.reduce_scatter [{}, {}] %arg0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

// CHECK-LABEL: func @all_reduce_all_slice_fusion_max
func.func @all_reduce_all_slice_fusion_max(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {}], unreduced=max{"x"}>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter max [{"x"}, {}] %arg0 out_sharding=<@mesh, [{"y", "x"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[RS]]
  %0 = sdy.all_reduce max {"x"} %arg0 out_sharding=<@mesh, [{"y"}, {}], replicated={"x"}> :  tensor<16x2xf32>
  %1 = sdy.all_slice [{"x"}, {}] %0 out_sharding=<@mesh, [{"y", "x"}, {}]> :  tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_reduce_all_slice_fusion_min
func.func @all_reduce_all_slice_fusion_min(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y"}, {}], unreduced=min{"x"}>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter min [{"x"}, {}] %arg0 out_sharding=<@mesh, [{"y", "x"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[RS]]
  %0 = sdy.all_reduce min {"x"} %arg0 out_sharding=<@mesh, [{"y"}, {}], replicated={"x"}> :  tensor<16x2xf32>
  %1 = sdy.all_slice [{"x"}, {}] %0 out_sharding=<@mesh, [{"y", "x"}, {}]> :  tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_gather_of_broadcast_in_dim_new_dim
func.func @all_gather_of_broadcast_in_dim_new_dim(%arg0 : tensor<4xf32>) -> tensor<3x4xf32> {
  // CHECK-NEXT: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  // CHECK-NEXT: return %[[BCAST]] : tensor<3x4xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<3x4xf32>
  return %1 : tensor<3x4xf32>
}

// CHECK-LABEL: func @all_gather_of_broadcast_in_dim_old_dim_not_folded
func.func @all_gather_of_broadcast_in_dim_old_dim_not_folded(%arg0 : tensor<4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}]>}) -> tensor<3x4xf32> {
  // CHECK-NEXT: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{}, {"x"}] %[[BCAST]] out_sharding=<@mesh, [{}, {}]> : tensor<3x4xf32>
  // CHECK-NEXT: return %[[AG]] : tensor<3x4xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  %1 = sdy.all_gather [{}, {"x"}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<3x4xf32>
  return %1 : tensor<3x4xf32>
}

// CHECK-LABEL: func @all_gather_of_broadcast_in_dim_partial_gather
func.func @all_gather_of_broadcast_in_dim_partial_gather(%arg0 : tensor<4xf32>) -> tensor<3x4xf32> {
  // CHECK-NEXT: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  // CHECK-NEXT: return %[[BCAST]] : tensor<3x4xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", "y"}, {}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  %1 = sdy.all_gather [{"y"}, {}] %0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<3x4xf32>
  return %1 : tensor<3x4xf32>
}

// CHECK-LABEL: func @all_gather_of_broadcast_in_dim_sharded_operand
func.func @all_gather_of_broadcast_in_dim_sharded_operand(%arg0 : tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) -> tensor<3x4xf32> {
  // CHECK-NEXT: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  // CHECK-NEXT: return %[[BCAST]] : tensor<3x4xf32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<3x4xf32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {"y"}]> : tensor<3x4xf32>
  return %1 : tensor<3x4xf32>
}

// CHECK-LABEL: func @all_to_all_of_iota
func.func @all_to_all_of_iota() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xi32>
  // CHECK-NEXT: return %[[IOTA]] : tensor<8x8xi32>
  %0 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : tensor<8x8xi32>
  %1 = sdy.all_to_all [{"x"}: 1->0] %0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_iota
func.func @all_gather_of_iota() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<8x8xi32>
  // CHECK-NEXT: return %[[IOTA]] : tensor<8x8xi32>
  %0 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xi32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_slice_of_iota
func.func @all_slice_of_iota() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xi32>
  // CHECK-NEXT: return %[[IOTA]] : tensor<8x8xi32>
  %0 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<8x8xi32>
  %1 = sdy.all_slice [{"x"}, {}] %0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @collective_permute_of_iota
func.func @collective_permute_of_iota() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_non_iota, [{"x"}, {}]>]>} : tensor<8x8xi32>
  // CHECK-NEXT: return %[[IOTA]] : tensor<8x8xi32>
  %0 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xi32>
  %1 = sdy.collective_permute %0 out_sharding=<@mesh_non_iota, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_iota_multiple_uses_not_folded
func.func @all_gather_of_iota_multiple_uses_not_folded() -> (tensor<8x8xi32>, tensor<8x8xi32>) {
  // CHECK: %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}, {}] %[[IOTA]] out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[IOTA]], %[[AG]] : tensor<8x8xi32>, tensor<8x8xi32>
  %0 = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : tensor<8x8xi32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  return %0, %1 : tensor<8x8xi32>, tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_constant
func.func @all_gather_of_constant() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[CST]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_slice_of_constant
func.func @all_slice_of_constant() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[CST]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_slice [{"x"}, {}] %0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_slice_of_unannotated_constant
func.func @all_slice_of_unannotated_constant() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[CST]] : tensor<8x8xi32>
  %0 = sdy.constant dense<1> : tensor<8x8xi32>
  %1 = sdy.all_slice [{"x"}, {}] %0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_to_all_of_constant
func.func @all_to_all_of_constant() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[CST]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_to_all [{"x"}: 1->0] %0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @collective_permute_of_constant
func.func @collective_permute_of_constant() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_non_iota, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[CST]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.collective_permute %0 out_sharding=<@mesh_non_iota, [{"x"}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_constant_multiple_uses_not_folded
func.func @all_gather_of_constant_multiple_uses_not_folded() -> (tensor<8x8xi32>, tensor<8x8xi32>) {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}, {}] %[[CST]] out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[CST]], %[[AG]] : tensor<8x8xi32>, tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  return %0, %1 : tensor<8x8xi32>, tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_constant_cross_region_not_folded
func.func @all_gather_of_constant_cross_region_not_folded(%pred: tensor<i1>, %arg1: tensor<8x8xi32>) -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: %[[IF:.*]] = "stablehlo.if"(%arg0) ({
  // CHECK-NEXT:   %[[AG:.*]] = sdy.all_gather [{"x"}, {}] %[[CST]] out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  // CHECK-NEXT:   stablehlo.return %[[AG]] : tensor<8x8xi32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return %arg1 : tensor<8x8xi32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x8xi32>
  // CHECK-NEXT: return %[[IF]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = "stablehlo.if"(%pred) ({
    %2 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
    stablehlo.return %2 : tensor<8x8xi32>
  }, {
    stablehlo.return %arg1 : tensor<8x8xi32>
  }) : (tensor<i1>) -> tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_stablehlo_constant_not_folded
func.func @all_gather_of_stablehlo_constant_not_folded() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}, {}] %[[CST]] out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[AG]] : tensor<8x8xi32>
  %0 = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_gather_of_constant_unreduced_input_not_folded
func.func @all_gather_of_constant_unreduced_input_not_folded() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x"}, {}] %[[CST]] out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[AG]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh, [{}, {}]> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_slice_of_constant_unreduced_output_not_folded
func.func @all_slice_of_constant_unreduced_output_not_folded() -> tensor<8x8xi32> {
  // CHECK-NEXT: %[[CST:.*]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} dense<1> : tensor<8x8xi32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"x"}, {}] %[[CST]] out_sharding=<@mesh, [{"x"}, {}], unreduced={"y"}> : tensor<8x8xi32>
  // CHECK-NEXT: return %[[AS]] : tensor<8x8xi32>
  %0 = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} dense<1> : tensor<8x8xi32>
  %1 = sdy.all_slice [{"x"}, {}] %0 out_sharding=<@mesh, [{"x"}, {}], unreduced={"y"}> : tensor<8x8xi32>
  return %1 : tensor<8x8xi32>
}

// CHECK-LABEL: func @all_slice_of_all_gather_different_mesh_device_ids
func.func @all_slice_of_all_gather_different_mesh_device_ids(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x", "y"}, {}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x", "y"}, {}] %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"x", "y"}, {}] %[[AG]] out_sharding=<@mesh_non_iota, [{"x", "y"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<16x2xf32>
  %0 = sdy.all_gather [{"x", "y"}, {}] %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<@mesh_non_iota, [{"x", "y"}, {}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_slice_of_all_gather_inlined_meshes_different_device_ids
func.func @all_slice_of_all_gather_inlined_meshes_different_device_ids(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<mesh<["x"=2, "y"=2]>, [{"x", "y"}, {}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %[[AG:.*]] = sdy.all_gather [{"x", "y"}, {}] %arg0 out_sharding=<mesh<["x"=2, "y"=2]>, [{}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"x", "y"}, {}] %[[AG]] out_sharding=<mesh<["x"=2, "y"=2], device_ids=[1, 0, 3, 2]>, [{"x", "y"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<16x2xf32>
  %0 = sdy.all_gather [{"x", "y"}, {}] %arg0 out_sharding=<mesh<["x"=2, "y"=2]>, [{}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{"x", "y"}, {}] %0 out_sharding=<mesh<["x"=2, "y"=2], device_ids=[1, 0, 3, 2]>, [{"x", "y"}, {}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @all_slice_of_all_gather_open_dim_sharding
func.func @all_slice_of_all_gather_open_dim_sharding(%arg0 : tensor<16x2xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"y", ?}, {"x"}]>}) -> tensor<16x2xf32> {
  // CHECK-NEXT: %0 = sdy.all_gather [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {}]> : tensor<16x2xf32>
  // CHECK-NEXT: return %arg0 : tensor<16x2xf32>
  %0 = sdy.all_gather [{}, {"x"}] %arg0 out_sharding=<@mesh, [{"y"}, {}]> : tensor<16x2xf32>
  %1 = sdy.all_slice [{}, {"x"}] %0 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose
func.func @reduce_scatter_fusion_across_transpose(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> tensor<4x16xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter [{"x"}, {"y"}] %arg0 out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([j, i]) {i=16, j=4}>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[T]] : tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([j, i]) {i=16, j=4}>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  return %2 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_omitted_sharding
func.func @reduce_scatter_fusion_across_transpose_omitted_sharding(%arg0 : tensor<16x4x8xf32>) -> tensor<16x8x4xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter [{}, {"y"}, {"x"}] %arg0 out_sharding=<@mesh, [{}, {"y"}, {"x"}]> : tensor<16x4x8xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS]], dims = [0, 2, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}, {"y"}]>]>} : (tensor<16x4x8xf32>) -> tensor<16x8x4xf32>
  // CHECK-NEXT: return %[[T]] : tensor<16x8x4xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}, {}]> : tensor<16x4x8xf32>
  %1 = stablehlo.transpose %0, dims = [0, 2, 1] : (tensor<16x4x8xf32>) -> tensor<16x8x4xf32>
  %2 = sdy.all_slice [{}, {"x"}, {"y"}] %1 out_sharding=<@mesh, [{}, {"x"}, {"y"}]> : tensor<16x8x4xf32>
  return %2 : tensor<16x8x4xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_chain_with_residual
func.func @reduce_scatter_fusion_across_transpose_chain_with_residual(%arg0 : tensor<16x32x64xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{"q":(1)2}, {}, {"x"}]>}) -> tensor<32x16x64xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter [{"q":(2)2}, {"y"}, {}] %arg0 out_sharding=<@mesh2, [{"q":(1)4}, {"y"}, {"x"}]> : tensor<16x32x64xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"q":(4)2, "z"}, {"p"}, {}] %[[RS]] out_sharding=<@mesh2, [{"q", "z"}, {"y", "p"}, {"x"}]> : tensor<16x32x64xf32>
  // CHECK-NEXT: %[[T0:.*]] = stablehlo.transpose %[[AS]], dims = [1, 2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"y", "p"}, {"x"}, {"q", "z"}]>]>} : (tensor<16x32x64xf32>) -> tensor<32x64x16xf32>
  // CHECK-NEXT: %[[T1:.*]] = stablehlo.transpose %[[T0]], dims = [0, 2, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"y", "p"}, {"q", "z"}, {"x"}]>]>} : (tensor<32x64x16xf32>) -> tensor<32x16x64xf32>
  // CHECK-NEXT: return %[[T1]] : tensor<32x16x64xf32>
  %0 = sdy.all_reduce {"y", "q":(2)2} %arg0 out_sharding=<@mesh2, [{"q":(1)2}, {}, {"x"}]> : tensor<16x32x64xf32>
  %1 = stablehlo.transpose %0, dims = [1, 2, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"x"}, {"q":(1)2}]>]>} : (tensor<16x32x64xf32>) -> tensor<32x64x16xf32>
  %2 = stablehlo.transpose %1, dims = [0, 2, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"q":(1)2}, {"x"}]>]>} : (tensor<32x64x16xf32>) -> tensor<32x16x64xf32>
  %3 = sdy.all_slice [{"y", "p"}, {"q":(2)4, "z"}, {}] %2 out_sharding=<@mesh2, [{"y", "p"}, {"q", "z"}, {"x"}]> : tensor<32x16x64xf32>
  return %3 : tensor<32x16x64xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_multiple_all_slice_users
func.func @reduce_scatter_fusion_across_transpose_multiple_all_slice_users(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<4x16xf32>, tensor<4x16xf32>) {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter [{"x"}, {"y"}] %arg0 out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[T]], %[[T]] : tensor<4x16xf32>, tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  %3 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  return %2, %3 : tensor<4x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_open_dim_and_replicated_axes
func.func @reduce_scatter_fusion_across_transpose_open_dim_and_replicated_axes(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh2, [{}, {}], replicated={"p"}>}) -> tensor<4x16xf32> {
  // CHECK-NEXT: %[[RS:.*]] = sdy.reduce_scatter [{"x"}, {"y"}] %arg0 out_sharding=<@mesh2, [{"x"}, {"y"}], replicated={"p"}> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[RS]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"y"}, {"x"}], replicated={"p"}>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: return %[[T]] : tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh2, [{}, {}], replicated={"p"}> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{?}, {?}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh2, [{"y"}, {"x"}], replicated={"p"}> : tensor<4x16xf32>
  return %2 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_all_reduce_multiple_uses
func.func @reduce_scatter_fusion_across_transpose_all_reduce_multiple_uses(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<4x16xf32>, tensor<16x4xf32>) {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"y"}, {"x"}] %[[T]] out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %[[AS]], %[[AR]] : tensor<4x16xf32>, tensor<16x4xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  return %2, %0 : tensor<4x16xf32>, tensor<16x4xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_intermediate_multiple_uses
func.func @reduce_scatter_fusion_across_transpose_intermediate_multiple_uses(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<16x4xf32>, tensor<4x16xf32>) {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T0:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[T1:.*]] = stablehlo.transpose %[[T0]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x16xf32>) -> tensor<16x4xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"x"}, {"y"}] %[[T1]] out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<16x4xf32>
  // CHECK-NEXT: return %[[AS]], %[[T0]] : tensor<16x4xf32>, tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<4x16xf32>) -> tensor<16x4xf32>
  %3 = sdy.all_slice [{"x"}, {"y"}] %2 out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<16x4xf32>
  return %3, %1 : tensor<16x4xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_non_slice_user
func.func @reduce_scatter_fusion_across_transpose_non_slice_user(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<4x16xf32>, tensor<4x16xf32>) {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"y"}, {"x"}] %[[T]] out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %[[AS]], %[[T]] : tensor<4x16xf32>, tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  return %2, %1 : tensor<4x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_different_slice_axes
func.func @reduce_scatter_fusion_across_transpose_different_slice_axes(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<4x16xf32>, tensor<4x16xf32>) {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[AS0:.*]] = sdy.all_slice [{"y"}, {"x"}] %[[T]] out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: %[[AS1:.*]] = sdy.all_slice [{"x"}, {"y"}] %[[T]] out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %[[AS0]], %[[AS1]] : tensor<4x16xf32>, tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  %3 = sdy.all_slice [{"x"}, {"y"}] %1 out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<4x16xf32>
  return %2, %3 : tensor<4x16xf32>, tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_alters_sharding
func.func @reduce_scatter_fusion_across_transpose_alters_sharding(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x16xf32> {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{}, {"y"}] %[[T]] out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<4x16xf32>
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{}, {"y"}] %1 out_sharding=<@mesh, [{"x"}, {"y"}]> : tensor<4x16xf32>
  return %2 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_drops_non_replicated_sharding
func.func @reduce_scatter_fusion_across_transpose_drops_non_replicated_sharding(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<4x16xf32> {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"y"}, {}] %[[T]] out_sharding=<@mesh, [{"y"}, {}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<4x16xf32>
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh, [{"x"}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {}] %1 out_sharding=<@mesh, [{"y"}, {}]> : tensor<4x16xf32>
  return %2 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_different_mesh
func.func @reduce_scatter_fusion_across_transpose_different_mesh(%arg0 : tensor<16x4xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> tensor<4x16xf32> {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_non_iota, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{"y"}, {"x"}] %[[T]] out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<4x16xf32>
  %0 = sdy.all_reduce {"x", "y"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<16x4xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_non_iota, [{}, {}]>]>} : (tensor<16x4xf32>) -> tensor<4x16xf32>
  %2 = sdy.all_slice [{"y"}, {"x"}] %1 out_sharding=<@mesh, [{"y"}, {"x"}]> : tensor<4x16xf32>
  return %2 : tensor<4x16xf32>
}

// CHECK-LABEL: func @reduce_scatter_fusion_across_transpose_residual_padding_mismatch
func.func @reduce_scatter_fusion_across_transpose_residual_padding_mismatch(%arg0 : tensor<6x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {}]>}) -> tensor<8x6xf32> {
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<6x8xf32>
  // CHECK-NEXT: %[[T:.*]] = stablehlo.transpose %[[AR]], dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x8xf32>) -> tensor<8x6xf32>
  // CHECK-NEXT: %[[AS:.*]] = sdy.all_slice [{}, {"x", "y"}] %[[T]] out_sharding=<@mesh, [{}, {"x", "y"}]> : tensor<8x6xf32>
  // CHECK-NEXT: return %[[AS]] : tensor<8x6xf32>
  %0 = sdy.all_reduce {"x"} %arg0 out_sharding=<@mesh, [{}, {}]> : tensor<6x8xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<6x8xf32>) -> tensor<8x6xf32>
  %2 = sdy.all_slice [{}, {"x", "y"}] %1 out_sharding=<@mesh, [{}, {"x", "y"}]> : tensor<8x6xf32>
  return %2 : tensor<8x6xf32>
}
