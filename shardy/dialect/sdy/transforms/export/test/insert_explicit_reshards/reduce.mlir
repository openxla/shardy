// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=true mark-partial-result-with-unreduced-axes=true' | FileCheck %s --check-prefixes=CHECK,UNREDUCED,UNREDUCED-SDY
// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=true mark-partial-result-with-unreduced-axes=true shardy-generates-device-code=false' | FileCheck %s --check-prefixes=CHECK,UNREDUCED,UNREDUCED-GSPMD
// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=true mark-partial-result-with-unreduced-axes=false' | FileCheck %s --check-prefixes=CHECK,NOUNREDUCED

sdy.mesh @mesh = <["x"=4, "y"=2]>
sdy.mesh @mesh_xyz = <["x"=4, "y"=2, "z"=2]>

// CHECK-LABEL: func @reduce_single_result_reduction_dim_not_sharded
func.func @reduce_single_result_reduction_dim_not_sharded(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}) -> tensor<2x13xf32> {
  // CHECK:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<2x13xf32>
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[REDUCE]] <@mesh, [{}, {}]> : tensor<2x13xf32>
  // CHECK-NEXT: return %[[RESHARD]] : tensor<2x13xf32>
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [1] : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<2x13xf32>
  return %1 : tensor<2x13xf32>
}

// CHECK-LABEL: func @reduce_single_result_reduction_dim_sharded
func.func @reduce_single_result_reduction_dim_sharded(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>}) -> tensor<2x13xf32> {
  // UNREDUCED:        %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x"}>]>}
  // NOUNREDUCED:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [1]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[REDUCE]] out_sharding=<@mesh, [{}, {}]>
  // CHECK-NEXT: return %[[ALL_REDUCE]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [1] : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<2x13xf32>
  return %1 : tensor<2x13xf32>
}

// CHECK-LABEL: func @reduce_single_result_multiple_reduction_dims_sharded
func.func @reduce_single_result_multiple_reduction_dims_sharded(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}, {}]>}) -> tensor<13xf32> {
  // UNREDUCED:        %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}], unreduced={"x", "y"}>]>}
  // NOUNREDUCED:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh, [{}]>
  // CHECK-NEXT: return %[[ALL_REDUCE]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<13xf32>
  return %1 : tensor<13xf32>
}

// CHECK-LABEL: func @reduce_single_result_multiple_reduction_dims_sharded_sub_axis
func.func @reduce_single_result_multiple_reduction_dims_sharded_sub_axis(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(2)2}, {"y", "x":(1)2}, {}]>}) -> tensor<13xf32> {
  // UNREDUCED:        %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}], unreduced={"x", "y"}>]>}
  // NOUNREDUCED:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh, [{}]>
  // CHECK-NEXT: return %[[ALL_REDUCE]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<13xf32>
  return %1 : tensor<13xf32>
}

// CHECK-LABEL: func @reduce_min_sharded
func.func @reduce_min_sharded(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>}) -> tensor<2x13xf32> {
  // UNREDUCED:        %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.minimum across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced=min{"x"}>]>}
  // NOUNREDUCED:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.minimum across dimensions = [1]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce min {"x"} %[[REDUCE]] out_sharding=<@mesh, [{}, {}]>
  // CHECK-NEXT: return %[[ALL_REDUCE]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.minimum across dimensions = [1] : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<2x13xf32>
  return %1 : tensor<2x13xf32>
}

// CHECK-LABEL: func @reduce_max_sharded
func.func @reduce_max_sharded(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>}) -> tensor<2x13xf32> {
  // UNREDUCED:        %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced=max{"x"}>]>}
  // NOUNREDUCED:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [1]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce max {"x"} %[[REDUCE]] out_sharding=<@mesh, [{}, {}]>
  // CHECK-NEXT: return %[[ALL_REDUCE]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.maximum across dimensions = [1] : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<2x13xf32>
  return %1 : tensor<2x13xf32>
}

// CHECK-LABEL: func @reduce_custom_combiner_without_unreduced
func.func @reduce_custom_combiner_without_unreduced(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>}) -> tensor<2x13xf32> {
  // CHECK:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.multiply across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // CHECK-NOT:  unreduced
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: return %[[REDUCE]]
  %0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %1 = "stablehlo.reduce"(%arg0, %0) <{dimensions = array<i64: 1>}> ({
  ^bb0(%arg1: tensor<f32>, %arg2: tensor<f32>):
    %2 = stablehlo.multiply %arg1, %arg2 : tensor<f32>
    stablehlo.return %2 : tensor<f32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  : (tensor<2x64x13xf32>, tensor<f32>) -> tensor<2x13xf32>
  return %1 : tensor<2x13xf32>
}

// CHECK-LABEL: func @reduce_boolean_and_without_unreduced
func.func @reduce_boolean_and_without_unreduced(%arg0: tensor<2x64xi1> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<2xi1> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
  // CHECK:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %c) applies stablehlo.and across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}
  // CHECK-NOT:  unreduced
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: %[[RESHARD:.*]] = sdy.reshard %[[REDUCE]] <@mesh, [{"x"}]>
  // CHECK-NEXT: return %[[RESHARD]]
  %0 = stablehlo.constant dense<true> : tensor<i1>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.and across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2x64xi1>, tensor<i1>) -> tensor<2xi1>
  return %1 : tensor<2xi1>
}

// CHECK-LABEL: func @reduce_log_sum_exp_ending_in_add_without_unreduced
func.func @reduce_log_sum_exp_ending_in_add_without_unreduced(%arg0: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> tensor<2xf32> {
  // CHECK:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}
  // CHECK-NOT:  unreduced
  // CHECK-NOT:  sdy.all_reduce
  // CHECK:      return %[[REDUCE]]
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %0 = stablehlo.reduce(%arg0 init: %neg_inf) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<2x64xf32>, tensor<f32>) -> tensor<2xf32>
      reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {
        %mx = stablehlo.maximum %lhs, %rhs : tensor<f32>
        %mn = stablehlo.minimum %lhs, %rhs : tensor<f32>
        %diff = stablehlo.subtract %mn, %mx : tensor<f32>
        %exp = stablehlo.exponential %diff : tensor<f32>
        %log1p = stablehlo.log_plus_one %exp : tensor<f32>
        %res = stablehlo.add %mx, %log1p : tensor<f32>
        stablehlo.return %res : tensor<f32>
      }
  return %0 : tensor<2xf32>
}

// CHECK-LABEL: func @reduce_multiple_results
func.func @reduce_multiple_results(%arg0: tensor<2x64x13xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}, %arg1: tensor<2x64x13xi32>)
    -> (tensor<64xf32>, tensor<64xi32>) {
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.constant dense<0> : tensor<i32>
  // CHECK:            %[[RESHARD:.*]] = sdy.reshard %arg1 <@mesh, [{"x"}, {}, {}]> : tensor<2x64x13xi32>
  // UNREDUCED-NEXT:   %[[REDUCE:.*]]:2 = stablehlo.reduce(%arg0 init: %{{.*}}), (%[[RESHARD]] init: %{{.*}}) across dimensions = [0, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}], unreduced={"x"}>, <@mesh, [{?}], unreduced={"x"}>]>}
  // NOUNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%arg0 init: %{{.*}}), (%[[RESHARD]] init: %{{.*}}) across dimensions = [0, 2]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK:            %[[ALL_REDUCE1:.*]] = sdy.all_reduce {"x"} %[[REDUCE]]#0 out_sharding=<@mesh, [{}]> : tensor<64xf32>
  // UNREDUCED-NEXT:   %[[ALL_REDUCE2:.*]] = sdy.all_reduce {"x"} %[[REDUCE]]#1 out_sharding=<@mesh, [{?}]> : tensor<64xi32>
  // NOUNREDUCED-NEXT: %[[ALL_REDUCE2:.*]] = sdy.all_reduce {"x"} %[[REDUCE]]#1 out_sharding=<@mesh, [{}]> : tensor<64xi32>
  // CHECK-NEXT:       return %[[ALL_REDUCE1]], %[[ALL_REDUCE2]] : tensor<64xf32>, tensor<64xi32>
  %2:2 = stablehlo.reduce(%arg0 init: %0), (%arg1 init: %1) across dimensions = [0, 2] :
    (tensor<2x64x13xf32>, tensor<2x64x13xi32>, tensor<f32>, tensor<i32>) -> (tensor<64xf32>, tensor<64xi32>)
    reducer(%arg2: tensor<f32>, %arg4: tensor<f32>) (%arg3: tensor<i32>, %arg5: tensor<i32>)  {
      %3 = stablehlo.add %arg2, %arg4 : tensor<f32>
      %4 = stablehlo.add %arg3, %arg5 : tensor<i32>
      stablehlo.return %3, %4 : tensor<f32>, tensor<i32>
    }
  return %2#0, %2#1 : tensor<64xf32>, tensor<64xi32>
}

// CHECK-LABEL: func @reduce_scalar_result_multiple_reduction_dims_sharded
func.func @reduce_scalar_result_multiple_reduction_dims_sharded(%arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"y"}, {"x"}]>}) -> tensor<f32> {
  // UNREDUCED:            %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced={"x", "y"}>]>}
  // UNREDUCED-SDY-NEXT:   %[[AR_X:.*]] = sdy.all_reduce {"x"} %[[REDUCE]] out_sharding=<@mesh_xyz, [], unreduced={"y"}> : tensor<f32>
  // UNREDUCED-SDY-NEXT:   %[[AR_Y:.*]] = sdy.all_reduce {"y"} %[[AR_X]] out_sharding=<@mesh_xyz, []> : tensor<f32>
  // UNREDUCED-SDY-NEXT:   return %[[AR_Y]]
  // UNREDUCED-GSPMD-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, []> : tensor<f32>
  // UNREDUCED-GSPMD-NEXT: return %[[AR]]
  // NOUNREDUCED:          %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1]
  // NOUNREDUCED-NOT:      sdy.sharding
  // NOUNREDUCED-NEXT:     %[[AR:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, []> : tensor<f32>
  // NOUNREDUCED-NEXT:     return %[[AR]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<8x16xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}

// CHECK-LABEL: func @reduce_local_scalar_result_multiple_reduction_dims_sharded
func.func @reduce_local_scalar_result_multiple_reduction_dims_sharded(%arg0: tensor<2x8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"z"}, {"y"}, {"x"}]>}) -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"z"}]>}) {
  // UNREDUCED:            %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}], unreduced={"x", "y"}>]>}
  // UNREDUCED-SDY-NEXT:   %[[AR_X:.*]] = sdy.all_reduce {"x"} %[[REDUCE]] out_sharding=<@mesh_xyz, [{"z"}], unreduced={"y"}> : tensor<2xf32>
  // UNREDUCED-SDY-NEXT:   %[[AR_Y:.*]] = sdy.all_reduce {"y"} %[[AR_X]] out_sharding=<@mesh_xyz, [{"z"}]> : tensor<2xf32>
  // UNREDUCED-SDY-NEXT:   return %[[AR_Y]]
  // UNREDUCED-GSPMD-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, [{"z"}]> : tensor<2xf32>
  // UNREDUCED-GSPMD-NEXT: return %[[AR]]
  // NOUNREDUCED:          %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}]>]>}
  // NOUNREDUCED-NEXT:     %[[AR:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, [{"z"}]> : tensor<2xf32>
  // NOUNREDUCED-NEXT:     return %[[AR]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"z"}]>]>} : (tensor<2x8x16xf32>, tensor<f32>) -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// CHECK-LABEL: func @reduce_scalar_result_sub_axes_same_mesh_axis
func.func @reduce_scalar_result_sub_axes_same_mesh_axis(%arg0: tensor<6x12xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x":(1)2}, {"z", "x":(2)2}]>}) -> tensor<f32> {
  // UNREDUCED:            %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced={"x", "z"}>]>}
  // UNREDUCED-SDY-NEXT:   %[[AR_MINOR:.*]] = sdy.all_reduce {"x":(2)2, "z"} %[[REDUCE]] out_sharding=<@mesh_xyz, [], unreduced={"x":(1)2}> : tensor<f32>
  // UNREDUCED-SDY-NEXT:   %[[AR_MAJOR:.*]] = sdy.all_reduce {"x":(1)2} %[[AR_MINOR]] out_sharding=<@mesh_xyz, []> : tensor<f32>
  // UNREDUCED-SDY-NEXT:   return %[[AR_MAJOR]]
  // UNREDUCED-GSPMD-NEXT: %[[AR:.*]] = sdy.all_reduce {"x", "z"} %[[REDUCE]] out_sharding=<@mesh_xyz, []> : tensor<f32>
  // UNREDUCED-GSPMD-NEXT: return %[[AR]]
  // NOUNREDUCED:          %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1]
  // NOUNREDUCED-NOT:      sdy.sharding
  // NOUNREDUCED-NEXT:     %[[AR:.*]] = sdy.all_reduce {"x", "z"} %[[REDUCE]] out_sharding=<@mesh_xyz, []> : tensor<f32>
  // NOUNREDUCED-NEXT:     return %[[AR]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<6x12xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}

// CHECK-LABEL: func @reduce_scalar_result_full_mesh_not_split
func.func @reduce_scalar_result_full_mesh_not_split(%arg0: tensor<6x12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<f32> {
  // UNREDUCED:        %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [], unreduced={"x", "y"}>]>}
  // NOUNREDUCED:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0, 1]
  // NOUNREDUCED-NOT:  sdy.sharding
  // CHECK-NEXT:       %[[AR:.*]] = sdy.all_reduce {"x", "y"} %[[REDUCE]] out_sharding=<@mesh, []> : tensor<f32>
  // CHECK-NEXT:       return %[[AR]]
  %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<6x12xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}

// CHECK-LABEL: func @reduce_complex_max_without_unreduced
func.func @reduce_complex_max_without_unreduced(%arg0: tensor<2x64x13xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>}) -> tensor<2x13xcomplex<f32>> {
  // CHECK:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // CHECK-NOT:  unreduced
  // CHECK-NOT:  sdy.all_reduce
  // CHECK-NEXT: return %[[REDUCE]]
  %0 = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.maximum across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<2x64x13xcomplex<f32>>, tensor<complex<f32>>) -> tensor<2x13xcomplex<f32>>
  return %1 : tensor<2x13xcomplex<f32>>
}

// CHECK-LABEL: func @reduce_multi_result_mixed_meshes_with_reduction_factor
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
func.func @reduce_multi_result_mixed_meshes_with_reduction_factor(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
        tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"z"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // UNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%[[ARG0]] init: %[[CST]]), (%[[ARG1]] init: %[[CST]]) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}], unreduced={"x"}>, <@mesh, [{"y"}], unreduced={"x"}>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
  // NOUNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%[[ARG0]] init: %[[CST]]), (%[[ARG1]] init: %[[CST]]) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh, [{"y"}]>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
  // CHECK-NEXT:   reducer(%[[LHS0:.*]]: tensor<f32>, %[[RHS0:.*]]: tensor<f32>) (%[[LHS1:.*]]: tensor<f32>, %[[RHS1:.*]]: tensor<f32>) {
  // CHECK-NEXT:     %[[A:.*]] = stablehlo.add %[[LHS0]], %[[RHS0]] : tensor<f32>
  // CHECK-NEXT:     %[[B:.*]] = stablehlo.add %[[LHS1]], %[[RHS1]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[A]], %[[B]] : tensor<f32>, tensor<f32>
  // CHECK-NEXT:   }
  // CHECK-NEXT: %[[AR0:.*]] = sdy.all_reduce {"x"} %[[REDUCE]]#0 out_sharding=<@mesh, [{"y"}]> : tensor<8xf32>
  // CHECK-NEXT: %[[AR1:.*]] = sdy.all_reduce {"x"} %[[REDUCE]]#1 out_sharding=<@mesh, [{"y"}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[AR1]] <@mesh, [{}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[R0]] <@mesh_xyz, [{}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R2:.*]] = sdy.reshard %[[R1]] <@mesh_xyz, [{"z"}]> : tensor<8xf32>
  // CHECK-NEXT: return %[[AR0]], %[[R2]] : tensor<8xf32>, tensor<8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0:2 = stablehlo.reduce(%arg0 init: %cst), (%arg1 init: %cst) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>, <@mesh_xyz, [{"z"}]>]>}
      : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
      reducer(%lhs0: tensor<f32>, %rhs0: tensor<f32>) (%lhs1: tensor<f32>, %rhs1: tensor<f32>) {
    %a = stablehlo.add %lhs0, %rhs0 : tensor<f32>
    %b = stablehlo.add %lhs1, %rhs1 : tensor<f32>
    stablehlo.return %a, %b : tensor<f32>, tensor<f32>
  }
  return %0#0, %0#1 : tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func @reduce_multi_result_subset_unreduced_and_mixed_meshes
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}], unreduced={"z"}>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}]>})
func.func @reduce_multi_result_subset_unreduced_and_mixed_meshes(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}], unreduced={"z"}>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}], unreduced={"z"}>},
        tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[IN_AR:.*]] = sdy.all_reduce {"z"} %[[ARG0]] out_sharding=<@mesh_xyz, [{"x"}, {"y"}]> : tensor<8x16xf32>
  // UNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%[[IN_AR]] init: %[[CST]]), (%[[ARG1]] init: %[[CST]]) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"x"}], unreduced={"y"}>, <@mesh_xyz, [{"x"}], unreduced={"y"}>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
  // NOUNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%[[IN_AR]] init: %[[CST]]), (%[[ARG1]] init: %[[CST]]) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"x"}]>, <@mesh_xyz, [{"x"}]>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
  // CHECK-NEXT:   reducer(%[[LHS0:.*]]: tensor<f32>, %[[RHS0:.*]]: tensor<f32>) (%[[LHS1:.*]]: tensor<f32>, %[[RHS1:.*]]: tensor<f32>) {
  // CHECK-NEXT:     %[[A:.*]] = stablehlo.add %[[LHS0]], %[[RHS0]] : tensor<f32>
  // CHECK-NEXT:     %[[B:.*]] = stablehlo.add %[[LHS1]], %[[RHS1]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[A]], %[[B]] : tensor<f32>, tensor<f32>
  // CHECK-NEXT:   }
  // CHECK-NEXT: %[[AR0:.*]] = sdy.all_reduce {"y"} %[[REDUCE]]#0 out_sharding=<@mesh_xyz, [{"x"}]> : tensor<8xf32>
  // CHECK-NEXT: %[[AR1:.*]] = sdy.all_reduce {"y"} %[[REDUCE]]#1 out_sharding=<@mesh_xyz, [{"x"}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R2U:.*]] = sdy.replicated_to_unreduced {"z"} %[[AR0]] out_sharding=<@mesh_xyz, [{"x"}], unreduced={"z"}> : tensor<8xf32>
  // CHECK-NEXT: %[[R0:.*]] = sdy.reshard %[[AR1]] <@mesh_xyz, [{}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R1:.*]] = sdy.reshard %[[R0]] <@mesh, [{}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R2:.*]] = sdy.reshard %[[R1]] <@mesh, [{"y"}]> : tensor<8xf32>
  // CHECK-NEXT: return %[[R2U]], %[[R2]] : tensor<8xf32>, tensor<8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0:2 = stablehlo.reduce(%arg0 init: %cst), (%arg1 init: %cst) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"x"}], unreduced={"z"}>, <@mesh, [{"y"}]>]>}
      : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
      reducer(%lhs0: tensor<f32>, %rhs0: tensor<f32>) (%lhs1: tensor<f32>, %rhs1: tensor<f32>) {
    %a = stablehlo.add %lhs0, %rhs0 : tensor<f32>
    %b = stablehlo.add %lhs1, %rhs1 : tensor<f32>
    stablehlo.return %a, %b : tensor<f32>, tensor<f32>
  }
  return %0#0, %0#1 : tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func @reduce_multi_result_subset_unreduced_with_kept_reduction_axis
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}], unreduced={"z"}>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}]>})
func.func @reduce_multi_result_subset_unreduced_with_kept_reduction_axis(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}], unreduced={"z"}>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}, {"y"}]>})
    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}], unreduced={"y", "z"}>},
        tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"x"}]>}) {
  // CHECK-NEXT: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  // CHECK-NEXT: %[[IN_AR:.*]] = sdy.all_reduce {"z"} %[[ARG0]] out_sharding=<@mesh_xyz, [{"x"}, {"y"}]> : tensor<8x16xf32>
  // UNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%[[IN_AR]] init: %[[CST]]), (%[[ARG1]] init: %[[CST]]) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"x"}], unreduced={"y"}>, <@mesh_xyz, [{"x"}], unreduced={"y"}>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
  // NOUNREDUCED-NEXT: %[[REDUCE:.*]]:2 = stablehlo.reduce(%[[IN_AR]] init: %[[CST]]), (%[[ARG1]] init: %[[CST]]) across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"x"}], unreduced={"y"}>, <@mesh_xyz, [{"x"}]>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
  // CHECK-NEXT:   reducer(%[[LHS0:.*]]: tensor<f32>, %[[RHS0:.*]]: tensor<f32>) (%[[LHS1:.*]]: tensor<f32>, %[[RHS1:.*]]: tensor<f32>) {
  // CHECK-NEXT:     %[[A:.*]] = stablehlo.add %[[LHS0]], %[[RHS0]] : tensor<f32>
  // CHECK-NEXT:     %[[B:.*]] = stablehlo.add %[[LHS1]], %[[RHS1]] : tensor<f32>
  // CHECK-NEXT:     stablehlo.return %[[A]], %[[B]] : tensor<f32>, tensor<f32>
  // CHECK-NEXT:   }
  // CHECK-NEXT: %[[AR1:.*]] = sdy.all_reduce {"y"} %[[REDUCE]]#1 out_sharding=<@mesh_xyz, [{"x"}]> : tensor<8xf32>
  // CHECK-NEXT: %[[R2U:.*]] = sdy.replicated_to_unreduced {"z"} %[[REDUCE]]#0 out_sharding=<@mesh_xyz, [{"x"}], unreduced={"y", "z"}> : tensor<8xf32>
  // CHECK-NEXT: return %[[R2U]], %[[AR1]] : tensor<8xf32>, tensor<8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0:2 = stablehlo.reduce(%arg0 init: %cst), (%arg1 init: %cst) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [{"x"}], unreduced={"y", "z"}>, <@mesh_xyz, [{"x"}]>]>}
      : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<f32>, tensor<f32>) -> (tensor<8xf32>, tensor<8xf32>)
      reducer(%lhs0: tensor<f32>, %rhs0: tensor<f32>) (%lhs1: tensor<f32>, %rhs1: tensor<f32>) {
    %a = stablehlo.add %lhs0, %rhs0 : tensor<f32>
    %b = stablehlo.add %lhs1, %rhs1 : tensor<f32>
    stablehlo.return %a, %b : tensor<f32>, tensor<f32>
  }
  return %0#0, %0#1 : tensor<8xf32>, tensor<8xf32>
}

// CHECK-LABEL: func @reduce_max_scalar_with_mismatched_unreduced_sum
func.func @reduce_max_scalar_with_mismatched_unreduced_sum(%arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"y"}, {"x"}], unreduced={"z"}>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [], unreduced={"z"}>}) {
  // CHECK:      %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced={"z"}>]>} : (tensor<8x16xf32>, tensor<f32>) -> tensor<f32>
  // CHECK-NEXT: %[[AR:.*]] = sdy.all_reduce max {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, [], unreduced={"z"}> : tensor<f32>
  // CHECK-NEXT: return %[[AR]] : tensor<f32>
  %0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.maximum across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced={"z"}>]>} : (tensor<8x16xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}

// CHECK-LABEL: func @reduce_max_scalar_with_matching_unreduced_max
func.func @reduce_max_scalar_with_matching_unreduced_max(%arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [{"y"}, {"x"}], unreduced=max{"z"}>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_xyz, [], unreduced=max{"z"}>}) {
  // UNREDUCED:            %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced=max{"x", "y", "z"}>]>} : (tensor<8x16xf32>, tensor<f32>) -> tensor<f32>
  // UNREDUCED-SDY-NEXT:   %[[AR_X:.*]] = sdy.all_reduce max {"x"} %[[REDUCE]] out_sharding=<@mesh_xyz, [], unreduced=max{"y", "z"}> : tensor<f32>
  // UNREDUCED-SDY-NEXT:   %[[AR_Y:.*]] = sdy.all_reduce max {"y"} %[[AR_X]] out_sharding=<@mesh_xyz, [], unreduced=max{"z"}> : tensor<f32>
  // UNREDUCED-SDY-NEXT:   return %[[AR_Y]] : tensor<f32>
  // UNREDUCED-GSPMD-NEXT: %[[AR:.*]] = sdy.all_reduce max {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, [], unreduced=max{"z"}> : tensor<f32>
  // UNREDUCED-GSPMD-NEXT: return %[[AR]] : tensor<f32>
  // NOUNREDUCED:          %[[REDUCE:.*]] = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.maximum across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced=max{"z"}>]>} : (tensor<8x16xf32>, tensor<f32>) -> tensor<f32>
  // NOUNREDUCED-NEXT:     %[[AR:.*]] = sdy.all_reduce max {"x", "y"} %[[REDUCE]] out_sharding=<@mesh_xyz, [], unreduced=max{"z"}> : tensor<f32>
  // NOUNREDUCED-NEXT:     return %[[AR]] : tensor<f32>
  %0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.maximum across dimensions = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_xyz, [], unreduced=max{"z"}>]>} : (tensor<8x16xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}
