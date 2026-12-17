// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh_2_2_2 = <["x"=2, "y"=2, "z"=2]>

// Collective permute inside a partial manual computation must keep manual axis
// "y" fixed while permuting free axis "x" to free axis "z".
func.func @collective_permute_in_manual_computation(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}]>})
  -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg1: tensor<4x2xi32>) {
    %1 = sdy.collective_permute %arg1 out_sharding=<@mesh_2_2_2, [{"z"}, {}]> : tensor<4x2xi32>
    sdy.return %1 : tensor<4x2xi32>
  } : (tensor<4x4xi32>) -> tensor<4x4xi32>
  return %0 : tensor<4x4xi32>
}

// Combined enclosing manual axis "y", dimension sharding "x" -> "z", and
// unreduced axis "z" -> "x" followed by all_reduce {"x"}.
func.func @collective_permute_in_manual_computation_with_unreduced_axes(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"x"}, {"y"}], unreduced={"z"}>})
  -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"z"}, {"y"}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_2_2_2, [{"x"}, {"y"}], unreduced={"z"}>]
      out_shardings=[<@mesh_2_2_2, [{"z"}, {"y"}], unreduced={"x"}>]
      manual_axes={"y"} (%arg1: tensor<4x2xi32>) {
    %1 = sdy.collective_permute %arg1 out_sharding=<@mesh_2_2_2, [{"z"}, {}], unreduced={"x"}> : tensor<4x2xi32>
    sdy.return %1 : tensor<4x2xi32>
  } : (tensor<4x4xi32>) -> tensor<4x4xi32>
  %2 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh_2_2_2, [{"z"}, {"y"}]> : tensor<4x4xi32>
  return %2 : tensor<4x4xi32>
}

//--- part2.mlir

func.func @main() {
  %x0_y0 = stablehlo.constant dense<[[1, 2], [5, 6]]> : tensor<2x2xi32>
  %x0_y1 = stablehlo.constant dense<[[3, 4], [7, 8]]> : tensor<2x2xi32>
  %x1_y0 = stablehlo.constant dense<[[9, 10], [13, 14]]> : tensor<2x2xi32>
  %x1_y1 = stablehlo.constant dense<[[11, 12], [15, 16]]> : tensor<2x2xi32>

  // Devices 0..7 correspond to (x, y, z) in {0, 1}^3. Input is sharded on
  // [{"x"}, {"y"}] and replicated on "z"; output is sharded on [{"z"}, {"y"}]
  // and replicated on "x".
  %res:8 = "interpreter.run_parallel"(
      %x0_y0, %x0_y0, %x0_y1, %x0_y1,
      %x1_y0, %x1_y0, %x1_y1, %x1_y1) {
    programs = [[@collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation,
                 @collective_permute_in_manual_computation]]
  } : (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>,
       tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>) ->
      (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>,
       tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>)

  "check.expect_eq"(%res#0, %x0_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#1, %x1_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#2, %x0_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#3, %x1_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#4, %x0_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#5, %x1_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#6, %x0_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res#7, %x1_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()

  // Combined manual axis "y" + dim "x"->"z" + unreduced "z"->"x" + all_reduce.
  %x0_y0_z1 = stablehlo.constant dense<[[10, 20], [50, 60]]> : tensor<2x2xi32>
  %x0_y1_z1 = stablehlo.constant dense<[[30, 40], [70, 80]]> : tensor<2x2xi32>
  %x1_y0_z1 = stablehlo.constant dense<[[90, 100], [130, 140]]> : tensor<2x2xi32>
  %x1_y1_z1 = stablehlo.constant dense<[[110, 120], [150, 160]]> : tensor<2x2xi32>
  %exp_x0_y0 = stablehlo.constant dense<[[11, 22], [55, 66]]> : tensor<2x2xi32>
  %exp_x0_y1 = stablehlo.constant dense<[[33, 44], [77, 88]]> : tensor<2x2xi32>
  %exp_x1_y0 = stablehlo.constant dense<[[99, 110], [143, 154]]> : tensor<2x2xi32>
  %exp_x1_y1 = stablehlo.constant dense<[[121, 132], [165, 176]]> : tensor<2x2xi32>

  %ures:8 = "interpreter.run_parallel"(
      %x0_y0, %x0_y0_z1, %x0_y1, %x0_y1_z1,
      %x1_y0, %x1_y0_z1, %x1_y1, %x1_y1_z1) {
    programs = [[@collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes,
                 @collective_permute_in_manual_computation_with_unreduced_axes]]
  } : (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>,
       tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>) ->
      (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>,
       tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>)

  "check.expect_eq"(%ures#0, %exp_x0_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#1, %exp_x1_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#2, %exp_x0_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#3, %exp_x1_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#4, %exp_x0_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#5, %exp_x1_y0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#6, %exp_x0_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%ures#7, %exp_x1_y1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()

  return
}
