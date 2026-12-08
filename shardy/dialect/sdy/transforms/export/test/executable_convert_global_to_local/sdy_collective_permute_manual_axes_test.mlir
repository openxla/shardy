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

  return
}
