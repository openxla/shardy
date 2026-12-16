// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

func.func @gather_with_carried_unreduced_max(
    %arg0: tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}], unreduced=max{"y"}>},
    %indices: tensor<2xi64>)
    -> (tensor<2x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>}) {
  %0 = "stablehlo.gather"(%arg0, %indices) {
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1>,
    slice_sizes = array<i64: 1, 3>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_2, [{}, {}], unreduced=max{"y"}>]>
  } : (tensor<4x3xi32>, tensor<2xi64>) -> tensor<2x3xi32>
  %1 = sdy.all_reduce max {"y"} %0 out_sharding=<@mesh_2_2, [{}, {}]> : tensor<2x3xi32>
  return %1 : tensor<2x3xi32>
}

//--- part2.mlir

func.func @main() {
  // Devices are ordered (x, y): 0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1).
  %x0y0 = stablehlo.constant dense<[[1, 2, 3], [4, 5, 6]]> : tensor<2x3xi32>
  %x0y1 = stablehlo.constant dense<[[10, 1, 30], [2, 50, 4]]> : tensor<2x3xi32>
  %x1y0 = stablehlo.constant dense<[[7, 8, 9], [10, 11, 12]]> : tensor<2x3xi32>
  %x1y1 = stablehlo.constant dense<[[70, 5, 90], [6, 110, 8]]> : tensor<2x3xi32>
  %indices = stablehlo.constant dense<[1, 2]> : tensor<2xi64>

  %res:4 = "interpreter.run_parallel"(%x0y0, %indices, %x0y1, %indices, %x1y0, %indices, %x1y1, %indices) {
    programs = [[@gather_with_carried_unreduced_max, @gather_with_carried_unreduced_max,
                 @gather_with_carried_unreduced_max, @gather_with_carried_unreduced_max]]
  } : (tensor<2x3xi32>, tensor<2xi64>, tensor<2x3xi32>, tensor<2xi64>,
       tensor<2x3xi32>, tensor<2xi64>, tensor<2x3xi32>, tensor<2xi64>)
      -> (tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>)

  %expected = stablehlo.constant dense<[[4, 50, 6], [70, 8, 90]]> : tensor<2x3xi32>
  "check.expect_eq"(%res#0, %expected) : (tensor<2x3xi32>, tensor<2x3xi32>) -> ()
  "check.expect_eq"(%res#1, %expected) : (tensor<2x3xi32>, tensor<2x3xi32>) -> ()
  "check.expect_eq"(%res#2, %expected) : (tensor<2x3xi32>, tensor<2x3xi32>) -> ()
  "check.expect_eq"(%res#3, %expected) : (tensor<2x3xi32>, tensor<2x3xi32>) -> ()
  return
}
