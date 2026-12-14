// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh_2_2_2 = <["a"=2, "b"=2, "c"=2]>

// Permute tensor sharding from `a` to `c` while preserving unreduced axis `b`,
// then reduce over `b`.
func.func @cp_and_reduce(
    %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"a"}], unreduced={"b"}>})
    -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2_2, [{"c"}]>}) {
  %0 = sdy.collective_permute %arg0 out_sharding=<@mesh_2_2_2, [{"c"}], unreduced={"b"}> : tensor<4xi32>
  %1 = sdy.all_reduce {"b"} %0 out_sharding=<@mesh_2_2_2, [{"c"}]> : tensor<4xi32>
  return %1 : tensor<4xi32>
}

//--- part2.mlir

func.func @main() {
  // Input slices by (a, b), replicated across c:
  //   a=0, b=0 (devs 0, 1): [1, 2]
  //   a=0, b=1 (devs 2, 3): [100, 200]   -> sum for slice 0 = [101, 202]
  //   a=1, b=0 (devs 4, 5): [10, 20]
  //   a=1, b=1 (devs 6, 7): [1000, 2000] -> sum for slice 1 = [1010, 2020]
  %a0b0 = stablehlo.constant dense<[1, 2]> : tensor<2xi32>
  %a0b1 = stablehlo.constant dense<[100, 200]> : tensor<2xi32>
  %a1b0 = stablehlo.constant dense<[10, 20]> : tensor<2xi32>
  %a1b1 = stablehlo.constant dense<[1000, 2000]> : tensor<2xi32>

  %res:8 = "interpreter.run_parallel"(%a0b0, %a0b0, %a0b1, %a0b1, %a1b0, %a1b0, %a1b1, %a1b1) {
    programs = [[@cp_and_reduce, @cp_and_reduce, @cp_and_reduce, @cp_and_reduce,
                 @cp_and_reduce, @cp_and_reduce, @cp_and_reduce, @cp_and_reduce]]
  } : (tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>,
       tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) ->
      (tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>,
       tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>)

  // Output is sharded on `c` (even devices hold slice 0, odd devices hold slice 1).
  %exp0 = stablehlo.constant dense<[101, 202]> : tensor<2xi32>
  %exp1 = stablehlo.constant dense<[1010, 2020]> : tensor<2xi32>

  "check.expect_eq"(%res#0, %exp0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#1, %exp1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#2, %exp0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#3, %exp1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#4, %exp0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#5, %exp1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#6, %exp0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res#7, %exp1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  return
}
