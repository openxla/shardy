// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir
sdy.mesh @mesh = <["y"=2, "x"=2, "z"=2]>

func.func @parallel_reshape_oversharded_passthrough(
    %arg0: tensor<2x2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>})
    -> (tensor<2x1x2x3x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}, {}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{"y", "x"}, {}, {"z"}]> : tensor<2x2x6xf32>
  %1 = stablehlo.abs %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y", "x"}, {}, {"z"}]>]>} : tensor<2x2x6xf32>
  %2 = stablehlo.reshape %1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}, {}, {"z"}, {}]>]>} : (tensor<2x2x6xf32>) -> tensor<2x1x2x3x2xf32>
  %3 = stablehlo.negate %2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}, {}, {"z"}, {}]>]>} : tensor<2x1x2x3x2xf32>
  %4 = sdy.reshard %3 <@mesh, [{}, {}, {}, {}, {}]> : tensor<2x1x2x3x2xf32>
  return %4 : tensor<2x1x2x3x2xf32>
}

func.func @sequential_reshape_oversharded_passthrough(%arg0: tensor<2x2x6xf32>) -> tensor<2x1x2x3x2xf32> {
  %0 = stablehlo.abs %arg0 : tensor<2x2x6xf32>
  %1 = stablehlo.reshape %0 : (tensor<2x2x6xf32>) -> tensor<2x1x2x3x2xf32>
  %2 = stablehlo.negate %1 : tensor<2x1x2x3x2xf32>
  return %2 : tensor<2x1x2x3x2xf32>
}

//--- part2.mlir
func.func @main() {
  %iota = stablehlo.iota dim = 0 : tensor<24xf32>
  %c1 = stablehlo.constant dense<1.0> : tensor<24xf32>
  %vals = stablehlo.add %iota, %c1 : tensor<24xf32>
  %in = stablehlo.reshape %vals : (tensor<24xf32>) -> tensor<2x2x6xf32>
  %seq = func.call @sequential_reshape_oversharded_passthrough(%in) : (tensor<2x2x6xf32>) -> tensor<2x1x2x3x2xf32>
  %res:8 = "interpreter.run_parallel"(%in, %in, %in, %in, %in, %in, %in, %in) {programs = [[@parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough, @parallel_reshape_oversharded_passthrough]]} : (tensor<2x2x6xf32>, tensor<2x2x6xf32>, tensor<2x2x6xf32>, tensor<2x2x6xf32>, tensor<2x2x6xf32>, tensor<2x2x6xf32>, tensor<2x2x6xf32>, tensor<2x2x6xf32>) -> (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>)
  "check.expect_eq"(%res#0, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#1, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#2, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#3, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#4, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#5, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#6, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  "check.expect_eq"(%res#7, %seq) : (tensor<2x1x2x3x2xf32>, tensor<2x1x2x3x2xf32>) -> ()
  return
}
