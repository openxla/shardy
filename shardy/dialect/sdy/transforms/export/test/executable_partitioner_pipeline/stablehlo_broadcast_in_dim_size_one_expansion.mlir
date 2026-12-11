// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_x2 = <["x"=2]>

// Guards against PadForDivisibilityPass shape-mismatch crash on 1 -> 4 expansion.
func.func @parallel_broadcast_1_to_4(
    %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_x2, [{"x"}, {}]> : tensor<1x2xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {}]>]>} : (tensor<1x2xf32>) -> tensor<4x2xf32>
  return %1 : tensor<4x2xf32>
}

func.func @sequential_broadcast_1_to_4(%arg0: tensor<1x2xf32>) -> tensor<4x2xf32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// Guards against silent zero-broadcast miscompilation on 1 -> 2 expansion.
func.func @parallel_broadcast_1_to_2(
    %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}]>})
    -> (tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_x2, [{}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_x2, [{"x"}, {}]> : tensor<1x2xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x2, [{}, {}]>]>} : (tensor<1x2xf32>) -> tensor<2x2xf32>
  return %1 : tensor<2x2xf32>
}

func.func @sequential_broadcast_1_to_2(%arg0: tensor<1x2xf32>) -> tensor<2x2xf32> {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<1x2xf32>) -> tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

//--- part2.mlir

func.func @main() {
  %in = stablehlo.constant dense<[[3.0, 5.0]]> : tensor<1x2xf32>

  %seq4 = func.call @sequential_broadcast_1_to_4(%in) : (tensor<1x2xf32>) -> tensor<4x2xf32>
  %res4:2 = "interpreter.run_parallel"(%in, %in) {
    programs = [[@parallel_broadcast_1_to_4, @parallel_broadcast_1_to_4]]
  } : (tensor<1x2xf32>, tensor<1x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
  "check.expect_eq"(%res4#0, %seq4) : (tensor<4x2xf32>, tensor<4x2xf32>) -> ()
  "check.expect_eq"(%res4#1, %seq4) : (tensor<4x2xf32>, tensor<4x2xf32>) -> ()

  %seq2 = func.call @sequential_broadcast_1_to_2(%in) : (tensor<1x2xf32>) -> tensor<2x2xf32>
  %res2:2 = "interpreter.run_parallel"(%in, %in) {
    programs = [[@parallel_broadcast_1_to_2, @parallel_broadcast_1_to_2]]
  } : (tensor<1x2xf32>, tensor<1x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>)
  "check.expect_eq"(%res2#0, %seq2) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()
  "check.expect_eq"(%res2#1, %seq2) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()

  return
}
