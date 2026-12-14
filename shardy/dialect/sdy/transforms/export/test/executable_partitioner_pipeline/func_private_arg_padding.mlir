// RUN: %S/run_sdy_interpreter_test.sh %s %t "true"
// RUN: %S/run_sdy_interpreter_test.sh %s %t "false"

//--- part1.mlir

sdy.mesh @mesh_y2 = <["y"=2]>

func.func private @callee(
    %a: tensor<2x7xf32> {sdy.sharding = #sdy.sharding<@mesh_y2, [{}, {"y"}]>})
    -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh_y2, [{}]>}) {
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = stablehlo.reduce(%a init: %init) applies stablehlo.add across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2, [{}], unreduced={"y"}>]>} : (tensor<2x7xf32>, tensor<f32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// The caller runs stablehlo.exponential on a padded tensor<2x7xf32>, turning
// padded zero lanes into 1.0 before passing the tensor to private @callee.
func.func @parallel_callee_pad(
    %arg0: tensor<2x7xf32> {sdy.sharding = #sdy.sharding<@mesh_y2, [{}, {}]>})
    -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh_y2, [{}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_y2, [{}, {"y"}]> : tensor<2x7xf32>
  %1 = stablehlo.exponential %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2, [{}, {"y"}]>]>} : tensor<2x7xf32>
  %2 = func.call @callee(%1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_y2, [{}]>]>} : (tensor<2x7xf32>) -> tensor<2xf32>
  return %2 : tensor<2xf32>
}

func.func @sequential_callee_pad(%arg0: tensor<2x7xf32>) -> tensor<2xf32> {
  %1 = stablehlo.exponential %arg0 : tensor<2x7xf32>
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = stablehlo.reduce(%1 init: %init) applies stablehlo.add across dimensions = [1] : (tensor<2x7xf32>, tensor<f32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

//--- part2.mlir

func.func @main() {
  %x = stablehlo.constant dense<0.0> : tensor<2x7xf32>
  %expected = func.call @sequential_callee_pad(%x) : (tensor<2x7xf32>) -> tensor<2xf32>
  %out:2 = "interpreter.run_parallel"(%x, %x) {
    programs = [[@parallel_callee_pad, @parallel_callee_pad]]
  } : (tensor<2x7xf32>, tensor<2x7xf32>) -> (tensor<2xf32>, tensor<2xf32>)
  check.expect_almost_eq %out#0, %expected : tensor<2xf32>
  check.expect_almost_eq %out#1, %expected : tensor<2xf32>
  return
}
