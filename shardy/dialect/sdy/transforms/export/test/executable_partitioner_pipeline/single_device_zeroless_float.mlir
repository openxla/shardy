// No need to run this test without HALO export.
// RUN: %S/run_sdy_interpreter_test.sh %s %t "false"

//--- part1.mlir

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

func.func @parallel_single_device_zeroless_float(
    %arg0: tensor<4xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
    -> (tensor<4xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %0 = "stablehlo.reverse"(%arg0) {
    dimensions = array<i64: 0>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<4xf8E8M0FNU>) -> tensor<4xf8E8M0FNU>
  return %0 : tensor<4xf8E8M0FNU>
}

func.func @sequential_single_device_zeroless_float(
    %arg0: tensor<4xf8E8M0FNU>) -> tensor<4xf8E8M0FNU> {
  %0 = "stablehlo.reverse"(%arg0) {
    dimensions = array<i64: 0>
  } : (tensor<4xf8E8M0FNU>) -> tensor<4xf8E8M0FNU>
  return %0 : tensor<4xf8E8M0FNU>
}

//--- part2.mlir

func.func @main() {
  %raw = stablehlo.constant dense<[0, 1, 127, 255]> : tensor<4xui8>
  %input = stablehlo.bitcast_convert %raw : (tensor<4xui8>) -> tensor<4xf8E8M0FNU>

  %seq = func.call @sequential_single_device_zeroless_float(%input)
      : (tensor<4xf8E8M0FNU>) -> tensor<4xf8E8M0FNU>

  %s0 = "stablehlo.slice"(%input) {start_indices = array<i64: 0>, limit_indices = array<i64: 2>, strides = array<i64: 1>} : (tensor<4xf8E8M0FNU>) -> tensor<2xf8E8M0FNU>
  %s1 = "stablehlo.slice"(%input) {start_indices = array<i64: 2>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<4xf8E8M0FNU>) -> tensor<2xf8E8M0FNU>

  %res:2 = "interpreter.run_parallel"(%s0, %s1) {
    programs = [[@parallel_single_device_zeroless_float, @parallel_single_device_zeroless_float]]
  } : (tensor<2xf8E8M0FNU>, tensor<2xf8E8M0FNU>) -> (tensor<4xf8E8M0FNU>, tensor<4xf8E8M0FNU>)

  %seq_u8 = stablehlo.bitcast_convert %seq : (tensor<4xf8E8M0FNU>) -> tensor<4xui8>
  %res0_u8 = stablehlo.bitcast_convert %res#0 : (tensor<4xf8E8M0FNU>) -> tensor<4xui8>
  %res1_u8 = stablehlo.bitcast_convert %res#1 : (tensor<4xf8E8M0FNU>) -> tensor<4xui8>
  "check.expect_eq"(%res0_u8, %seq_u8) : (tensor<4xui8>, tensor<4xui8>) -> ()
  "check.expect_eq"(%res1_u8, %seq_u8) : (tensor<4xui8>, tensor<4xui8>) -> ()

  return
}
