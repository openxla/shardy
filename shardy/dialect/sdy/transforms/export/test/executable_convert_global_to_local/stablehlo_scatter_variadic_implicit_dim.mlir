// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>

func.func @parallel_variadic_scatter(
    %in0: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>},
    %in1: tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>},
    %indices: tensor<2x1xi64> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %upd0: tensor<2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %upd1: tensor<2x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x3xf32>, tensor<4x3xi32>) {
  %0:2 = "stablehlo.scatter"(%in0, %in1, %indices, %upd0, %upd1) ({
  ^bb0(%lhs0: tensor<f32>, %lhs1: tensor<i32>, %rhs0: tensor<f32>, %rhs1: tensor<i32>):
    %sum0 = stablehlo.add %lhs0, %rhs0 : tensor<f32>
    %sum1 = stablehlo.add %lhs1, %rhs1 : tensor<i32>
    stablehlo.return %sum0, %sum1 : tensor<f32>, tensor<i32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[
      #sdy.sharding<@mesh_2, [{}, {}]>,
      #sdy.sharding<@mesh_2, [{}, {}]>]>
  } : (tensor<4x3xf32>, tensor<4x3xi32>, tensor<2x1xi64>, tensor<2x3xf32>, tensor<2x3xi32>)
      -> (tensor<4x3xf32>, tensor<4x3xi32>)
  return %0#0, %0#1 : tensor<4x3xf32>, tensor<4x3xi32>
}

//--- part2.mlir

func.func @main() {
  %in0 = stablehlo.constant dense<1.0> : tensor<4x3xf32>
  %in1 = stablehlo.constant dense<10> : tensor<4x3xi32>
  %indices = stablehlo.constant dense<[[1], [1]]> : tensor<2x1xi64>
  %upd0 = stablehlo.constant dense<[[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]> : tensor<2x3xf32>
  %upd1 = stablehlo.constant dense<[[20, 30, 40], [50, 60, 70]]> : tensor<2x3xi32>

  %seq:2 = func.call @sequential_variadic_scatter(%in0, %in1, %indices, %upd0, %upd1)
    : (tensor<4x3xf32>, tensor<4x3xi32>, tensor<2x1xi64>, tensor<2x3xf32>, tensor<2x3xi32>)
      -> (tensor<4x3xf32>, tensor<4x3xi32>)

  %idx0 = "stablehlo.slice"(%indices) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 1, 1>, strides = array<i64: 1, 1>} : (tensor<2x1xi64>) -> tensor<1x1xi64>
  %idx1 = "stablehlo.slice"(%indices) {start_indices = array<i64: 1, 0>, limit_indices = array<i64: 2, 1>, strides = array<i64: 1, 1>} : (tensor<2x1xi64>) -> tensor<1x1xi64>
  %u0_0 = "stablehlo.slice"(%upd0) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 1, 3>, strides = array<i64: 1, 1>} : (tensor<2x3xf32>) -> tensor<1x3xf32>
  %u0_1 = "stablehlo.slice"(%upd0) {start_indices = array<i64: 1, 0>, limit_indices = array<i64: 2, 3>, strides = array<i64: 1, 1>} : (tensor<2x3xf32>) -> tensor<1x3xf32>
  %u1_0 = "stablehlo.slice"(%upd1) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 1, 3>, strides = array<i64: 1, 1>} : (tensor<2x3xi32>) -> tensor<1x3xi32>
  %u1_1 = "stablehlo.slice"(%upd1) {start_indices = array<i64: 1, 0>, limit_indices = array<i64: 2, 3>, strides = array<i64: 1, 1>} : (tensor<2x3xi32>) -> tensor<1x3xi32>

  %pars:4 = "interpreter.run_parallel"(%in0, %in1, %idx0, %u0_0, %u1_0, %in0, %in1, %idx1, %u0_1, %u1_1) {
    programs = [[@parallel_variadic_scatter, @parallel_variadic_scatter]]
  } : (tensor<4x3xf32>, tensor<4x3xi32>, tensor<1x1xi64>, tensor<1x3xf32>, tensor<1x3xi32>,
       tensor<4x3xf32>, tensor<4x3xi32>, tensor<1x1xi64>, tensor<1x3xf32>, tensor<1x3xi32>)
      -> (tensor<4x3xf32>, tensor<4x3xi32>, tensor<4x3xf32>, tensor<4x3xi32>)

  "check.expect_eq"(%pars#0, %seq#0) : (tensor<4x3xf32>, tensor<4x3xf32>) -> ()
  "check.expect_eq"(%pars#1, %seq#1) : (tensor<4x3xi32>, tensor<4x3xi32>) -> ()
  "check.expect_eq"(%pars#2, %seq#0) : (tensor<4x3xf32>, tensor<4x3xf32>) -> ()
  "check.expect_eq"(%pars#3, %seq#1) : (tensor<4x3xi32>, tensor<4x3xi32>) -> ()
  return
}
