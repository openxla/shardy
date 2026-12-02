// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir

sdy.mesh @mesh = <["x"=2]>

func.func @parallel_scatter_max_f32(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
  %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
  %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %res = stablehlo.maximum %lhs, %rhs : tensor<f32>
    stablehlo.return %res : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func @parallel_scatter_max_ui32(
  %arg0: tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
  %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
  %arg2: tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<ui32>, %rhs: tensor<ui32>):
    %res = stablehlo.maximum %lhs, %rhs : tensor<ui32>
    stablehlo.return %res : tensor<ui32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>
  } : (tensor<4x2xui32>, tensor<4x1xi32>, tensor<4x2xui32>) -> tensor<4x2xui32>
  return %0 : tensor<4x2xui32>
}

func.func @parallel_scatter_min_ui32(
  %arg0: tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
  %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
  %arg2: tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<ui32>, %rhs: tensor<ui32>):
    %res = stablehlo.minimum %lhs, %rhs : tensor<ui32>
    stablehlo.return %res : tensor<ui32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>
  } : (tensor<4x2xui32>, tensor<4x1xi32>, tensor<4x2xui32>) -> tensor<4x2xui32>
  return %0 : tensor<4x2xui32>
}

func.func @parallel_scatter_max_i1(
  %arg0: tensor<4x2xi1> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
  %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
  %arg2: tensor<4x2xi1> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x2xi1> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
    %res = stablehlo.maximum %lhs, %rhs : tensor<i1>
    stablehlo.return %res : tensor<i1>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>
  } : (tensor<4x2xi1>, tensor<4x1xi32>, tensor<4x2xi1>) -> tensor<4x2xi1>
  return %0 : tensor<4x2xi1>
}

func.func @parallel_scatter_add_neg_zero_f32(
  %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
  %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
  %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %res = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %res : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

//--- part2.mlir

func.func @main() {
  %idx = stablehlo.constant dense<[[0], [2], [0], [2]]> : tensor<4x1xi32>
  %idx0 = stablehlo.slice %idx [0:2, 0:1] : (tensor<4x1xi32>) -> tensor<2x1xi32>
  %idx1 = stablehlo.slice %idx [2:4, 0:1] : (tensor<4x1xi32>) -> tensor<2x1xi32>

  %in_f32 = stablehlo.constant dense<0xFF800000> : tensor<4x2xf32>
  %upd_f32 = stablehlo.constant dense<[[1.5, -2.0], [3.25, 0.5], [-4.0, 2.0], [0.25, 4.5]]> : tensor<4x2xf32>
  %upd_f32_0 = stablehlo.slice %upd_f32 [0:2, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %upd_f32_1 = stablehlo.slice %upd_f32 [2:4, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %exp_f32 = func.call @sequential_scatter_max_f32(%in_f32, %idx, %upd_f32)
    : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  %res_f32:2 = "interpreter.run_parallel"(
    %in_f32, %idx0, %upd_f32_0,
    %in_f32, %idx1, %upd_f32_1
  ) {
    programs = [[@parallel_scatter_max_f32, @parallel_scatter_max_f32]]
  } : (tensor<4x2xf32>, tensor<2x1xi32>, tensor<2x2xf32>,
       tensor<4x2xf32>, tensor<2x1xi32>, tensor<2x2xf32>)
      -> (tensor<4x2xf32>, tensor<4x2xf32>)
  "check.expect_eq"(%res_f32#0, %exp_f32) : (tensor<4x2xf32>, tensor<4x2xf32>) -> ()
  "check.expect_eq"(%res_f32#1, %exp_f32) : (tensor<4x2xf32>, tensor<4x2xf32>) -> ()

  %in_u32_max = stablehlo.constant dense<0> : tensor<4x2xui32>
  %upd_u32_max = stablehlo.constant dense<[[5, 12], [19, 3], [9, 7], [4, 21]]> : tensor<4x2xui32>
  %upd_u32_max_0 = stablehlo.slice %upd_u32_max [0:2, 0:2] : (tensor<4x2xui32>) -> tensor<2x2xui32>
  %upd_u32_max_1 = stablehlo.slice %upd_u32_max [2:4, 0:2] : (tensor<4x2xui32>) -> tensor<2x2xui32>
  %exp_u32_max = func.call @sequential_scatter_max_ui32(%in_u32_max, %idx, %upd_u32_max)
    : (tensor<4x2xui32>, tensor<4x1xi32>, tensor<4x2xui32>) -> tensor<4x2xui32>
  %res_u32_max:2 = "interpreter.run_parallel"(
    %in_u32_max, %idx0, %upd_u32_max_0,
    %in_u32_max, %idx1, %upd_u32_max_1
  ) {
    programs = [[@parallel_scatter_max_ui32, @parallel_scatter_max_ui32]]
  } : (tensor<4x2xui32>, tensor<2x1xi32>, tensor<2x2xui32>,
       tensor<4x2xui32>, tensor<2x1xi32>, tensor<2x2xui32>)
      -> (tensor<4x2xui32>, tensor<4x2xui32>)
  "check.expect_eq"(%res_u32_max#0, %exp_u32_max) : (tensor<4x2xui32>, tensor<4x2xui32>) -> ()
  "check.expect_eq"(%res_u32_max#1, %exp_u32_max) : (tensor<4x2xui32>, tensor<4x2xui32>) -> ()

  %in_u32_min = stablehlo.constant dense<4294967295> : tensor<4x2xui32>
  %upd_u32_min = stablehlo.constant dense<[[3000000010, 3000000050], [3000000020, 3000000040], [3000000030, 3000000005], [3000000025, 3000000015]]> : tensor<4x2xui32>
  %upd_u32_min_0 = stablehlo.slice %upd_u32_min [0:2, 0:2] : (tensor<4x2xui32>) -> tensor<2x2xui32>
  %upd_u32_min_1 = stablehlo.slice %upd_u32_min [2:4, 0:2] : (tensor<4x2xui32>) -> tensor<2x2xui32>
  %exp_u32_min = func.call @sequential_scatter_min_ui32(%in_u32_min, %idx, %upd_u32_min)
    : (tensor<4x2xui32>, tensor<4x1xi32>, tensor<4x2xui32>) -> tensor<4x2xui32>
  %res_u32_min:2 = "interpreter.run_parallel"(
    %in_u32_min, %idx0, %upd_u32_min_0,
    %in_u32_min, %idx1, %upd_u32_min_1
  ) {
    programs = [[@parallel_scatter_min_ui32, @parallel_scatter_min_ui32]]
  } : (tensor<4x2xui32>, tensor<2x1xi32>, tensor<2x2xui32>,
       tensor<4x2xui32>, tensor<2x1xi32>, tensor<2x2xui32>)
      -> (tensor<4x2xui32>, tensor<4x2xui32>)
  "check.expect_eq"(%res_u32_min#0, %exp_u32_min) : (tensor<4x2xui32>, tensor<4x2xui32>) -> ()
  "check.expect_eq"(%res_u32_min#1, %exp_u32_min) : (tensor<4x2xui32>, tensor<4x2xui32>) -> ()

  %in_i1 = stablehlo.constant dense<false> : tensor<4x2xi1>
  %upd_i1 = stablehlo.constant dense<[[false, true], [false, false], [false, false], [true, false]]> : tensor<4x2xi1>
  %upd_i1_0 = stablehlo.slice %upd_i1 [0:2, 0:2] : (tensor<4x2xi1>) -> tensor<2x2xi1>
  %upd_i1_1 = stablehlo.slice %upd_i1 [2:4, 0:2] : (tensor<4x2xi1>) -> tensor<2x2xi1>
  %exp_i1 = func.call @sequential_scatter_max_i1(%in_i1, %idx, %upd_i1)
    : (tensor<4x2xi1>, tensor<4x1xi32>, tensor<4x2xi1>) -> tensor<4x2xi1>
  %res_i1:2 = "interpreter.run_parallel"(
    %in_i1, %idx0, %upd_i1_0,
    %in_i1, %idx1, %upd_i1_1
  ) {
    programs = [[@parallel_scatter_max_i1, @parallel_scatter_max_i1]]
  } : (tensor<4x2xi1>, tensor<2x1xi32>, tensor<2x2xi1>,
       tensor<4x2xi1>, tensor<2x1xi32>, tensor<2x2xi1>)
      -> (tensor<4x2xi1>, tensor<4x2xi1>)
  "check.expect_eq"(%res_i1#0, %exp_i1) : (tensor<4x2xi1>, tensor<4x2xi1>) -> ()
  "check.expect_eq"(%res_i1#1, %exp_i1) : (tensor<4x2xi1>, tensor<4x2xi1>) -> ()

  %in_add = stablehlo.constant dense<-0.000000e+00> : tensor<4x2xf32>
  %exp_add = func.call @sequential_scatter_add_neg_zero_f32(%in_add, %idx, %upd_f32)
    : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  %res_add:2 = "interpreter.run_parallel"(
    %in_add, %idx0, %upd_f32_0,
    %in_add, %idx1, %upd_f32_1
  ) {
    programs = [[@parallel_scatter_add_neg_zero_f32, @parallel_scatter_add_neg_zero_f32]]
  } : (tensor<4x2xf32>, tensor<2x1xi32>, tensor<2x2xf32>,
       tensor<4x2xf32>, tensor<2x1xi32>, tensor<2x2xf32>)
      -> (tensor<4x2xf32>, tensor<4x2xf32>)
  %exp_add_bits = stablehlo.bitcast_convert %exp_add : (tensor<4x2xf32>) -> tensor<4x2xi32>
  %res_add_bits0 = stablehlo.bitcast_convert %res_add#0 : (tensor<4x2xf32>) -> tensor<4x2xi32>
  %res_add_bits1 = stablehlo.bitcast_convert %res_add#1 : (tensor<4x2xf32>) -> tensor<4x2xi32>
  "check.expect_eq"(%res_add_bits0, %exp_add_bits) : (tensor<4x2xi32>, tensor<4x2xi32>) -> ()
  "check.expect_eq"(%res_add_bits1, %exp_add_bits) : (tensor<4x2xi32>, tensor<4x2xi32>) -> ()

  return
}
