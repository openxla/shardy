// RUN: %S/run_sdy_interpreter_test.sh %s %t

//--- part1.mlir
sdy.mesh @mesh_6 = <["a"=6]>

func.func @parallel_gather(%arg0: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(1)2}, {}]>}, %arg1: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(3)2}]>}) -> (tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(3)2}, {}]>}) {
  %0 = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh_6, [{"a":(3)2}, {}]>]>} : (tensor<4x2xi32>, tensor<4xi32>) -> tensor<4x2xi32>
  return %0 : tensor<4x2xi32>
}

func.func @parallel_scatter(%arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(1)2}]>}, %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(3)2}, {}]>}, %arg2: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(3)2}]>}) -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_6, [{"a":(1)2}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %s = stablehlo.add %a, %b : tensor<i32>
    stablehlo.return %s : tensor<i32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_6, [{"a":(1)2}]>]>} : (tensor<4xi32>, tensor<4x1xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

//--- part2.mlir
func.func @main() {
  %tbl = stablehlo.constant dense<[[1, 2], [3, 4], [5, 6], [7, 8]]> : tensor<4x2xi32>
  %t0 = stablehlo.slice %tbl [0:2, 0:2] : (tensor<4x2xi32>) -> tensor<2x2xi32>
  %t1 = stablehlo.slice %tbl [2:4, 0:2] : (tensor<4x2xi32>) -> tensor<2x2xi32>
  %idx = stablehlo.constant dense<[0, 3, 1, 2]> : tensor<4xi32>
  %i0 = stablehlo.slice %idx [0:2] : (tensor<4xi32>) -> tensor<2xi32>
  %i1 = stablehlo.slice %idx [2:4] : (tensor<4xi32>) -> tensor<2xi32>
  %ge = func.call @sequential_gather(%tbl, %idx) : (tensor<4x2xi32>, tensor<4xi32>) -> tensor<4x2xi32>
  %ge0 = stablehlo.slice %ge [0:2, 0:2] : (tensor<4x2xi32>) -> tensor<2x2xi32>
  %ge1 = stablehlo.slice %ge [2:4, 0:2] : (tensor<4x2xi32>) -> tensor<2x2xi32>
  %g:6 = "interpreter.run_parallel"(%t0, %i0, %t0, %i1, %t0, %i0, %t1, %i1, %t1, %i0, %t1, %i1) {
    programs = [[@parallel_gather, @parallel_gather, @parallel_gather, @parallel_gather, @parallel_gather, @parallel_gather]]
  } : (tensor<2x2xi32>, tensor<2xi32>, tensor<2x2xi32>, tensor<2xi32>, tensor<2x2xi32>, tensor<2xi32>, tensor<2x2xi32>, tensor<2xi32>, tensor<2x2xi32>, tensor<2xi32>, tensor<2x2xi32>, tensor<2xi32>) -> (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>)
  "check.expect_eq"(%g#0, %ge0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%g#1, %ge1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%g#2, %ge0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%g#3, %ge1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%g#4, %ge0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%g#5, %ge1) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()

  %op = stablehlo.constant dense<[10, 20, 30, 40]> : tensor<4xi32>
  %o0 = stablehlo.slice %op [0:2] : (tensor<4xi32>) -> tensor<2xi32>
  %o1 = stablehlo.slice %op [2:4] : (tensor<4xi32>) -> tensor<2xi32>
  %sidx = stablehlo.constant dense<[[0], [1], [2], [3]]> : tensor<4x1xi32>
  %si0 = stablehlo.slice %sidx [0:2, 0:1] : (tensor<4x1xi32>) -> tensor<2x1xi32>
  %si1 = stablehlo.slice %sidx [2:4, 0:1] : (tensor<4x1xi32>) -> tensor<2x1xi32>
  %upd = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi32>
  %u0 = stablehlo.slice %upd [0:2] : (tensor<4xi32>) -> tensor<2xi32>
  %u1 = stablehlo.slice %upd [2:4] : (tensor<4xi32>) -> tensor<2xi32>
  %se = func.call @sequential_scatter(%op, %sidx, %upd) : (tensor<4xi32>, tensor<4x1xi32>, tensor<4xi32>) -> tensor<4xi32>
  %se0 = stablehlo.slice %se [0:2] : (tensor<4xi32>) -> tensor<2xi32>
  %se1 = stablehlo.slice %se [2:4] : (tensor<4xi32>) -> tensor<2xi32>
  %s:6 = "interpreter.run_parallel"(%o0, %si0, %u0, %o0, %si1, %u1, %o0, %si0, %u0, %o1, %si1, %u1, %o1, %si0, %u0, %o1, %si1, %u1) {
    programs = [[@parallel_scatter, @parallel_scatter, @parallel_scatter, @parallel_scatter, @parallel_scatter, @parallel_scatter]]
  } : (tensor<2xi32>, tensor<2x1xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2x1xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2x1xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2x1xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2x1xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2x1xi32>, tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>)
  "check.expect_eq"(%s#0, %se0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%s#1, %se0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%s#2, %se0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%s#3, %se1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%s#4, %se1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%s#5, %se1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  return
}
