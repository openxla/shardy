// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true --partition_count=4

//--- part1.mlir

sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Case 1: Multi-operand argmax reduction over an indivisible sharded dimension
// ("y" on dim 5) with a sharded batch dimension ("x" on dim 3), distinct
// non-zero init values (-inf, INT_MAX), negative values, and deterministic
// tie-breaking on index. Exercises per-input init padding in
// PadForDivisibility and the multi-result reshape + all_gather + reduce
// lowering in ConvertGlobalToLocal.
func.func @parallel_reduce_argmax_indivisible_2d(
    %vals: tensor<3x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>},
    %idxs: tensor<3x5xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>})
    -> (tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}]>},
        tensor<3xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}]>}) {
  %vals_sharded = sdy.reshard %vals <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xf32>
  %idxs_sharded = sdy.reshard %idxs <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xi32>
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %int_max = stablehlo.constant dense<2147483647> : tensor<i32>
  %red:2 = stablehlo.reduce(%vals_sharded init: %neg_inf), (%idxs_sharded init: %int_max) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}]>, <@mesh_2_2, [{"x"}]>]>}
      : (tensor<3x5xf32>, tensor<3x5xi32>, tensor<f32>, tensor<i32>) -> (tensor<3xf32>, tensor<3xi32>)
    reducer(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>) (%lhs_i: tensor<i32>, %rhs_i: tensor<i32>) {
      %gt = stablehlo.compare GT, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %eq = stablehlo.compare EQ, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %lt_idx = stablehlo.compare LT, %lhs_i, %rhs_i : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %tie = stablehlo.and %eq, %lt_idx : tensor<i1>
      %take_lhs = stablehlo.or %gt, %tie : tensor<i1>
      %out_v = stablehlo.select %take_lhs, %lhs_v, %rhs_v : tensor<i1>, tensor<f32>
      %out_i = stablehlo.select %take_lhs, %lhs_i, %rhs_i : tensor<i1>, tensor<i32>
      stablehlo.return %out_v, %out_i : tensor<f32>, tensor<i32>
    }
  %out_v = sdy.reshard %red#0 <@mesh_2_2, [{}]> : tensor<3xf32>
  %out_i = sdy.reshard %red#1 <@mesh_2_2, [{}]> : tensor<3xi32>
  return %out_v, %out_i : tensor<3xf32>, tensor<3xi32>
}

func.func @sequential_reduce_argmax_indivisible_2d(
    %vals: tensor<3x5xf32>, %idxs: tensor<3x5xi32>) -> (tensor<3xf32>, tensor<3xi32>) {
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %int_max = stablehlo.constant dense<2147483647> : tensor<i32>
  %red:2 = stablehlo.reduce(%vals init: %neg_inf), (%idxs init: %int_max) across dimensions = [1]
      : (tensor<3x5xf32>, tensor<3x5xi32>, tensor<f32>, tensor<i32>) -> (tensor<3xf32>, tensor<3xi32>)
    reducer(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>) (%lhs_i: tensor<i32>, %rhs_i: tensor<i32>) {
      %gt = stablehlo.compare GT, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %eq = stablehlo.compare EQ, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %lt_idx = stablehlo.compare LT, %lhs_i, %rhs_i : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %tie = stablehlo.and %eq, %lt_idx : tensor<i1>
      %take_lhs = stablehlo.or %gt, %tie : tensor<i1>
      %out_v = stablehlo.select %take_lhs, %lhs_v, %rhs_v : tensor<i1>, tensor<f32>
      %out_i = stablehlo.select %take_lhs, %lhs_i, %rhs_i : tensor<i1>, tensor<i32>
      stablehlo.return %out_v, %out_i : tensor<f32>, tensor<i32>
    }
  return %red#0, %red#1 : tensor<3xf32>, tensor<3xi32>
}

// Case 2: Multi-operand argmax reduction over all dimensions to rank-0 scalar
// outputs on a 2D mesh with indivisible dimensions and distinct non-zero init
// values, exercising gatherDim = 0 (tensor<1> -> tensor<4>) in
// ConvertGlobalToLocal.
func.func @parallel_reduce_argmax_scalar_indivisible(
    %vals: tensor<3x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>},
    %idxs: tensor<3x5xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>})
    -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_2_2, []>},
        tensor<i32> {sdy.sharding = #sdy.sharding<@mesh_2_2, []>}) {
  %vals_sharded = sdy.reshard %vals <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xf32>
  %idxs_sharded = sdy.reshard %idxs <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xi32>
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %int_max = stablehlo.constant dense<2147483647> : tensor<i32>
  %red:2 = stablehlo.reduce(%vals_sharded init: %neg_inf), (%idxs_sharded init: %int_max) across dimensions = [0, 1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, []>, <@mesh_2_2, []>]>}
      : (tensor<3x5xf32>, tensor<3x5xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>) (%lhs_i: tensor<i32>, %rhs_i: tensor<i32>) {
      %gt = stablehlo.compare GT, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %eq = stablehlo.compare EQ, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %lt_idx = stablehlo.compare LT, %lhs_i, %rhs_i : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %tie = stablehlo.and %eq, %lt_idx : tensor<i1>
      %take_lhs = stablehlo.or %gt, %tie : tensor<i1>
      %out_v = stablehlo.select %take_lhs, %lhs_v, %rhs_v : tensor<i1>, tensor<f32>
      %out_i = stablehlo.select %take_lhs, %lhs_i, %rhs_i : tensor<i1>, tensor<i32>
      stablehlo.return %out_v, %out_i : tensor<f32>, tensor<i32>
    }
  return %red#0, %red#1 : tensor<f32>, tensor<i32>
}

func.func @sequential_reduce_argmax_scalar_indivisible(
    %vals: tensor<3x5xf32>, %idxs: tensor<3x5xi32>) -> (tensor<f32>, tensor<i32>) {
  %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %int_max = stablehlo.constant dense<2147483647> : tensor<i32>
  %red:2 = stablehlo.reduce(%vals init: %neg_inf), (%idxs init: %int_max) across dimensions = [0, 1]
      : (tensor<3x5xf32>, tensor<3x5xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
    reducer(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>) (%lhs_i: tensor<i32>, %rhs_i: tensor<i32>) {
      %gt = stablehlo.compare GT, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %eq = stablehlo.compare EQ, %lhs_v, %rhs_v : (tensor<f32>, tensor<f32>) -> tensor<i1>
      %lt_idx = stablehlo.compare LT, %lhs_i, %rhs_i : (tensor<i32>, tensor<i32>) -> tensor<i1>
      %tie = stablehlo.and %eq, %lt_idx : tensor<i1>
      %take_lhs = stablehlo.or %gt, %tie : tensor<i1>
      %out_v = stablehlo.select %take_lhs, %lhs_v, %rhs_v : tensor<i1>, tensor<f32>
      %out_i = stablehlo.select %take_lhs, %lhs_i, %rhs_i : tensor<i1>, tensor<i32>
      stablehlo.return %out_v, %out_i : tensor<f32>, tensor<i32>
    }
  return %red#0, %red#1 : tensor<f32>, tensor<i32>
}

//--- part2.mlir

func.func @main() {
  // === Case 1: 2D argmax (row 0 positive with cross-shard tie, row 1 all negative, row 2 tie on later shard) ===
  %vals1 = stablehlo.constant dense<[
    [ 1.5,  3.0, -2.0,  3.0,  0.5],
    [-4.0, -2.5, -9.0, -1.5, -3.0],
    [-1.0,  2.0,  2.0,  1.0, -5.0]
  ]> : tensor<3x5xf32>
  %idxs1 = stablehlo.constant dense<[
    [10, 11, 12, 13, 14],
    [20, 21, 22, 23, 24],
    [30, 31, 32, 33, 34]
  ]> : tensor<3x5xi32>

  %seq1:2 = func.call @sequential_reduce_argmax_indivisible_2d(%vals1, %idxs1)
      : (tensor<3x5xf32>, tensor<3x5xi32>) -> (tensor<3xf32>, tensor<3xi32>)
  %par1:8 = "interpreter.run_parallel"(
      %vals1, %idxs1, %vals1, %idxs1, %vals1, %idxs1, %vals1, %idxs1) {
    programs = [[@parallel_reduce_argmax_indivisible_2d,
                 @parallel_reduce_argmax_indivisible_2d,
                 @parallel_reduce_argmax_indivisible_2d,
                 @parallel_reduce_argmax_indivisible_2d]]
  } : (tensor<3x5xf32>, tensor<3x5xi32>, tensor<3x5xf32>, tensor<3x5xi32>,
       tensor<3x5xf32>, tensor<3x5xi32>, tensor<3x5xf32>, tensor<3x5xi32>)
    -> (tensor<3xf32>, tensor<3xi32>, tensor<3xf32>, tensor<3xi32>,
        tensor<3xf32>, tensor<3xi32>, tensor<3xf32>, tensor<3xi32>)
  check.expect_eq %par1#0, %seq1#0 : tensor<3xf32>
  check.expect_eq %par1#1, %seq1#1 : tensor<3xi32>
  check.expect_eq %par1#2, %seq1#0 : tensor<3xf32>
  check.expect_eq %par1#3, %seq1#1 : tensor<3xi32>
  check.expect_eq %par1#4, %seq1#0 : tensor<3xf32>
  check.expect_eq %par1#5, %seq1#1 : tensor<3xi32>
  check.expect_eq %par1#6, %seq1#0 : tensor<3xf32>
  check.expect_eq %par1#7, %seq1#1 : tensor<3xi32>

  // === Case 2: Rank-0 scalar argmax with all-negative values (global max = -1.5, index = 23) ===
  %vals2 = stablehlo.constant dense<[
    [-8.0, -5.0, -2.0, -9.0, -7.0],
    [-4.0, -2.5, -9.0, -1.5, -3.0],
    [-6.0, -1.5, -3.5, -4.5, -8.5]
  ]> : tensor<3x5xf32>

  %seq2:2 = func.call @sequential_reduce_argmax_scalar_indivisible(%vals2, %idxs1)
      : (tensor<3x5xf32>, tensor<3x5xi32>) -> (tensor<f32>, tensor<i32>)
  %par2:8 = "interpreter.run_parallel"(
      %vals2, %idxs1, %vals2, %idxs1, %vals2, %idxs1, %vals2, %idxs1) {
    programs = [[@parallel_reduce_argmax_scalar_indivisible,
                 @parallel_reduce_argmax_scalar_indivisible,
                 @parallel_reduce_argmax_scalar_indivisible,
                 @parallel_reduce_argmax_scalar_indivisible]]
  } : (tensor<3x5xf32>, tensor<3x5xi32>, tensor<3x5xf32>, tensor<3x5xi32>,
       tensor<3x5xf32>, tensor<3x5xi32>, tensor<3x5xf32>, tensor<3x5xi32>)
    -> (tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>,
        tensor<f32>, tensor<i32>, tensor<f32>, tensor<i32>)
  check.expect_eq %par2#0, %seq2#0 : tensor<f32>
  check.expect_eq %par2#1, %seq2#1 : tensor<i32>
  check.expect_eq %par2#2, %seq2#0 : tensor<f32>
  check.expect_eq %par2#3, %seq2#1 : tensor<i32>
  check.expect_eq %par2#4, %seq2#0 : tensor<f32>
  check.expect_eq %par2#5, %seq2#1 : tensor<i32>
  check.expect_eq %par2#6, %seq2#0 : tensor<f32>
  check.expect_eq %par2#7, %seq2#1 : tensor<i32>

  return
}
