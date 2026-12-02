// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Test 1: func.call with caller/callee operand and result sharding mismatches
// on a 1D mesh, exercising insertExplicitReshardsOnCallOp and
// insertExplicitReshardsOnCallResults.
func.func private @parallel_callee_reshard(
    %a: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>},
    %b: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %prod = stablehlo.multiply %a, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<4x6xf32>
  %res = stablehlo.subtract %prod, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<4x6xf32>
  return %res : tensor<4x6xf32>
}

func.func @parallel_call_reshard(
    %x: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %y: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>}) {
  %0 = func.call @parallel_callee_reshard(%x, %y) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>} : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
  return %0 : tensor<4x6xf32>
}

func.func @sequential_call_reshard(
    %x: tensor<4x6xf32>, %y: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %prod = stablehlo.multiply %x, %y : tensor<4x6xf32>
  %res = stablehlo.subtract %prod, %y : tensor<4x6xf32>
  return %res : tensor<4x6xf32>
}

// Test 2: Multi-result func.call on a 2D mesh with cross-axis operand and
// result resharding (including a replicated call-site result).
func.func private @parallel_callee_2d_multi_result(
    %a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>},
    %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
        tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>}) {
  %sum = stablehlo.add %a, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>} : tensor<4x4xf32>
  %diff = stablehlo.subtract %a, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>]>} : tensor<4x4xf32>
  return %sum, %diff : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func @parallel_call_2d_multi_result(
    %a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
    %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
        tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>}) {
  %0:2 = func.call @parallel_callee_2d_multi_result(%a, %b) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>, <@mesh_2_2, [{}, {}]>]>} : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  return %0#0, %0#1 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func @sequential_call_2d_multi_result(
    %a: tensor<4x4xf32>, %b: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %sum = stablehlo.add %a, %b : tensor<4x4xf32>
  %diff = stablehlo.subtract %a, %b : tensor<4x4xf32>
  return %sum, %diff : tensor<4x4xf32>, tensor<4x4xf32>
}

// Test 3: Private callee with indivisible sharded IO (tensor<3x6xf32> on
// @mesh_2 [{"x"}, {}]), exercising pad-for-divisibility on private FuncOp and
// CallOp, plus multiple calls to the same private callee.
func.func private @parallel_callee_indivisible(
    %p0: tensor<3x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %p1: tensor<3x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<3x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %prod = stablehlo.multiply %p0, %p1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<3x6xf32>
  %sum = stablehlo.add %prod, %p0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<3x6xf32>
  return %sum : tensor<3x6xf32>
}

func.func @parallel_call_indivisible(
    %a: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %b: tensor<3x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<3x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %sa = stablehlo.slice %a [0:3, 0:6] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<4x6xf32>) -> tensor<3x6xf32>
  %0 = func.call @parallel_callee_indivisible(%sa, %b) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<3x6xf32>, tensor<3x6xf32>) -> tensor<3x6xf32>
  %1 = func.call @parallel_callee_indivisible(%0, %sa) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}]>]>} : (tensor<3x6xf32>, tensor<3x6xf32>) -> tensor<3x6xf32>
  return %1 : tensor<3x6xf32>
}

func.func @sequential_call_indivisible(
    %a: tensor<4x6xf32>, %b: tensor<3x6xf32>) -> tensor<3x6xf32> {
  %sa = stablehlo.slice %a [0:3, 0:6] : (tensor<4x6xf32>) -> tensor<3x6xf32>
  %p0 = stablehlo.multiply %sa, %b : tensor<3x6xf32>
  %s0 = stablehlo.add %p0, %sa : tensor<3x6xf32>
  %p1 = stablehlo.multiply %s0, %sa : tensor<3x6xf32>
  %s1 = stablehlo.add %p1, %s0 : tensor<3x6xf32>
  return %s1 : tensor<3x6xf32>
}

//--- part2.mlir

func.func @main() {
  // === Test 1: 1D func.call operand + result resharding ===
  %x1 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0,  5.0,  6.0],
    [ 7.0,  8.0,  9.0, 10.0, 11.0, 12.0],
    [13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
    [19.0, 20.0, 21.0, 22.0, 23.0, 24.0]
  ]> : tensor<4x6xf32>
  %y1 = stablehlo.constant dense<[
    [ 2.0, -1.0,  3.0,  0.5, -2.0,  4.0],
    [ 1.0,  2.5, -3.0,  4.0,  1.5, -1.0],
    [-2.0,  3.0,  1.0, -0.5,  2.0,  3.5],
    [ 0.5, -1.5,  2.0,  3.0, -4.0,  1.0]
  ]> : tensor<4x6xf32>

  %x1_s0 = stablehlo.slice %x1 [0:2, 0:6] : (tensor<4x6xf32>) -> tensor<2x6xf32>
  %x1_s1 = stablehlo.slice %x1 [2:4, 0:6] : (tensor<4x6xf32>) -> tensor<2x6xf32>
  %y1_s0 = stablehlo.slice %y1 [0:2, 0:6] : (tensor<4x6xf32>) -> tensor<2x6xf32>
  %y1_s1 = stablehlo.slice %y1 [2:4, 0:6] : (tensor<4x6xf32>) -> tensor<2x6xf32>

  %seq1 = func.call @sequential_call_reshard(%x1, %y1)
    : (tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>
  %pars1:2 = "interpreter.run_parallel"(%x1_s0, %y1_s0, %x1_s1, %y1_s1) {
    programs = [[@parallel_call_reshard, @parallel_call_reshard]]
  } : (tensor<2x6xf32>, tensor<2x6xf32>, tensor<2x6xf32>, tensor<2x6xf32>)
    -> (tensor<4x3xf32>, tensor<4x3xf32>)
  %par1 = "stablehlo.concatenate"(%pars1#0, %pars1#1) {dimension = 1 : i64}
    : (tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<4x6xf32>
  check.expect_eq %seq1, %par1 : tensor<4x6xf32>

  // === Test 2: 2D multi-result func.call ===
  %a2 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0],
    [ 5.0,  6.0,  7.0,  8.0],
    [ 9.0, 10.0, 11.0, 12.0],
    [13.0, 14.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  %b2 = stablehlo.constant dense<[
    [ 2.0,  1.0,  4.0,  3.0],
    [-1.0,  3.0, -2.0,  5.0],
    [ 6.0, -4.0,  8.0, -2.0],
    [ 3.0,  7.0, -5.0,  9.0]
  ]> : tensor<4x4xf32>

  %a2_00 = stablehlo.slice %a2 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a2_01 = stablehlo.slice %a2 [0:2, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a2_10 = stablehlo.slice %a2 [2:4, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a2_11 = stablehlo.slice %a2 [2:4, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>

  %b2_00 = stablehlo.slice %b2 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b2_01 = stablehlo.slice %b2 [2:4, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b2_10 = stablehlo.slice %b2 [0:2, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b2_11 = stablehlo.slice %b2 [2:4, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>

  %seq2:2 = func.call @sequential_call_2d_multi_result(%a2, %b2)
    : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  %pars2:8 = "interpreter.run_parallel"(
      %a2_00, %b2_00, %a2_01, %b2_01,
      %a2_10, %b2_10, %a2_11, %b2_11) {
    programs = [[@parallel_call_2d_multi_result,
                 @parallel_call_2d_multi_result,
                 @parallel_call_2d_multi_result,
                 @parallel_call_2d_multi_result]]
  } : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>,
       tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>)
    -> (tensor<2x2xf32>, tensor<4x4xf32>, tensor<2x2xf32>, tensor<4x4xf32>,
        tensor<2x2xf32>, tensor<4x4xf32>, tensor<2x2xf32>, tensor<4x4xf32>)
  %p2_r0 = "stablehlo.concatenate"(%pars2#0, %pars2#2) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %p2_r1 = "stablehlo.concatenate"(%pars2#4, %pars2#6) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %par2_0 = "stablehlo.concatenate"(%p2_r0, %p2_r1) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  check.expect_eq %seq2#0, %par2_0 : tensor<4x4xf32>
  check.expect_eq %seq2#1, %pars2#1 : tensor<4x4xf32>
  check.expect_eq %seq2#1, %pars2#3 : tensor<4x4xf32>
  check.expect_eq %seq2#1, %pars2#5 : tensor<4x4xf32>
  check.expect_eq %seq2#1, %pars2#7 : tensor<4x4xf32>

  // === Test 3: Private callee with indivisible sharded IO ===
  %b_ind = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0,  5.0,  6.0],
    [-2.0,  1.5, -1.0,  2.5, -3.0,  0.5],
    [ 4.0, -3.0,  2.0, -1.0,  5.0, -2.5]
  ]> : tensor<3x6xf32>

  %seq3 = func.call @sequential_call_indivisible(%x1, %b_ind)
    : (tensor<4x6xf32>, tensor<3x6xf32>) -> tensor<3x6xf32>
  %pars3:2 = "interpreter.run_parallel"(%x1_s0, %b_ind, %x1_s1, %b_ind) {
    programs = [[@parallel_call_indivisible, @parallel_call_indivisible]]
  } : (tensor<2x6xf32>, tensor<3x6xf32>, tensor<2x6xf32>, tensor<3x6xf32>)
    -> (tensor<3x6xf32>, tensor<3x6xf32>)
  check.expect_eq %seq3, %pars3#0 : tensor<3x6xf32>
  check.expect_eq %seq3, %pars3#1 : tensor<3x6xf32>

  return
}
