// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

// Test 1: Multi-operand/multi-result stablehlo.optimization_barrier on a 2D mesh
// with mismatched input vs. barrier shardings and downstream arithmetic forcing
// reshards on both barrier operands and results.
func.func @parallel_barrier_2d_multi_result_reshard(
    %a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
    %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
        tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {}]>}) {
  %bar:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>, <@mesh_2_2, [{}, {"y"}]>]>
  } %a, %b : tensor<4x4xf32>, tensor<4x4xf32>
  %out0 = stablehlo.add %bar#0, %bar#1 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>
  } : tensor<4x4xf32>
  %out1 = stablehlo.subtract %bar#1, %bar#0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {}]>]>
  } : tensor<4x4xf32>
  return %out0, %out1 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func @sequential_barrier_2d_multi_result_reshard(
    %a: tensor<4x4xf32>, %b: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %bar:2 = stablehlo.optimization_barrier %a, %b : tensor<4x4xf32>, tensor<4x4xf32>
  %out0 = stablehlo.add %bar#0, %bar#1 : tensor<4x4xf32>
  %out1 = stablehlo.subtract %bar#1, %bar#0 : tensor<4x4xf32>
  return %out0, %out1 : tensor<4x4xf32>, tensor<4x4xf32>
}

// Test 2: Indivisible sharded tensor (3x5 on mesh_2, sliced from 4x5 with
// sentinel values in row 3) passing through stablehlo.optimization_barrier and
// reduced along dim 0, verifying pad-for-divisibility zero-pads across the
// barrier without leaking row 3.
func.func @parallel_barrier_indivisible_reduce(
    %arg0: tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %s = stablehlo.slice %arg0 [0:3, 0:5] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %bar = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } %s : tensor<3x5xf32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %red = "stablehlo.reduce"(%bar, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {dimensions = array<i64: 0>, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}]>]>}
    : (tensor<3x5xf32>, tensor<f32>) -> tensor<5xf32>
  return %red : tensor<5xf32>
}

func.func @sequential_barrier_indivisible_reduce(%arg0: tensor<4x5xf32>) -> tensor<5xf32> {
  %s = stablehlo.slice %arg0 [0:3, 0:5] : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %bar = stablehlo.optimization_barrier %s : tensor<3x5xf32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %red = "stablehlo.reduce"(%bar, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {dimensions = array<i64: 0>} : (tensor<3x5xf32>, tensor<f32>) -> tensor<5xf32>
  return %red : tensor<5xf32>
}

// Test 3: Mixed single-device (@single_dev_1) and tiled (@mesh_2, [{"x"}, {}])
// slots on a 2-operand stablehlo.optimization_barrier, both consumed after the
// barrier.
func.func @parallel_barrier_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %y: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
        tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %tiled = stablehlo.add %x, %y {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : tensor<4x2xf32>
  %y_sd = sdy.reshard %y <@single_dev_1, []> : tensor<4x2xf32>
  %part_id = stablehlo.partition_id : tensor<ui32>
  %part_id_f32 = stablehlo.convert %part_id : (tensor<ui32>) -> tensor<f32>
  %part_id_bc = stablehlo.broadcast_in_dim %part_id_f32, dims = [] : (tensor<f32>) -> tensor<4x2xf32>
  %c1_f = stablehlo.constant dense<1.0> : tensor<4x2xf32>
  %scale = stablehlo.add %part_id_bc, %c1_f {
    sdy.sharding = #sdy.sharding_per_value<[<@single_dev_1, []>]>
  } : tensor<4x2xf32>
  %sd = stablehlo.multiply %y_sd, %scale {
    sdy.sharding = #sdy.sharding_per_value<[<@single_dev_1, []>]>
  } : tensor<4x2xf32>
  %bar:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>, <@single_dev_1, []>]>
  } %tiled, %sd : tensor<4x2xf32>, tensor<4x2xf32>
  %out_tiled = stablehlo.add %bar#0, %bar#1 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : tensor<4x2xf32>
  %out_sd = sdy.reshard %bar#1 <@mesh_2, [{}, {}]> : tensor<4x2xf32>
  return %out_tiled, %out_sd : tensor<4x2xf32>, tensor<4x2xf32>
}

func.func @sequential_barrier_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32>, %y: tensor<4x2xf32>)
    -> (tensor<4x2xf32>, tensor<4x2xf32>) {
  %tiled = stablehlo.add %x, %y : tensor<4x2xf32>
  %c2_f = stablehlo.constant dense<2.0> : tensor<4x2xf32>
  %sd = stablehlo.multiply %y, %c2_f : tensor<4x2xf32>
  %bar:2 = stablehlo.optimization_barrier %tiled, %sd : tensor<4x2xf32>, tensor<4x2xf32>
  %out_tiled = stablehlo.add %bar#0, %bar#1 : tensor<4x2xf32>
  return %out_tiled, %bar#1 : tensor<4x2xf32>, tensor<4x2xf32>
}

// Test 4: unreduced={"x"} partial dot_general result carried through
// stablehlo.optimization_barrier before sdy.reshard reduces it to [{}, {}].
func.func @parallel_barrier_unreduced(
    %a: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>},
    %b: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %dot = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}], unreduced={"x"}>]>
  } : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %bar = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}], unreduced={"x"}>]>
  } %dot : tensor<2x3xf32>
  %res = sdy.reshard %bar <@mesh_2, [{}, {}]> : tensor<2x3xf32>
  return %res : tensor<2x3xf32>
}

func.func @sequential_barrier_unreduced(
    %a: tensor<2x4xf32>, %b: tensor<4x3xf32>) -> tensor<2x3xf32> {
  %dot = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
    : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %bar = stablehlo.optimization_barrier %dot : tensor<2x3xf32>
  return %bar : tensor<2x3xf32>
}

//--- part2.mlir

func.func @main() {
  // === Test 1: 2D multi-operand/multi-result optimization_barrier reshard ===
  %a1 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0],
    [ 5.0,  6.0,  7.0,  8.0],
    [-1.0, -2.0, -3.0, -4.0],
    [ 2.0, -3.0,  4.0, -5.0]
  ]> : tensor<4x4xf32>
  %b1 = stablehlo.constant dense<[
    [ 2.0, -1.0,  3.0, -2.0],
    [ 1.0,  2.0, -1.0,  3.0],
    [-2.0,  4.0,  1.0, -3.0],
    [ 3.0, -2.0,  2.0,  1.0]
  ]> : tensor<4x4xf32>

  %a1_00 = stablehlo.slice %a1 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a1_01 = stablehlo.slice %a1 [0:2, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a1_10 = stablehlo.slice %a1 [2:4, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a1_11 = stablehlo.slice %a1 [2:4, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>

  %b1_00 = stablehlo.slice %b1 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b1_01 = stablehlo.slice %b1 [2:4, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b1_10 = stablehlo.slice %b1 [0:2, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b1_11 = stablehlo.slice %b1 [2:4, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>

  %seq1:2 = func.call @sequential_barrier_2d_multi_result_reshard(%a1, %b1)
    : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  %pars1:8 = "interpreter.run_parallel"(
      %a1_00, %b1_00, %a1_01, %b1_01,
      %a1_10, %b1_10, %a1_11, %b1_11) {
    programs = [[@parallel_barrier_2d_multi_result_reshard,
                 @parallel_barrier_2d_multi_result_reshard,
                 @parallel_barrier_2d_multi_result_reshard,
                 @parallel_barrier_2d_multi_result_reshard]]
  } : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>,
       tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>)
    -> (tensor<2x2xf32>, tensor<2x4xf32>, tensor<2x2xf32>, tensor<2x4xf32>,
        tensor<2x2xf32>, tensor<2x4xf32>, tensor<2x2xf32>, tensor<2x4xf32>)
  %p1_0_r0 = "stablehlo.concatenate"(%pars1#0, %pars1#2) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %p1_0_r1 = "stablehlo.concatenate"(%pars1#4, %pars1#6) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %par1_0 = "stablehlo.concatenate"(%p1_0_r0, %p1_0_r1) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  %par1_1_x0 = "stablehlo.concatenate"(%pars1#1, %pars1#3) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  %par1_1_x1 = "stablehlo.concatenate"(%pars1#5, %pars1#7) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  check.expect_eq %seq1#0, %par1_0 : tensor<4x4xf32>
  check.expect_eq %seq1#1, %par1_1_x0 : tensor<4x4xf32>
  check.expect_eq %seq1#1, %par1_1_x1 : tensor<4x4xf32>

  // === Test 2: Indivisible sharded tensor through barrier + dim-0 reduce ===
  %in2 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0,  5.0],
    [-2.0,  4.0, -6.0,  8.0, -10.0],
    [ 3.0, -1.0,  2.0, -3.0,  4.0],
    [99.0, 99.0, 99.0, 99.0, 99.0]
  ]> : tensor<4x5xf32>
  %in2_s0 = stablehlo.slice %in2 [0:2, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %in2_s1 = stablehlo.slice %in2 [2:4, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %seq2 = func.call @sequential_barrier_indivisible_reduce(%in2)
    : (tensor<4x5xf32>) -> tensor<5xf32>
  %pars2:2 = "interpreter.run_parallel"(%in2_s0, %in2_s1) {
    programs = [[@parallel_barrier_indivisible_reduce,
                 @parallel_barrier_indivisible_reduce]]
  } : (tensor<2x5xf32>, tensor<2x5xf32>) -> (tensor<5xf32>, tensor<5xf32>)
  check.expect_eq %seq2, %pars2#0 : tensor<5xf32>
  check.expect_eq %seq2, %pars2#1 : tensor<5xf32>

  // === Test 3: Mixed single-device + tiled barrier operands/results ===
  %x3 = stablehlo.constant dense<[
    [ 1.0,  2.0],
    [ 3.0,  4.0],
    [-5.0,  6.0],
    [ 7.0, -8.0]
  ]> : tensor<4x2xf32>
  %y3 = stablehlo.constant dense<[
    [ 2.0, -1.0],
    [ 0.5,  1.5],
    [-2.0,  3.0],
    [ 4.0, -0.5]
  ]> : tensor<4x2xf32>
  %x3_s0 = stablehlo.slice %x3 [0:2, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %x3_s1 = stablehlo.slice %x3 [2:4, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %seq3:2 = func.call @sequential_barrier_mixed_single_device_and_tiled(%x3, %y3)
    : (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
  %pars3:4 = "interpreter.run_parallel"(%x3_s0, %y3, %x3_s1, %y3) {
    programs = [[@parallel_barrier_mixed_single_device_and_tiled,
                 @parallel_barrier_mixed_single_device_and_tiled]]
  } : (tensor<2x2xf32>, tensor<4x2xf32>, tensor<2x2xf32>, tensor<4x2xf32>)
    -> (tensor<2x2xf32>, tensor<4x2xf32>, tensor<2x2xf32>, tensor<4x2xf32>)
  %par3_0 = "stablehlo.concatenate"(%pars3#0, %pars3#2) {dimension = 0 : i64}
    : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
  check.expect_eq %seq3#0, %par3_0 : tensor<4x2xf32>
  check.expect_eq %seq3#1, %pars3#1 : tensor<4x2xf32>
  check.expect_eq %seq3#1, %pars3#3 : tensor<4x2xf32>

  // === Test 4: unreduced={"x"} carried through barrier ===
  %a4 = stablehlo.constant dense<[
    [ 1.0, -2.0,  3.0,  4.0],
    [-5.0,  6.0, -7.0,  8.0]
  ]> : tensor<2x4xf32>
  %b4 = stablehlo.constant dense<[
    [ 2.0,  1.0, -3.0],
    [-1.0,  4.0,  2.0],
    [ 3.0, -2.0,  5.0],
    [ 4.0,  3.0, -1.0]
  ]> : tensor<4x3xf32>
  %a4_s0 = stablehlo.slice %a4 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
  %a4_s1 = stablehlo.slice %a4 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
  %b4_s0 = stablehlo.slice %b4 [0:2, 0:3] : (tensor<4x3xf32>) -> tensor<2x3xf32>
  %b4_s1 = stablehlo.slice %b4 [2:4, 0:3] : (tensor<4x3xf32>) -> tensor<2x3xf32>
  %seq4 = func.call @sequential_barrier_unreduced(%a4, %b4)
    : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %pars4:2 = "interpreter.run_parallel"(%a4_s0, %b4_s0, %a4_s1, %b4_s1) {
    programs = [[@parallel_barrier_unreduced, @parallel_barrier_unreduced]]
  } : (tensor<2x2xf32>, tensor<2x3xf32>, tensor<2x2xf32>, tensor<2x3xf32>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>)
  check.expect_eq %seq4, %pars4#0 : tensor<2x3xf32>
  check.expect_eq %seq4, %pars4#1 : tensor<2x3xf32>

  return
}
