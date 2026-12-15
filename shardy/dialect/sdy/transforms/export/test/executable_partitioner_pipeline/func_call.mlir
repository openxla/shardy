// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

// Test 1: Caller/callee sharding mismatch on 1D mesh (both argument and result
// mismatches) with a reduction collective inside the callee.
func.func private @callee_mismatch(
    %a: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>},
    %b: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %row_sum = "stablehlo.reduce"(%a, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {dimensions = array<i64: 1>, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}]>]>} : (tensor<4x2xf32>, tensor<f32>) -> tensor<4xf32>
  %row_bc = stablehlo.broadcast_in_dim %row_sum, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<4xf32>) -> tensor<4x2xf32>
  %out = stablehlo.add %row_bc, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<4x2xf32>
  return %out : tensor<4x2xf32>
}

func.func @parallel_call_mismatch(
    %a: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %b: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>}) {
  %0 = func.call @callee_mismatch(%a, %b) {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func private @seq_callee_mismatch(
    %a: tensor<4x2xf32>, %b: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %row_sum = "stablehlo.reduce"(%a, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {dimensions = array<i64: 1>} : (tensor<4x2xf32>, tensor<f32>) -> tensor<4xf32>
  %row_bc = stablehlo.broadcast_in_dim %row_sum, dims = [0] : (tensor<4xf32>) -> tensor<4x2xf32>
  %out = stablehlo.add %row_bc, %b : tensor<4x2xf32>
  return %out : tensor<4x2xf32>
}

func.func @sequential_call_mismatch(
    %a: tensor<4x2xf32>, %b: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %0 = func.call @seq_callee_mismatch(%a, %b)
      : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// Test 2: 2D mesh multi-result func.call returning two sharded tensors with
// collectives inside the callee and post-call resharding on both results.
func.func private @callee_2d_multi_result(
    %x: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
    %y: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
        tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>}) {
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %row_sum = "stablehlo.reduce"(%x, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {dimensions = array<i64: 1>, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}]>]>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
  %row_bc = stablehlo.broadcast_in_dim %row_sum, dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>} : (tensor<4xf32>) -> tensor<4x4xf32>
  %col_sum = "stablehlo.reduce"(%y, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {dimensions = array<i64: 0>, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}]>]>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
  %col_bc = stablehlo.broadcast_in_dim %col_sum, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>]>} : (tensor<4xf32>) -> tensor<4x4xf32>
  %xy = stablehlo.add %x, %y {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>} : tensor<4x4xf32>
  %out0 = stablehlo.add %xy, %row_bc {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>} : tensor<4x4xf32>
  %out1 = stablehlo.subtract %y, %col_bc {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>]>} : tensor<4x4xf32>
  return %out0, %out1 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func @parallel_call_2d_multi_result(
    %a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
    %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>},
        tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}]>}) {
  %0:2 = func.call @callee_2d_multi_result(%a, %b) {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>, <@mesh_2_2, [{"x"}, {}]>]>
  } : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  return %0#0, %0#1 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func private @seq_callee_2d_multi_result(
    %x: tensor<4x4xf32>, %y: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %row_sum = "stablehlo.reduce"(%x, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {dimensions = array<i64: 1>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
  %row_bc = stablehlo.broadcast_in_dim %row_sum, dims = [0] : (tensor<4xf32>) -> tensor<4x4xf32>
  %col_sum = "stablehlo.reduce"(%y, %cf0) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) {dimensions = array<i64: 0>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<4xf32>
  %col_bc = stablehlo.broadcast_in_dim %col_sum, dims = [1] : (tensor<4xf32>) -> tensor<4x4xf32>
  %xy = stablehlo.add %x, %y : tensor<4x4xf32>
  %out0 = stablehlo.add %xy, %row_bc : tensor<4x4xf32>
  %out1 = stablehlo.subtract %y, %col_bc : tensor<4x4xf32>
  return %out0, %out1 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func @sequential_call_2d_multi_result(
    %a: tensor<4x4xf32>, %b: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %0:2 = func.call @seq_callee_2d_multi_result(%a, %b)
      : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  return %0#0, %0#1 : tensor<4x4xf32>, tensor<4x4xf32>
}

// Test 3: Private callee with indivisible dimension (3x5 on mesh_2) sliced from
// a divisible 4x5 caller input and padded back to 4x5 after func.call.
func.func private @callee_indivisible(
    %x: tensor<3x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<3x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %c2 = stablehlo.constant dense<2.0> : tensor<3x5xf32>
  %scaled = stablehlo.multiply %x, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<3x5xf32>
  %gathered = sdy.reshard %scaled <@mesh_2, [{}, {}]> : tensor<3x5xf32>
  %res = sdy.reshard %gathered <@mesh_2, [{"x"}, {}]> : tensor<3x5xf32>
  return %res : tensor<3x5xf32>
}

func.func @parallel_call_indivisible(
    %arg0: tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %sliced = stablehlo.slice %arg0 [0:3, 0:5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %call = func.call @callee_indivisible(%sliced) {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<3x5xf32>) -> tensor<3x5xf32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %out = stablehlo.pad %call, %cf0, low = [0, 0], high = [1, 0], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<3x5xf32>, tensor<f32>) -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

func.func private @seq_callee_indivisible(
    %x: tensor<3x5xf32>) -> tensor<3x5xf32> {
  %c2 = stablehlo.constant dense<2.0> : tensor<3x5xf32>
  %res = stablehlo.multiply %x, %c2 : tensor<3x5xf32>
  return %res : tensor<3x5xf32>
}

func.func @sequential_call_indivisible(
    %arg0: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %sliced = stablehlo.slice %arg0 [0:3, 0:5] : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %call = func.call @seq_callee_indivisible(%sliced) : (tensor<3x5xf32>) -> tensor<3x5xf32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %out = stablehlo.pad %call, %cf0, low = [0, 0], high = [1, 0], interior = [0, 0]
      : (tensor<3x5xf32>, tensor<f32>) -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

// Test 4: Mixed single-device (@single_dev_1) + tiled (@mesh_2) func.call
// operands and results.
func.func private @callee_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %y: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<4x2xf32>, tensor<4x2xf32>) {
  %c2 = stablehlo.constant dense<2.0> : tensor<4x2xf32>
  %y_sd = sdy.reshard %y <@single_dev_1, []> : tensor<4x2xf32>
  %sd_mul = stablehlo.multiply %y_sd, %c2 {
    sdy.sharding = #sdy.sharding_per_value<[<@single_dev_1, []>]>
  } : tensor<4x2xf32>
  %sd_repl = sdy.reshard %sd_mul <@mesh_2, [{}, {}]> : tensor<4x2xf32>
  %tiled_add = stablehlo.add %x, %sd_repl {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : tensor<4x2xf32>
  %tiled_repl = sdy.reshard %tiled_add <@mesh_2, [{}, {}]> : tensor<4x2xf32>
  return %tiled_repl, %sd_repl : tensor<4x2xf32>, tensor<4x2xf32>
}

func.func @parallel_call_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %y: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
        tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %y_sd = sdy.reshard %y <@single_dev_1, []> : tensor<4x2xf32>
  %in_sd = stablehlo.negate %y_sd {
    sdy.sharding = #sdy.sharding_per_value<[<@single_dev_1, []>]>
  } : tensor<4x2xf32>
  %call:2 = func.call @callee_mixed_single_device_and_tiled(%x, %in_sd) {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}]>, <@single_dev_1, []>]>
  } : (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
  %out_tiled = sdy.reshard %call#0 <@mesh_2, [{"x"}, {}]> : tensor<4x2xf32>
  %out_sd = sdy.reshard %call#1 <@mesh_2, [{}, {}]> : tensor<4x2xf32>
  return %out_tiled, %out_sd : tensor<4x2xf32>, tensor<4x2xf32>
}

func.func private @seq_callee_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32>, %y: tensor<4x2xf32>)
    -> (tensor<4x2xf32>, tensor<4x2xf32>) {
  %c2 = stablehlo.constant dense<2.0> : tensor<4x2xf32>
  %sd_mul = stablehlo.multiply %y, %c2 : tensor<4x2xf32>
  %tiled_add = stablehlo.add %x, %sd_mul : tensor<4x2xf32>
  return %tiled_add, %sd_mul : tensor<4x2xf32>, tensor<4x2xf32>
}

func.func @sequential_call_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32>, %y: tensor<4x2xf32>)
    -> (tensor<4x2xf32>, tensor<4x2xf32>) {
  %in_sd = stablehlo.negate %y : tensor<4x2xf32>
  %call:2 = func.call @seq_callee_mixed_single_device_and_tiled(%x, %in_sd)
      : (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
  return %call#0, %call#1 : tensor<4x2xf32>, tensor<4x2xf32>
}

//--- part2.mlir

func.func @main() {
  // === Test 1: Caller/callee sharding mismatch on 1D mesh ===
  %a1 = stablehlo.constant dense<[
    [ 1.0,  2.0],
    [-3.0,  4.0],
    [ 5.0, -6.0],
    [ 7.0,  8.0]
  ]> : tensor<4x2xf32>
  %b1 = stablehlo.constant dense<[
    [ 0.5, -1.5],
    [ 2.5, -3.5],
    [-4.5,  5.5],
    [ 6.5, -7.5]
  ]> : tensor<4x2xf32>
  %a1_s0 = stablehlo.slice %a1 [0:2, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %a1_s1 = stablehlo.slice %a1 [2:4, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %b1_s0 = stablehlo.slice %b1 [0:4, 0:1] : (tensor<4x2xf32>) -> tensor<4x1xf32>
  %b1_s1 = stablehlo.slice %b1 [0:4, 1:2] : (tensor<4x2xf32>) -> tensor<4x1xf32>
  %seq1 = func.call @sequential_call_mismatch(%a1, %b1)
      : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  %pars1:2 = "interpreter.run_parallel"(%a1_s0, %b1_s0, %a1_s1, %b1_s1) {
    programs = [[@parallel_call_mismatch, @parallel_call_mismatch]]
  } : (tensor<2x2xf32>, tensor<4x1xf32>, tensor<2x2xf32>, tensor<4x1xf32>)
    -> (tensor<4x1xf32>, tensor<4x1xf32>)
  %par1 = "stablehlo.concatenate"(%pars1#0, %pars1#1) {dimension = 1 : i64}
      : (tensor<4x1xf32>, tensor<4x1xf32>) -> tensor<4x2xf32>
  check.expect_eq %seq1, %par1 : tensor<4x2xf32>

  // === Test 2: 2D mesh multi-result func.call ===
  %a2 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0],
    [ 5.0,  6.0,  7.0,  8.0],
    [-1.0, -2.0, -3.0, -4.0],
    [ 2.0, -3.0,  4.0, -5.0]
  ]> : tensor<4x4xf32>
  %b2 = stablehlo.constant dense<[
    [ 2.0, -1.0,  3.0, -2.0],
    [ 1.0,  2.0, -1.0,  3.0],
    [-2.0,  4.0,  1.0, -3.0],
    [ 3.0, -2.0,  2.0,  1.0]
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
    -> (tensor<2x2xf32>, tensor<2x4xf32>, tensor<2x2xf32>, tensor<2x4xf32>,
        tensor<2x2xf32>, tensor<2x4xf32>, tensor<2x2xf32>, tensor<2x4xf32>)
  %p2_0_r0 = "stablehlo.concatenate"(%pars2#0, %pars2#4) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %p2_0_r1 = "stablehlo.concatenate"(%pars2#2, %pars2#6) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %par2_0 = "stablehlo.concatenate"(%p2_0_r0, %p2_0_r1) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  %par2_1_a = "stablehlo.concatenate"(%pars2#1, %pars2#5) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  %par2_1_b = "stablehlo.concatenate"(%pars2#3, %pars2#7) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  check.expect_eq %seq2#0, %par2_0 : tensor<4x4xf32>
  check.expect_eq %seq2#1, %par2_1_a : tensor<4x4xf32>
  check.expect_eq %seq2#1, %par2_1_b : tensor<4x4xf32>

  // === Test 3: Private callee with indivisible dimension (3x5 on mesh_2) ===
  %in3 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0,  5.0],
    [-2.0,  4.0, -6.0,  8.0, -10.0],
    [ 3.0, -1.0,  2.0, -3.0,  4.0],
    [99.0, 99.0, 99.0, 99.0, 99.0]
  ]> : tensor<4x5xf32>
  %in3_s0 = stablehlo.slice %in3 [0:2, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %in3_s1 = stablehlo.slice %in3 [2:4, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %seq3 = func.call @sequential_call_indivisible(%in3)
      : (tensor<4x5xf32>) -> tensor<4x5xf32>
  %pars3:2 = "interpreter.run_parallel"(%in3_s0, %in3_s1) {
    programs = [[@parallel_call_indivisible, @parallel_call_indivisible]]
  } : (tensor<2x5xf32>, tensor<2x5xf32>) -> (tensor<2x5xf32>, tensor<2x5xf32>)
  %par3 = "stablehlo.concatenate"(%pars3#0, %pars3#1) {dimension = 0 : i64}
      : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<4x5xf32>
  check.expect_eq %seq3, %par3 : tensor<4x5xf32>

  // === Test 4: Mixed single-device + tiled func.call operands/results ===
  %x4 = stablehlo.constant dense<[
    [ 1.0,  2.0],
    [ 3.0,  4.0],
    [-5.0,  6.0],
    [ 7.0, -8.0]
  ]> : tensor<4x2xf32>
  %y4 = stablehlo.constant dense<[
    [ 2.0, -1.0],
    [ 0.5,  1.5],
    [-2.0,  3.0],
    [ 4.0, -0.5]
  ]> : tensor<4x2xf32>
  %x4_s0 = stablehlo.slice %x4 [0:2, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %x4_s1 = stablehlo.slice %x4 [2:4, 0:2] : (tensor<4x2xf32>) -> tensor<2x2xf32>
  %seq4:2 = func.call @sequential_call_mixed_single_device_and_tiled(%x4, %y4)
      : (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
  %pars4:4 = "interpreter.run_parallel"(%x4_s0, %y4, %x4_s1, %y4) {
    programs = [[@parallel_call_mixed_single_device_and_tiled,
                 @parallel_call_mixed_single_device_and_tiled]]
  } : (tensor<2x2xf32>, tensor<4x2xf32>, tensor<2x2xf32>, tensor<4x2xf32>)
    -> (tensor<2x2xf32>, tensor<4x2xf32>, tensor<2x2xf32>, tensor<4x2xf32>)
  %par4_0 = "stablehlo.concatenate"(%pars4#0, %pars4#2) {dimension = 0 : i64}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
  check.expect_eq %seq4#0, %par4_0 : tensor<4x2xf32>
  check.expect_eq %seq4#1, %pars4#1 : tensor<4x2xf32>
  check.expect_eq %seq4#1, %pars4#3 : tensor<4x2xf32>

  return
}
