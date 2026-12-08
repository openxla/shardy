// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

// Test 1: Indivisible loop-carried sharded tensor (3x5 on mesh_2) with a
// reduction across the padded dim and a pad+slice permutation op across 3
// iterations.
func.func @parallel_while_indivisible_halo(
    %arg0: tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %init = stablehlo.slice %arg0 [0:3, 0:5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %w:2 = stablehlo.while(%iter_i = %c0, %iter_x = %init) : tensor<i32>, tensor<3x5xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, []>, <@mesh_2, [{"x"}, {}]>]>}
  cond {
    %cond = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %sum_cols = "stablehlo.reduce"(%iter_x, %cf0) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {dimensions = array<i64: 0>, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}]>]>} : (tensor<3x5xf32>, tensor<f32>) -> tensor<5xf32>
    %sum_bc = stablehlo.broadcast_in_dim %sum_cols, dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<5xf32>) -> tensor<3x5xf32>
    %padded = stablehlo.pad %iter_x, %cf0, low = [1, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<3x5xf32>, tensor<f32>) -> tensor<5x5xf32>
    %shifted = stablehlo.slice %padded [2:5, 0:5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<5x5xf32>) -> tensor<3x5xf32>
    %next_x = stablehlo.add %shifted, %sum_bc {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<3x5xf32>
    stablehlo.return %next_i, %next_x : tensor<i32>, tensor<3x5xf32>
  }
  %out = stablehlo.pad %w#1, %cf0, low = [0, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}]>]>} : (tensor<3x5xf32>, tensor<f32>) -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

func.func @sequential_while_indivisible_halo(%arg0: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %init = stablehlo.slice %arg0 [0:3, 0:5] : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %w:2 = stablehlo.while(%iter_i = %c0, %iter_x = %init) : tensor<i32>, tensor<3x5xf32>
  cond {
    %cond = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %sum_cols = "stablehlo.reduce"(%iter_x, %cf0) ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %s = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {dimensions = array<i64: 0>} : (tensor<3x5xf32>, tensor<f32>) -> tensor<5xf32>
    %sum_bc = stablehlo.broadcast_in_dim %sum_cols, dims = [1] : (tensor<5xf32>) -> tensor<3x5xf32>
    %padded = stablehlo.pad %iter_x, %cf0, low = [1, 0], high = [1, 0], interior = [0, 0] : (tensor<3x5xf32>, tensor<f32>) -> tensor<5x5xf32>
    %shifted = stablehlo.slice %padded [2:5, 0:5] : (tensor<5x5xf32>) -> tensor<3x5xf32>
    %next_x = stablehlo.add %shifted, %sum_bc : tensor<3x5xf32>
    stablehlo.return %next_i, %next_x : tensor<i32>, tensor<3x5xf32>
  }
  %out = stablehlo.pad %w#1, %cf0, low = [0, 0], high = [1, 0], interior = [0, 0] : (tensor<3x5xf32>, tensor<f32>) -> tensor<4x5xf32>
  return %out : tensor<4x5xf32>
}

// Test 2: 2D mesh multi-result stablehlo.while with captured sharded tensor and
// cross-iteration resharding across cond/body boundaries.
func.func @parallel_while_2d_multi_result_captured(
    %a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
    %b: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>},
    %cap: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}]>})
    -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
        tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>}) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %cf_min = stablehlo.constant dense<-1000000.0> : tensor<f32>
  %w:3 = stablehlo.while(%iter_i = %c0, %iter_x = %a, %iter_y = %b)
      : tensor<i32>, tensor<4x4xf32>, tensor<4x4xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, []>, <@mesh_2_2, [{"x"}, {"y"}]>, <@mesh_2_2, [{"y"}, {"x"}]>]>}
  cond {
    %lt = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %sum_x = "stablehlo.reduce"(%iter_x, %cf0) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {dimensions = array<i64: 0, 1>, sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, []>]>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<f32>
    %gt = stablehlo.compare GT, %sum_x, %cf_min : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %cond = stablehlo.and %lt, %gt : tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %next_x = stablehlo.add %iter_x, %iter_y {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>]>} : tensor<4x4xf32>
    %scaled_y = stablehlo.multiply %iter_y, %cap {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {}]>]>} : tensor<4x4xf32>
    %next_y = stablehlo.subtract %scaled_y, %iter_x {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>} : tensor<4x4xf32>
    stablehlo.return %next_i, %next_x, %next_y : tensor<i32>, tensor<4x4xf32>, tensor<4x4xf32>
  }
  return %w#1, %w#2 : tensor<4x4xf32>, tensor<4x4xf32>
}

func.func @sequential_while_2d_multi_result_captured(
    %a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %cap: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %cf0 = stablehlo.constant dense<0.0> : tensor<f32>
  %cf_min = stablehlo.constant dense<-1000000.0> : tensor<f32>
  %w:3 = stablehlo.while(%iter_i = %c0, %iter_x = %a, %iter_y = %b)
      : tensor<i32>, tensor<4x4xf32>, tensor<4x4xf32>
  cond {
    %lt = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    %sum_x = "stablehlo.reduce"(%iter_x, %cf0) ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) {dimensions = array<i64: 0, 1>} : (tensor<4x4xf32>, tensor<f32>) -> tensor<f32>
    %gt = stablehlo.compare GT, %sum_x, %cf_min : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %cond = stablehlo.and %lt, %gt : tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %next_x = stablehlo.add %iter_x, %iter_y : tensor<4x4xf32>
    %scaled_y = stablehlo.multiply %iter_y, %cap : tensor<4x4xf32>
    %next_y = stablehlo.subtract %scaled_y, %iter_x : tensor<4x4xf32>
    stablehlo.return %next_i, %next_x, %next_y : tensor<i32>, tensor<4x4xf32>, tensor<4x4xf32>
  }
  return %w#1, %w#2 : tensor<4x4xf32>, tensor<4x4xf32>
}

// Test 3: unreduced={"x"} loop-carried state in stablehlo.while across 3
// iterations, reduced after the loop.
func.func @parallel_while_unreduced(
    %a: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>},
    %b: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %init_dot = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}], unreduced={"x"}>]>}
      : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %w:2 = stablehlo.while(%iter_i = %c0, %iter_acc = %init_dot) : tensor<i32>, tensor<2x3xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, []>, <@mesh_2, [{}, {}], unreduced={"x"}>]>}
  cond {
    %cond = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %i_f = stablehlo.convert %next_i : (tensor<i32>) -> tensor<f32>
    %i_bc = stablehlo.broadcast_in_dim %i_f, dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}]>]>} : (tensor<f32>) -> tensor<2x4xf32>
    %a_scaled = stablehlo.multiply %a, %i_bc {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>} : tensor<2x4xf32>
    %step_dot = stablehlo.dot_general %a_scaled, %b, contracting_dims = [1] x [0]
        {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}], unreduced={"x"}>]>}
        : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
    %next_acc = stablehlo.add %iter_acc, %step_dot
        {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}], unreduced={"x"}>]>}
        : tensor<2x3xf32>
    stablehlo.return %next_i, %next_acc : tensor<i32>, tensor<2x3xf32>
  }
  %res = sdy.reshard %w#1 <@mesh_2, [{}, {}]> : tensor<2x3xf32>
  return %res : tensor<2x3xf32>
}

func.func @sequential_while_unreduced(
    %a: tensor<2x4xf32>, %b: tensor<4x3xf32>) -> tensor<2x3xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %init_dot = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0]
      : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %w:2 = stablehlo.while(%iter_i = %c0, %iter_acc = %init_dot) : tensor<i32>, tensor<2x3xf32>
  cond {
    %cond = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %i_f = stablehlo.convert %next_i : (tensor<i32>) -> tensor<f32>
    %i_bc = stablehlo.broadcast_in_dim %i_f, dims = [] : (tensor<f32>) -> tensor<2x4xf32>
    %a_scaled = stablehlo.multiply %a, %i_bc : tensor<2x4xf32>
    %step_dot = stablehlo.dot_general %a_scaled, %b, contracting_dims = [1] x [0]
        : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
    %next_acc = stablehlo.add %iter_acc, %step_dot : tensor<2x3xf32>
    stablehlo.return %next_i, %next_acc : tensor<i32>, tensor<2x3xf32>
  }
  return %w#1 : tensor<2x3xf32>
}

// Test 4: Mixed single-device (@single_dev_1) + tiled (@mesh_2, [{"x"}, {}])
// + replicated loop counter ([]) operands/results on stablehlo.while.
func.func @parallel_while_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %y: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
        tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c2_f = stablehlo.constant dense<2.0> : tensor<4x2xf32>
  %init_sd = sdy.reshard %y <@single_dev_1, []> : tensor<4x2xf32>
  %w:3 = stablehlo.while(%iter_i = %c0, %iter_tiled = %x, %iter_sd = %init_sd)
      : tensor<i32>, tensor<4x2xf32>, tensor<4x2xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, []>, <@mesh_2, [{"x"}, {}]>, <@single_dev_1, []>]>}
  cond {
    %cond = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %next_sd = stablehlo.multiply %iter_sd, %c2_f {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_1, []>]>} : tensor<4x2xf32>
    %next_tiled = stablehlo.add %iter_tiled, %next_sd {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<4x2xf32>
    stablehlo.return %next_i, %next_tiled, %next_sd : tensor<i32>, tensor<4x2xf32>, tensor<4x2xf32>
  }
  %out_sd = sdy.reshard %w#2 <@mesh_2, [{}, {}]> : tensor<4x2xf32>
  return %w#1, %out_sd : tensor<4x2xf32>, tensor<4x2xf32>
}

func.func @sequential_while_mixed_single_device_and_tiled(
    %x: tensor<4x2xf32>, %y: tensor<4x2xf32>)
    -> (tensor<4x2xf32>, tensor<4x2xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c2_f = stablehlo.constant dense<2.0> : tensor<4x2xf32>
  %w:3 = stablehlo.while(%iter_i = %c0, %iter_tiled = %x, %iter_sd = %y)
      : tensor<i32>, tensor<4x2xf32>, tensor<4x2xf32>
  cond {
    %cond = stablehlo.compare LT, %iter_i, %c3 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next_i = stablehlo.add %iter_i, %c1 : tensor<i32>
    %next_sd = stablehlo.multiply %iter_sd, %c2_f : tensor<4x2xf32>
    %next_tiled = stablehlo.add %iter_tiled, %next_sd : tensor<4x2xf32>
    stablehlo.return %next_i, %next_tiled, %next_sd : tensor<i32>, tensor<4x2xf32>, tensor<4x2xf32>
  }
  return %w#1, %w#2 : tensor<4x2xf32>, tensor<4x2xf32>
}

//--- part2.mlir

func.func @main() {
  // === Test 1: Indivisible loop-carried sharded tensor + halo ===
  %in1 = stablehlo.constant dense<[
    [ 1.0,  2.0,  3.0,  4.0,  5.0],
    [-2.0,  4.0, -6.0,  8.0, -10.0],
    [ 3.0, -1.0,  2.0, -3.0,  4.0],
    [99.0, 99.0, 99.0, 99.0, 99.0]
  ]> : tensor<4x5xf32>
  %in1_s0 = stablehlo.slice %in1 [0:2, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %in1_s1 = stablehlo.slice %in1 [2:4, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %seq1 = func.call @sequential_while_indivisible_halo(%in1)
      : (tensor<4x5xf32>) -> tensor<4x5xf32>
  %pars1:2 = "interpreter.run_parallel"(%in1_s0, %in1_s1) {
    programs = [[@parallel_while_indivisible_halo, @parallel_while_indivisible_halo]]
  } : (tensor<2x5xf32>, tensor<2x5xf32>) -> (tensor<4x5xf32>, tensor<4x5xf32>)
  check.expect_eq %seq1, %pars1#0 : tensor<4x5xf32>
  check.expect_eq %seq1, %pars1#1 : tensor<4x5xf32>

  // === Test 2: 2D mesh multi-result with captured tensor and cross-iter resharding ===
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
  %cap2 = stablehlo.constant dense<[
    [ 1.0,  2.0, -1.0,  1.0],
    [ 2.0, -1.0,  1.0,  2.0],
    [-1.0,  1.0,  2.0, -1.0],
    [ 1.0,  1.0, -2.0,  2.0]
  ]> : tensor<4x4xf32>

  %a2_00 = stablehlo.slice %a2 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a2_01 = stablehlo.slice %a2 [0:2, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a2_10 = stablehlo.slice %a2 [2:4, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %a2_11 = stablehlo.slice %a2 [2:4, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>

  %b2_00 = stablehlo.slice %b2 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b2_01 = stablehlo.slice %b2 [2:4, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b2_10 = stablehlo.slice %b2 [0:2, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %b2_11 = stablehlo.slice %b2 [2:4, 2:4] : (tensor<4x4xf32>) -> tensor<2x2xf32>

  %cap2_0 = stablehlo.slice %cap2 [0:2, 0:4] : (tensor<4x4xf32>) -> tensor<2x4xf32>
  %cap2_1 = stablehlo.slice %cap2 [2:4, 0:4] : (tensor<4x4xf32>) -> tensor<2x4xf32>

  %seq2:2 = func.call @sequential_while_2d_multi_result_captured(%a2, %b2, %cap2)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  %pars2:8 = "interpreter.run_parallel"(
      %a2_00, %b2_00, %cap2_0, %a2_01, %b2_01, %cap2_0,
      %a2_10, %b2_10, %cap2_1, %a2_11, %b2_11, %cap2_1) {
    programs = [[@parallel_while_2d_multi_result_captured,
                 @parallel_while_2d_multi_result_captured,
                 @parallel_while_2d_multi_result_captured,
                 @parallel_while_2d_multi_result_captured]]
  } : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x4xf32>,
       tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x4xf32>,
       tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x4xf32>,
       tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x4xf32>)
    -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>,
        tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>)
  %p2_0_r0 = "stablehlo.concatenate"(%pars2#0, %pars2#2) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %p2_0_r1 = "stablehlo.concatenate"(%pars2#4, %pars2#6) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %par2_0 = "stablehlo.concatenate"(%p2_0_r0, %p2_0_r1) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  %p2_1_r0 = "stablehlo.concatenate"(%pars2#1, %pars2#5) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %p2_1_r1 = "stablehlo.concatenate"(%pars2#3, %pars2#7) {dimension = 1 : i64} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
  %par2_1 = "stablehlo.concatenate"(%p2_1_r0, %p2_1_r1) {dimension = 0 : i64} : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<4x4xf32>
  check.expect_eq %seq2#0, %par2_0 : tensor<4x4xf32>
  check.expect_eq %seq2#1, %par2_1 : tensor<4x4xf32>

  // === Test 3: unreduced={"x"} loop-carried state ===
  %a3 = stablehlo.constant dense<[
    [ 1.0, -2.0,  3.0,  4.0],
    [-5.0,  6.0, -7.0,  8.0]
  ]> : tensor<2x4xf32>
  %b3 = stablehlo.constant dense<[
    [ 2.0,  1.0, -3.0],
    [-1.0,  4.0,  2.0],
    [ 3.0, -2.0,  5.0],
    [ 4.0,  3.0, -1.0]
  ]> : tensor<4x3xf32>
  %a3_s0 = stablehlo.slice %a3 [0:2, 0:2] : (tensor<2x4xf32>) -> tensor<2x2xf32>
  %a3_s1 = stablehlo.slice %a3 [0:2, 2:4] : (tensor<2x4xf32>) -> tensor<2x2xf32>
  %b3_s0 = stablehlo.slice %b3 [0:2, 0:3] : (tensor<4x3xf32>) -> tensor<2x3xf32>
  %b3_s1 = stablehlo.slice %b3 [2:4, 0:3] : (tensor<4x3xf32>) -> tensor<2x3xf32>
  %seq3 = func.call @sequential_while_unreduced(%a3, %b3)
      : (tensor<2x4xf32>, tensor<4x3xf32>) -> tensor<2x3xf32>
  %pars3:2 = "interpreter.run_parallel"(%a3_s0, %b3_s0, %a3_s1, %b3_s1) {
    programs = [[@parallel_while_unreduced, @parallel_while_unreduced]]
  } : (tensor<2x2xf32>, tensor<2x3xf32>, tensor<2x2xf32>, tensor<2x3xf32>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>)
  check.expect_eq %seq3, %pars3#0 : tensor<2x3xf32>
  check.expect_eq %seq3, %pars3#1 : tensor<2x3xf32>

  // === Test 4: Mixed single-device + tiled while operands/results ===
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
  %seq4:2 = func.call @sequential_while_mixed_single_device_and_tiled(%x4, %y4)
      : (tensor<4x2xf32>, tensor<4x2xf32>) -> (tensor<4x2xf32>, tensor<4x2xf32>)
  %pars4:4 = "interpreter.run_parallel"(%x4_s0, %y4, %x4_s1, %y4) {
    programs = [[@parallel_while_mixed_single_device_and_tiled,
                 @parallel_while_mixed_single_device_and_tiled]]
  } : (tensor<2x2xf32>, tensor<4x2xf32>, tensor<2x2xf32>, tensor<4x2xf32>)
    -> (tensor<2x2xf32>, tensor<4x2xf32>, tensor<2x2xf32>, tensor<4x2xf32>)
  %par4_0 = "stablehlo.concatenate"(%pars4#0, %pars4#2) {dimension = 0 : i64}
      : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
  check.expect_eq %seq4#0, %par4_0 : tensor<4x2xf32>
  check.expect_eq %seq4#1, %pars4#1 : tensor<4x2xf32>
  check.expect_eq %seq4#1, %pars4#3 : tensor<4x2xf32>

  return
}
