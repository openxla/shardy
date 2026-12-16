// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Case 1: Scalar min/max bounds with 2D sharded operand and output reshard
// [{"x"}, {"y"}] -> [{"y"}, {"x"}].
func.func @parallel_clamp_scalar_bounds_2d(
    %min: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_2_2, []>},
    %operand: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>},
    %max: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_2_2, []>})
    -> (tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>}) {
  %0 = stablehlo.clamp %min, %operand, %max {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>
  } : (tensor<f32>, tensor<4x6xf32>, tensor<f32>) -> tensor<4x6xf32>
  return %0 : tensor<4x6xf32>
}

// Case 2: Tensor bounds with mismatched operand shardings forcing explicit
// input reshards before clamp.
func.func @parallel_clamp_tensor_bounds_mismatch(
    %min: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"y"}]>},
    %operand: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}]>},
    %max: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>})
    -> (tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>}) {
  %0 = stablehlo.clamp %min, %operand, %max {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>
  } : tensor<4x6xf32>
  return %0 : tensor<4x6xf32>
}

// Case 3: Scalar-bounded clamp on an indivisible sharded dim (3 on mesh_2)
// with negative values, feeding a MAX reduction over the sharded dim.
func.func @parallel_clamp_indivisible_with_max_reduce(
    %min: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_2, []>},
    %operand: tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %max: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh_2, []>})
    -> (tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
        tensor<5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %sliced = stablehlo.slice %operand [0:3, 0:5] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %clamped = stablehlo.clamp %min, %sliced, %max {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<f32>, tensor<3x5xf32>, tensor<f32>) -> tensor<3x5xf32>
  %init = stablehlo.constant dense<-100.0> : tensor<f32>
  %red = "stablehlo.reduce"(%clamped, %init) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %m = stablehlo.maximum %lhs, %rhs : tensor<f32>
    stablehlo.return %m : tensor<f32>
  }) {
    dimensions = array<i64: 0>,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}]>]>
  } : (tensor<3x5xf32>, tensor<f32>) -> tensor<5xf32>
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %out_clamped = stablehlo.pad %clamped, %c0, low = [0, 0], high = [1, 0], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<3x5xf32>, tensor<f32>) -> tensor<4x5xf32>
  return %out_clamped, %red : tensor<4x5xf32>, tensor<5xf32>
}

//--- part2.mlir

func.func @main() {
  // === Case 1: Scalar bounds with 2D sharded operand and output reshard ===
  %min1 = stablehlo.constant dense<-2.5> : tensor<f32>
  %max1 = stablehlo.constant dense<3.5> : tensor<f32>
  %op1 = stablehlo.constant dense<[
    [-5.0, -3.0, -1.0,  0.0,  2.0,  4.0],
    [-4.0, -2.5,  1.5,  3.5,  6.0, -6.0],
    [ 1.0, -0.5,  3.0, -3.5,  5.0,  0.5],
    [ 7.0, -7.0,  2.5, -1.5,  3.25, -2.0]
  ]> : tensor<4x6xf32>

  %seq1 = func.call @sequential_clamp_scalar_bounds_2d(%min1, %op1, %max1)
      : (tensor<f32>, tensor<4x6xf32>, tensor<f32>) -> tensor<4x6xf32>

  %op1_00 = stablehlo.slice %op1 [0:2, 0:3] : (tensor<4x6xf32>) -> tensor<2x3xf32>
  %op1_01 = stablehlo.slice %op1 [0:2, 3:6] : (tensor<4x6xf32>) -> tensor<2x3xf32>
  %op1_10 = stablehlo.slice %op1 [2:4, 0:3] : (tensor<4x6xf32>) -> tensor<2x3xf32>
  %op1_11 = stablehlo.slice %op1 [2:4, 3:6] : (tensor<4x6xf32>) -> tensor<2x3xf32>

  %pars1:4 = "interpreter.run_parallel"(
      %min1, %op1_00, %max1,
      %min1, %op1_01, %max1,
      %min1, %op1_10, %max1,
      %min1, %op1_11, %max1) {
    programs = [[@parallel_clamp_scalar_bounds_2d,
                 @parallel_clamp_scalar_bounds_2d,
                 @parallel_clamp_scalar_bounds_2d,
                 @parallel_clamp_scalar_bounds_2d]]
  } : (tensor<f32>, tensor<2x3xf32>, tensor<f32>,
       tensor<f32>, tensor<2x3xf32>, tensor<f32>,
       tensor<f32>, tensor<2x3xf32>, tensor<f32>,
       tensor<f32>, tensor<2x3xf32>, tensor<f32>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>)

  %p1_r0 = "stablehlo.concatenate"(%pars1#0, %pars1#2) {dimension = 1 : i64}
      : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x6xf32>
  %p1_r1 = "stablehlo.concatenate"(%pars1#1, %pars1#3) {dimension = 1 : i64}
      : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x6xf32>
  %par1 = "stablehlo.concatenate"(%p1_r0, %p1_r1) {dimension = 0 : i64}
      : (tensor<2x6xf32>, tensor<2x6xf32>) -> tensor<4x6xf32>
  check.expect_eq %seq1, %par1 : tensor<4x6xf32>

  // === Case 2: Tensor bounds with mismatched operand shardings ===
  %min2 = stablehlo.constant dense<[
    [-3.0, -2.0, -1.0,  0.0,  1.0,  2.0],
    [-4.0, -1.5,  0.5, -2.5,  1.5, -0.5],
    [-2.0, -3.0, -0.5,  1.0, -1.0,  0.0],
    [-5.0,  0.0, -1.5, -3.0,  0.5, -2.0]
  ]> : tensor<4x6xf32>
  %max2 = stablehlo.constant dense<[
    [ 2.0,  1.0,  3.0,  4.0,  5.0,  6.0],
    [ 1.0,  2.5,  3.5,  1.5,  4.5,  2.0],
    [ 3.0,  0.5,  2.5,  4.0,  3.0,  5.0],
    [ 0.5,  4.0,  1.5,  2.0,  3.5,  1.0]
  ]> : tensor<4x6xf32>

  %seq2 = func.call @sequential_clamp_tensor_bounds_mismatch(%min2, %op1, %max2)
      : (tensor<4x6xf32>, tensor<4x6xf32>, tensor<4x6xf32>) -> tensor<4x6xf32>

  // %min2 sharded [{}, {"y"}]
  %min2_y0 = stablehlo.slice %min2 [0:4, 0:3] : (tensor<4x6xf32>) -> tensor<4x3xf32>
  %min2_y1 = stablehlo.slice %min2 [0:4, 3:6] : (tensor<4x6xf32>) -> tensor<4x3xf32>

  // %op1 sharded [{"x"}, {}]
  %op2_x0 = stablehlo.slice %op1 [0:2, 0:6] : (tensor<4x6xf32>) -> tensor<2x6xf32>
  %op2_x1 = stablehlo.slice %op1 [2:4, 0:6] : (tensor<4x6xf32>) -> tensor<2x6xf32>

  // %max2 sharded [{"y"}, {"x"}]
  %max2_00 = stablehlo.slice %max2 [0:2, 0:3] : (tensor<4x6xf32>) -> tensor<2x3xf32>
  %max2_01 = stablehlo.slice %max2 [2:4, 0:3] : (tensor<4x6xf32>) -> tensor<2x3xf32>
  %max2_10 = stablehlo.slice %max2 [0:2, 3:6] : (tensor<4x6xf32>) -> tensor<2x3xf32>
  %max2_11 = stablehlo.slice %max2 [2:4, 3:6] : (tensor<4x6xf32>) -> tensor<2x3xf32>

  %pars2:4 = "interpreter.run_parallel"(
      %min2_y0, %op2_x0, %max2_00,
      %min2_y1, %op2_x0, %max2_01,
      %min2_y0, %op2_x1, %max2_10,
      %min2_y1, %op2_x1, %max2_11) {
    programs = [[@parallel_clamp_tensor_bounds_mismatch,
                 @parallel_clamp_tensor_bounds_mismatch,
                 @parallel_clamp_tensor_bounds_mismatch,
                 @parallel_clamp_tensor_bounds_mismatch]]
  } : (tensor<4x3xf32>, tensor<2x6xf32>, tensor<2x3xf32>,
       tensor<4x3xf32>, tensor<2x6xf32>, tensor<2x3xf32>,
       tensor<4x3xf32>, tensor<2x6xf32>, tensor<2x3xf32>,
       tensor<4x3xf32>, tensor<2x6xf32>, tensor<2x3xf32>)
    -> (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>)

  %p2_r0 = "stablehlo.concatenate"(%pars2#0, %pars2#1) {dimension = 1 : i64}
      : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x6xf32>
  %p2_r1 = "stablehlo.concatenate"(%pars2#2, %pars2#3) {dimension = 1 : i64}
      : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x6xf32>
  %par2 = "stablehlo.concatenate"(%p2_r0, %p2_r1) {dimension = 0 : i64}
      : (tensor<2x6xf32>, tensor<2x6xf32>) -> tensor<4x6xf32>
  check.expect_eq %seq2, %par2 : tensor<4x6xf32>

  // === Case 3: Indivisible clamp with negative values and MAX reduction ===
  %min3 = stablehlo.constant dense<-5.0> : tensor<f32>
  %max3 = stablehlo.constant dense<5.0> : tensor<f32>
  %op3 = stablehlo.constant dense<[
    [-8.0, -4.0, -1.5, -12.0, -3.0],
    [-2.0, -6.0, -7.0,  -2.5, -1.0],
    [-3.5, -2.0, -9.0,  -4.5, -8.0],
    [99.0, 99.0, 99.0,  99.0, 99.0]
  ]> : tensor<4x5xf32>

  %seq3:2 = func.call @sequential_clamp_indivisible_with_max_reduce(%min3, %op3, %max3)
      : (tensor<f32>, tensor<4x5xf32>, tensor<f32>) -> (tensor<4x5xf32>, tensor<5xf32>)

  %op3_s0 = stablehlo.slice %op3 [0:2, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %op3_s1 = stablehlo.slice %op3 [2:4, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>

  %pars3:4 = "interpreter.run_parallel"(%min3, %op3_s0, %max3, %min3, %op3_s1, %max3) {
    programs = [[@parallel_clamp_indivisible_with_max_reduce,
                 @parallel_clamp_indivisible_with_max_reduce]]
  } : (tensor<f32>, tensor<2x5xf32>, tensor<f32>,
       tensor<f32>, tensor<2x5xf32>, tensor<f32>)
    -> (tensor<2x5xf32>, tensor<5xf32>, tensor<2x5xf32>, tensor<5xf32>)

  %par3_clamped_full = "stablehlo.concatenate"(%pars3#0, %pars3#2) {dimension = 0 : i64}
      : (tensor<2x5xf32>, tensor<2x5xf32>) -> tensor<4x5xf32>
  %par3_clamped = stablehlo.slice %par3_clamped_full [0:3, 0:5] : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %seq3_clamped = stablehlo.slice %seq3#0 [0:3, 0:5] : (tensor<4x5xf32>) -> tensor<3x5xf32>

  check.expect_eq %seq3_clamped, %par3_clamped : tensor<3x5xf32>
  check.expect_eq %seq3#1, %pars3#1 : tensor<5xf32>
  check.expect_eq %seq3#1, %pars3#3 : tensor<5xf32>

  return
}
