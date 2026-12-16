// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

// Case 1: 3D transpose with non-trivial permutation [2, 0, 1] on a 2D mesh and
// mismatched output sharding forcing a reshard after transpose.
func.func @parallel_transpose_2d_perm_and_mismatch(
    %arg0: tensor<4x6x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}, {}]>})
    -> (tensor<3x4x6xf32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {"y"}, {"x"}]>}) {
  %0 = stablehlo.transpose %arg0, dims = [2, 0, 1] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{}, {"x"}, {"y"}]>]>
  } : (tensor<4x6x3xf32>) -> tensor<3x4x6xf32>
  return %0 : tensor<3x4x6xf32>
}

// Case 2: Transpose of an indivisible sharded dim (3 on mesh_2) into
// [{}, {"x"}], feeding both a MAX reduction over negative values (sensitive to
// zero padding) and a direct sharded transpose output.
func.func @parallel_transpose_indivisible_with_reduce(
    %arg0: tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<5x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>},
        tensor<5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %sliced = stablehlo.slice %arg0 [0:3, 0:5] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %tr = stablehlo.transpose %sliced, dims = [1, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<3x5xf32>) -> tensor<5x3xf32>
  %init = stablehlo.constant dense<-100.0> : tensor<f32>
  %red = "stablehlo.reduce"(%tr, %init) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %m = stablehlo.maximum %lhs, %rhs : tensor<f32>
    stablehlo.return %m : tensor<f32>
  }) {
    dimensions = array<i64: 1>,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}]>]>
  } : (tensor<5x3xf32>, tensor<f32>) -> tensor<5xf32>
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %tr_pad = stablehlo.pad %tr, %c0, low = [0, 0], high = [0, 1], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<5x3xf32>, tensor<f32>) -> tensor<5x4xf32>
  return %tr_pad, %red : tensor<5x4xf32>, tensor<5xf32>
}

// Case 3: Single-device transpose transitioning between indivisible sharded
// mesh_2 tensors (3x5 -> 5x3).
func.func @parallel_transpose_single_device(
    %arg0: tensor<4x5xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<6x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) {
  %sliced = stablehlo.slice %arg0 [0:3, 0:5] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<4x5xf32>) -> tensor<3x5xf32>
  %tr = stablehlo.transpose %sliced, dims = [1, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@single_dev_1, []>]>
  } : (tensor<3x5xf32>) -> tensor<5x3xf32>
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %out = stablehlo.pad %tr, %c0, low = [0, 0], high = [1, 0], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<5x3xf32>, tensor<f32>) -> tensor<6x3xf32>
  return %out : tensor<6x3xf32>
}

//--- part2.mlir

func.func @main() {
  // === Case 1: 3D transpose with 2D mesh and mismatched output sharding ===
  %iota1 = stablehlo.iota dim = 0 : tensor<72xi32>
  %iota1_f = stablehlo.convert %iota1 : (tensor<72xi32>) -> tensor<72xf32>
  %in1 = stablehlo.reshape %iota1_f : (tensor<72xf32>) -> tensor<4x6x3xf32>

  %seq1 = func.call @sequential_transpose_2d_perm_and_mismatch(%in1)
      : (tensor<4x6x3xf32>) -> tensor<3x4x6xf32>

  %in1_00 = stablehlo.slice %in1 [0:2, 0:3, 0:3] : (tensor<4x6x3xf32>) -> tensor<2x3x3xf32>
  %in1_01 = stablehlo.slice %in1 [0:2, 3:6, 0:3] : (tensor<4x6x3xf32>) -> tensor<2x3x3xf32>
  %in1_10 = stablehlo.slice %in1 [2:4, 0:3, 0:3] : (tensor<4x6x3xf32>) -> tensor<2x3x3xf32>
  %in1_11 = stablehlo.slice %in1 [2:4, 3:6, 0:3] : (tensor<4x6x3xf32>) -> tensor<2x3x3xf32>

  %pars1:4 = "interpreter.run_parallel"(%in1_00, %in1_01, %in1_10, %in1_11) {
    programs = [[@parallel_transpose_2d_perm_and_mismatch,
                 @parallel_transpose_2d_perm_and_mismatch,
                 @parallel_transpose_2d_perm_and_mismatch,
                 @parallel_transpose_2d_perm_and_mismatch]]
  } : (tensor<2x3x3xf32>, tensor<2x3x3xf32>, tensor<2x3x3xf32>, tensor<2x3x3xf32>)
    -> (tensor<3x2x3xf32>, tensor<3x2x3xf32>, tensor<3x2x3xf32>, tensor<3x2x3xf32>)

  %p1_x0 = "stablehlo.concatenate"(%pars1#0, %pars1#1) {dimension = 1 : i64}
      : (tensor<3x2x3xf32>, tensor<3x2x3xf32>) -> tensor<3x4x3xf32>
  %p1_x1 = "stablehlo.concatenate"(%pars1#2, %pars1#3) {dimension = 1 : i64}
      : (tensor<3x2x3xf32>, tensor<3x2x3xf32>) -> tensor<3x4x3xf32>
  %par1 = "stablehlo.concatenate"(%p1_x0, %p1_x1) {dimension = 2 : i64}
      : (tensor<3x4x3xf32>, tensor<3x4x3xf32>) -> tensor<3x4x6xf32>
  check.expect_eq %seq1, %par1 : tensor<3x4x6xf32>

  // === Case 2: Indivisible transpose feeding MAX reduce and sharded output ===
  %in2 = stablehlo.constant dense<[
    [ -8.0, -12.0,  -3.0, -25.0,  -9.0],
    [ -2.0,  -5.0,  -7.0,  -4.0, -11.0],
    [ -6.0,  -9.0,  -1.0, -15.0,  -3.5],
    [ 99.0,  99.0,  99.0,  99.0,  99.0]
  ]> : tensor<4x5xf32>

  %seq2:2 = func.call @sequential_transpose_indivisible_with_reduce(%in2)
      : (tensor<4x5xf32>) -> (tensor<5x4xf32>, tensor<5xf32>)

  %in2_s0 = stablehlo.slice %in2 [0:2, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>
  %in2_s1 = stablehlo.slice %in2 [2:4, 0:5] : (tensor<4x5xf32>) -> tensor<2x5xf32>

  %pars2:4 = "interpreter.run_parallel"(%in2_s0, %in2_s1) {
    programs = [[@parallel_transpose_indivisible_with_reduce,
                 @parallel_transpose_indivisible_with_reduce]]
  } : (tensor<2x5xf32>, tensor<2x5xf32>)
    -> (tensor<5x2xf32>, tensor<5xf32>, tensor<5x2xf32>, tensor<5xf32>)

  %par2_tr_full = "stablehlo.concatenate"(%pars2#0, %pars2#2) {dimension = 1 : i64}
      : (tensor<5x2xf32>, tensor<5x2xf32>) -> tensor<5x4xf32>
  %par2_tr = stablehlo.slice %par2_tr_full [0:5, 0:3] : (tensor<5x4xf32>) -> tensor<5x3xf32>
  %seq2_tr = stablehlo.slice %seq2#0 [0:5, 0:3] : (tensor<5x4xf32>) -> tensor<5x3xf32>

  check.expect_eq %seq2_tr, %par2_tr : tensor<5x3xf32>
  check.expect_eq %seq2#1, %pars2#1 : tensor<5xf32>
  check.expect_eq %seq2#1, %pars2#3 : tensor<5xf32>

  // === Case 3: Single-device transpose with indivisible mesh_2 IO ===
  %seq3 = func.call @sequential_transpose_single_device(%in2)
      : (tensor<4x5xf32>) -> tensor<6x3xf32>

  %pars3:2 = "interpreter.run_parallel"(%in2_s0, %in2_s1) {
    programs = [[@parallel_transpose_single_device,
                 @parallel_transpose_single_device]]
  } : (tensor<2x5xf32>, tensor<2x5xf32>) -> (tensor<3x3xf32>, tensor<3x3xf32>)

  %par3_full = "stablehlo.concatenate"(%pars3#0, %pars3#1) {dimension = 0 : i64}
      : (tensor<3x3xf32>, tensor<3x3xf32>) -> tensor<6x3xf32>
  %par3 = stablehlo.slice %par3_full [0:5, 0:3] : (tensor<6x3xf32>) -> tensor<5x3xf32>
  %seq3_valid = stablehlo.slice %seq3 [0:5, 0:3] : (tensor<6x3xf32>) -> tensor<5x3xf32>

  check.expect_eq %seq3_valid, %par3 : tensor<5x3xf32>

  return
}
