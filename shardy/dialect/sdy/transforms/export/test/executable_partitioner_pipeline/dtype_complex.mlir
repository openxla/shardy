// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Contracting-dim sharded dot_general on complex<f32> with indivisible dims
// (exercises complex zero padding and complex all_reduce).
func.func @parallel_complex_f32_dot_indivisible(
    %arg0: tensor<3x5xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>},
    %arg1: tensor<5x7xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>})
    -> (tensor<3x7xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xcomplex<f32>>
  %1 = sdy.reshard %arg1 <@mesh_2_2, [{"y"}, {}]> : tensor<5x7xcomplex<f32>>
  %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_2, [{"x"}, {}], unreduced={"y"}>]>
  } : (tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>) -> tensor<3x7xcomplex<f32>>
  %3 = sdy.reshard %2 <@mesh_2_2, [{}, {}]> : tensor<3x7xcomplex<f32>>
  return %3 : tensor<3x7xcomplex<f32>>
}

func.func @sequential_complex_f32_dot_indivisible(
    %arg0: tensor<3x5xcomplex<f32>>, %arg1: tensor<5x7xcomplex<f32>>)
    -> tensor<3x7xcomplex<f32>> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
      : (tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>) -> tensor<3x7xcomplex<f32>>
  return %0 : tensor<3x7xcomplex<f32>>
}

// Product reduction along an indivisible sharded dim on complex<f32>
// (exercises complex multiplicative identity (1.0, 0.0) in pad-for-divisibility
// and convert-global-to-local).
func.func @parallel_complex_f32_reduce_mul_indivisible(
    %arg0: tensor<3x5xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<3xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<3x5xcomplex<f32>>
  %init = stablehlo.constant dense<(1.0, 0.0)> : tensor<complex<f32>>
  %1 = stablehlo.reduce(%0 init: %init) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2, [{}]>]>}
      : (tensor<3x5xcomplex<f32>>, tensor<complex<f32>>) -> tensor<3xcomplex<f32>>
      reducer(%lhs: tensor<complex<f32>>, %rhs: tensor<complex<f32>>) {
        %mul = stablehlo.multiply %lhs, %rhs : tensor<complex<f32>>
        stablehlo.return %mul : tensor<complex<f32>>
      }
  return %1 : tensor<3xcomplex<f32>>
}

func.func @sequential_complex_f32_reduce_mul_indivisible(
    %arg0: tensor<3x5xcomplex<f32>>) -> tensor<3xcomplex<f32>> {
  %init = stablehlo.constant dense<(1.0, 0.0)> : tensor<complex<f32>>
  %1 = stablehlo.reduce(%arg0 init: %init) across dimensions = [1]
      : (tensor<3x5xcomplex<f32>>, tensor<complex<f32>>) -> tensor<3xcomplex<f32>>
      reducer(%lhs: tensor<complex<f32>>, %rhs: tensor<complex<f32>>) {
        %mul = stablehlo.multiply %lhs, %rhs : tensor<complex<f32>>
        stablehlo.return %mul : tensor<complex<f32>>
      }
  return %1 : tensor<3xcomplex<f32>>
}

// Sharded iota on complex<f32>.
func.func @parallel_complex_f32_iota()
    -> (tensor<4x6xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>}) {
  %0 = stablehlo.iota dim = 1 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>
  } : tensor<4x6xcomplex<f32>>
  return %0 : tensor<4x6xcomplex<f32>>
}

func.func @sequential_complex_f32_iota() -> tensor<4x6xcomplex<f32>> {
  %0 = stablehlo.iota dim = 1 : tensor<4x6xcomplex<f32>>
  return %0 : tensor<4x6xcomplex<f32>>
}

// All-to-all reshard, pad with halo exchange, and sum reduction on complex<f64>.
func.func @parallel_complex_f64_pad_reshard_reduce(
    %arg0: tensor<4x6xcomplex<f64>> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<6xcomplex<f64>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %resharded = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<4x6xcomplex<f64>>
  %pad_val = stablehlo.constant dense<(0.5, -0.25)> : tensor<complex<f64>>
  %padded = stablehlo.pad %resharded, %pad_val, low = [1, 1], high = [1, 1], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<4x6xcomplex<f64>>, tensor<complex<f64>>) -> tensor<6x8xcomplex<f64>>
  %init = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f64>>
  %reduced = stablehlo.reduce(%padded init: %init) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2, [{}]>]>}
      : (tensor<6x8xcomplex<f64>>, tensor<complex<f64>>) -> tensor<6xcomplex<f64>>
      reducer(%lhs: tensor<complex<f64>>, %rhs: tensor<complex<f64>>) {
        %add = stablehlo.add %lhs, %rhs : tensor<complex<f64>>
        stablehlo.return %add : tensor<complex<f64>>
      }
  return %reduced : tensor<6xcomplex<f64>>
}

func.func @sequential_complex_f64_pad_reshard_reduce(
    %arg0: tensor<4x6xcomplex<f64>>) -> tensor<6xcomplex<f64>> {
  %pad_val = stablehlo.constant dense<(0.5, -0.25)> : tensor<complex<f64>>
  %padded = stablehlo.pad %arg0, %pad_val, low = [1, 1], high = [1, 1], interior = [0, 0]
      : (tensor<4x6xcomplex<f64>>, tensor<complex<f64>>) -> tensor<6x8xcomplex<f64>>
  %init = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f64>>
  %reduced = stablehlo.reduce(%padded init: %init) across dimensions = [1]
      : (tensor<6x8xcomplex<f64>>, tensor<complex<f64>>) -> tensor<6xcomplex<f64>>
      reducer(%lhs: tensor<complex<f64>>, %rhs: tensor<complex<f64>>) {
        %add = stablehlo.add %lhs, %rhs : tensor<complex<f64>>
        stablehlo.return %add : tensor<complex<f64>>
      }
  return %reduced : tensor<6xcomplex<f64>>
}

//--- part2.mlir

func.func @main() {
  // Test 1: complex<f32> indivisible contracting dot_general.
  %lhs_c32 = stablehlo.constant dense<[
    [(1.0, 0.5), (-2.0, 1.0), (0.5, -1.5), (3.0, 0.0), (-1.0, 2.0)],
    [(2.0, -0.5), (1.5, 1.5), (-3.0, 0.5), (0.0, -2.0), (1.0, 1.0)],
    [(-0.5, 2.5), (2.0, -1.0), (1.0, 0.0), (-1.5, 0.5), (0.5, -0.5)]
  ]> : tensor<3x5xcomplex<f32>>
  %rhs_c32 = stablehlo.constant dense<[
    [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.5), (2.0, -1.0), (0.5, 0.5), (-0.5, 1.0), (1.5, -0.5)],
    [(0.5, -0.5), (2.0, 0.0), (1.0, 1.0), (-1.0, 0.5), (0.0, -1.0), (1.5, 0.5), (-2.0, 1.0)],
    [(-1.0, 1.0), (0.5, -1.0), (2.0, 0.0), (0.5, 1.5), (-1.5, 0.5), (0.0, -0.5), (1.0, 0.5)],
    [(2.0, 0.5), (-1.0, 0.5), (0.5, -0.5), (1.0, 0.0), (1.0, 1.0), (-2.0, 0.0), (0.5, -1.5)],
    [(0.0, -1.0), (1.5, 0.5), (-0.5, 1.5), (0.5, -0.5), (2.0, 0.0), (1.0, -1.0), (-1.0, 0.0)]
  ]> : tensor<5x7xcomplex<f32>>

  %seq_dot = func.call @sequential_complex_f32_dot_indivisible(%lhs_c32, %rhs_c32)
    : (tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>) -> tensor<3x7xcomplex<f32>>
  %par_dot:4 = "interpreter.run_parallel"(
      %lhs_c32, %rhs_c32, %lhs_c32, %rhs_c32,
      %lhs_c32, %rhs_c32, %lhs_c32, %rhs_c32) {
    programs = [[@parallel_complex_f32_dot_indivisible,
                 @parallel_complex_f32_dot_indivisible,
                 @parallel_complex_f32_dot_indivisible,
                 @parallel_complex_f32_dot_indivisible]]
  } : (tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>,
       tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>,
       tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>,
       tensor<3x5xcomplex<f32>>, tensor<5x7xcomplex<f32>>)
    -> (tensor<3x7xcomplex<f32>>, tensor<3x7xcomplex<f32>>,
        tensor<3x7xcomplex<f32>>, tensor<3x7xcomplex<f32>>)
  check.expect_eq %seq_dot, %par_dot#0 : tensor<3x7xcomplex<f32>>
  check.expect_eq %seq_dot, %par_dot#3 : tensor<3x7xcomplex<f32>>

  // Test 2: complex<f32> indivisible product reduction.
  %seq_mul = func.call @sequential_complex_f32_reduce_mul_indivisible(%lhs_c32)
    : (tensor<3x5xcomplex<f32>>) -> tensor<3xcomplex<f32>>
  %par_mul:2 = "interpreter.run_parallel"(%lhs_c32, %lhs_c32) {
    programs = [[@parallel_complex_f32_reduce_mul_indivisible,
                 @parallel_complex_f32_reduce_mul_indivisible]]
  } : (tensor<3x5xcomplex<f32>>, tensor<3x5xcomplex<f32>>)
    -> (tensor<3xcomplex<f32>>, tensor<3xcomplex<f32>>)
  check.expect_eq %seq_mul, %par_mul#0 : tensor<3xcomplex<f32>>
  check.expect_eq %seq_mul, %par_mul#1 : tensor<3xcomplex<f32>>

  // Test 3: complex<f32> sharded iota.
  %seq_iota = func.call @sequential_complex_f32_iota() : () -> tensor<4x6xcomplex<f32>>
  %par_iota:4 = "interpreter.run_parallel"() {
    programs = [[@parallel_complex_f32_iota, @parallel_complex_f32_iota,
                 @parallel_complex_f32_iota, @parallel_complex_f32_iota]]
  } : () -> (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>,
             tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>)
  %iota_r0 = "stablehlo.concatenate"(%par_iota#0, %par_iota#1) {dimension = 1 : i64}
    : (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x6xcomplex<f32>>
  %iota_r1 = "stablehlo.concatenate"(%par_iota#2, %par_iota#3) {dimension = 1 : i64}
    : (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x6xcomplex<f32>>
  %out_iota = "stablehlo.concatenate"(%iota_r0, %iota_r1) {dimension = 0 : i64}
    : (tensor<2x6xcomplex<f32>>, tensor<2x6xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
  check.expect_eq %seq_iota, %out_iota : tensor<4x6xcomplex<f32>>

  // Test 4: complex<f64> reshard + pad + reduce.
  %in_c64 = stablehlo.constant dense<[
    [(1.0, -0.5), (2.5, 1.0), (-1.5, 0.25), (3.0, -2.0), (0.5, 1.5), (-2.0, 0.0)],
    [(0.25, 2.0), (-1.0, -1.5), (4.0, 0.5), (-0.5, 1.0), (1.5, -0.25), (2.0, 3.0)],
    [(-3.0, 0.5), (0.5, 2.5), (1.0, -1.0), (2.25, 0.0), (-1.25, -0.5), (0.0, 1.5)],
    [(2.0, 1.25), (-2.5, 0.0), (0.75, -2.25), (-1.0, 0.5), (3.5, 1.0), (-0.5, -1.0)]
  ]> : tensor<4x6xcomplex<f64>>
  %c64_0 = stablehlo.slice %in_c64 [0:2, 0:6] : (tensor<4x6xcomplex<f64>>) -> tensor<2x6xcomplex<f64>>
  %c64_1 = stablehlo.slice %in_c64 [2:4, 0:6] : (tensor<4x6xcomplex<f64>>) -> tensor<2x6xcomplex<f64>>

  %seq_c64 = func.call @sequential_complex_f64_pad_reshard_reduce(%in_c64)
    : (tensor<4x6xcomplex<f64>>) -> tensor<6xcomplex<f64>>
  %par_c64:2 = "interpreter.run_parallel"(%c64_0, %c64_1) {
    programs = [[@parallel_complex_f64_pad_reshard_reduce,
                 @parallel_complex_f64_pad_reshard_reduce]]
  } : (tensor<2x6xcomplex<f64>>, tensor<2x6xcomplex<f64>>)
    -> (tensor<6xcomplex<f64>>, tensor<6xcomplex<f64>>)
  check.expect_eq %seq_c64, %par_c64#0 : tensor<6xcomplex<f64>>
  check.expect_eq %seq_c64, %par_c64#1 : tensor<6xcomplex<f64>>

  return
}
