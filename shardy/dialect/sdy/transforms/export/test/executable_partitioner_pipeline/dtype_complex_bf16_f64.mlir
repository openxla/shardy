// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Complex<f32> multiplicative scatter with sharded indices/updates (exercises
// ComplexType (1.0, 0.0) reduction-identity masking and multiply all_reduce).
func.func @parallel_complex_f32_scatter_mul(
    %arg0: tensor<4x2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>},
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<complex<f32>>, %rhs: tensor<complex<f32>>):
    %mul = stablehlo.multiply %lhs, %rhs : tensor<complex<f32>>
    stablehlo.return %mul : tensor<complex<f32>>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {}]>]>
  } : (tensor<4x2xcomplex<f32>>, tensor<4x1xi32>, tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  return %0 : tensor<4x2xcomplex<f32>>
}

func.func @sequential_complex_f32_scatter_mul(
    %arg0: tensor<4x2xcomplex<f32>>,
    %arg1: tensor<4x1xi32>,
    %arg2: tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<complex<f32>>, %rhs: tensor<complex<f32>>):
    %mul = stablehlo.multiply %lhs, %rhs : tensor<complex<f32>>
    stablehlo.return %mul : tensor<complex<f32>>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>
  } : (tensor<4x2xcomplex<f32>>, tensor<4x1xi32>, tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  return %0 : tensor<4x2xcomplex<f32>>
}

// Non-splat complex<f32> constant sharded on an indivisible dim (exercises
// Complex<APFloat> padding in padElementsAttr).
func.func @parallel_complex_f32_constant_pad_indivisible(
    %arg0: tensor<3x5xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<3x5xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>}) {
  %cst = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>} dense<[
    [(1.0, -1.0), (2.0, 0.5), (-3.0, 1.5), (0.5, 2.0), (4.0, -0.5)],
    [(-1.5, 0.0), (0.0, 3.0), (2.5, -2.0), (-0.5, 1.0), (1.0, 1.0)],
    [(3.0, 2.0), (-2.0, -1.5), (1.5, 0.5), (2.0, -3.0), (-1.0, 0.25)]
  ]> : tensor<3x5xcomplex<f32>>
  %0 = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<3x5xcomplex<f32>>
  %1 = stablehlo.add %0, %cst {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : tensor<3x5xcomplex<f32>>
  %2 = sdy.reshard %1 <@mesh_2, [{}, {}]> : tensor<3x5xcomplex<f32>>
  return %2 : tensor<3x5xcomplex<f32>>
}

func.func @sequential_complex_f32_constant_pad_indivisible(
    %arg0: tensor<3x5xcomplex<f32>>) -> tensor<3x5xcomplex<f32>> {
  %cst = stablehlo.constant dense<[
    [(1.0, -1.0), (2.0, 0.5), (-3.0, 1.5), (0.5, 2.0), (4.0, -0.5)],
    [(-1.5, 0.0), (0.0, 3.0), (2.5, -2.0), (-0.5, 1.0), (1.0, 1.0)],
    [(3.0, 2.0), (-2.0, -1.5), (1.5, 0.5), (2.0, -3.0), (-1.0, 0.25)]
  ]> : tensor<3x5xcomplex<f32>>
  %1 = stablehlo.add %arg0, %cst : tensor<3x5xcomplex<f32>>
  return %1 : tensor<3x5xcomplex<f32>>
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

// Complex<f64> all-to-all reshard, asymmetric pad with cross-shard halo
// exchange, and sum reduction across the sharded dim.
func.func @parallel_complex_f64_halo_pad_reduce(
    %arg0: tensor<4x6xcomplex<f64>> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4xcomplex<f64>> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %resharded = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<4x6xcomplex<f64>>
  %pad_val = stablehlo.constant dense<(0.5, -0.25)> : tensor<complex<f64>>
  %padded = stablehlo.pad %resharded, %pad_val, low = [0, 2], high = [0, 0], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<4x6xcomplex<f64>>, tensor<complex<f64>>) -> tensor<4x8xcomplex<f64>>
  %init = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f64>>
  %reduced = stablehlo.reduce(%padded init: %init) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}]>]>}
      : (tensor<4x8xcomplex<f64>>, tensor<complex<f64>>) -> tensor<4xcomplex<f64>>
      reducer(%lhs: tensor<complex<f64>>, %rhs: tensor<complex<f64>>) {
        %add = stablehlo.add %lhs, %rhs : tensor<complex<f64>>
        stablehlo.return %add : tensor<complex<f64>>
      }
  return %reduced : tensor<4xcomplex<f64>>
}

func.func @sequential_complex_f64_halo_pad_reduce(
    %arg0: tensor<4x6xcomplex<f64>>) -> tensor<4xcomplex<f64>> {
  %pad_val = stablehlo.constant dense<(0.5, -0.25)> : tensor<complex<f64>>
  %padded = stablehlo.pad %arg0, %pad_val, low = [0, 2], high = [0, 0], interior = [0, 0]
      : (tensor<4x6xcomplex<f64>>, tensor<complex<f64>>) -> tensor<4x8xcomplex<f64>>
  %init = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f64>>
  %reduced = stablehlo.reduce(%padded init: %init) across dimensions = [1]
      : (tensor<4x8xcomplex<f64>>, tensor<complex<f64>>) -> tensor<4xcomplex<f64>>
      reducer(%lhs: tensor<complex<f64>>, %rhs: tensor<complex<f64>>) {
        %add = stablehlo.add %lhs, %rhs : tensor<complex<f64>>
        stablehlo.return %add : tensor<complex<f64>>
      }
  return %reduced : tensor<4xcomplex<f64>>
}

// Sharded bf16 iota exceeding 8-bit significand precision (514 > 256, shard 1
// offset 257 is not exact in bf16; exercises i32 iota + convert fallback).
func.func @parallel_bf16_iota_precision()
    -> (tensor<514xbf16> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>}) {
  %0 = stablehlo.iota dim = 0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>
  } : tensor<514xbf16>
  return %0 : tensor<514xbf16>
}

func.func @sequential_bf16_iota_precision() -> tensor<514xbf16> {
  %0 = stablehlo.iota dim = 0 : tensor<514xbf16>
  return %0 : tensor<514xbf16>
}

// Indivisible contracting dot_general on bf16.
func.func @parallel_bf16_dot_indivisible(
    %arg0: tensor<3x5xbf16> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>},
    %arg1: tensor<5x7xbf16> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>})
    -> (tensor<3x7xbf16> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xbf16>
  %1 = sdy.reshard %arg1 <@mesh_2_2, [{"y"}, {}]> : tensor<5x7xbf16>
  %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_2, [{"x"}, {}], unreduced={"y"}>]>
  } : (tensor<3x5xbf16>, tensor<5x7xbf16>) -> tensor<3x7xbf16>
  %3 = sdy.reshard %2 <@mesh_2_2, [{}, {}]> : tensor<3x7xbf16>
  return %3 : tensor<3x7xbf16>
}

func.func @sequential_bf16_dot_indivisible(
    %arg0: tensor<3x5xbf16>, %arg1: tensor<5x7xbf16>) -> tensor<3x7xbf16> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
      : (tensor<3x5xbf16>, tensor<5x7xbf16>) -> tensor<3x7xbf16>
  return %0 : tensor<3x7xbf16>
}

// Indivisible contracting dot_general on f64.
func.func @parallel_f64_dot_indivisible(
    %arg0: tensor<3x5xf64> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>},
    %arg1: tensor<5x7xf64> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>})
    -> (tensor<3x7xf64> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_2_2, [{"x"}, {"y"}]> : tensor<3x5xf64>
  %1 = sdy.reshard %arg1 <@mesh_2_2, [{"y"}, {}]> : tensor<5x7xf64>
  %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0] {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_2, [{"x"}, {}], unreduced={"y"}>]>
  } : (tensor<3x5xf64>, tensor<5x7xf64>) -> tensor<3x7xf64>
  %3 = sdy.reshard %2 <@mesh_2_2, [{}, {}]> : tensor<3x7xf64>
  return %3 : tensor<3x7xf64>
}

func.func @sequential_f64_dot_indivisible(
    %arg0: tensor<3x5xf64>, %arg1: tensor<5x7xf64>) -> tensor<3x7xf64> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
      : (tensor<3x5xf64>, tensor<5x7xf64>) -> tensor<3x7xf64>
  return %0 : tensor<3x7xf64>
}

// f64 all-to-all reshard, asymmetric halo-exchange pad, negate (prevents
// pad+slice folding), and offset slice.
func.func @parallel_f64_halo_pad_slice(
    %arg0: tensor<4x6xf64> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x6xf64> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>}) {
  %resharded = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<4x6xf64>
  %pad_val = stablehlo.constant dense<-0.125> : tensor<f64>
  %padded = stablehlo.pad %resharded, %pad_val, low = [1, 2], high = [0, 0], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<4x6xf64>, tensor<f64>) -> tensor<5x8xf64>
  %neg = stablehlo.negate %padded {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : tensor<5x8xf64>
  %sliced = stablehlo.slice %neg [0:4, 1:7] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<5x8xf64>) -> tensor<4x6xf64>
  return %sliced : tensor<4x6xf64>
}

func.func @sequential_f64_halo_pad_slice(
    %arg0: tensor<4x6xf64>) -> tensor<4x6xf64> {
  %pad_val = stablehlo.constant dense<-0.125> : tensor<f64>
  %padded = stablehlo.pad %arg0, %pad_val, low = [1, 2], high = [0, 0], interior = [0, 0]
      : (tensor<4x6xf64>, tensor<f64>) -> tensor<5x8xf64>
  %neg = stablehlo.negate %padded : tensor<5x8xf64>
  %sliced = stablehlo.slice %neg [0:4, 1:7]
      : (tensor<5x8xf64>) -> tensor<4x6xf64>
  return %sliced : tensor<4x6xf64>
}

//--- part2.mlir

func.func @main() {
  // Test 1: complex<f32> multiplicative scatter (overlapping and untouched rows).
  %sc_in = stablehlo.constant dense<[
    [(2.0, -1.0), (0.5, 1.5)],
    [(-1.0, 2.0), (3.0, -0.5)],
    [(1.5, 0.5), (-2.0, 1.0)],
    [(0.25, -1.5), (1.0, 2.0)]
  ]> : tensor<4x2xcomplex<f32>>
  %sc_idx = stablehlo.constant dense<[[0], [2], [0], [2]]> : tensor<4x1xi32>
  %sc_upd = stablehlo.constant dense<[
    [(1.0, 1.0), (2.0, -0.5)],
    [(0.5, -1.0), (-1.5, 0.5)],
    [(-0.5, 2.0), (1.0, 1.5)],
    [(2.0, 0.5), (0.5, -2.0)]
  ]> : tensor<4x2xcomplex<f32>>
  %sc_idx0 = stablehlo.slice %sc_idx [0:2, 0:1] : (tensor<4x1xi32>) -> tensor<2x1xi32>
  %sc_idx1 = stablehlo.slice %sc_idx [2:4, 0:1] : (tensor<4x1xi32>) -> tensor<2x1xi32>
  %sc_upd0 = stablehlo.slice %sc_upd [0:2, 0:2] : (tensor<4x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
  %sc_upd1 = stablehlo.slice %sc_upd [2:4, 0:2] : (tensor<4x2xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
  %seq_sc = func.call @sequential_complex_f32_scatter_mul(%sc_in, %sc_idx, %sc_upd)
    : (tensor<4x2xcomplex<f32>>, tensor<4x1xi32>, tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  %par_sc:2 = "interpreter.run_parallel"(
      %sc_in, %sc_idx0, %sc_upd0, %sc_in, %sc_idx1, %sc_upd1) {
    programs = [[@parallel_complex_f32_scatter_mul,
                 @parallel_complex_f32_scatter_mul]]
  } : (tensor<4x2xcomplex<f32>>, tensor<2x1xi32>, tensor<2x2xcomplex<f32>>,
       tensor<4x2xcomplex<f32>>, tensor<2x1xi32>, tensor<2x2xcomplex<f32>>)
    -> (tensor<4x2xcomplex<f32>>, tensor<4x2xcomplex<f32>>)
  check.expect_eq %seq_sc, %par_sc#0 : tensor<4x2xcomplex<f32>>
  check.expect_eq %seq_sc, %par_sc#1 : tensor<4x2xcomplex<f32>>

  // Test 2: complex<f32> indivisible non-splat constant padding.
  %c32_in = stablehlo.constant dense<[
    [(0.5, 1.0), (-1.0, 0.5), (2.0, -0.5), (-0.5, -1.0), (1.5, 0.25)],
    [(1.0, -0.5), (2.5, 1.0), (-1.0, 0.0), (0.25, -2.0), (-0.5, 1.5)],
    [(-2.0, 0.5), (0.5, -1.5), (1.0, 2.0), (-1.5, 0.5), (0.0, -1.0)]
  ]> : tensor<3x5xcomplex<f32>>
  %seq_cst = func.call @sequential_complex_f32_constant_pad_indivisible(%c32_in)
    : (tensor<3x5xcomplex<f32>>) -> tensor<3x5xcomplex<f32>>
  %par_cst:2 = "interpreter.run_parallel"(%c32_in, %c32_in) {
    programs = [[@parallel_complex_f32_constant_pad_indivisible,
                 @parallel_complex_f32_constant_pad_indivisible]]
  } : (tensor<3x5xcomplex<f32>>, tensor<3x5xcomplex<f32>>)
    -> (tensor<3x5xcomplex<f32>>, tensor<3x5xcomplex<f32>>)
  check.expect_eq %seq_cst, %par_cst#0 : tensor<3x5xcomplex<f32>>
  check.expect_eq %seq_cst, %par_cst#1 : tensor<3x5xcomplex<f32>>

  // Test 3: complex<f32> sharded iota.
  %seq_ciota = func.call @sequential_complex_f32_iota() : () -> tensor<4x6xcomplex<f32>>
  %par_ciota:4 = "interpreter.run_parallel"() {
    programs = [[@parallel_complex_f32_iota, @parallel_complex_f32_iota,
                 @parallel_complex_f32_iota, @parallel_complex_f32_iota]]
  } : () -> (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>,
             tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>)
  %ciota_r0 = "stablehlo.concatenate"(%par_ciota#0, %par_ciota#1) {dimension = 1 : i64}
    : (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x6xcomplex<f32>>
  %ciota_r1 = "stablehlo.concatenate"(%par_ciota#2, %par_ciota#3) {dimension = 1 : i64}
    : (tensor<2x3xcomplex<f32>>, tensor<2x3xcomplex<f32>>) -> tensor<2x6xcomplex<f32>>
  %out_ciota = "stablehlo.concatenate"(%ciota_r0, %ciota_r1) {dimension = 0 : i64}
    : (tensor<2x6xcomplex<f32>>, tensor<2x6xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
  check.expect_eq %seq_ciota, %out_ciota : tensor<4x6xcomplex<f32>>

  // Test 4: complex<f64> reshard + cross-shard halo pad + reduce(add).
  %in_c64 = stablehlo.constant dense<[
    [(1.0, -0.5), (2.5, 1.0), (-1.5, 0.25), (3.0, -2.0), (0.5, 1.5), (-2.0, 0.0)],
    [(0.25, 2.0), (-1.0, -1.5), (4.0, 0.5), (-0.5, 1.0), (1.5, -0.25), (2.0, 3.0)],
    [(-3.0, 0.5), (0.5, 2.5), (1.0, -1.0), (2.25, 0.0), (-1.25, -0.5), (0.0, 1.5)],
    [(2.0, 1.25), (-2.5, 0.0), (0.75, -2.25), (-1.0, 0.5), (3.5, 1.0), (-0.5, -1.0)]
  ]> : tensor<4x6xcomplex<f64>>
  %c64_0 = stablehlo.slice %in_c64 [0:2, 0:6] : (tensor<4x6xcomplex<f64>>) -> tensor<2x6xcomplex<f64>>
  %c64_1 = stablehlo.slice %in_c64 [2:4, 0:6] : (tensor<4x6xcomplex<f64>>) -> tensor<2x6xcomplex<f64>>
  %seq_c64 = func.call @sequential_complex_f64_halo_pad_reduce(%in_c64)
    : (tensor<4x6xcomplex<f64>>) -> tensor<4xcomplex<f64>>
  %par_c64:2 = "interpreter.run_parallel"(%c64_0, %c64_1) {
    programs = [[@parallel_complex_f64_halo_pad_reduce,
                 @parallel_complex_f64_halo_pad_reduce]]
  } : (tensor<2x6xcomplex<f64>>, tensor<2x6xcomplex<f64>>)
    -> (tensor<4xcomplex<f64>>, tensor<4xcomplex<f64>>)
  check.expect_eq %seq_c64, %par_c64#0 : tensor<4xcomplex<f64>>
  check.expect_eq %seq_c64, %par_c64#1 : tensor<4xcomplex<f64>>

  // Test 5: bf16 sharded iota beyond 8-bit significand precision.
  %seq_biota = func.call @sequential_bf16_iota_precision() : () -> tensor<514xbf16>
  %par_biota:2 = "interpreter.run_parallel"() {
    programs = [[@parallel_bf16_iota_precision, @parallel_bf16_iota_precision]]
  } : () -> (tensor<257xbf16>, tensor<257xbf16>)
  %out_biota = "stablehlo.concatenate"(%par_biota#0, %par_biota#1) {dimension = 0 : i64}
    : (tensor<257xbf16>, tensor<257xbf16>) -> tensor<514xbf16>
  check.expect_eq %seq_biota, %out_biota : tensor<514xbf16>

  // Test 6: bf16 indivisible contracting dot_general.
  %lhs_bf16 = stablehlo.constant dense<[
    [1.0, -2.0, 0.5, 3.0, -1.0],
    [2.0, 1.0, -3.0, 0.0, 1.5],
    [-0.5, 2.0, 1.0, -1.0, 0.5]
  ]> : tensor<3x5xbf16>
  %rhs_bf16 = stablehlo.constant dense<[
    [1.0, 0.0, -1.0, 2.0, 0.5, -0.5, 1.0],
    [0.5, 2.0, 1.0, -1.0, 0.0, 1.0, -2.0],
    [-1.0, 0.5, 2.0, 0.5, -1.5, 0.0, 1.0],
    [2.0, -1.0, 0.5, 1.0, 1.0, -2.0, 0.5],
    [0.0, 1.0, -0.5, 0.5, 2.0, 1.0, -1.0]
  ]> : tensor<5x7xbf16>
  %seq_bdot = func.call @sequential_bf16_dot_indivisible(%lhs_bf16, %rhs_bf16)
    : (tensor<3x5xbf16>, tensor<5x7xbf16>) -> tensor<3x7xbf16>
  %par_bdot:4 = "interpreter.run_parallel"(
      %lhs_bf16, %rhs_bf16, %lhs_bf16, %rhs_bf16,
      %lhs_bf16, %rhs_bf16, %lhs_bf16, %rhs_bf16) {
    programs = [[@parallel_bf16_dot_indivisible,
                 @parallel_bf16_dot_indivisible,
                 @parallel_bf16_dot_indivisible,
                 @parallel_bf16_dot_indivisible]]
  } : (tensor<3x5xbf16>, tensor<5x7xbf16>,
       tensor<3x5xbf16>, tensor<5x7xbf16>,
       tensor<3x5xbf16>, tensor<5x7xbf16>,
       tensor<3x5xbf16>, tensor<5x7xbf16>)
    -> (tensor<3x7xbf16>, tensor<3x7xbf16>,
        tensor<3x7xbf16>, tensor<3x7xbf16>)
  check.expect_eq %seq_bdot, %par_bdot#0 : tensor<3x7xbf16>
  check.expect_eq %seq_bdot, %par_bdot#1 : tensor<3x7xbf16>
  check.expect_eq %seq_bdot, %par_bdot#2 : tensor<3x7xbf16>
  check.expect_eq %seq_bdot, %par_bdot#3 : tensor<3x7xbf16>

  // Test 7: f64 indivisible contracting dot_general.
  %lhs_f64 = stablehlo.constant dense<[
    [1.125, -2.5, 0.75, 3.25, -1.5],
    [2.0, 1.375, -3.25, 0.125, 1.75],
    [-0.625, 2.25, 1.0, -1.875, 0.5]
  ]> : tensor<3x5xf64>
  %rhs_f64 = stablehlo.constant dense<[
    [1.0, 0.25, -1.5, 2.0, 0.5, -0.75, 1.25],
    [0.5, 2.125, 1.0, -1.25, 0.0, 1.5, -2.0],
    [-1.25, 0.5, 2.0, 0.75, -1.5, 0.25, 1.0],
    [2.0, -1.0, 0.625, 1.0, 1.25, -2.0, 0.5],
    [0.125, 1.5, -0.5, 0.5, 2.0, 1.0, -1.125]
  ]> : tensor<5x7xf64>
  %seq_fdot = func.call @sequential_f64_dot_indivisible(%lhs_f64, %rhs_f64)
    : (tensor<3x5xf64>, tensor<5x7xf64>) -> tensor<3x7xf64>
  %par_fdot:4 = "interpreter.run_parallel"(
      %lhs_f64, %rhs_f64, %lhs_f64, %rhs_f64,
      %lhs_f64, %rhs_f64, %lhs_f64, %rhs_f64) {
    programs = [[@parallel_f64_dot_indivisible,
                 @parallel_f64_dot_indivisible,
                 @parallel_f64_dot_indivisible,
                 @parallel_f64_dot_indivisible]]
  } : (tensor<3x5xf64>, tensor<5x7xf64>,
       tensor<3x5xf64>, tensor<5x7xf64>,
       tensor<3x5xf64>, tensor<5x7xf64>,
       tensor<3x5xf64>, tensor<5x7xf64>)
    -> (tensor<3x7xf64>, tensor<3x7xf64>,
        tensor<3x7xf64>, tensor<3x7xf64>)
  check.expect_eq %seq_fdot, %par_fdot#0 : tensor<3x7xf64>
  check.expect_eq %seq_fdot, %par_fdot#1 : tensor<3x7xf64>
  check.expect_eq %seq_fdot, %par_fdot#2 : tensor<3x7xf64>
  check.expect_eq %seq_fdot, %par_fdot#3 : tensor<3x7xf64>

  // Test 8: f64 reshard + cross-shard halo pad + negate + cross-shard slice.
  %in_f64 = stablehlo.constant dense<[
    [1.125, 2.25, 3.375, 4.5, 5.625, 6.75],
    [-1.5, -2.5, -3.5, -4.5, -5.5, -6.5],
    [0.25, 1.25, 2.25, 3.25, 4.25, 5.25],
    [-0.75, -1.75, -2.75, -3.75, -4.75, -5.75]
  ]> : tensor<4x6xf64>
  %f0 = stablehlo.slice %in_f64 [0:2, 0:6] : (tensor<4x6xf64>) -> tensor<2x6xf64>
  %f1 = stablehlo.slice %in_f64 [2:4, 0:6] : (tensor<4x6xf64>) -> tensor<2x6xf64>
  %seq_fpad = func.call @sequential_f64_halo_pad_slice(%in_f64)
    : (tensor<4x6xf64>) -> tensor<4x6xf64>
  %par_fpad:2 = "interpreter.run_parallel"(%f0, %f1) {
    programs = [[@parallel_f64_halo_pad_slice,
                 @parallel_f64_halo_pad_slice]]
  } : (tensor<2x6xf64>, tensor<2x6xf64>)
    -> (tensor<4x3xf64>, tensor<4x3xf64>)
  %out_fpad = "stablehlo.concatenate"(%par_fpad#0, %par_fpad#1) {dimension = 1 : i64}
    : (tensor<4x3xf64>, tensor<4x3xf64>) -> tensor<4x6xf64>
  check.expect_eq %seq_fpad, %out_fpad : tensor<4x6xf64>

  return
}
