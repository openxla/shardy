// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Contracting-dim sharded dot_general on f64 with indivisible dims.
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

// Product reduction along an indivisible sharded dim on f64.
func.func @parallel_f64_reduce_mul_indivisible(
    %arg0: tensor<3x5xf64> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<3xf64> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<3x5xf64>
  %init = stablehlo.constant dense<1.0> : tensor<f64>
  %1 = stablehlo.reduce(%0 init: %init) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2, [{}]>]>}
      : (tensor<3x5xf64>, tensor<f64>) -> tensor<3xf64>
      reducer(%lhs: tensor<f64>, %rhs: tensor<f64>) {
        %mul = stablehlo.multiply %lhs, %rhs : tensor<f64>
        stablehlo.return %mul : tensor<f64>
      }
  return %1 : tensor<3xf64>
}

func.func @sequential_f64_reduce_mul_indivisible(
    %arg0: tensor<3x5xf64>) -> tensor<3xf64> {
  %init = stablehlo.constant dense<1.0> : tensor<f64>
  %1 = stablehlo.reduce(%arg0 init: %init) across dimensions = [1]
      : (tensor<3x5xf64>, tensor<f64>) -> tensor<3xf64>
      reducer(%lhs: tensor<f64>, %rhs: tensor<f64>) {
        %mul = stablehlo.multiply %lhs, %rhs : tensor<f64>
        stablehlo.return %mul : tensor<f64>
      }
  return %1 : tensor<3xf64>
}

// All-to-all reshard, pad with halo exchange, and offset slice on f64.
func.func @parallel_f64_reshard_pad_slice(
    %arg0: tensor<4x6xf64> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4x6xf64> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>}) {
  %resharded = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<4x6xf64>
  %pad_val = stablehlo.constant dense<-0.125> : tensor<f64>
  %padded = stablehlo.pad %resharded, %pad_val, low = [1, 2], high = [1, 1], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<4x6xf64>, tensor<f64>) -> tensor<6x9xf64>
  %sliced = stablehlo.slice %padded [1:5, 2:8] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<6x9xf64>) -> tensor<4x6xf64>
  return %sliced : tensor<4x6xf64>
}

func.func @sequential_f64_reshard_pad_slice(
    %arg0: tensor<4x6xf64>) -> tensor<4x6xf64> {
  %pad_val = stablehlo.constant dense<-0.125> : tensor<f64>
  %padded = stablehlo.pad %arg0, %pad_val, low = [1, 2], high = [1, 1], interior = [0, 0]
      : (tensor<4x6xf64>, tensor<f64>) -> tensor<6x9xf64>
  %sliced = stablehlo.slice %padded [1:5, 2:8]
      : (tensor<6x9xf64>) -> tensor<4x6xf64>
  return %sliced : tensor<4x6xf64>
}

// Sharded iota on f64.
func.func @parallel_f64_iota()
    -> (tensor<4x6xf64> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>}) {
  %0 = stablehlo.iota dim = 1 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>
  } : tensor<4x6xf64>
  return %0 : tensor<4x6xf64>
}

func.func @sequential_f64_iota() -> tensor<4x6xf64> {
  %0 = stablehlo.iota dim = 1 : tensor<4x6xf64>
  return %0 : tensor<4x6xf64>
}

//--- part2.mlir

func.func @main() {
  // Test 1: f64 indivisible contracting dot_general.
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

  %seq_dot = func.call @sequential_f64_dot_indivisible(%lhs_f64, %rhs_f64)
    : (tensor<3x5xf64>, tensor<5x7xf64>) -> tensor<3x7xf64>
  %par_dot:4 = "interpreter.run_parallel"(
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
  check.expect_eq %seq_dot, %par_dot#0 : tensor<3x7xf64>
  check.expect_eq %seq_dot, %par_dot#3 : tensor<3x7xf64>

  // Test 2: f64 indivisible product reduction.
  %seq_mul = func.call @sequential_f64_reduce_mul_indivisible(%lhs_f64)
    : (tensor<3x5xf64>) -> tensor<3xf64>
  %par_mul:2 = "interpreter.run_parallel"(%lhs_f64, %lhs_f64) {
    programs = [[@parallel_f64_reduce_mul_indivisible,
                 @parallel_f64_reduce_mul_indivisible]]
  } : (tensor<3x5xf64>, tensor<3x5xf64>)
    -> (tensor<3xf64>, tensor<3xf64>)
  check.expect_eq %seq_mul, %par_mul#0 : tensor<3xf64>
  check.expect_eq %seq_mul, %par_mul#1 : tensor<3xf64>

  // Test 3: f64 reshard + pad + offset slice.
  %in_f64 = stablehlo.constant dense<[
    [1.125, 2.25, 3.375, 4.5, 5.625, 6.75],
    [-1.5, -2.5, -3.5, -4.5, -5.5, -6.5],
    [0.25, 1.25, 2.25, 3.25, 4.25, 5.25],
    [-0.75, -1.75, -2.75, -3.75, -4.75, -5.75]
  ]> : tensor<4x6xf64>
  %f0 = stablehlo.slice %in_f64 [0:2, 0:6] : (tensor<4x6xf64>) -> tensor<2x6xf64>
  %f1 = stablehlo.slice %in_f64 [2:4, 0:6] : (tensor<4x6xf64>) -> tensor<2x6xf64>

  %seq_slice = func.call @sequential_f64_reshard_pad_slice(%in_f64)
    : (tensor<4x6xf64>) -> tensor<4x6xf64>
  %par_slice:2 = "interpreter.run_parallel"(%f0, %f1) {
    programs = [[@parallel_f64_reshard_pad_slice,
                 @parallel_f64_reshard_pad_slice]]
  } : (tensor<2x6xf64>, tensor<2x6xf64>)
    -> (tensor<4x3xf64>, tensor<4x3xf64>)
  %out_slice = "stablehlo.concatenate"(%par_slice#0, %par_slice#1) {dimension = 1 : i64}
    : (tensor<4x3xf64>, tensor<4x3xf64>) -> tensor<4x6xf64>
  check.expect_eq %seq_slice, %out_slice : tensor<4x6xf64>

  // Test 4: f64 sharded iota.
  %seq_iota = func.call @sequential_f64_iota() : () -> tensor<4x6xf64>
  %par_iota:4 = "interpreter.run_parallel"() {
    programs = [[@parallel_f64_iota, @parallel_f64_iota,
                 @parallel_f64_iota, @parallel_f64_iota]]
  } : () -> (tensor<2x3xf64>, tensor<2x3xf64>,
             tensor<2x3xf64>, tensor<2x3xf64>)
  %iota_r0 = "stablehlo.concatenate"(%par_iota#0, %par_iota#1) {dimension = 1 : i64}
    : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<2x6xf64>
  %iota_r1 = "stablehlo.concatenate"(%par_iota#2, %par_iota#3) {dimension = 1 : i64}
    : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<2x6xf64>
  %out_iota = "stablehlo.concatenate"(%iota_r0, %iota_r1) {dimension = 0 : i64}
    : (tensor<2x6xf64>, tensor<2x6xf64>) -> tensor<4x6xf64>
  check.expect_eq %seq_iota, %out_iota : tensor<4x6xf64>

  return
}
