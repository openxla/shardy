// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Contracting-dim sharded dot_general on bf16 with indivisible dims.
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

// Max reduction along an indivisible sharded dim on bf16 (exercises bf16
// negative-infinity padding identity).
func.func @parallel_bf16_reduce_max_indivisible(
    %arg0: tensor<3x5xbf16> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {}]>})
    -> (tensor<3xbf16> {sdy.sharding = #sdy.sharding<@mesh_2, [{}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<3x5xbf16>
  %init = stablehlo.constant dense<0xFF80> : tensor<bf16>
  %1 = stablehlo.reduce(%0 init: %init) across dimensions = [1]
      {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2, [{}]>]>}
      : (tensor<3x5xbf16>, tensor<bf16>) -> tensor<3xbf16>
      reducer(%lhs: tensor<bf16>, %rhs: tensor<bf16>) {
        %max = stablehlo.maximum %lhs, %rhs : tensor<bf16>
        stablehlo.return %max : tensor<bf16>
      }
  return %1 : tensor<3xbf16>
}

func.func @sequential_bf16_reduce_max_indivisible(
    %arg0: tensor<3x5xbf16>) -> tensor<3xbf16> {
  %init = stablehlo.constant dense<0xFF80> : tensor<bf16>
  %1 = stablehlo.reduce(%arg0 init: %init) across dimensions = [1]
      : (tensor<3x5xbf16>, tensor<bf16>) -> tensor<3xbf16>
      reducer(%lhs: tensor<bf16>, %rhs: tensor<bf16>) {
        %max = stablehlo.maximum %lhs, %rhs : tensor<bf16>
        stablehlo.return %max : tensor<bf16>
      }
  return %1 : tensor<3xbf16>
}

// All-to-all reshard + pad with halo exchange on bf16.
func.func @parallel_bf16_reshard_and_pad(
    %arg0: tensor<4x6xbf16> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<6x8xbf16> {sdy.sharding = #sdy.sharding<@mesh_2, [{}, {"x"}]>}) {
  %resharded = sdy.reshard %arg0 <@mesh_2, [{}, {"x"}]> : tensor<4x6xbf16>
  %pad_val = stablehlo.constant dense<-1.5> : tensor<bf16>
  %padded = stablehlo.pad %resharded, %pad_val, low = [1, 1], high = [1, 1], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{}, {"x"}]>]>
  } : (tensor<4x6xbf16>, tensor<bf16>) -> tensor<6x8xbf16>
  return %padded : tensor<6x8xbf16>
}

func.func @sequential_bf16_reshard_and_pad(
    %arg0: tensor<4x6xbf16>) -> tensor<6x8xbf16> {
  %pad_val = stablehlo.constant dense<-1.5> : tensor<bf16>
  %padded = stablehlo.pad %arg0, %pad_val, low = [1, 1], high = [1, 1], interior = [0, 0]
      : (tensor<4x6xbf16>, tensor<bf16>) -> tensor<6x8xbf16>
  return %padded : tensor<6x8xbf16>
}

// Sharded iota on bf16.
func.func @parallel_bf16_iota()
    -> (tensor<4x6xbf16> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>}) {
  %0 = stablehlo.iota dim = 1 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>
  } : tensor<4x6xbf16>
  return %0 : tensor<4x6xbf16>
}

func.func @sequential_bf16_iota() -> tensor<4x6xbf16> {
  %0 = stablehlo.iota dim = 1 : tensor<4x6xbf16>
  return %0 : tensor<4x6xbf16>
}

//--- part2.mlir

func.func @main() {
  // Exact small integer/dyadic values so bf16 arithmetic matches bit-for-bit.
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

  // Test 1: bf16 indivisible contracting dot_general.
  %seq_dot = func.call @sequential_bf16_dot_indivisible(%lhs_bf16, %rhs_bf16)
    : (tensor<3x5xbf16>, tensor<5x7xbf16>) -> tensor<3x7xbf16>
  %par_dot:4 = "interpreter.run_parallel"(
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
  check.expect_eq %seq_dot, %par_dot#0 : tensor<3x7xbf16>
  check.expect_eq %seq_dot, %par_dot#3 : tensor<3x7xbf16>

  // Test 2: bf16 indivisible max reduction with all-negative values.
  %neg_bf16 = stablehlo.constant dense<[
    [-5.0, -2.0, -8.0, -1.5, -4.0],
    [-10.0, -3.5, -7.0, -6.0, -2.5],
    [-4.0, -9.0, -1.0, -3.0, -6.5]
  ]> : tensor<3x5xbf16>
  %seq_max = func.call @sequential_bf16_reduce_max_indivisible(%neg_bf16)
    : (tensor<3x5xbf16>) -> tensor<3xbf16>
  %par_max:2 = "interpreter.run_parallel"(%neg_bf16, %neg_bf16) {
    programs = [[@parallel_bf16_reduce_max_indivisible,
                 @parallel_bf16_reduce_max_indivisible]]
  } : (tensor<3x5xbf16>, tensor<3x5xbf16>)
    -> (tensor<3xbf16>, tensor<3xbf16>)
  check.expect_eq %seq_max, %par_max#0 : tensor<3xbf16>
  check.expect_eq %seq_max, %par_max#1 : tensor<3xbf16>

  // Test 3: bf16 reshard + pad with halo exchange.
  %in_pad = stablehlo.constant dense<[
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0],
    [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
    [-0.5, -1.5, -2.5, -3.5, -4.5, -5.5]
  ]> : tensor<4x6xbf16>
  %p0 = stablehlo.slice %in_pad [0:2, 0:6] : (tensor<4x6xbf16>) -> tensor<2x6xbf16>
  %p1 = stablehlo.slice %in_pad [2:4, 0:6] : (tensor<4x6xbf16>) -> tensor<2x6xbf16>

  %seq_pad = func.call @sequential_bf16_reshard_and_pad(%in_pad)
    : (tensor<4x6xbf16>) -> tensor<6x8xbf16>
  %par_pad:2 = "interpreter.run_parallel"(%p0, %p1) {
    programs = [[@parallel_bf16_reshard_and_pad,
                 @parallel_bf16_reshard_and_pad]]
  } : (tensor<2x6xbf16>, tensor<2x6xbf16>)
    -> (tensor<6x4xbf16>, tensor<6x4xbf16>)
  %out_pad = "stablehlo.concatenate"(%par_pad#0, %par_pad#1) {dimension = 1 : i64}
    : (tensor<6x4xbf16>, tensor<6x4xbf16>) -> tensor<6x8xbf16>
  check.expect_eq %seq_pad, %out_pad : tensor<6x8xbf16>

  // Test 4: bf16 sharded iota.
  %seq_iota = func.call @sequential_bf16_iota() : () -> tensor<4x6xbf16>
  %par_iota:4 = "interpreter.run_parallel"() {
    programs = [[@parallel_bf16_iota, @parallel_bf16_iota,
                 @parallel_bf16_iota, @parallel_bf16_iota]]
  } : () -> (tensor<2x3xbf16>, tensor<2x3xbf16>,
             tensor<2x3xbf16>, tensor<2x3xbf16>)
  %iota_r0 = "stablehlo.concatenate"(%par_iota#0, %par_iota#1) {dimension = 1 : i64}
    : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x6xbf16>
  %iota_r1 = "stablehlo.concatenate"(%par_iota#2, %par_iota#3) {dimension = 1 : i64}
    : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x6xbf16>
  %out_iota = "stablehlo.concatenate"(%iota_r0, %iota_r1) {dimension = 0 : i64}
    : (tensor<2x6xbf16>, tensor<2x6xbf16>) -> tensor<4x6xbf16>
  check.expect_eq %seq_iota, %out_iota : tensor<4x6xbf16>

  return
}
