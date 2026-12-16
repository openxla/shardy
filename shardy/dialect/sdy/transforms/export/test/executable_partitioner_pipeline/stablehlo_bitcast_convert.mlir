// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Case 1: Widening bitcast_convert (ui16 -> ui32) where the innermost casting
// dim is sharded on "y", forcing kNeedReplication before the bitcast and an
// output reshard to [{"y"}, {"x"}] (padded on dim 1 from 3 to 4).
func.func @parallel_bitcast_widening_kneed_replication(
    %arg0: tensor<4x3x2xui16> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}, {"y"}]>})
    -> (tensor<4x4xui32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"y"}, {"x"}]>}) {
  %bc = stablehlo.bitcast_convert %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {}]>]>
  } : (tensor<4x3x2xui16>) -> tensor<4x3xui32>
  %c0 = stablehlo.constant dense<0> : tensor<ui32>
  %out = stablehlo.pad %bc, %c0, low = [0, 0], high = [0, 1], interior = [0, 0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"y"}, {"x"}]>]>
  } : (tensor<4x3xui32>, tensor<ui32>) -> tensor<4x4xui32>
  return %out : tensor<4x4xui32>
}

// Case 2: Narrowing bitcast_convert (ui32 -> ui8) with output reshard onto
// the extra minor dimension along "y".
func.func @parallel_bitcast_narrowing_kneed_replication(
    %arg0: tensor<4x3xui32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}]>})
    -> (tensor<4x3x4xui8> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {}, {"y"}]>}) {
  %0 = stablehlo.bitcast_convert %arg0 {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {}, {}]>]>
  } : (tensor<4x3xui32>) -> tensor<4x3x4xui8>
  return %0 : tensor<4x3x4xui8>
}

// Case 3: Widening bitcast_convert with an indivisible sharded outer dim (3 on
// mesh_2).
func.func @parallel_bitcast_indivisible_outer(
    %arg0: tensor<4x2xui16> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
    -> (tensor<4xui32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>}) {
  %sliced = stablehlo.slice %arg0 [0:3, 0:2] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>
  } : (tensor<4x2xui16>) -> tensor<3x2xui16>
  %bc = stablehlo.bitcast_convert %sliced {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>
  } : (tensor<3x2xui16>) -> tensor<3xui32>
  %c0 = stablehlo.constant dense<0> : tensor<ui32>
  %out = stablehlo.pad %bc, %c0, low = [0], high = [1], interior = [0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>
  } : (tensor<3xui32>, tensor<ui32>) -> tensor<4xui32>
  return %out : tensor<4xui32>
}

// Case 4: Same-bitwidth bitcast_convert (f32 -> i32) on an indivisible 1D
// tensor (5 on mesh_2).
func.func @parallel_bitcast_same_rank_f32_to_i32(
    %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>})
    -> (tensor<6xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}]>}) {
  %sliced = stablehlo.slice %arg0 [0:5] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>
  } : (tensor<6xf32>) -> tensor<5xf32>
  %bc = stablehlo.bitcast_convert %sliced {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>
  } : (tensor<5xf32>) -> tensor<5xi32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %out = stablehlo.pad %bc, %c0, low = [0], high = [1], interior = [0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}]>]>
  } : (tensor<5xi32>, tensor<i32>) -> tensor<6xi32>
  return %out : tensor<6xi32>
}

//--- part2.mlir

func.func @main() {
  // === Case 1: Widening bitcast_convert with kNeedReplication ===
  %in1 = stablehlo.constant dense<[
    [[  1,  2], [  3,  4], [  5,  6]],
    [[  7,  8], [  9, 10], [ 11, 12]],
    [[ 13, 14], [ 15, 16], [ 17, 18]],
    [[ 19, 20], [ 21, 22], [ 23, 24]]
  ]> : tensor<4x3x2xui16>

  %seq1 = func.call @sequential_bitcast_widening_kneed_replication(%in1)
      : (tensor<4x3x2xui16>) -> tensor<4x4xui32>

  %in1_00 = stablehlo.slice %in1 [0:2, 0:3, 0:1] : (tensor<4x3x2xui16>) -> tensor<2x3x1xui16>
  %in1_01 = stablehlo.slice %in1 [0:2, 0:3, 1:2] : (tensor<4x3x2xui16>) -> tensor<2x3x1xui16>
  %in1_10 = stablehlo.slice %in1 [2:4, 0:3, 0:1] : (tensor<4x3x2xui16>) -> tensor<2x3x1xui16>
  %in1_11 = stablehlo.slice %in1 [2:4, 0:3, 1:2] : (tensor<4x3x2xui16>) -> tensor<2x3x1xui16>

  %pars1:4 = "interpreter.run_parallel"(%in1_00, %in1_01, %in1_10, %in1_11) {
    programs = [[@parallel_bitcast_widening_kneed_replication,
                 @parallel_bitcast_widening_kneed_replication,
                 @parallel_bitcast_widening_kneed_replication,
                 @parallel_bitcast_widening_kneed_replication]]
  } : (tensor<2x3x1xui16>, tensor<2x3x1xui16>, tensor<2x3x1xui16>, tensor<2x3x1xui16>)
    -> (tensor<2x2xui32>, tensor<2x2xui32>, tensor<2x2xui32>, tensor<2x2xui32>)

  %p1_r0 = "stablehlo.concatenate"(%pars1#0, %pars1#2) {dimension = 1 : i64}
      : (tensor<2x2xui32>, tensor<2x2xui32>) -> tensor<2x4xui32>
  %p1_r1 = "stablehlo.concatenate"(%pars1#1, %pars1#3) {dimension = 1 : i64}
      : (tensor<2x2xui32>, tensor<2x2xui32>) -> tensor<2x4xui32>
  %par1_full = "stablehlo.concatenate"(%p1_r0, %p1_r1) {dimension = 0 : i64}
      : (tensor<2x4xui32>, tensor<2x4xui32>) -> tensor<4x4xui32>
  %par1 = stablehlo.slice %par1_full [0:4, 0:3] : (tensor<4x4xui32>) -> tensor<4x3xui32>
  %seq1_valid = stablehlo.slice %seq1 [0:4, 0:3] : (tensor<4x4xui32>) -> tensor<4x3xui32>
  check.expect_eq %seq1_valid, %par1 : tensor<4x3xui32>

  // === Case 2: Narrowing bitcast_convert with output reshard ===
  %in2 = stablehlo.constant dense<[
    [0x01020304, 0x05060708, 0x090A0B0C],
    [0x11121314, 0x15161718, 0x191A1B1C],
    [0x21222324, 0x25262728, 0x292A2B2C],
    [0x31323334, 0x35363738, 0x393A3B3C]
  ]> : tensor<4x3xui32>

  %seq2 = func.call @sequential_bitcast_narrowing_kneed_replication(%in2)
      : (tensor<4x3xui32>) -> tensor<4x3x4xui8>

  %in2_s0 = stablehlo.slice %in2 [0:2, 0:3] : (tensor<4x3xui32>) -> tensor<2x3xui32>
  %in2_s1 = stablehlo.slice %in2 [2:4, 0:3] : (tensor<4x3xui32>) -> tensor<2x3xui32>

  %pars2:4 = "interpreter.run_parallel"(%in2_s0, %in2_s0, %in2_s1, %in2_s1) {
    programs = [[@parallel_bitcast_narrowing_kneed_replication,
                 @parallel_bitcast_narrowing_kneed_replication,
                 @parallel_bitcast_narrowing_kneed_replication,
                 @parallel_bitcast_narrowing_kneed_replication]]
  } : (tensor<2x3xui32>, tensor<2x3xui32>, tensor<2x3xui32>, tensor<2x3xui32>)
    -> (tensor<2x3x2xui8>, tensor<2x3x2xui8>, tensor<2x3x2xui8>, tensor<2x3x2xui8>)

  %p2_x0 = "stablehlo.concatenate"(%pars2#0, %pars2#1) {dimension = 2 : i64}
      : (tensor<2x3x2xui8>, tensor<2x3x2xui8>) -> tensor<2x3x4xui8>
  %p2_x1 = "stablehlo.concatenate"(%pars2#2, %pars2#3) {dimension = 2 : i64}
      : (tensor<2x3x2xui8>, tensor<2x3x2xui8>) -> tensor<2x3x4xui8>
  %par2 = "stablehlo.concatenate"(%p2_x0, %p2_x1) {dimension = 0 : i64}
      : (tensor<2x3x4xui8>, tensor<2x3x4xui8>) -> tensor<4x3x4xui8>
  check.expect_eq %seq2, %par2 : tensor<4x3x4xui8>

  // === Case 3: Widening bitcast_convert with indivisible outer dim ===
  %in3 = stablehlo.constant dense<[
    [101, 202],
    [303, 404],
    [505, 606],
    [999, 999]
  ]> : tensor<4x2xui16>

  %seq3 = func.call @sequential_bitcast_indivisible_outer(%in3)
      : (tensor<4x2xui16>) -> tensor<4xui32>

  %in3_s0 = stablehlo.slice %in3 [0:2, 0:2] : (tensor<4x2xui16>) -> tensor<2x2xui16>
  %in3_s1 = stablehlo.slice %in3 [2:4, 0:2] : (tensor<4x2xui16>) -> tensor<2x2xui16>

  %pars3:2 = "interpreter.run_parallel"(%in3_s0, %in3_s1) {
    programs = [[@parallel_bitcast_indivisible_outer,
                 @parallel_bitcast_indivisible_outer]]
  } : (tensor<2x2xui16>, tensor<2x2xui16>) -> (tensor<2xui32>, tensor<2xui32>)

  %par3_full = "stablehlo.concatenate"(%pars3#0, %pars3#1) {dimension = 0 : i64}
      : (tensor<2xui32>, tensor<2xui32>) -> tensor<4xui32>
  %par3 = stablehlo.slice %par3_full [0:3] : (tensor<4xui32>) -> tensor<3xui32>
  %seq3_valid = stablehlo.slice %seq3 [0:3] : (tensor<4xui32>) -> tensor<3xui32>
  check.expect_eq %seq3_valid, %par3 : tensor<3xui32>

  // === Case 4: Same-rank f32 -> i32 bitcast_convert on indivisible 1D tensor ===
  %in4 = stablehlo.constant dense<[-1.5, 0.0, 2.25, -3.75, 42.5, 99.0]> : tensor<6xf32>

  %seq4 = func.call @sequential_bitcast_same_rank_f32_to_i32(%in4)
      : (tensor<6xf32>) -> tensor<6xi32>

  %in4_s0 = stablehlo.slice %in4 [0:3] : (tensor<6xf32>) -> tensor<3xf32>
  %in4_s1 = stablehlo.slice %in4 [3:6] : (tensor<6xf32>) -> tensor<3xf32>

  %pars4:2 = "interpreter.run_parallel"(%in4_s0, %in4_s1) {
    programs = [[@parallel_bitcast_same_rank_f32_to_i32,
                 @parallel_bitcast_same_rank_f32_to_i32]]
  } : (tensor<3xf32>, tensor<3xf32>) -> (tensor<3xi32>, tensor<3xi32>)

  %par4_full = "stablehlo.concatenate"(%pars4#0, %pars4#1) {dimension = 0 : i64}
      : (tensor<3xi32>, tensor<3xi32>) -> tensor<6xi32>
  %par4 = stablehlo.slice %par4_full [0:5] : (tensor<6xi32>) -> tensor<5xi32>
  %seq4_valid = stablehlo.slice %seq4 [0:5] : (tensor<6xi32>) -> tensor<5xi32>
  check.expect_eq %seq4_valid, %par4 : tensor<5xi32>

  return
}
