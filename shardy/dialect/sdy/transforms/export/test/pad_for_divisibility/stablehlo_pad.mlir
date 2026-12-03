// RUN: sdy_opt %s -sdy-pad-for-divisibility | FileCheck %s

sdy.mesh @mesh_4 = <["x"=4]>
sdy.mesh @mesh_2 = <["x"=2]>
sdy.mesh @mesh_3 = <["x"=3]>

// CHECK-LABEL: func @extend_padding(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<10x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare  LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xi32>, tensor<8x8xi32>) -> tensor<8x8xi1>
// CHECK-NEXT:    %[[BCAST_CST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_CST]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi1>, tensor<8x8xf32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SELECT]], %[[CST]], low = [1, 0], high = [3, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<12x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD]] out_sharding=<@mesh_4, [{}, {}]> : tensor<12x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:10, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<12x8xf32>) -> tensor<10x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<10x8xf32>
// CHECK-NEXT:  }
func.func @extend_padding(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<10x8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [1, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<10x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<10x8xf32>
  return %2 : tensor<10x8xf32>
}

// CHECK-LABEL: func @interior_padding(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<15x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare  LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xi32>, tensor<8x8xi32>) -> tensor<8x8xi1>
// CHECK-NEXT:    %[[BCAST_CST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_CST]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi1>, tensor<8x8xf32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SELECT]], %[[CST]], low = [1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<16x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD]] out_sharding=<@mesh_4, [{}, {}]> : tensor<16x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:15, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<16x8xf32>) -> tensor<15x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<15x8xf32>
// CHECK-NEXT:  }
func.func @interior_padding(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<15x8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [1, 0], high = [1, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<15x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<15x8xf32>
  return %2 : tensor<15x8xf32>
}

// CHECK-LABEL: func @no_op(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<12x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SLICE]], %[[CST]], low = [2, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<12x8xf32>
// CHECK-NEXT:    return %[[PAD]] : tensor<12x8xf32>
// CHECK-NEXT:  }
func.func @no_op(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<12x8xf32> {
  %0 = stablehlo.slice %arg0 [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [2, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<12x8xf32>
  return %1 : tensor<12x8xf32>
}

// The pad below is padded for divisibility along dim 0 (9 -> 12) with its own
// zero padding value, so the trailing rows 9-11 are already zero. The pad
// pattern registers this zero padding in the padding cache, so the dot_general
// pattern can contract over dim 0 without inserting an iota/compare/select mask
// on the lhs. Without caching, the lhs would be masked with a stablehlo.select.
// CHECK-LABEL: func @pad_then_dot_general
// CHECK-SAME:    %[[ARG0:.*]]: tensor<7x7xf32>, %[[ARG1:.*]]: tensor<9x5xf32>
// CHECK-DAG:     %[[CST0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:     %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST0]], low = [1, 0], high = [4, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x7xf32>, tensor<f32>) -> tensor<12x7xf32>
// CHECK-DAG:     %[[CST1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-DAG:     %[[PAD1:.*]] = stablehlo.pad %[[ARG1]], %[[CST1]], low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<9x5xf32>, tensor<f32>) -> tensor<12x5xf32>
// CHECK-DAG:     %[[SLICE:.*]] = sdy.all_slice [{"x"}, {}] %[[PAD1]] out_sharding=<@mesh_4, [{"x"}, {}]> : tensor<12x5xf32>
// CHECK-NOT:     stablehlo.select
// The dot_general consumes %[[PAD0]] directly, i.e. no mask is applied.
// CHECK:         %[[DOT:.*]] = stablehlo.dot_general %[[PAD0]], %[[SLICE]], contracting_dims = [0] x [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<12x7xf32>, tensor<12x5xf32>) -> tensor<7x5xf32>
// CHECK-NEXT:    return %[[DOT]] : tensor<7x5xf32>
func.func @pad_then_dot_general(%arg0: tensor<7x7xf32>, %arg1: tensor<9x5xf32>) -> tensor<7x5xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.pad %arg0, %cst, low = [1, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x7xf32>, tensor<f32>) -> tensor<9x7xf32>
  %arg1_sharded = sdy.all_slice [{"x"}, {}] %arg1 out_sharding=<@mesh_4, [{"x"}, {}]> : tensor<9x5xf32>
  %1 = stablehlo.dot_general %0, %arg1_sharded, contracting_dims = [0] x [0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}, {}]>]>} : (tensor<9x7xf32>, tensor<9x5xf32>) -> tensor<7x5xf32>
  return %1 : tensor<7x5xf32>
}

// Same idea for stablehlo.reduce: the pad result is sharded along the
// reduction dim and padded for divisibility (7 -> 8) with zero. Zero is the
// identity of add, so the reduce consumes the padded tensor directly instead
// of masking column 7 with a stablehlo.select.
// CHECK-LABEL: func @zero_pad_then_reduce_add
// CHECK-SAME:    %[[ARG0:.*]]: tensor<4x5xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [0, 3], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {"x"}]>]>} : (tensor<4x5xf32>, tensor<f32>) -> tensor<4x8xf32>
// CHECK-NEXT:    %[[REDUCE:.*]] = stablehlo.reduce(%[[PAD]] init: %[[CST]]) applies stablehlo.add across dimensions = [1]
// CHECK-SAME:    : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[REDUCE]] : tensor<4xf32>
func.func @zero_pad_then_reduce_add(%arg0: tensor<4x5xf32>) -> tensor<4xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.pad %arg0, %cst, low = [0, 0], high = [0, 2], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}, {"x"}]>]>} : (tensor<4x5xf32>, tensor<f32>) -> tensor<4x7xf32>
  %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}]>]>} : (tensor<4x7xf32>, tensor<f32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}

// Negative case: the pad value is 1, so the padded column 7 holds 1, which is
// not the identity of add. The mask must stay: column 7 (iota >= 7) is replaced
// with the init value 0 before the reduce. The real padding in columns 5-6
// (iota < 7) is kept, since those 1s are part of the original tensor.
// CHECK-LABEL: func @one_pad_then_reduce_add
// CHECK-SAME:    %[[ARG0:.*]]: tensor<4x5xf32>
// CHECK-DAG:     %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// CHECK-DAG:     %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK:         %[[PAD:.*]] = stablehlo.pad %[[ARG0]], %[[ONE]], low = [0, 0], high = [0, 3], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {"x"}]>]>} : (tensor<4x5xf32>, tensor<f32>) -> tensor<4x8xf32>
// CHECK:         %[[IOTA:.*]] = stablehlo.iota dim = 1
// CHECK:         %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK:         %[[MASK:.*]] = stablehlo.compare  LT, %[[IOTA]], %{{.*}}
// CHECK:         %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[PAD]], %{{.*}}
// CHECK:         %[[REDUCE:.*]] = stablehlo.reduce(%[[SELECT]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [1]
// CHECK-SAME:    : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
// CHECK-NEXT:    return %[[REDUCE]] : tensor<4xf32>
func.func @one_pad_then_reduce_add(%arg0: tensor<4x5xf32>) -> tensor<4xf32> {
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.pad %arg0, %one, low = [0, 0], high = [0, 2], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}, {"x"}]>]>} : (tensor<4x5xf32>, tensor<f32>) -> tensor<4x7xf32>
  %1 = stablehlo.reduce(%0 init: %zero) applies stablehlo.add across dimensions = [1] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}]>]>} : (tensor<4x7xf32>, tensor<f32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}

// CHECK-LABEL: func @negative_high_padding(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<7x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SLICE]], %[[CST]], low = [1, 0], high = [-1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD]] out_sharding=<@mesh_4, [{}, {}]> : tensor<8x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<7x8xf32>
// CHECK-NEXT:  }
func.func @negative_high_padding(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<7x8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [1, 0], high = [-1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<7x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<7x8xf32>
  return %2 : tensor<7x8xf32>
}

// CHECK-LABEL: func @negative_low_padding(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<7x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare  LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xi32>, tensor<8x8xi32>) -> tensor<8x8xi1>
// CHECK-NEXT:    %[[BCAST_CST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_CST]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi1>, tensor<8x8xf32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SELECT]], %[[CST]], low = [-1, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD]] out_sharding=<@mesh_4, [{}, {}]> : tensor<8x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<7x8xf32>
// CHECK-NEXT:  }
func.func @negative_low_padding(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<7x8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [-1, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<7x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<7x8xf32>
  return %2 : tensor<7x8xf32>
}

// CHECK-LABEL: func @negative_high_padding_become_noop(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<6x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SLICE]], %[[CST]], low = [0, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD]] out_sharding=<@mesh_4, [{}, {}]> : tensor<8x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:6, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<8x8xf32>) -> tensor<6x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<6x8xf32>
// CHECK-NEXT:  }
func.func @negative_high_padding_become_noop(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<6x8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [0, 0], high = [-1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<6x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<6x8xf32>
  return %2 : tensor<6x8xf32>
}

// CHECK-LABEL: func @interior_padding_divisible_result(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<16x8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare  LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xi32>, tensor<8x8xi32>) -> tensor<8x8xi1>
// CHECK-NEXT:    %[[BCAST_CST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_CST]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi1>, tensor<8x8xf32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SELECT]], %[[CST]], low = [1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<16x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD]] out_sharding=<@mesh_4, [{}, {}]> : tensor<16x8xf32>
// CHECK-NEXT:    return %[[ALL_GATHER]] : tensor<16x8xf32>
// CHECK-NEXT:  }
func.func @interior_padding_divisible_result(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<16x8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [1, 0], high = [2, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<16x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<16x8xf32>
  return %2 : tensor<16x8xf32>
}

// When high padding is reduced (high = [1, 0] -> [0, 0]) and the input is
// already padded with the matching padding value in PaddingCache (here 0.0 from
// sdy.all_slice), no iota/compare/select mask is needed before stablehlo.pad.
// CHECK-LABEL: func @high_padding_reduced_matching_cached_padding(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<7x8xf32>) -> tensor<15x8xf32> {
// CHECK-NEXT:    %[[ZERO0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[ZERO0]], low = [0, 0], high = [1, 0], interior = [0, 0] : (tensor<7x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[ALL_SLICE:.*]] = sdy.all_slice [{"x"}, {}] %[[PAD0]] out_sharding=<@mesh_4, [{"x"}, {}]> : tensor<8x8xf32>
// CHECK-NEXT:    %[[ZERO1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NOT:     stablehlo.select
// CHECK-NEXT:    %[[PAD1:.*]] = stablehlo.pad %[[ALL_SLICE]], %[[ZERO1]], low = [1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<16x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD1]] out_sharding=<@mesh_4, [{}, {}]> : tensor<16x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:15, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<16x8xf32>) -> tensor<15x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<15x8xf32>
// CHECK-NEXT:  }
func.func @high_padding_reduced_matching_cached_padding(%arg0: tensor<7x8xf32>) -> tensor<15x8xf32> {
  %0 = sdy.all_slice [{"x"}, {}] %arg0 out_sharding=<@mesh_4, [{"x"}, {}]> : tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [1, 0], high = [1, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<15x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<15x8xf32>
  return %2 : tensor<15x8xf32>
}

// Negative case: when high padding is reduced and the input's cached padding
// (0.0 from sdy.all_slice) does not match the pad op's padding value (1.0),
// ensurePaddingWithValue must still mask the padded region with 1.0.
// CHECK-LABEL: func @high_padding_reduced_mismatched_cached_padding(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<7x8xf32>) -> tensor<15x8xf32> {
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[ZERO]], low = [0, 0], high = [1, 0], interior = [0, 0] : (tensor<7x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[ALL_SLICE:.*]] = sdy.all_slice [{"x"}, {}] %[[PAD0]] out_sharding=<@mesh_4, [{"x"}, {}]> : tensor<8x8xf32>
// CHECK-NEXT:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xi32>, tensor<8x8xi32>) -> tensor<8x8xi1>
// CHECK-NEXT:    %[[BCAST_ONE:.*]] = stablehlo.broadcast_in_dim %[[ONE]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[ALL_SLICE]], %[[BCAST_ONE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi1>, tensor<8x8xf32>
// CHECK-NEXT:    %[[PAD1:.*]] = stablehlo.pad %[[SELECT]], %[[ONE]], low = [1, 0], high = [0, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<16x8xf32>
// CHECK-NEXT:    %[[ALL_GATHER:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD1]] out_sharding=<@mesh_4, [{}, {}]> : tensor<16x8xf32>
// CHECK-NEXT:    %[[TRIM:.*]] = stablehlo.slice %[[ALL_GATHER]] [0:15, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<16x8xf32>) -> tensor<15x8xf32>
// CHECK-NEXT:    return %[[TRIM]] : tensor<15x8xf32>
// CHECK-NEXT:  }
func.func @high_padding_reduced_mismatched_cached_padding(%arg0: tensor<7x8xf32>) -> tensor<15x8xf32> {
  %0 = sdy.all_slice [{"x"}, {}] %arg0 out_sharding=<@mesh_4, [{"x"}, {}]> : tensor<7x8xf32>
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %one, low = [1, 0], high = [1, 0], interior = [1, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<15x8xf32>
  %2 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<15x8xf32>
  return %2 : tensor<15x8xf32>
}

// Negative case: when stablehlo.pad has negative high padding (high = [-1, 0])
// along a dimension that is padded for divisibility (6 -> 8), row 6 in the
// padded result comes from the unpadded input data that was cropped off by the
// negative high padding. As such, the result must NOT be registered in
// PaddingCache, and downstream reduce_add must insert a select mask.
// CHECK-LABEL: func @negative_high_padding_does_not_preserve_padding_cache(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<8xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[PAD:.*]] = stablehlo.pad %[[SLICE]], %[[CST]], low = [0, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>, tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<6> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x8xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare  LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xi32>, tensor<8x8xi32>) -> tensor<8x8xi1>
// CHECK-NEXT:    %[[BCAST_CST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x8xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[PAD]], %[[BCAST_CST]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x8xi1>, tensor<8x8xf32>
// CHECK-NEXT:    %[[REDUCE:.*]] = stablehlo.reduce(%[[SELECT]] init: %[[CST]]) applies stablehlo.add across dimensions = [0]
// CHECK-SAME:      : (tensor<8x8xf32>, tensor<f32>) -> tensor<8xf32>
// CHECK-NEXT:    return %[[REDUCE]] : tensor<8xf32>
// CHECK-NEXT:  }
func.func @negative_high_padding_does_not_preserve_padding_cache(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<8xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x8xf32>) -> tensor<7x8xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.pad %0, %cst, low = [0, 0], high = [-1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<7x8xf32>, tensor<f32>) -> tensor<6x8xf32>
  %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}]>]>} : (tensor<6x8xf32>, tensor<f32>) -> tensor<8xf32>
  return %2 : tensor<8xf32>
}

// Uses i64 iota and limit when a padded dimension exceeds INT32_MAX
// (origSize = 2147483649 padded to 2147483650 on 2 shards).
// CHECK-LABEL: func @large_padded_dim_exceeds_int32_max(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<2147483650x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) -> tensor<2xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:2147483650, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<2147483650x2xf32>) -> tensor<2147483650x2xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<2147483650x2xi64>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<2147483649> : tensor<i64>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<i64>) -> tensor<2147483650x2xi64>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<2147483650x2xi64>, tensor<2147483650x2xi64>) -> tensor<2147483650x2xi1>
// CHECK-NEXT:    %[[BCAST_ZERO:.*]] = stablehlo.broadcast_in_dim %[[ZERO]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<2147483650x2xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2, [{"x"}, {}]>]>} : tensor<2147483650x2xi1>, tensor<2147483650x2xf32>
// CHECK-NEXT:    %[[REDUCE:.*]] = stablehlo.reduce(%[[SELECT]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0]
// CHECK-SAME:      : (tensor<2147483650x2xf32>, tensor<f32>) -> tensor<2xf32>
// CHECK-NEXT:    return %[[REDUCE]] : tensor<2xf32>
// CHECK-NEXT:  }
func.func @large_padded_dim_exceeds_int32_max(%arg0: tensor<2147483650x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>}) -> tensor<2xf32> {
  %0 = stablehlo.slice %arg0 [0:2147483649, 0:2] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2, [{"x"}, {}]>]>} : (tensor<2147483650x2xf32>) -> tensor<2147483649x2xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2, [{}]>]>} : (tensor<2147483649x2xf32>, tensor<f32>) -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// Uses i64 iota and limit when origSize == INT32_MAX (2147483647) is padded
// past INT32_MAX (2147483649 on 3 shards).
// CHECK-LABEL: func @padded_dim_exceeds_int32_max_from_int32_max_orig_size(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<2147483649x2xf32> {sdy.sharding = #sdy.sharding<@mesh_3, [{"x"}, {}]>}) -> tensor<2xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:2147483649, 0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3, [{"x"}, {}]>]>} : (tensor<2147483649x2xf32>) -> tensor<2147483649x2xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3, [{"x"}, {}]>]>} : tensor<2147483649x2xi64>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<2147483647> : tensor<i64>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3, [{"x"}, {}]>]>} : (tensor<i64>) -> tensor<2147483649x2xi64>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3, [{"x"}, {}]>]>} : (tensor<2147483649x2xi64>, tensor<2147483649x2xi64>) -> tensor<2147483649x2xi1>
// CHECK-NEXT:    %[[BCAST_ZERO:.*]] = stablehlo.broadcast_in_dim %[[ZERO]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<2147483649x2xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_3, [{"x"}, {}]>]>} : tensor<2147483649x2xi1>, tensor<2147483649x2xf32>
// CHECK-NEXT:    %[[REDUCE:.*]] = stablehlo.reduce(%[[SELECT]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0]
// CHECK-SAME:      : (tensor<2147483649x2xf32>, tensor<f32>) -> tensor<2xf32>
// CHECK-NEXT:    return %[[REDUCE]] : tensor<2xf32>
// CHECK-NEXT:  }
func.func @padded_dim_exceeds_int32_max_from_int32_max_orig_size(%arg0: tensor<2147483649x2xf32> {sdy.sharding = #sdy.sharding<@mesh_3, [{"x"}, {}]>}) -> tensor<2xf32> {
  %0 = stablehlo.slice %arg0 [0:2147483647, 0:2] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_3, [{"x"}, {}]>]>} : (tensor<2147483649x2xf32>) -> tensor<2147483647x2xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_3, [{}]>]>} : (tensor<2147483647x2xf32>, tensor<f32>) -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// Keeps i32 iota and limit when the padded dimension fits in i32 even if an
// unpadded sibling dimension exceeds INT32_MAX.
// CHECK-LABEL: func @small_padded_dim_with_large_unpadded_dim_stays_i32(
// CHECK-SAME:    %[[ARG0:.*]]: tensor<8x2147483650xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<2147483650xf32> {
// CHECK-NEXT:    %[[SLICE:.*]] = stablehlo.slice %[[ARG0]] [0:8, 0:2147483650] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x2147483650xf32>) -> tensor<8x2147483650xf32>
// CHECK-NEXT:    %[[ZERO:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:    %[[IOTA:.*]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x2147483650xi32>
// CHECK-NEXT:    %[[LIMIT:.*]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK-NEXT:    %[[BCAST_LIMIT:.*]] = stablehlo.broadcast_in_dim %[[LIMIT]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<i32>) -> tensor<8x2147483650xi32>
// CHECK-NEXT:    %[[MASK:.*]] = stablehlo.compare LT, %[[IOTA]], %[[BCAST_LIMIT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x2147483650xi32>, tensor<8x2147483650xi32>) -> tensor<8x2147483650xi1>
// CHECK-NEXT:    %[[BCAST_ZERO:.*]] = stablehlo.broadcast_in_dim %[[ZERO]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<f32>) -> tensor<8x2147483650xf32>
// CHECK-NEXT:    %[[SELECT:.*]] = stablehlo.select %[[MASK]], %[[SLICE]], %[[BCAST_ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : tensor<8x2147483650xi1>, tensor<8x2147483650xf32>
// CHECK-NEXT:    %[[REDUCE:.*]] = stablehlo.reduce(%[[SELECT]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [0]
// CHECK-SAME:      : (tensor<8x2147483650xf32>, tensor<f32>) -> tensor<2147483650xf32>
// CHECK-NEXT:    return %[[REDUCE]] : tensor<2147483650xf32>
// CHECK-NEXT:  }
func.func @small_padded_dim_with_large_unpadded_dim_stays_i32(%arg0: tensor<8x2147483650xf32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> tensor<2147483650xf32> {
  %0 = stablehlo.slice %arg0 [0:7, 0:2147483650] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<8x2147483650xf32>) -> tensor<7x2147483650xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [0] {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{}]>]>} : (tensor<7x2147483650xf32>, tensor<f32>) -> tensor<2147483650xf32>
  return %1 : tensor<2147483650xf32>
}

// CHECK-LABEL: func @extend_padding_preserves_frontend_attrs
// CHECK-SAME:    (%[[ARG0:.*]]: tensor<4x8xbf16> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> (tensor<7x8xbf16>, tensor<7x8xbf16>, tensor<7x8xbf16>) {
// CHECK-NEXT:    %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
// CHECK-NEXT:    %[[PAD0:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [4, 0], interior = [0, 0] {mhlo.frontend_attributes = {allow_excess_precision = "false"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<8x8xbf16>
// CHECK-NEXT:    %[[PAD1:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [4, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<8x8xbf16>
// CHECK-NEXT:    %[[PAD2:.*]] = stablehlo.pad %[[ARG0]], %[[CST]], low = [0, 0], high = [4, 0], interior = [0, 0] {mhlo.frontend_attributes = {allow_excess_precision = "false"}, sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{"x"}, {}]>]>} : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<8x8xbf16>
// CHECK-NEXT:    %[[AG0:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD0]] out_sharding=<@mesh_4, [{}, {}]> : tensor<8x8xbf16>
// CHECK-NEXT:    %[[TRIM0:.*]] = stablehlo.slice %[[AG0]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<8x8xbf16>) -> tensor<7x8xbf16>
// CHECK-NEXT:    %[[AG1:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD1]] out_sharding=<@mesh_4, [{}, {}]> : tensor<8x8xbf16>
// CHECK-NEXT:    %[[TRIM1:.*]] = stablehlo.slice %[[AG1]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<8x8xbf16>) -> tensor<7x8xbf16>
// CHECK-NEXT:    %[[AG2:.*]] = sdy.all_gather [{"x"}, {}] %[[PAD2]] out_sharding=<@mesh_4, [{}, {}]> : tensor<8x8xbf16>
// CHECK-NEXT:    %[[TRIM2:.*]] = stablehlo.slice %[[AG2]] [0:7, 0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_4, [{}, {}]>]>} : (tensor<8x8xbf16>) -> tensor<7x8xbf16>
// CHECK-NEXT:    return %[[TRIM0]], %[[TRIM1]], %[[TRIM2]] : tensor<7x8xbf16>, tensor<7x8xbf16>, tensor<7x8xbf16>
// CHECK-NEXT:  }
func.func @extend_padding_preserves_frontend_attrs(%arg0: tensor<4x8xbf16> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) -> (tensor<7x8xbf16>, tensor<7x8xbf16>, tensor<7x8xbf16>) {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
  %0 = stablehlo.pad %arg0, %cst, low = [0, 0], high = [3, 0], interior = [0, 0] {mhlo.frontend_attributes = {allow_excess_precision = "false", kernel_window_bounds = "2,1", output_window_bounds = "1,1"}, sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<7x8xbf16>
  %1 = stablehlo.pad %arg0, %cst, low = [0, 0], high = [3, 0], interior = [0, 0] {mhlo.frontend_attributes = {output_window_bounds = "1,1"}, sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<7x8xbf16>
  %2 = stablehlo.pad %arg0, %cst, low = [0, 0], high = [3, 0], interior = [0, 0] {mhlo.frontend_attributes = {allow_excess_precision = "false"}, sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4, [{"x"}, {}]>]>} : (tensor<4x8xbf16>, tensor<bf16>) -> tensor<7x8xbf16>
  %3 = sdy.all_gather [{"x"}, {}] %0 out_sharding=<@mesh_4, [{}, {}]> : tensor<7x8xbf16>
  %4 = sdy.all_gather [{"x"}, {}] %1 out_sharding=<@mesh_4, [{}, {}]> : tensor<7x8xbf16>
  %5 = sdy.all_gather [{"x"}, {}] %2 out_sharding=<@mesh_4, [{}, {}]> : tensor<7x8xbf16>
  return %3, %4, %5 : tensor<7x8xbf16>, tensor<7x8xbf16>, tensor<7x8xbf16>
}
