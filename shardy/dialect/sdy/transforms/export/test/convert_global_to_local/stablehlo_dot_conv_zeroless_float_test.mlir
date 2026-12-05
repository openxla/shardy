// RUN: sdy_opt %s --sdy-convert-global-to-local | FileCheck %s
// RUN: sdy_opt %s --sdy-insert-explicit-reshards="enable-full-version=true mark-partial-result-with-unreduced-axes=true" --sdy-reshard-to-collectives --sdy-pad-for-divisibility --sdy-convert-global-to-local | FileCheck %s

sdy.mesh @mesh = <["x"=4]>

// CHECK-LABEL: func @dot_f8e8m0fnu
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x2xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> tensor<1x2xf8E8M0FNU> {
func.func @dot_f8e8m0fnu(
  %arg0: tensor<1x4xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
  %arg1: tensor<4x2xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> tensor<1x2xf8E8M0FNU> {
  // CHECK-NEXT: %[[DOT:.*]] = stablehlo.dot %[[ARG0]], %[[ARG1]]
  // CHECK-SAME: (tensor<1x1xf8E8M0FNU>, tensor<1x2xf8E8M0FNU>) -> tensor<1x2xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[DOT]])
  // CHECK-NEXT: ^bb0(%[[LHS:.*]]: tensor<f32>, %[[RHS:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[LHS]], %[[RHS]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<1x2xf32>) -> tensor<1x2xf32>
  // CHECK-NEXT: %[[CVT:.*]] = stablehlo.convert %[[AR]] : (tensor<1x2xf32>) -> tensor<1x2xf8E8M0FNU>
  // CHECK-NEXT: return %[[CVT]] : tensor<1x2xf8E8M0FNU>
  %0 = stablehlo.dot %arg0, %arg1
    : (tensor<1x4xf8E8M0FNU>, tensor<4x2xf8E8M0FNU>) -> tensor<1x2xf8E8M0FNU>
  return %0 : tensor<1x2xf8E8M0FNU>
}

// CHECK-LABEL: func @dot_general_f8e8m0fnu
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> tensor<1x2xf8E8M0FNU> {
func.func @dot_general_f8e8m0fnu(
  %arg0: tensor<1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
  %arg1: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> tensor<1x2xf8E8M0FNU> {
  // CHECK-NEXT: %[[DOT:.*]] = stablehlo.dot_general %[[ARG0]], %[[ARG1]], contracting_dims = [1] x [0]
  // CHECK-SAME: (tensor<1x1xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[DOT]])
  // CHECK-NEXT: ^bb0(%[[LHS:.*]]: tensor<f32>, %[[RHS:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[LHS]], %[[RHS]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<1x2xf32>) -> tensor<1x2xf32>
  // CHECK-NEXT: %[[CVT:.*]] = stablehlo.convert %[[AR]] : (tensor<1x2xf32>) -> tensor<1x2xf8E8M0FNU>
  // CHECK-NEXT: return %[[CVT]] : tensor<1x2xf8E8M0FNU>
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
    : (tensor<1x4xf32>, tensor<4x2xf32>) -> tensor<1x2xf8E8M0FNU>
  return %0 : tensor<1x2xf8E8M0FNU>
}

// CHECK-LABEL: func @dot_general_f8e5m3fnu
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> tensor<1x2xf8E5M3FNU> {
func.func @dot_general_f8e5m3fnu(
  %arg0: tensor<1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
  %arg1: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> tensor<1x2xf8E5M3FNU> {
  // CHECK-NEXT: %[[DOT:.*]] = stablehlo.dot_general %[[ARG0]], %[[ARG1]], contracting_dims = [1] x [0]
  // CHECK-SAME: (tensor<1x1xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[DOT]])
  // CHECK-NEXT: ^bb0(%[[LHS:.*]]: tensor<f32>, %[[RHS:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[LHS]], %[[RHS]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<1x2xf32>) -> tensor<1x2xf32>
  // CHECK-NEXT: %[[CVT:.*]] = stablehlo.convert %[[AR]] : (tensor<1x2xf32>) -> tensor<1x2xf8E5M3FNU>
  // CHECK-NEXT: return %[[CVT]] : tensor<1x2xf8E5M3FNU>
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
    : (tensor<1x4xf32>, tensor<4x2xf32>) -> tensor<1x2xf8E5M3FNU>
  return %0 : tensor<1x2xf8E5M3FNU>
}

// CHECK-LABEL: func @convolution_f8e8m0fnu
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x2x1xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x1x2xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>})
// CHECK-SAME: -> tensor<1x2x2xf8E8M0FNU> {
func.func @convolution_f8e8m0fnu(
  %arg0: tensor<1x2x4xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}]>},
  %arg1: tensor<1x4x2xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>})
  -> tensor<1x2x2xf8E8M0FNU> {
  // CHECK-NEXT: %[[CONV:.*]] = stablehlo.convolution(%[[ARG0]], %[[ARG1]])
  // CHECK-SAME: (tensor<1x2x1xf8E8M0FNU>, tensor<1x1x2xf8E8M0FNU>) -> tensor<1x2x2xf32>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[CONV]])
  // CHECK-NEXT: ^bb0(%[[LHS:.*]]: tensor<f32>, %[[RHS:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[LHS]], %[[RHS]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  // CHECK-NEXT: %[[CVT:.*]] = stablehlo.convert %[[AR]] : (tensor<1x2x2xf32>) -> tensor<1x2x2xf8E8M0FNU>
  // CHECK-NEXT: return %[[CVT]] : tensor<1x2x2xf8E8M0FNU>
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [1], pad = [[0, 0]]}
    {batch_group_count = 1 : i64, feature_group_count = 1 : i64}
    : (tensor<1x2x4xf8E8M0FNU>, tensor<1x4x2xf8E8M0FNU>) -> tensor<1x2x2xf8E8M0FNU>
  return %0 : tensor<1x2x2xf8E8M0FNU>
}

// CHECK-LABEL: func @dot_general_f8e4m3fn_keeps_f8_reduction
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x1xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<1x2xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> tensor<1x2xf8E4M3FN> {
func.func @dot_general_f8e4m3fn_keeps_f8_reduction(
  %arg0: tensor<1x4xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
  %arg1: tensor<4x2xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> tensor<1x2xf8E4M3FN> {
  // CHECK-NEXT: %[[DOT:.*]] = stablehlo.dot_general %[[ARG0]], %[[ARG1]], contracting_dims = [1] x [0]
  // CHECK-SAME: (tensor<1x1xf8E4M3FN>, tensor<1x2xf8E4M3FN>) -> tensor<1x2xf8E4M3FN>
  // CHECK-NEXT: %[[AR:.*]] = "stablehlo.all_reduce"(%[[DOT]])
  // CHECK-NEXT: ^bb0(%[[LHS:.*]]: tensor<f8E4M3FN>, %[[RHS:.*]]: tensor<f8E4M3FN>):
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %[[LHS]], %[[RHS]] : tensor<f8E4M3FN>
  // CHECK-NEXT:   stablehlo.return %[[ADD]] : tensor<f8E4M3FN>
  // CHECK-NEXT: }) : (tensor<1x2xf8E4M3FN>) -> tensor<1x2xf8E4M3FN>
  // CHECK-NEXT: return %[[AR]] : tensor<1x2xf8E4M3FN>
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
    : (tensor<1x4xf8E4M3FN>, tensor<4x2xf8E4M3FN>) -> tensor<1x2xf8E4M3FN>
  return %0 : tensor<1x2xf8E4M3FN>
}
