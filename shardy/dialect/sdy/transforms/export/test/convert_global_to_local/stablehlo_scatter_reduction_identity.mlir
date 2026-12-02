// RUN: sdy_opt %s --sdy-convert-global-to-local -split-input-file -verify-diagnostics | FileCheck %s

sdy.mesh @mesh_2 = <["x"=2]>

// CHECK-LABEL: func @scatter_max_f32_uses_neg_inf_identity(
func.func @scatter_max_f32_uses_neg_inf_identity(
    %arg0: tensor<4x2xf32>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf32> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0xFF800000> : tensor<f32>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f32>) -> tensor<4x2xf32>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[MASKED]], %arg1, %arg2)
  // CHECK: "stablehlo.all_reduce"(%[[SCATTER]])
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %1 = stablehlo.maximum %lhs, %rhs : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @scatter_min_f32_uses_pos_inf_identity(
func.func @scatter_min_f32_uses_pos_inf_identity(
    %arg0: tensor<4x2xf32>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf32> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0x7F800000> : tensor<f32>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f32>) -> tensor<4x2xf32>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[MASKED]], %arg1, %arg2)
  // CHECK: "stablehlo.all_reduce"(%[[SCATTER]])
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %1 = stablehlo.minimum %lhs, %rhs : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @scatter_max_ui32_uses_zero_identity(
func.func @scatter_max_ui32_uses_zero_identity(
    %arg0: tensor<4x2xui32>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xui32> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<ui32>) -> tensor<4x2xui32>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<ui32>, %rhs: tensor<ui32>):
    %1 = stablehlo.maximum %lhs, %rhs : tensor<ui32>
    stablehlo.return %1 : tensor<ui32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xui32>, tensor<4x1xi32>, tensor<4x2xui32>) -> tensor<4x2xui32>
  return %0 : tensor<4x2xui32>
}

// CHECK-LABEL: func @scatter_min_ui32_uses_uint_max_identity(
func.func @scatter_min_ui32_uses_uint_max_identity(
    %arg0: tensor<4x2xui32>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xui32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xui32> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<4294967295> : tensor<ui32>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<ui32>) -> tensor<4x2xui32>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<ui32>, %rhs: tensor<ui32>):
    %1 = stablehlo.minimum %lhs, %rhs : tensor<ui32>
    stablehlo.return %1 : tensor<ui32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xui32>, tensor<4x1xi32>, tensor<4x2xui32>) -> tensor<4x2xui32>
  return %0 : tensor<4x2xui32>
}

// CHECK-LABEL: func @scatter_max_i1_uses_false_identity(
func.func @scatter_max_i1_uses_false_identity(
    %arg0: tensor<4x2xi1>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xi1> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xi1> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<false> : tensor<i1>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<i1>) -> tensor<4x2xi1>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
    %1 = stablehlo.maximum %lhs, %rhs : tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xi1>, tensor<4x1xi32>, tensor<4x2xi1>) -> tensor<4x2xi1>
  return %0 : tensor<4x2xi1>
}

// CHECK-LABEL: func @scatter_min_i1_uses_true_identity(
func.func @scatter_min_i1_uses_true_identity(
    %arg0: tensor<4x2xi1>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xi1> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xi1> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<true> : tensor<i1>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<i1>) -> tensor<4x2xi1>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<i1>, %rhs: tensor<i1>):
    %1 = stablehlo.minimum %lhs, %rhs : tensor<i1>
    stablehlo.return %1 : tensor<i1>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xi1>, tensor<4x1xi32>, tensor<4x2xi1>) -> tensor<4x2xi1>
  return %0 : tensor<4x2xi1>
}

// CHECK-LABEL: func @scatter_max_f8e4m3fn_uses_min_finite_identity(
func.func @scatter_max_f8e4m3fn_uses_min_finite_identity(
    %arg0: tensor<4x2xf8E4M3FN>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf8E4M3FN> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<-4.480000e+02> : tensor<f8E4M3FN>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f8E4M3FN>) -> tensor<4x2xf8E4M3FN>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f8E4M3FN>, %rhs: tensor<f8E4M3FN>):
    %1 = stablehlo.maximum %lhs, %rhs : tensor<f8E4M3FN>
    stablehlo.return %1 : tensor<f8E4M3FN>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf8E4M3FN>, tensor<4x1xi32>, tensor<4x2xf8E4M3FN>) -> tensor<4x2xf8E4M3FN>
  return %0 : tensor<4x2xf8E4M3FN>
}

// CHECK-LABEL: func @scatter_max_f8e8m0fnu_uses_smallest_identity(
func.func @scatter_max_f8e8m0fnu_uses_smallest_identity(
    %arg0: tensor<4x2xf8E8M0FNU>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf8E8M0FNU> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<5.877470e-39> : tensor<f8E8M0FNU>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f8E8M0FNU>) -> tensor<4x2xf8E8M0FNU>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f8E8M0FNU>, %rhs: tensor<f8E8M0FNU>):
    %1 = stablehlo.maximum %lhs, %rhs : tensor<f8E8M0FNU>
    stablehlo.return %1 : tensor<f8E8M0FNU>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf8E8M0FNU>, tensor<4x1xi32>, tensor<4x2xf8E8M0FNU>) -> tensor<4x2xf8E8M0FNU>
  return %0 : tensor<4x2xf8E8M0FNU>
}

// CHECK-LABEL: func @scatter_add_f32_uses_neg_zero_identity(
func.func @scatter_add_f32_uses_neg_zero_identity(
    %arg0: tensor<4x2xf32>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf32> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f32>) -> tensor<4x2xf32>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %1 = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// CHECK-LABEL: func @scatter_add_f8e4m3fnuz_uses_pos_zero_identity(
func.func @scatter_add_f8e4m3fnuz_uses_pos_zero_identity(
    %arg0: tensor<4x2xf8E4M3FNUZ>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf8E4M3FNUZ> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf8E4M3FNUZ> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<f8E4M3FNUZ>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f8E4M3FNUZ>) -> tensor<4x2xf8E4M3FNUZ>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f8E4M3FNUZ>, %rhs: tensor<f8E4M3FNUZ>):
    %1 = stablehlo.add %lhs, %rhs : tensor<f8E4M3FNUZ>
    stablehlo.return %1 : tensor<f8E4M3FNUZ>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf8E4M3FNUZ>, tensor<4x1xi32>, tensor<4x2xf8E4M3FNUZ>) -> tensor<4x2xf8E4M3FNUZ>
  return %0 : tensor<4x2xf8E4M3FNUZ>
}

// CHECK-LABEL: func @scatter_add_f8e4m3fn_uses_neg_zero_identity(
func.func @scatter_add_f8e4m3fn_uses_neg_zero_identity(
    %arg0: tensor<4x2xf8E4M3FN>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf8E4M3FN> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf8E4M3FN> {
  // CHECK: %[[CST:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f8E4M3FN>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = [] : (tensor<f8E4M3FN>) -> tensor<4x2xf8E4M3FN>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[NON_LEADER:.*]] = stablehlo.convert %[[PID]] : (tensor<ui32>) -> tensor<i1>
  // CHECK: %[[MASKED:.*]] = stablehlo.select %[[NON_LEADER]], %[[BCAST]], %arg0
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f8E4M3FN>, %rhs: tensor<f8E4M3FN>):
    %1 = stablehlo.add %lhs, %rhs : tensor<f8E4M3FN>
    stablehlo.return %1 : tensor<f8E4M3FN>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf8E4M3FN>, tensor<4x1xi32>, tensor<4x2xf8E4M3FN>) -> tensor<4x2xf8E4M3FN>
  return %0 : tensor<4x2xf8E4M3FN>
}

// -----

sdy.mesh @mesh_2 = <["x"=2]>

func.func @scatter_add_f8e8m0fnu_emits_error(
    %arg0: tensor<4x2xf8E8M0FNU>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xf8E8M0FNU> {
  // expected-error @+2 {{failed to get scatter reduction identity.}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.scatter' that was explicitly marked illegal}}
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f8E8M0FNU>, %rhs: tensor<f8E8M0FNU>):
    %1 = stablehlo.add %lhs, %rhs : tensor<f8E8M0FNU>
    stablehlo.return %1 : tensor<f8E8M0FNU>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xf8E8M0FNU>, tensor<4x1xi32>, tensor<4x2xf8E8M0FNU>) -> tensor<4x2xf8E8M0FNU>
  return %0 : tensor<4x2xf8E8M0FNU>
}

// -----

sdy.mesh @mesh_2 = <["x"=2]>

func.func @scatter_xor_i32_emits_error(
    %arg0: tensor<4x2xi32>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh_2, [{"x"}, {}]>})
 -> tensor<4x2xi32> {
  // expected-error @+2 {{failed to get scatter reduction identity.}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.scatter' that was explicitly marked illegal}}
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %1 = stablehlo.xor %lhs, %rhs : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  } : (tensor<4x2xi32>, tensor<4x1xi32>, tensor<4x2xi32>) -> tensor<4x2xi32>
  return %0 : tensor<4x2xi32>
}
