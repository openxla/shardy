// RUN: sdy_opt %s --sdy-convert-global-to-local -split-input-file -verify-diagnostics | FileCheck %s

// CHECK: sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

// This test checks the logic to localize a scatter as if it is a generic op.
//
// ([k, l, m], [i, j, n], [i, j, o]) -> ([k, l, m])
// reductioin={i, j} need_replication= {n, o}
//
// CHECK-LABEL: func @input_not_sharded_scatter_indices_update_sharded_on_implicit_batch_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<3x4x2xf32>,
// CHECK-SAME: %[[ARG1:.*]]: tensor<1x3x2xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<1x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>}) -> tensor<3x4x2xf32> {
func.func @input_not_sharded_scatter_indices_update_sharded_on_implicit_batch_dim(
    %arg0: tensor<3x4x2xf32>,
    %arg1: tensor<2x3x2xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
    %arg2: tensor<2x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>})
 -> tensor<3x4x2xf32> {
  // CHECK-DAG:  %[[CST:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  // CHECK-DAG:  %[[ID_BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = []
  // CHECK-DAG:  %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK:      %[[TABLE:.*]] = stablehlo.constant dense<[true, true, true, true, false, false, false, false]> : tensor<8xi1>
  // CHECK:      %[[IS_LEADER_SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1]
  // CHECK:      %[[IS_LEADER:.*]] = stablehlo.reshape %[[IS_LEADER_SLICE]] : (tensor<1xi1>) -> tensor<i1>
  // CHECK:      %[[INPUT_SEL:.*]] = stablehlo.select %[[IS_LEADER]], %[[ARG0]], %[[ID_BCAST]]
  // CHECK:      %[[SCATTER:.*]] = "stablehlo.scatter"(%[[INPUT_SEL]], %[[ARG1]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>
  // CHECK: (tensor<3x4x2xf32>, tensor<1x3x2xi64>, tensor<1x3x1xf32>) -> tensor<3x4x2xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [2],
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 2
    >
  } : (tensor<3x4x2xf32>, tensor<2x3x2xi64>, tensor<2x3x1xf32>) -> tensor<3x4x2xf32>

  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[SCATTER]])
  // CHECK-SAME: channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>
  // CHECK-SAME: replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>
  // CHECK: (tensor<3x4x2xf32>) -> tensor<3x4x2xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh_2_4, [{}, {}, {}]> : tensor<3x4x2xf32>

  // CHECK: return %[[RES]] : tensor<3x4x2xf32>
  return %1 : tensor<3x4x2xf32>
}

// ([], [i, n], [i, o]) -> ([])
// reduction={i} need_replication= {n, o}
//
// CHECK-LABEL: func @input_scalar_scatter_indices_update_sharded_on_implicit_batch_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<f32>,
// CHECK-SAME: %[[ARG1:.*]]: tensor<1x0xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}]>}) -> tensor<f32> {
func.func @input_scalar_scatter_indices_update_sharded_on_implicit_batch_dim(
    %arg0: tensor<f32>,
    %arg1: tensor<2x0xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg2: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}]>})
 -> tensor<f32> {
  // CHECK-DAG:  %[[CST:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  // CHECK-DAG:  %[[ID_BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = []
  // CHECK-DAG:  %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK:      %[[TABLE:.*]] = stablehlo.constant dense<[true, true, true, true, false, false, false, false]> : tensor<8xi1>
  // CHECK:      %[[IS_LEADER_SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1]
  // CHECK:      %[[IS_LEADER:.*]] = stablehlo.reshape %[[IS_LEADER_SLICE]] : (tensor<1xi1>) -> tensor<i1>
  // CHECK:      %[[INPUT_SEL:.*]] = stablehlo.select %[[IS_LEADER]], %[[ARG0]], %[[ID_BCAST]]
  // CHECK:      %[[SCATTER:.*]] = "stablehlo.scatter"(%[[INPUT_SEL]], %[[ARG1]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<index_vector_dim = 1>
  // CHECK: (tensor<f32>, tensor<1x0xi64>, tensor<1xf32>) -> tensor<f32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [],
      inserted_window_dims = [],
      scatter_dims_to_operand_dims = [],
      index_vector_dim = 1
    >
  } : (tensor<f32>, tensor<2x0xi64>, tensor<2xf32>) -> tensor<f32>

  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[SCATTER]])
  // CHECK-SAME: channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>
  // CHECK-SAME: replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>
  // CHECK: (tensor<f32>) -> tensor<f32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh_2_4, []> : tensor<f32>

  // CHECK: return %[[RES]] : tensor<f32>
  return %1 : tensor<f32>
}


// This test checks that even though operand is sharded, the op is also
// converted like a generic op.
//
// ([k, l, m], [i, j, n], [i, j, o]) -> ([k, l, m])
// reductioin={i, j} need_replication= {n, o}
//
// CHECK-LABEL: func @input_sharded_not_on_indexed_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<3x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<1x3x2xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<1x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>})
// CHECK-SAME: -> (tensor<3x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>}) {
func.func @input_sharded_not_on_indexed_dim(
    %arg0: tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>},
    %arg1: tensor<2x3x2xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
    %arg2: tensor<2x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>})
 -> (tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>}) {
  // CHECK-DAG:  %[[CST:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  // CHECK-DAG:  %[[ID_BCAST:.*]] = stablehlo.broadcast_in_dim %[[CST]], dims = []
  // CHECK-DAG:  %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK:      %[[TABLE:.*]] = stablehlo.constant dense<[true, true, true, true, false, false, false, false]> : tensor<8xi1>
  // CHECK:      %[[IS_LEADER_SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1]
  // CHECK:      %[[IS_LEADER:.*]] = stablehlo.reshape %[[IS_LEADER_SLICE]] : (tensor<1xi1>) -> tensor<i1>
  // CHECK:      %[[INPUT_SEL:.*]] = stablehlo.select %[[IS_LEADER]], %[[ARG0]], %[[ID_BCAST]]
  // CHECK:      %[[SCATTER:.*]] = "stablehlo.scatter"(%[[INPUT_SEL]], %[[ARG1]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>
  // CHECK: (tensor<3x4x1xf32>, tensor<1x3x2xi64>, tensor<1x3x1xf32>) -> tensor<3x4x1xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [2],
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 2
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>]>
  } : (tensor<3x4x2xf32>, tensor<2x3x2xi64>, tensor<2x3x1xf32>) -> tensor<3x4x2xf32>

  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[SCATTER]])
  // CHECK-SAME: channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>
  // CHECK-SAME: replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>
  // CHECK: (tensor<3x4x1xf32>) -> tensor<3x4x1xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh_2_4, [{}, {}, {"y":(2)2}]> : tensor<3x4x2xf32>

  // CHECK: return %[[RES]] : tensor<3x4x1xf32>
  return %1 : tensor<3x4x2xf32>
}

// This test checks the scatter_indice adjustment logic when the operand is
// sharded on the inserted window dim.
//
// ([k, l, m], [i, j, n], [i, j, o]) -> ([k, l, m])
// reductioin={i, j} need_replication= {n, o}
//
// CHECK-LABEL: func @input_sharded_on_indexed_inserted__window_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<3x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<2x3x2xi64>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<2x3x1xf32>)
// CHECK-SAME: -> (tensor<3x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
func.func @input_sharded_on_indexed_inserted__window_dim(
    %arg0: tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>},
    %arg1: tensor<2x3x2xi64>,
    %arg2: tensor<2x3x1xf32>)
 -> (tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>}) {
  // CHECK: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 2, 2, 2, 2]> : tensor<8xi32>
  // CHECK: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK: %[[RESHAPE_OFF:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE_OFF]] : (tensor<i32>) -> tensor<i64>
  // CHECK: %[[OFF0:.*]] = stablehlo.reshape %[[C0]] : (tensor<i64>) -> tensor<1xi64>
  // CHECK: %[[OFF1:.*]] = stablehlo.reshape %[[OFFSET]] : (tensor<i64>) -> tensor<1xi64>
  // CHECK: %[[CONCAT:.*]] = stablehlo.concatenate %[[OFF0]], %[[OFF1]], dim = 0 : (tensor<1xi64>, tensor<1xi64>) -> tensor<2xi64>
  // CHECK: %[[OFF_VEC:.*]] = stablehlo.broadcast_in_dim %[[CONCAT]], dims = [2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}, {}]>]>} : (tensor<2xi64>) -> tensor<2x3x2xi64>
  // CHECK: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG1]], %[[OFF_VEC]] : tensor<2x3x2xi64>
  // CHECK: %[[RES:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>
  // CHECK: (tensor<3x2x2xf32>, tensor<2x3x2xi64>, tensor<2x3x1xf32>) -> tensor<3x2x2xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [2],
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 2
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {"x"}, {}]>]>
  } : (tensor<3x4x2xf32>, tensor<2x3x2xi64>, tensor<2x3x1xf32>) -> tensor<3x4x2xf32>

  // CHECK: return %[[RES]] : tensor<3x2x2xf32>
  return %0 : tensor<3x4x2xf32>
}

// This test checks the scatter_indice adjustment logic when the operand is
// sharded on the non-inserted window dim.
//
// ([k, l, m], [i, j, n], [i, j, o]) -> ([k, l, m])
// reductioin={i, j} need_replication= {n, o}
//
// CHECK-LABEL: func @input_sharded_on_indexed_but_non_inserted_window_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<3x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<2x3x3xi64>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<2x3x1xf32>)
// CHECK-SAME: -> (tensor<3x4x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>}) {
func.func @input_sharded_on_indexed_but_non_inserted_window_dim(
    %arg0: tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>},
    %arg1: tensor<2x3x3xi64>,
    %arg2: tensor<2x3x1xf32>)
 -> (tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>}) {

  // Base offset logic for unsharded dimensions 0 and 1
  // CHECK-DAG: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
  // CHECK-DAG: %[[C0_1:.*]] = stablehlo.constant dense<0> : tensor<i64>

  // Shard offset calculation logic for sharded dimension 2 (axis "y:(2)2")
  // CHECK-DAG: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-DAG: %[[TABLE:.*]] = stablehlo.constant dense<[0, 1, 0, 1, 0, 1, 0, 1]> : tensor<8xi32>
  // CHECK: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK: %[[RESHAPE_OFF:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE_OFF]] : (tensor<i32>) -> tensor<i64>

  // Index vector construction for [dim0_offset, dim1_offset, dim2_offset]
  // CHECK: %[[OFF0:.*]] = stablehlo.reshape %[[C0]] : (tensor<i64>) -> tensor<1xi64>
  // CHECK: %[[OFF1:.*]] = stablehlo.reshape %[[C0_1]] : (tensor<i64>) -> tensor<1xi64>
  // CHECK: %[[OFF2:.*]] = stablehlo.reshape %[[OFFSET]] : (tensor<i64>) -> tensor<1xi64>
  // CHECK: %[[CONCAT:.*]] = stablehlo.concatenate %[[OFF0]], %[[OFF1]], %[[OFF2]], dim = 0 : (tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<3xi64>
  // CHECK: %[[OFF_VEC:.*]] = stablehlo.broadcast_in_dim %[[CONCAT]], dims = [2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}, {}]>]>} : (tensor<3xi64>) -> tensor<2x3x3xi64>

  // Coordinate shift and local scatter execution
  // CHECK: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG1]], %[[OFF_VEC]] : tensor<2x3x3xi64>
  // CHECK: %[[RES:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [2], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 2>
  // CHECK: (tensor<3x4x1xf32>, tensor<2x3x3xi64>, tensor<2x3x1xf32>) -> tensor<3x4x1xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [2],
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1, 2],
      index_vector_dim = 2
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>]>
  } : (tensor<3x4x2xf32>, tensor<2x3x3xi64>, tensor<2x3x1xf32>) -> tensor<3x4x2xf32>

  // CHECK: return %[[RES]] : tensor<3x4x1xf32>
  return %0 : tensor<3x4x2xf32>
}

// Sharding Rule:
// ([k], [], []) -> ([k])
//
// CHECK-LABEL: func @shard_indexd_dim_scalar_scatter_indices(
// CHECK-SAME: %[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<i64>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<i32>)
// CHECK-SAME: -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>}) {
func.func @shard_indexd_dim_scalar_scatter_indices(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
  %arg1: tensor<i64>,
  %arg2: tensor<i32>)
  -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>}) {
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 4, 4, 0, 0, 4, 4]> : tensor<8xi32>
  // CHECK: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE]] : (tensor<i32>) -> tensor<i64>
  // CHECK: %[[OFF_BCAST:.*]] = stablehlo.broadcast_in_dim %[[OFFSET]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, []>]>} : (tensor<i64>) -> tensor<i64>
  // CHECK: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG1]], %[[OFF_BCAST]] : tensor<i64>
  // CHECK: %[[RES:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>
  // CHECK: (tensor<4xi32>, tensor<i64>, tensor<i32>) -> tensor<4xi32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<i32>, %arg4: tensor<i32>):
    %1 = stablehlo.and %arg3, %arg4 : tensor<i32>
    stablehlo.return %1 : tensor<i32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 0
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"y":(1)2}]>]>
  } : (tensor<8xi32>, tensor<i64>, tensor<i32>) -> tensor<8xi32>

  // CHECK: return %[[RES]] : tensor<4xi32>
  return %0 : tensor<8xi32>
}

// Sharding Rule:
// ([k], [], []) -> ([k])
//
// Note that I have to use %arg0 in this test instead of using variable name
// matching %[[ARG0:.*]], because %arg0 and %arg1 have the same type and confuse
// FileCheck, and causes it to match ARGO all the way to the ":" right after
// %arg1.
//
// CHECK-LABEL: func.func @shard_indexd_dim_scalar_scatter_indices_variadic(
// CHECK-SAME: %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<i64>,
// CHECK-SAME: %[[ARG3:.*]]: tensor<i32>,
// CHECK-SAME: %[[ARG4:.*]]: tensor<i32>)
// CHECK-SAME: -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
// CHECK-SAME: {{.*}}tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>}) {
func.func @shard_indexd_dim_scalar_scatter_indices_variadic(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
  %arg1: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>},
  %arg2: tensor<i64>,
  %arg3: tensor<i32>,
  %arg4: tensor<i32>)
  -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>}, tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>}) {
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 4, 4, 0, 0, 4, 4]> : tensor<8xi32>
  // CHECK: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE]] : (tensor<i32>) -> tensor<i64>
  // CHECK: %[[OFF_BCAST:.*]] = stablehlo.broadcast_in_dim %[[OFFSET]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, []>]>} : (tensor<i64>) -> tensor<i64>
  // CHECK: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG2]], %[[OFF_BCAST]] : tensor<i64>
  // CHECK: %[[RES:.*]]:2 = "stablehlo.scatter"(%arg0, %[[ARG1]], %[[LOCAL_IDX]], %[[ARG3]], %[[ARG4]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0]>
  // CHECK: (tensor<4xi32>, tensor<4xi32>, tensor<i64>, tensor<i32>, tensor<i32>) -> (tensor<4xi32>, tensor<4xi32>)
  %0:2 = "stablehlo.scatter"(%arg0, %arg1, %arg2, %arg3, %arg4) ({
  ^bb0(%arg5: tensor<i32>, %arg6: tensor<i32>, %arg7: tensor<i32>, %arg8: tensor<i32>):
    %1 = stablehlo.and %arg5, %arg6 : tensor<i32>
    %2 = stablehlo.and %arg7, %arg8 : tensor<i32>
    stablehlo.return %1, %2 : tensor<i32>, tensor<i32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 0
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"y":(1)2}]>, #sdy.sharding<@mesh_2_4, [{"y":(1)2}]>]>
  } : (tensor<8xi32>, tensor<8xi32>, tensor<i64>, tensor<i32>, tensor<i32>) -> (tensor<8xi32>, tensor<8xi32>)

  // CHECK: return %[[RES]]#0, %[[RES]]#1 : tensor<4xi32>, tensor<4xi32>
  return %0#0, %0#1 : tensor<8xi32>, tensor<8xi32>
}

// CHECK-LABEL: func @scatter_replicated_bounds(
// CHECK-SAME: %[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y"}, {}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<2x1xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>})
func.func @scatter_replicated_bounds(
    %arg0: tensor<8x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y"}, {}]>},
    %arg1: tensor<2x1xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>},
    %arg2: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>})
 -> (tensor<8x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y"}, {}]>}) {
  // CHECK: %[[OFF_BCAST:.*]] = stablehlo.broadcast_in_dim %[[OFFSET:.*]], dims = []
  // CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}]>]>}
  // CHECK: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG1]], %[[OFF_BCAST]]
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[SCATTER]])
  // CHECK: return %[[RES]] : tensor<2x2xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"y"}, {}]>]>
  } : (tensor<8x2xf32>, tensor<2x1xi64>, tensor<2x2xf32>) -> tensor<8x2xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@mesh_2_4, [{"y"}, {}]> : tensor<8x2xf32>
  return %1 : tensor<8x2xf32>
}

// When an indexed operand dimension is a pass through update window dimension
// (full window size matching the operand dimension, with updates sharded on the
// same axes), each shard already holds its local window at local offset 0 and
// scatter_indices must not be shifted by the shard offset.
// CHECK-LABEL: func @input_and_update_sharded_on_indexed_passthrough_window_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<2x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<2x2xi32>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<2x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>})
// CHECK-SAME: -> (tensor<2x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>}) {
func.func @input_and_update_sharded_on_indexed_passthrough_window_dim(
    %arg0: tensor<2x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>},
    %arg1: tensor<2x2xi32>,
    %arg2: tensor<2x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>})
 -> (tensor<2x4x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>}) {
  // CHECK-NOT: stablehlo.subtract
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[ARG1]], %[[ARG2]])
  // CHECK-SAME: scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1, 2], index_vector_dim = 1>
  // CHECK: (tensor<2x4x4xf32>, tensor<2x2xi32>, tensor<2x2x4xf32>) -> tensor<2x4x4xf32>
  // CHECK: return %[[SCATTER]] : tensor<2x4x4xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    stablehlo.return %arg4 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1, 2],
      input_batching_dims = [0],
      scatter_indices_batching_dims = [0],
      scatter_dims_to_operand_dims = [1, 2],
      index_vector_dim = 1
    >,
    indices_are_sorted = true,
    unique_indices = true,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {"x"}]>]>
  } : (tensor<2x4x8xf32>, tensor<2x2xi32>, tensor<2x2x8xf32>) -> tensor<2x4x8xf32>
  return %0 : tensor<2x4x8xf32>
}

// When operand dimension 0 is a sharded inserted window dimension (trivial
// slice) and operand dimension 2 is a sharded pass through update window
// dimension, only coordinate 0 of scatter_indices is shifted by the shard
// offset while coordinates 1 and 2 subtract 0.
// CHECK-LABEL: func @input_sharded_on_both_trivial_inserted_and_passthrough_window_dims(
// CHECK-SAME: %[[ARG0:.*]]: tensor<2x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y":(2)2}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<3x3xi32>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<3x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>})
// CHECK-SAME: -> (tensor<2x2x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y":(2)2}]>}) {
func.func @input_sharded_on_both_trivial_inserted_and_passthrough_window_dims(
    %arg0: tensor<4x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y":(2)2}]>},
    %arg1: tensor<3x3xi32>,
    %arg2: tensor<3x1x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {"y":(2)2}]>})
 -> (tensor<4x2x8xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y":(2)2}]>}) {
  // CHECK: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 2, 2, 2, 2]> : tensor<8xi32>
  // CHECK: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK: %[[CONVERT:.*]] = stablehlo.convert %[[RESHAPE]] : tensor<i32>
  // CHECK: %[[C0_A:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK: %[[C0_B:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK: %[[OFF0:.*]] = stablehlo.reshape %[[CONVERT]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK: %[[OFF1:.*]] = stablehlo.reshape %[[C0_A]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK: %[[OFF2:.*]] = stablehlo.reshape %[[C0_B]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK: %[[CONCAT:.*]] = stablehlo.concatenate %[[OFF0]], %[[OFF1]], %[[OFF2]], dim = 0 : (tensor<1xi32>, tensor<1xi32>, tensor<1xi32>) -> tensor<3xi32>
  // CHECK: %[[BCAST:.*]] = stablehlo.broadcast_in_dim %[[CONCAT]], dims = [1] {{.*}} : (tensor<3xi32>) -> tensor<3x3xi32>
  // CHECK: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG1]], %[[BCAST]] : tensor<3x3xi32>
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK: return %[[SCATTER]] : tensor<2x2x4xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1, 2],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0, 1, 2],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y":(2)2}]>]>
  } : (tensor<4x2x8xf32>, tensor<3x3xi32>, tensor<3x1x8xf32>) -> tensor<4x2x8xf32>
  return %0 : tensor<4x2x8xf32>
}

// CHECK-LABEL: func @scatter_unreduced_axes_fallback_all_reduce(
// CHECK-SAME: %[[ARG0:.*]]: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y"}, {}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<1x1xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
func.func @scatter_unreduced_axes_fallback_all_reduce(
    %arg0: tensor<8x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y"}, {}]>},
    %arg1: tensor<2x1xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg2: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
 -> (tensor<8x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"y"}, {}]>}) {
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%{{.*}}, %{{.*}}, %[[ARG2]])
  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[SCATTER]])
  // CHECK-SAME: channel_handle = #stablehlo.channel_handle<handle = {{.*}}, type = 1>
  // CHECK-SAME: replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>
  // CHECK: stablehlo.minimum
  // CHECK: return %[[RES]] : tensor<2x2xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.minimum %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"y"}, {}]>]>
  } : (tensor<8x2xf32>, tensor<2x1xi64>, tensor<2x2xf32>) -> tensor<8x2xf32>
  return %0 : tensor<8x2xf32>
}

// CHECK-LABEL: func @scatter_sorted_i32_clamps_negative_indices_to_neg_one(
// CHECK-SAME: %[[ARG0:.*]]: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<4x1xi32>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<4x4xf32>)
// CHECK-SAME: -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>}) {
func.func @scatter_sorted_i32_clamps_negative_indices_to_neg_one(
    %arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg1: tensor<4x1xi32>,
    %arg2: tensor<4x4xf32>)
    -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[NEG_ONE:.*]] = stablehlo.constant dense<-1> : tensor<4x1xi32>
  // CHECK-NEXT: %[[CLAMPED:.*]] = stablehlo.maximum %[[ARG1]], %[[NEG_ONE]] : tensor<4x1xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 4, 4, 4, 4]> : tensor<8xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE]] : tensor<i32>
  // CHECK-NEXT: %[[OFF_BCAST:.*]] = stablehlo.broadcast_in_dim %[[OFFSET]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}]>]>} : (tensor<i32>) -> tensor<4x1xi32>
  // CHECK-NEXT: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[CLAMPED]], %[[OFF_BCAST]] : tensor<4x1xi32>
  // CHECK-NEXT: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: indices_are_sorted = true
  // CHECK: (tensor<4x4xf32>, tensor<4x1xi32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  // CHECK-NEXT: return %[[SCATTER]] : tensor<4x4xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {
    indices_are_sorted = true,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"x"}, {}]>]>
  } : (tensor<8x4xf32>, tensor<4x1xi32>, tensor<4x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// CHECK-LABEL: func @scatter_sorted_scalar_i64_clamps_negative_index_to_neg_one(
// CHECK-SAME: %[[ARG0:.*]]: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<i64>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<i32>)
// CHECK-SAME: -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}]>}) {
func.func @scatter_sorted_scalar_i64_clamps_negative_index_to_neg_one(
    %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}]>},
    %arg1: tensor<i64>,
    %arg2: tensor<i32>)
    -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}]>}) {
  // CHECK-NEXT: %[[NEG_ONE:.*]] = stablehlo.constant dense<-1> : tensor<i64>
  // CHECK-NEXT: %[[CLAMPED:.*]] = stablehlo.maximum %[[ARG1]], %[[NEG_ONE]] : tensor<i64>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 4, 4, 4, 4]> : tensor<8xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE]] : (tensor<i32>) -> tensor<i64>
  // CHECK-NEXT: %[[OFF_BCAST:.*]] = stablehlo.broadcast_in_dim %[[OFFSET]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, []>]>} : (tensor<i64>) -> tensor<i64>
  // CHECK-NEXT: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[CLAMPED]], %[[OFF_BCAST]] : tensor<i64>
  // CHECK-NEXT: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: indices_are_sorted = true
  // CHECK: (tensor<4xi32>, tensor<i64>, tensor<i32>) -> tensor<4xi32>
  // CHECK-NEXT: return %[[SCATTER]] : tensor<4xi32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<i32>
    stablehlo.return %sum : tensor<i32>
  }) {
    indices_are_sorted = true,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 0>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"x"}]>]>
  } : (tensor<8xi32>, tensor<i64>, tensor<i32>) -> tensor<8xi32>
  return %0 : tensor<8xi32>
}

// CHECK-LABEL: func @scatter_sorted_ui32_does_not_clamp_to_neg_one(
// CHECK-SAME: %[[ARG0:.*]]: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<4x1xui32>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<4x4xf32>)
// CHECK-SAME: -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>}) {
func.func @scatter_sorted_ui32_does_not_clamp_to_neg_one(
    %arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg1: tensor<4x1xui32>,
    %arg2: tensor<4x4xf32>)
    -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[CAP:.*]] = stablehlo.constant dense<2147483647> : tensor<4x1xui32>
  // CHECK-NEXT: %[[SAT:.*]] = stablehlo.minimum %[[ARG1]], %[[CAP]] : tensor<4x1xui32>
  // CHECK-NEXT: %[[IDX_I32:.*]] = stablehlo.convert %[[SAT]] : (tensor<4x1xui32>) -> tensor<4x1xi32>
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 4, 4, 4, 4]> : tensor<8xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE]] : tensor<i32>
  // CHECK-NEXT: %[[OFF_BCAST:.*]] = stablehlo.broadcast_in_dim %[[OFFSET]], dims = [] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}]>]>} : (tensor<i32>) -> tensor<4x1xi32>
  // CHECK-NEXT: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[IDX_I32]], %[[OFF_BCAST]] : tensor<4x1xi32>
  // CHECK-NEXT: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: indices_are_sorted = true
  // CHECK: (tensor<4x4xf32>, tensor<4x1xi32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  // CHECK-NEXT: return %[[SCATTER]] : tensor<4x4xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {
    indices_are_sorted = true,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"x"}, {}]>]>
  } : (tensor<8x4xf32>, tensor<4x1xui32>, tensor<4x4xf32>) -> tensor<8x4xf32>
  return %0 : tensor<8x4xf32>
}

// CHECK-LABEL: func @scatter_sorted_multi_dim_sharded_clears_indices_are_sorted(
// CHECK-SAME: %[[ARG0:.*]]: tensor<2x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
// CHECK-SAME: %[[ARG1:.*]]: tensor<2x2xi32>,
// CHECK-SAME: %[[ARG2:.*]]: tensor<2x2xf32>)
// CHECK-SAME: -> (tensor<2x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>}) {
func.func @scatter_sorted_multi_dim_sharded_clears_indices_are_sorted(
    %arg0: tensor<4x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
    %arg1: tensor<2x2xi32>,
    %arg2: tensor<2x2xf32>)
    -> (tensor<4x4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>}) {
  // CHECK-NEXT: %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[TABLE:.*]] = stablehlo.constant dense<[0, 0, 0, 0, 2, 2, 2, 2]> : tensor<8xi32>
  // CHECK-NEXT: %[[SLICE:.*]] = stablehlo.dynamic_slice %[[TABLE]], %[[PID]], sizes = [1] : (tensor<8xi32>, tensor<ui32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1xi32>) -> tensor<i32>
  // CHECK-NEXT: %[[OFFSET:.*]] = stablehlo.convert %[[RESHAPE]] : tensor<i32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[OFF0:.*]] = stablehlo.reshape %[[OFFSET]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[OFF1:.*]] = stablehlo.reshape %[[C0]] : (tensor<i32>) -> tensor<1xi32>
  // CHECK-NEXT: %[[CONCAT:.*]] = stablehlo.concatenate %[[OFF0]], %[[OFF1]], dim = 0 : (tensor<1xi32>, tensor<1xi32>) -> tensor<2xi32>
  // CHECK-NEXT: %[[OFF_VEC:.*]] = stablehlo.broadcast_in_dim %[[CONCAT]], dims = [1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_4, [{}, {}]>]>} : (tensor<2xi32>) -> tensor<2x2xi32>
  // CHECK-NEXT: %[[LOCAL_IDX:.*]] = stablehlo.subtract %[[ARG1]], %[[OFF_VEC]] : tensor<2x2xi32>
  // CHECK-NEXT: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[ARG0]], %[[LOCAL_IDX]], %[[ARG2]])
  // CHECK-SAME: indices_are_sorted = false
  // CHECK: (tensor<2x4x2xf32>, tensor<2x2xi32>, tensor<2x2xf32>) -> tensor<2x4x2xf32>
  // CHECK-NEXT: return %[[SCATTER]] : tensor<2x4x2xf32>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {
    indices_are_sorted = true,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>]>
  } : (tensor<4x4x2xf32>, tensor<2x2xi32>, tensor<2x2xf32>) -> tensor<4x4x2xf32>
  return %0 : tensor<4x4x2xf32>
}

// CHECK-LABEL: func @scatter_complex_mul_sharded_batch_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<4x2xcomplex<f32>>,
// CHECK-SAME: %[[ARG1:.*]]: tensor<2x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[ARG2:.*]]: tensor<2x2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
func.func @scatter_complex_mul_sharded_batch_dim(
    %arg0: tensor<4x2xcomplex<f32>>,
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg2: tensor<4x2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
    -> tensor<4x2xcomplex<f32>> {
  // CHECK: %[[IDENTITY:.*]] = stablehlo.constant dense<(1.000000e+00,0.000000e+00)> : tensor<complex<f32>>
  // CHECK: %[[INIT_BCAST:.*]] = stablehlo.broadcast_in_dim %[[IDENTITY]], dims = [] : (tensor<complex<f32>>) -> tensor<4x2xcomplex<f32>>
  // CHECK: %[[SELECT:.*]] = stablehlo.select %{{.*}}, %[[ARG0]], %[[INIT_BCAST]] : tensor<i1>, tensor<4x2xcomplex<f32>>
  // CHECK: %[[SCATTER:.*]] = "stablehlo.scatter"(%[[SELECT]], %[[ARG1]], %[[ARG2]])
  // CHECK: %[[RES:.*]] = "stablehlo.all_reduce"(%[[SCATTER]]) <{
  // CHECK-SAME:   replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>,
  // CHECK-SAME:   use_global_device_ids
  // CHECK-SAME: }> ({
  // CHECK-NEXT: ^bb0(%[[LHS:.*]]: tensor<complex<f32>>, %[[RHS:.*]]: tensor<complex<f32>>):
  // CHECK-NEXT:   %[[MUL:.*]] = stablehlo.multiply %[[LHS]], %[[RHS]] : tensor<complex<f32>>
  // CHECK-NEXT:   stablehlo.return %[[MUL]] : tensor<complex<f32>>
  // CHECK-NEXT: }) : (tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  // CHECK-NEXT: return %[[RES]] : tensor<4x2xcomplex<f32>>
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<complex<f32>>, %rhs: tensor<complex<f32>>):
    %prod = stablehlo.multiply %lhs, %rhs : tensor<complex<f32>>
    stablehlo.return %prod : tensor<complex<f32>>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}]>]>
  } : (tensor<4x2xcomplex<f32>>, tensor<4x1xi32>, tensor<4x2xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
  return %0 : tensor<4x2xcomplex<f32>>
}

// CHECK-LABEL: func @variadic_scatter_heterogeneous_types_sharded_batch_dim(
// CHECK-SAME: %[[ARG0:.*]]: tensor<5x3xf32>,
// CHECK-SAME: %[[ARG1:.*]]: tensor<5x3xi32>,
// CHECK-SAME: %[[INDICES:.*]]: tensor<2x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[UPD0:.*]]: tensor<2x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
// CHECK-SAME: %[[UPD1:.*]]: tensor<2x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
func.func @variadic_scatter_heterogeneous_types_sharded_batch_dim(
    %arg0: tensor<5x3xf32>,
    %arg1: tensor<5x3xi32>,
    %indices: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %upd0: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %upd1: tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>})
    -> (tensor<5x3xf32>, tensor<5x3xi32>) {
  // CHECK: %[[ID0:.*]] = stablehlo.constant dense<-0.000000e+00> : tensor<f32>
  // CHECK: %[[BCAST0:.*]] = stablehlo.broadcast_in_dim %[[ID0]], dims = [] : (tensor<f32>) -> tensor<5x3xf32>
  // CHECK: %[[ID1:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK: %[[BCAST1:.*]] = stablehlo.broadcast_in_dim %[[ID1]], dims = [] : (tensor<i32>) -> tensor<5x3xi32>
  // CHECK: %[[SEL0:.*]] = stablehlo.select %[[LEADER:.*]], %[[ARG0]], %[[BCAST0]] : tensor<i1>, tensor<5x3xf32>
  // CHECK: %[[SEL1:.*]] = stablehlo.select %[[LEADER]], %[[ARG1]], %[[BCAST1]] : tensor<i1>, tensor<5x3xi32>
  // CHECK: %[[SCATTER:.*]]:2 = "stablehlo.scatter"(%[[SEL0]], %[[SEL1]], %[[INDICES]], %[[UPD0]], %[[UPD1]])
  // CHECK: %[[AR0:.*]] = "stablehlo.all_reduce"(%[[SCATTER]]#0) <{
  // CHECK-SAME:   replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>,
  // CHECK-SAME:   use_global_device_ids
  // CHECK-SAME: }> ({
  // CHECK-NEXT: ^bb0(%[[L0:.*]]: tensor<f32>, %[[R0:.*]]: tensor<f32>):
  // CHECK-NEXT:   %[[ADD0:.*]] = stablehlo.add %[[L0]], %[[R0]] : tensor<f32>
  // CHECK-NEXT:   stablehlo.return %[[ADD0]] : tensor<f32>
  // CHECK-NEXT: }) : (tensor<5x3xf32>) -> tensor<5x3xf32>
  // CHECK: %[[AR1:.*]] = "stablehlo.all_reduce"(%[[SCATTER]]#1) <{
  // CHECK-SAME:   replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>,
  // CHECK-SAME:   use_global_device_ids
  // CHECK-SAME: }> ({
  // CHECK-NEXT: ^bb0(%[[L1:.*]]: tensor<i32>, %[[R1:.*]]: tensor<i32>):
  // CHECK-NEXT:   %[[ADD1:.*]] = stablehlo.add %[[L1]], %[[R1]] : tensor<i32>
  // CHECK-NEXT:   stablehlo.return %[[ADD1]] : tensor<i32>
  // CHECK-NEXT: }) : (tensor<5x3xi32>) -> tensor<5x3xi32>
  // CHECK-NEXT: return %[[AR0]], %[[AR1]] : tensor<5x3xf32>, tensor<5x3xi32>
  %0:2 = "stablehlo.scatter"(%arg0, %arg1, %indices, %upd0, %upd1) ({
  ^bb0(%lhs0: tensor<f32>, %lhs1: tensor<i32>, %rhs0: tensor<f32>, %rhs1: tensor<i32>):
    %sum0 = stablehlo.add %lhs0, %rhs0 : tensor<f32>
    %sum1 = stablehlo.add %lhs1, %rhs1 : tensor<i32>
    stablehlo.return %sum0, %sum1 : tensor<f32>, tensor<i32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[
      #sdy.sharding<@mesh_2_4, [{}, {}]>,
      #sdy.sharding<@mesh_2_4, [{}, {}]>]>
  } : (tensor<5x3xf32>, tensor<5x3xi32>, tensor<4x1xi32>, tensor<4x3xf32>, tensor<4x3xi32>)
      -> (tensor<5x3xf32>, tensor<5x3xi32>)
  return %0#0, %0#1 : tensor<5x3xf32>, tensor<5x3xi32>
}

// -----

sdy.mesh @empty = <[]>
sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

// CHECK-LABEL: func @empty_mesh_input_with_sharded_update
// CHECK:       %[[SCATTER:.*]] = "stablehlo.scatter"
// CHECK:       "stablehlo.all_reduce"(%[[SCATTER]])
// CHECK-SAME:    replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh_2_4, axes = [#stablehlo.axis_ref<name = "x">]>
func.func @empty_mesh_input_with_sharded_update(
    %arg0: tensor<3x4x2xf32> {sdy.sharding = #sdy.sharding<@empty, [{}, {}, {}]>},
    %arg1: tensor<2x3x2xi64> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>},
    %arg2: tensor<2x3x1xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {}]>})
    -> tensor<3x4x2xf32> {
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
    %1 = stablehlo.add %arg3, %arg4 : tensor<f32>
    stablehlo.return %1 : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [2],
      inserted_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1],
      index_vector_dim = 2>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}, {}]>]>
  } : (tensor<3x4x2xf32>, tensor<2x3x2xi64>, tensor<2x3x1xf32>) -> tensor<3x4x2xf32>
  return %0 : tensor<3x4x2xf32>
}

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>

func.func @mismatched_mesh_scatter(
    %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{"x"}, {}]>})
    -> tensor<4x2xf32> {
  // expected-error @+2 {{'stablehlo.scatter' op failed to resolve mesh}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.scatter' that was explicitly marked illegal}}
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{}, {}]>]>
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>

func.func @mismatched_result_mesh_scatter(
    %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>},
    %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{"x"}, {}]>}) {
  // expected-error @+2 {{'stablehlo.scatter' op failed to resolve mesh}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.scatter' that was explicitly marked illegal}}
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_4_2, [{"x"}, {}]>]>
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>
sdy.mesh @mesh_4_2 = <["x"=4, "y"=2]>

func.func @mismatched_indices_mesh_scatter(
    %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>},
    %arg1: tensor<4x1xi32> {sdy.sharding = #sdy.sharding<@mesh_4_2, [{"x"}, {}]>},
    %arg2: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}]>}) {
  // expected-error @+2 {{'stablehlo.scatter' op failed to resolve mesh}}
  // expected-error @+1 {{failed to legalize operation 'stablehlo.scatter' that was explicitly marked illegal}}
  %0 = "stablehlo.scatter"(%arg0, %arg1, %arg2) ({
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %sum = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) {
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [1],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1>,
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2_4, [{"x"}, {}]>]>
  } : (tensor<4x2xf32>, tensor<4x1xi32>, tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

