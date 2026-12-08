// RUN: sdy_opt %s -sdy-resolve-single-device-sharding | FileCheck %s

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @mesh2 = <["y"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

// CHECK-LABEL: func @custom_call_single_device_0
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<4x32xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @custom_call_single_device_0(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<4x32xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[IN_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES:.*]]:3 = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:   %[[EXEC:.*]]:3 = stablehlo.custom_call @SomeCustomCall(%[[IN_REPL]]) : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token)
  // CHECK-NEXT:   stablehlo.return %[[EXEC]]#0, %[[EXEC]]#1, %[[EXEC]]#2 : tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[ZEROS1:.*]] = stablehlo.constant dense<0> : tensor<4x32xi32>
  // CHECK-NEXT:   %[[TOKEN:.*]] = stablehlo.create_token
  // CHECK-NEXT:   stablehlo.return %[[ZEROS0]], %[[ZEROS1]], %[[TOKEN]] : tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token
  // CHECK-NEXT: }) : (tensor<i1>) -> (tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token)
  // CHECK-NEXT: %[[ALL_REDUCE0:.*]] = sdy.all_reduce {"x"} %[[IF_RES]]#0 out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[ALL_REDUCE1:.*]] = sdy.all_reduce {"x"} %[[IF_RES]]#1 out_sharding=<@mesh, [{}, {}]> : tensor<4x32xi32>
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %1 = sdy.reshard %0 <@single_dev_0, []> : tensor<8x16xf32>
  %2:3 = stablehlo.custom_call @SomeCustomCall(%1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh, []>]>
  } : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token)
  %3 = sdy.reshard %2#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %4 = sdy.reshard %2#1 <@mesh, [{}, {}]> : tensor<4x32xi32>

  // CHECK-NEXT: return %[[ALL_REDUCE0]], %[[ALL_REDUCE1]], %[[IF_RES]]#2 : tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token
  return %3, %4, %2#2 : tensor<8x16xf32>, tensor<4x32xi32>, !stablehlo.token
}

// CHECK-LABEL: func @elementwise_single_device_1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @elementwise_single_device_1(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C1:.*]] = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV1:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C1]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES:.*]] = "stablehlo.if"(%[[IS_DEV1]]) ({
  // CHECK-NEXT:   %[[EXEC:.*]] = stablehlo.add %[[ARG0]], %[[ARG1]] : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[IF_RES]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  %0 = sdy.reshard %arg0 <@single_dev_1, []> : tensor<8x16xf32>
  %1 = sdy.reshard %arg1 <@single_dev_1, []> : tensor<8x16xf32>
  %2 = stablehlo.add %0, %1 {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : tensor<8x16xf32>
  %3 = sdy.reshard %2 <@mesh, [{}, {}]> : tensor<8x16xf32>

  // CHECK-NEXT: return %[[ALL_REDUCE]] : tensor<8x16xf32>
  return %3 : tensor<8x16xf32>
}

// CHECK-LABEL: func @single_device_op0_to_single_device_op1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @single_device_op0_to_single_device_op1(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[IN_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[PART_ID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID0]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES0:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:   %[[EXEC0:.*]] = stablehlo.custom_call @CustomOp0(%[[IN_REPL]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXEC0]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ZEROS0]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[ALL_REDUCE0:.*]] = sdy.all_reduce {"x"} %[[IF_RES0]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[PART_ID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C1:.*]] = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV1:.*]] = stablehlo.compare EQ, %[[PART_ID1]], %[[C1]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES1:.*]] = "stablehlo.if"(%[[IS_DEV1]]) ({
  // CHECK-NEXT:   %[[EXEC1:.*]] = stablehlo.custom_call @CustomOp1(%[[ALL_REDUCE0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXEC1]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ZEROS1]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[ALL_REDUCE1:.*]] = sdy.all_reduce {"x"} %[[IF_RES1]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %1 = sdy.reshard %0 <@single_dev_0, []> : tensor<8x16xf32>
  %2 = stablehlo.custom_call @CustomOp0(%1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %3 = sdy.reshard %2 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %4 = sdy.reshard %3 <@single_dev_1, []> : tensor<8x16xf32>
  %5 = stablehlo.custom_call @CustomOp1(%4) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %6 = sdy.reshard %5 <@mesh, [{}, {}]> : tensor<8x16xf32>

  // CHECK-NEXT: return %[[ALL_REDUCE1]] : tensor<8x16xf32>
  return %6 : tensor<8x16xf32>
}

// CHECK-LABEL: func @single_device_op_with_token_result
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @single_device_op_with_token_result(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[IN_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES:.*]]:2 = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:   %[[EXEC:.*]]:2 = stablehlo.custom_call @OpWithTokenResult(%[[IN_REPL]]) : (tensor<8x16xf32>) -> (tensor<8x16xf32>, !stablehlo.token)
  // CHECK-NEXT:   stablehlo.return %[[EXEC]]#0, %[[EXEC]]#1 : tensor<8x16xf32>, !stablehlo.token
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[TOKEN:.*]] = stablehlo.create_token
  // CHECK-NEXT:   stablehlo.return %[[ZEROS]], %[[TOKEN]] : tensor<8x16xf32>, !stablehlo.token
  // CHECK-NEXT: }) : (tensor<i1>) -> (tensor<8x16xf32>, !stablehlo.token)
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[IF_RES]]#0 out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %1 = sdy.reshard %0 <@single_dev_0, []> : tensor<8x16xf32>
  %2:2 = stablehlo.custom_call @OpWithTokenResult(%1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh, []>]>
  } : (tensor<8x16xf32>) -> (tensor<8x16xf32>, !stablehlo.token)
  %3 = sdy.reshard %2#0 <@mesh, [{}, {}]> : tensor<8x16xf32>

  // CHECK-NEXT: return %[[ALL_REDUCE]], %[[IF_RES]]#1 : tensor<8x16xf32>, !stablehlo.token
  return %3, %2#1 : tensor<8x16xf32>, !stablehlo.token
}

// CHECK-LABEL: func @single_device_op_reshard_to_other_replicated_mesh
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{}, {}]>}) {
func.func @single_device_op_reshard_to_other_replicated_mesh(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{}, {}]>}) {
  // CHECK-NEXT: %[[IN_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:   %[[EXEC:.*]] = stablehlo.custom_call @SomeCustomCall(%[[IN_REPL]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[IF_RES]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[RESHARD_MESH2:.*]] = sdy.reshard %[[ALL_REDUCE]] <@mesh2, [{}, {}]> : tensor<8x16xf32>
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %1 = sdy.reshard %0 <@single_dev_0, []> : tensor<8x16xf32>
  %2 = stablehlo.custom_call @SomeCustomCall(%1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %3 = sdy.reshard %2 <@mesh2, [{}, {}]> : tensor<8x16xf32>

  // CHECK-NEXT: return %[[RESHARD_MESH2]] : tensor<8x16xf32>
  return %3 : tensor<8x16xf32>
}

// CHECK-LABEL: func @single_device_send_and_recv
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
// CHECK-SAME:  %[[TOKEN:.*]]: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @single_device_send_and_recv(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %token: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[IN_REPL:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[SEND:.*]] = "stablehlo.send"(%[[IN_REPL]], %[[TOKEN]])
  // CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>]>}
  // CHECK-NEXT: %[[RECV:.*]]:2 = "stablehlo.recv"(%[[SEND]])
  // CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>, <@single_dev_0, []>]>}
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[IS_DEV0]], %[[RECV]]#0, %[[ZEROS]] : tensor<i1>, tensor<8x16xf32>
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[SEL]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: return %[[ALL_REDUCE]], %[[RECV]]#1 : tensor<8x16xf32>, !stablehlo.token
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %1 = sdy.reshard %0 <@single_dev_0, []> : tensor<8x16xf32>
  %2 = "stablehlo.send"(%1, %token) <{
    channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
    is_host_transfer = true
  }> {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>, !stablehlo.token) -> !stablehlo.token
  %3:2 = "stablehlo.recv"(%2) <{
    channel_handle = #stablehlo.channel_handle<handle = 2, type = 3>,
    is_host_transfer = true
  }> {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>]>
  } : (!stablehlo.token) -> (tensor<8x16xf32>, !stablehlo.token)
  %4 = sdy.reshard %3#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %4, %3#1 : tensor<8x16xf32>, !stablehlo.token
}

// CHECK-LABEL: func @while_mixed_single_device_and_tiled
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
func.func @while_mixed_single_device_and_tiled(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
  // CHECK-NEXT: %[[WHILE:.*]]:2 = stablehlo.while(%[[ITER0:.*]] = %[[ARG0]], %[[ITER1:.*]] = %[[ARG1]]) : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-SAME: attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh2, [{"y"}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<true> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF_RES:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Step(%[[ITER0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[IF_RES]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[ABS:.*]] = stablehlo.abs %[[ITER1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"y"}, {}]>]>} : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ALL_REDUCE]], %[[ABS]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: return %[[WHILE]]#0, %[[WHILE]]#1 : tensor<8x16xf32>, tensor<8x16xf32>
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %0:2 = stablehlo.while(%iter = %in_sd, %iter_1 = %arg1) : tensor<8x16xf32>, tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh2, [{"y"}, {}]>]>}
  cond {
    %c = stablehlo.constant dense<true> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %1 = stablehlo.custom_call @Step(%iter) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = sdy.reshard %1 <@single_dev_0, []> : tensor<8x16xf32>
    %4 = stablehlo.abs %iter_1 {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh2, [{"y"}, {}]>]>
    } : tensor<8x16xf32>
    stablehlo.return %3, %4 : tensor<8x16xf32>, tensor<8x16xf32>
  }
  %out_repl = sdy.reshard %0#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out_repl, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @if_single_device_and_replicated
// CHECK-SAME: (%[[COND:.*]]: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>},
// CHECK-SAME:  %[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @if_single_device_and_replicated(
    %cond: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>},
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[IF:.*]]:2 = "stablehlo.if"(%[[COND]]) ({
  // CHECK-NEXT:   %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[GUARD:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @TrueOp(%[[ARG0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[GUARD]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ALL_REDUCE]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return %[[ARG0]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>]>} : (tensor<i1>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  // CHECK-NEXT: return %[[IF]]#0, %[[IF]]#1 : tensor<8x16xf32>, tensor<8x16xf32>
  %f_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %0:2 = "stablehlo.if"(%cond) ({
    %t_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
    %1 = stablehlo.custom_call @TrueOp(%t_sd) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = sdy.reshard %1 <@single_dev_0, []> : tensor<8x16xf32>
    stablehlo.return %3, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>
  }, {
    stablehlo.return %f_sd, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>
  }) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh, [{}, {}]>]>
  } : (tensor<i1>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  %out = sdy.reshard %0#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @case_mixed_single_device_and_tiled
// CHECK-SAME: (%[[IDX:.*]]: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh, []>},
// CHECK-SAME:  %[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
func.func @case_mixed_single_device_and_tiled(
    %idx: tensor<i32> {sdy.sharding = #sdy.sharding<@mesh, []>},
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
  // CHECK-NEXT: %[[CASE:.*]]:2 = "stablehlo.case"(%[[IDX]]) ({
  // CHECK-NEXT:   %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C1:.*]] = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK-NEXT:   %[[IS_DEV1:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C1]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[GUARD:.*]] = "stablehlo.if"(%[[IS_DEV1]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Branch0(%[[ARG0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[GUARD]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[ALL_REDUCE]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return %[[ARG0]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh2, [{"y"}, {}]>]>} : (tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  // CHECK-NEXT: return %[[CASE]]#0, %[[CASE]]#1 : tensor<8x16xf32>, tensor<8x16xf32>
  %b1_sd = sdy.reshard %arg0 <@single_dev_1, []> : tensor<8x16xf32>
  %0:2 = "stablehlo.case"(%idx) ({
    %b0_sd = sdy.reshard %arg0 <@single_dev_1, []> : tensor<8x16xf32>
    %1 = stablehlo.custom_call @Branch0(%b0_sd) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %3 = sdy.reshard %1 <@single_dev_1, []> : tensor<8x16xf32>
    stablehlo.return %3, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>
  }, {
    stablehlo.return %b1_sd, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>
  }) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>, #sdy.sharding<@mesh2, [{"y"}, {}]>]>
  } : (tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  %out = sdy.reshard %0#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @optimization_barrier_mixed_single_device_and_tiled
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
func.func @optimization_barrier_mixed_single_device_and_tiled(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
  // CHECK-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh2, [{"y"}, {}]>]>} %[[ARG0]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: return %[[BARRIER]]#0, %[[BARRIER]]#1 : tensor<8x16xf32>, tensor<8x16xf32>
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %0:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh2, [{"y"}, {}]>]>
  } %in_sd, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>
  %out_repl = sdy.reshard %0#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out_repl, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}

func.func private @callee_unannotated_results_for_call_test(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
    -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  %0 = sdy.reshard %arg1 <@mesh2, [{}, {}]> : tensor<8x16xf32>
  return %arg0, %0 : tensor<8x16xf32>, tensor<8x16xf32>
}

// Callee results are unannotated so InsertExplicitReshardsPass preserves the
// call's single-device result slot while closing the sibling slot to replicated
// and re-tiling after the call.
// CHECK-LABEL: func @call_mixed_single_device_and_tiled
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
func.func @call_mixed_single_device_and_tiled(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{"y"}, {}]>}) {
  // CHECK-NEXT: %[[CALL:.*]]:2 = call @callee_unannotated_results_for_call_test(%[[ARG0]], %[[ARG1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh2, [{}, {}]>]>} : (tensor<8x16xf32>, tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  // CHECK-NEXT: %[[TILED:.*]] = sdy.reshard %[[CALL]]#1 <@mesh2, [{"y"}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: return %[[CALL]]#0, %[[TILED]] : tensor<8x16xf32>, tensor<8x16xf32>
  %0:2 = func.call @callee_unannotated_results_for_call_test(%arg0, %arg1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh2, [{}, {}]>]>
  } : (tensor<8x16xf32>, tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  %out_tiled = sdy.reshard %0#1 <@mesh2, [{"y"}, {}]> : tensor<8x16xf32>
  %out_repl = sdy.reshard %0#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out_repl, %out_tiled : tensor<8x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @while_single_device_cond_and_body_consumer_reshards
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @while_single_device_cond_and_body_consumer_reshards(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[WHILE:.*]] = stablehlo.while(%[[ITER:.*]] = %[[ARG0]]) : tensor<8x16xf32>
  // CHECK-SAME: attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[Z:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[CMP:.*]] = stablehlo.compare GT, %[[ITER]], %[[Z]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xi1>
  // CHECK-NEXT:   %[[SLICE:.*]] = stablehlo.slice %[[CMP]] [0:1, 0:1] : (tensor<8x16xi1>) -> tensor<1x1xi1>
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.reshape %[[SLICE]] : (tensor<1x1xi1>) -> tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[NEG:.*]] = stablehlo.negate %[[ITER]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<8x16xf32>
  // CHECK-NEXT:   %[[M2:.*]] = sdy.reshard %[[ITER]] <@mesh2, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[M2_TILED:.*]] = sdy.reshard %[[M2]] <@mesh2, [{"y"}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[ABS_M2:.*]] = stablehlo.abs %[[M2_TILED]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"y"}, {}]>]>} : tensor<8x16xf32>
  // CHECK-NEXT:   %[[M2_REPL:.*]] = sdy.reshard %[[ABS_M2]] <@mesh2, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF_RES:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Step(%[[ITER]], %[[NEG]], %[[M2_REPL]]) : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR:.*]] = sdy.all_reduce {"x"} %[[IF_RES]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[AR]] : tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: return %[[WHILE]] : tensor<8x16xf32>
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %0 = stablehlo.while(%iter = %in_sd) : tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>}
  cond {
    %cond_repl = sdy.reshard %iter <@mesh, [{}, {}]> : tensor<8x16xf32>
    %z = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
    %cmp = stablehlo.compare GT, %cond_repl, %z {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}]>]>
    } : (tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xi1>
    %slice = stablehlo.slice %cmp [0:1, 0:1] : (tensor<8x16xi1>) -> tensor<1x1xi1>
    %cond = stablehlo.reshape %slice : (tensor<1x1xi1>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %body_repl = sdy.reshard %iter <@mesh, [{}, {}]> : tensor<8x16xf32>
    %neg = stablehlo.negate %body_repl {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}]>]>
    } : tensor<8x16xf32>
    %body_mesh2 = sdy.reshard %iter <@mesh2, [{}, {}]> : tensor<8x16xf32>
    %body_mesh2_tiled = sdy.reshard %body_mesh2 <@mesh2, [{"y"}, {}]> : tensor<8x16xf32>
    %abs_m2 = stablehlo.abs %body_mesh2_tiled {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh2, [{"y"}, {}]>]>
    } : tensor<8x16xf32>
    %neg_sd = sdy.reshard %neg <@single_dev_0, []> : tensor<8x16xf32>
    %m2_repl = sdy.reshard %abs_m2 <@mesh2, [{}, {}]> : tensor<8x16xf32>
    %m2_sd = sdy.reshard %m2_repl <@single_dev_0, []> : tensor<8x16xf32>
    %step = stablehlo.custom_call @Step(%iter, %neg_sd, %m2_sd) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
    %step_sd = sdy.reshard %step <@single_dev_0, []> : tensor<8x16xf32>
    stablehlo.return %step_sd : tensor<8x16xf32>
  }
  %out_repl = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out_repl : tensor<8x16xf32>
}

// CHECK-LABEL: func @while_single_device_cross_device_chain
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @while_single_device_cross_device_chain(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[PART_ID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID0]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF0:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:   %[[EXEC0:.*]] = stablehlo.custom_call @Custom0(%[[ARG0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXEC0]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[Z0]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[AR0:.*]] = sdy.all_reduce {"x"} %[[IF0]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[WHILE:.*]] = stablehlo.while(%[[ITER:.*]] = %[[AR0]]) : tensor<8x16xf32>
  // CHECK-SAME: attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<true> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[PART_ID_STEP:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0_STEP:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[IS_DEV0_STEP:.*]] = stablehlo.compare EQ, %[[PART_ID_STEP]], %[[C0_STEP]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF_STEP:.*]] = "stablehlo.if"(%[[IS_DEV0_STEP]]) ({
  // CHECK-NEXT:     %[[EXEC_STEP:.*]] = stablehlo.custom_call @Step(%[[ITER]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC_STEP]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[Z_STEP:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[Z_STEP]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR_STEP:.*]] = sdy.all_reduce {"x"} %[[IF_STEP]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[AR_STEP]] : tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[PART_ID_POST:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C1_POST:.*]] = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV1_POST:.*]] = stablehlo.compare EQ, %[[PART_ID_POST]], %[[C1_POST]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_POST:.*]] = "stablehlo.if"(%[[IS_DEV1_POST]]) ({
  // CHECK-NEXT:   %[[EXEC_POST:.*]] = stablehlo.custom_call @Post(%[[WHILE]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXEC_POST]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z_POST:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[Z_POST]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[AR_POST:.*]] = sdy.all_reduce {"x"} %[[IF_POST]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: return %[[AR_POST]] : tensor<8x16xf32>
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %init = stablehlo.custom_call @Custom0(%in_sd) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %init_sd = sdy.reshard %init <@single_dev_0, []> : tensor<8x16xf32>
  %0 = stablehlo.while(%iter = %init_sd) : tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>}
  cond {
    %c = stablehlo.constant dense<true> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %step = stablehlo.custom_call @Step(%iter) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %step_sd = sdy.reshard %step <@single_dev_0, []> : tensor<8x16xf32>
    stablehlo.return %step_sd : tensor<8x16xf32>
  }
  %mid_repl = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %mid_sd1 = sdy.reshard %mid_repl <@single_dev_1, []> : tensor<8x16xf32>
  %post = stablehlo.custom_call @Post(%mid_sd1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %out_repl = sdy.reshard %post <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out_repl : tensor<8x16xf32>
}

func.func private @void_single_device_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  return
}

// CHECK-LABEL: func @call_zero_results_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @call_zero_results_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: call @void_single_device_callee(%[[ARG0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : (tensor<8x16xf32>) -> ()
  // CHECK-NEXT: return
  func.call @void_single_device_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> ()
  return
}

// CHECK-LABEL: func @call_and_while_unsharded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @call_and_while_unsharded(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: call @void_single_device_callee(%[[ARG0]]) : (tensor<8x16xf32>) -> ()
  // CHECK-NEXT: %[[WHILE:.*]] = stablehlo.while(%[[ITER:.*]] = %[[ARG0]]) : tensor<8x16xf32>
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<true> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF_RES:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:     %[[EXEC:.*]] = stablehlo.custom_call @Step(%[[ITER]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[EXEC]] : tensor<8x16xf32>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[ZEROS:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:     stablehlo.return %[[ZEROS]] : tensor<8x16xf32>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT:   %[[AR:.*]] = sdy.all_reduce {"x"} %[[IF_RES]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[AR]] : tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: return %[[WHILE]] : tensor<8x16xf32>
  func.call @void_single_device_callee(%arg0) : (tensor<8x16xf32>) -> ()
  %0 = stablehlo.while(%iter = %arg0) : tensor<8x16xf32>
  cond {
    %c = stablehlo.constant dense<true> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %iter_sd = sdy.reshard %iter <@single_dev_0, []> : tensor<8x16xf32>
    %step = stablehlo.custom_call @Step(%iter_sd) {
      sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
    } : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %step_repl = sdy.reshard %step <@mesh, [{}, {}]> : tensor<8x16xf32>
    stablehlo.return %step_repl : tensor<8x16xf32>
  }
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @boundary_single_device_reshard_non_global_mesh_input
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @boundary_single_device_reshard_non_global_mesh_input(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[BRIDGE0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>]>} %[[BRIDGE0]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: return %[[BARRIER]]#0, %[[BARRIER]]#1 : tensor<8x16xf32>, tensor<8x16xf32>
  %in_sd0 = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %in_sd1 = sdy.reshard %arg1 <@single_dev_0, []> : tensor<8x16xf32>
  %0:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>]>
  } %in_sd0, %in_sd1 : tensor<8x16xf32>, tensor<8x16xf32>
  %out0 = sdy.reshard %0#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %out1 = sdy.reshard %0#1 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out0, %out1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// CHECK-LABEL: func @reshard_global_to_single_device_to_global_erased
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @reshard_global_to_single_device_to_global_erased(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[BARRIER:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} %[[ARG0]] : tensor<8x16xf32>
  // CHECK-NEXT: return %[[ARG0]], %[[BARRIER]] : tensor<8x16xf32>, tensor<8x16xf32>
  %sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %bar = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } %sd : tensor<8x16xf32>
  %bar_repl = sdy.reshard %bar <@mesh, [{}, {}]> : tensor<8x16xf32>
  %repl = sdy.reshard %sd <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %repl, %bar_repl : tensor<8x16xf32>, tensor<8x16xf32>
}

func.func private @token_and_multi_slot_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %tok: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  return %arg0, %arg1, %tok : tensor<8x16xf32>, tensor<8x16xf32>, !stablehlo.token
}

// CHECK-LABEL: func @token_single_device_boundary_ops
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[TOK:.*]]: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @token_single_device_boundary_ops(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %tok: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, []>]>} %[[ARG0]], %[[TOK]] : tensor<8x16xf32>, !stablehlo.token
  // CHECK-NEXT: %[[WHILE:.*]]:2 = stablehlo.while(%[[ITER_X:.*]] = %[[BARRIER]]#0, %[[ITER_T:.*]] = %[[BARRIER]]#1) : tensor<8x16xf32>, !stablehlo.token
  // CHECK-SAME: attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, []>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<false> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   stablehlo.return %[[ITER_X]], %[[ITER_T]] : tensor<8x16xf32>, !stablehlo.token
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[CALL:.*]]:3 = call @token_and_multi_slot_callee(%[[WHILE]]#0, %[[ARG0]], %[[WHILE]]#1) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>, <@mesh, []>]>} : (tensor<8x16xf32>, tensor<8x16xf32>, !stablehlo.token) -> (tensor<8x16xf32>, tensor<8x16xf32>, !stablehlo.token)
  // CHECK-NEXT: return %[[CALL]]#0, %[[CALL]]#2 : tensor<8x16xf32>, !stablehlo.token
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %bar:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>]>
  } %in_sd, %tok : tensor<8x16xf32>, !stablehlo.token
  %while:2 = stablehlo.while(%iter_x = %bar#0, %iter_t = %bar#1) : tensor<8x16xf32>, !stablehlo.token
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>]>}
  cond {
    %c = stablehlo.constant dense<false> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    stablehlo.return %iter_x, %iter_t : tensor<8x16xf32>, !stablehlo.token
  }
  %call_arg0 = sdy.reshard %while#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %call:3 = func.call @token_and_multi_slot_callee(%call_arg0, %arg0, %while#1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{}, {}]>, #sdy.sharding<@mesh, [{}, {}]>, #sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>, tensor<8x16xf32>, !stablehlo.token) -> (tensor<8x16xf32>, tensor<8x16xf32>, !stablehlo.token)
  return %call#0, %call#2 : tensor<8x16xf32>, !stablehlo.token
}

// CHECK-LABEL: func @multiple_single_device_meshes_bridged_transition
// CHECK-SAME: (%[[PRED:.*]]: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>},
// CHECK-SAME:  %[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @multiple_single_device_meshes_bridged_transition(
    %pred: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>},
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[BARRIER:.*]]:2 = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>]>} %[[ARG0]], %[[ARG1]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: %[[WHILE:.*]]:2 = stablehlo.while(%[[ITER0:.*]] = %[[BARRIER]]#0, %[[ITER1:.*]] = %[[BARRIER]]#1) : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-SAME: attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[COND:.*]] = stablehlo.constant dense<false> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[COND]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   stablehlo.return %[[ITER1]], %[[ITER0]] : tensor<8x16xf32>, tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[IF:.*]] = "stablehlo.if"(%[[PRED]]) ({
  // CHECK-NEXT:   stablehlo.return %[[WHILE]]#0 : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return %[[WHILE]]#1 : tensor<8x16xf32>
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: return %[[IF]], %[[WHILE]]#1 : tensor<8x16xf32>, tensor<8x16xf32>
  %in0 = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %in1 = sdy.reshard %arg1 <@single_dev_1, []> : tensor<8x16xf32>
  %bar:2 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_1, []>]>
  } %in0, %in1 : tensor<8x16xf32>, tensor<8x16xf32>
  %while:2 = stablehlo.while(%iter0 = %bar#0, %iter1 = %bar#1) : tensor<8x16xf32>, tensor<8x16xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_1, []>]>}
  cond {
    %c = stablehlo.constant dense<false> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %swap0 = sdy.reshard %iter1 <@mesh, [{}, {}]> : tensor<8x16xf32>
    %swap0_sd0 = sdy.reshard %swap0 <@single_dev_0, []> : tensor<8x16xf32>
    %swap1 = sdy.reshard %iter0 <@mesh, [{}, {}]> : tensor<8x16xf32>
    %swap1_sd1 = sdy.reshard %swap1 <@single_dev_1, []> : tensor<8x16xf32>
    stablehlo.return %swap0_sd0, %swap1_sd1 : tensor<8x16xf32>, tensor<8x16xf32>
  }
  %t_repl = sdy.reshard %while#0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %t_sd1 = sdy.reshard %t_repl <@single_dev_1, []> : tensor<8x16xf32>
  %if_res = "stablehlo.if"(%pred) ({
    stablehlo.return %t_sd1 : tensor<8x16xf32>
  }, {
    stablehlo.return %while#1 : tensor<8x16xf32>
  }) {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>} : (tensor<i1>) -> tensor<8x16xf32>
  %out0 = sdy.reshard %if_res <@mesh, [{}, {}]> : tensor<8x16xf32>
  %out1 = sdy.reshard %while#1 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out0, %out1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// ManualComputationOp::verifySymbolUses enforces shape.size() ==
// dimShardings.size() via llvm::zip_equal, so only rank-0 tensors (or tokens)
// can carry rank-0 single-device shardings.
// CHECK-LABEL: func @manual_computation_single_device_scalar_untouched
// CHECK-SAME: (%[[ARG0:.*]]: tensor<f32>) -> tensor<f32> {
func.func @manual_computation_single_device_scalar_untouched(%arg0: tensor<f32>) -> tensor<f32> {
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ARG0]]) in_shardings=[<@single_dev_0, []>] out_shardings=[<@single_dev_0, []>] manual_axes={} (%[[BLOCK_ARG:.*]]: tensor<f32>) {
  // CHECK-NEXT:   %[[REPL:.*]] = sdy.reshard %[[BLOCK_ARG]] <@mesh, []> : tensor<f32>
  // CHECK-NEXT:   %[[NEG:.*]] = stablehlo.negate %[[REPL]] : tensor<f32>
  // CHECK-NEXT:   sdy.return %[[NEG]] : tensor<f32>
  // CHECK-NEXT: } : (tensor<f32>) -> tensor<f32>
  // CHECK-NEXT: return %[[MC]] : tensor<f32>
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@single_dev_0, []>] out_shardings=[<@single_dev_0, []>] manual_axes={} (%arg1: tensor<f32>) {
    %1 = sdy.reshard %arg1 <@mesh, []> : tensor<f32>
    %2 = stablehlo.negate %1 : tensor<f32>
    sdy.return %2 : tensor<f32>
  } : (tensor<f32>) -> tensor<f32>
  return %0 : tensor<f32>
}

// CHECK-LABEL: func @boundary_unannotated_input_single_device_reshard
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32>, %[[ARG1:.*]]: tensor<8x16xf32>)
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @boundary_unannotated_input_single_device_reshard(
    %arg0: tensor<8x16xf32>, %arg1: tensor<8x16xf32>)
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[REPL0:.*]] = sdy.reshard %[[ARG0]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[BARRIER0:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} %[[REPL0]] : tensor<8x16xf32>
  // CHECK-NEXT: %[[REPL1:.*]] = sdy.reshard %[[ARG1]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[BARRIER1:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} %[[REPL1]] : tensor<8x16xf32>
  // CHECK-NEXT: return %[[BARRIER0]], %[[REPL1]], %[[BARRIER1]] : tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %0 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } %in_sd : tensor<8x16xf32>
  %out_repl = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %in_sd1 = sdy.reshard %arg1 <@single_dev_0, []> : tensor<8x16xf32>
  %bar1 = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } %in_sd1 : tensor<8x16xf32>
  %bar1_repl = sdy.reshard %bar1 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %in_repl1 = sdy.reshard %in_sd1 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out_repl, %in_repl1, %bar1_repl : tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>
}

func.func private @void_multi_arg_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  return
}

// CHECK-LABEL: func @zero_result_boundary_ops_edge_case
// CHECK-SAME: (%[[PRED:.*]]: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>},
// CHECK-SAME:  %[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[ARG1:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @zero_result_boundary_ops_edge_case(
    %pred: tensor<i1> {sdy.sharding = #sdy.sharding<@mesh, []>},
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: call @void_multi_arg_callee(%[[ARG0]], %[[ARG1]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : (tensor<8x16xf32>, tensor<8x16xf32>) -> ()
  // CHECK-NEXT: "stablehlo.if"(%[[PRED]]) ({
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: }) : (tensor<i1>) -> ()
  // CHECK-NEXT: "stablehlo.if"(%[[PRED]]) ({
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} : (tensor<i1>) -> ()
  // CHECK-NEXT: return
  func.call @void_multi_arg_callee(%arg0, %arg1) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>, tensor<8x16xf32>) -> ()
  "stablehlo.if"(%pred) ({
    stablehlo.return
  }, {
    stablehlo.return
  }) : (tensor<i1>) -> ()
  "stablehlo.if"(%pred) ({
    stablehlo.return
  }, {
    stablehlo.return
  }) {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>} : (tensor<i1>) -> ()
  return
}

// CHECK-LABEL: func @while_single_device_in_cond
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
func.func @while_single_device_in_cond(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // CHECK-NEXT: %[[WHILE:.*]] = stablehlo.while(%[[ITER:.*]] = %[[ARG0]]) : tensor<8x16xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %[[IN_REPL:.*]] = sdy.reshard %[[ITER]] <@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT:   %[[PID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT:   %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT:   %[[EQ:.*]] = stablehlo.compare EQ, %[[PID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT:   %[[IF:.*]] = "stablehlo.if"(%[[EQ]]) ({
  // CHECK-NEXT:     %[[COND_RES:.*]] = stablehlo.custom_call @CheckCond(%[[IN_REPL]]) : (tensor<8x16xf32>) -> tensor<i1>
  // CHECK-NEXT:     stablehlo.return %[[COND_RES]] : tensor<i1>
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     %[[FALSE:.*]] = stablehlo.constant dense<false> : tensor<i1>
  // CHECK-NEXT:     stablehlo.return %[[FALSE]] : tensor<i1>
  // CHECK-NEXT:   }) : (tensor<i1>) -> tensor<i1>
  // CHECK-NEXT:   %[[AR:.*]] = sdy.all_reduce {"x"} %[[IF]] out_sharding=<@mesh, []> : tensor<i1>
  // CHECK-NEXT:   stablehlo.return %[[AR]] : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   stablehlo.return %[[ITER]] : tensor<8x16xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: return %[[WHILE]] : tensor<8x16xf32>
  %0 = stablehlo.while(%iterArg = %arg0) : tensor<8x16xf32> attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>}
  cond {
    %1 = sdy.reshard %iterArg <@mesh, [{}, {}]> : tensor<8x16xf32>
    %2 = sdy.reshard %1 <@single_dev_0, []> : tensor<8x16xf32>
    %3 = stablehlo.custom_call @CheckCond(%2) {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>]>} : (tensor<8x16xf32>) -> tensor<i1>
    %4 = sdy.reshard %3 <@mesh, []> : tensor<i1>
    stablehlo.return %4 : tensor<i1>
  } do {
    stablehlo.return %iterArg : tensor<8x16xf32>
  }
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @token_reshard_cross_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:  %[[TOKEN:.*]]: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (!stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @token_reshard_cross_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
    %token: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (!stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[BAR:.*]] = stablehlo.optimization_barrier {sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>} %[[TOKEN]] : !stablehlo.token
  // CHECK-NEXT: %[[SEND:.*]] = "stablehlo.send"(%[[ARG0]], %[[TOKEN]]) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>, is_host_transfer = true}> {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>]>} : (tensor<8x16xf32>, !stablehlo.token) -> !stablehlo.token
  // CHECK-NEXT: %[[SEND_REPL:.*]] = sdy.reshard %[[SEND]] <@mesh, []> : !stablehlo.token
  // CHECK-NEXT: return %[[BAR]], %[[SEND_REPL]] : !stablehlo.token, !stablehlo.token
  %bar = stablehlo.optimization_barrier {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } %token : !stablehlo.token
  %bar_tok = sdy.reshard %bar <@single_dev_1, []> : !stablehlo.token
  %in_sd = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %send = "stablehlo.send"(%in_sd, %token) <{
    channel_handle = #stablehlo.channel_handle<handle = 1, type = 2>,
    is_host_transfer = true
  }> {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>, !stablehlo.token) -> !stablehlo.token
  %send_tok = sdy.reshard %send <@single_dev_1, []> : !stablehlo.token
  return %bar_tok, %send_tok : !stablehlo.token, !stablehlo.token
}

func.func private @external_callee(tensor<8x16xf32>) -> tensor<8x16xf32>
func.func private @external_void_callee(tensor<8x16xf32>)

func.func private @unannotated_defined_callee(
    %arg0: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %0 = stablehlo.custom_call @SideEffect(%arg0) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// CHECK-LABEL: func @call_external_and_unannotated_callees_guarded
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @call_external_and_unannotated_callees_guarded(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[PID0:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[EQ0:.*]] = stablehlo.compare EQ, %[[PID0]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF0:.*]] = "stablehlo.if"(%[[EQ0]]) ({
  // CHECK-NEXT:   %[[EXT:.*]] = func.call @external_callee(%[[ARG0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[EXT]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z0:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[Z0]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[AR0:.*]] = sdy.all_reduce {"x"} %[[IF0]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: %[[PID1:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C1:.*]] = stablehlo.constant dense<1> : tensor<ui32>
  // CHECK-NEXT: %[[EQ1:.*]] = stablehlo.compare EQ, %[[PID1]], %[[C1]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: "stablehlo.if"(%[[EQ1]]) ({
  // CHECK-NEXT:   func.call @external_void_callee(%[[ARG0]]) : (tensor<8x16xf32>) -> ()
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   stablehlo.return
  // CHECK-NEXT: }) : (tensor<i1>) -> ()
  // CHECK-NEXT: %[[PID2:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0_2:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[EQ2:.*]] = stablehlo.compare EQ, %[[PID2]], %[[C0_2]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF2:.*]] = "stablehlo.if"(%[[EQ2]]) ({
  // CHECK-NEXT:   %[[UNANN:.*]] = func.call @unannotated_defined_callee(%[[ARG0]]) : (tensor<8x16xf32>) -> tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[UNANN]] : tensor<8x16xf32>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[Z2:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
  // CHECK-NEXT:   stablehlo.return %[[Z2]] : tensor<8x16xf32>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf32>
  // CHECK-NEXT: %[[AR2:.*]] = sdy.all_reduce {"x"} %[[IF2]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xf32>
  // CHECK-NEXT: return %[[AR0]], %[[AR2]] : tensor<8x16xf32>, tensor<8x16xf32>
  %in0 = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf32>
  %r0 = func.call @external_callee(%in0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  func.call @external_void_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>) -> ()
  %r1 = func.call @unannotated_defined_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  %out0 = sdy.reshard %r0 <@mesh, [{}, {}]> : tensor<8x16xf32>
  %out1 = sdy.reshard %r1 <@mesh, [{}, {}]> : tensor<8x16xf32>
  return %out0, %out1 : tensor<8x16xf32>, tensor<8x16xf32>
}

func.func private @size_one_tuple_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> tuple<tensor<8x16xf32>> {
  %0 = stablehlo.tuple %arg0 : tuple<tensor<8x16xf32>>
  return %0 : tuple<tensor<8x16xf32>>
}

// CHECK-LABEL: func @boundary_size_one_tuple_single_device
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tuple<tensor<8x16xf32>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @boundary_size_one_tuple_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tuple<tensor<8x16xf32>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[CALL:.*]] = call @size_one_tuple_callee(%[[ARG0]]) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x16xf32>) -> tuple<tensor<8x16xf32>>
  // CHECK-NEXT: return %[[CALL]] : tuple<tensor<8x16xf32>>
  %0 = func.call @size_one_tuple_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tuple<tensor<8x16xf32>>
  return %0 : tuple<tensor<8x16xf32>>
}

// CHECK-LABEL: func @f8e8m0fnu_single_device_if
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8x16xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
// CHECK-SAME: -> (tensor<8x16xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
func.func @f8e8m0fnu_single_device_if(
    %arg0: tensor<8x16xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[IF_RES:.*]] = "stablehlo.if"(%[[IS_DEV0]]) ({
  // CHECK-NEXT:   %[[EXEC:.*]] = stablehlo.custom_call @SomeCustomCall(%[[ARG0]]) : (tensor<8x16xf8E8M0FNU>) -> tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT:   stablehlo.return %[[EXEC]] : tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: }, {
  // CHECK-NEXT:   %[[ZEROS:.*]] = stablehlo.constant dense<5.877470e-39> : tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT:   stablehlo.return %[[ZEROS]] : tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: }) : (tensor<i1>) -> tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: %[[TO_UI8:.*]] = stablehlo.bitcast_convert %[[IF_RES]] : (tensor<8x16xf8E8M0FNU>) -> tensor<8x16xui8>
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[TO_UI8]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xui8>
  // CHECK-NEXT: %[[FROM_UI8:.*]] = stablehlo.bitcast_convert %[[ALL_REDUCE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x16xui8>) -> tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: return %[[FROM_UI8]] : tensor<8x16xf8E8M0FNU>
  %0 = sdy.reshard %arg0 <@single_dev_0, []> : tensor<8x16xf8E8M0FNU>
  %1 = stablehlo.custom_call @SomeCustomCall(%0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf8E8M0FNU>) -> tensor<8x16xf8E8M0FNU>
  %2 = sdy.reshard %1 <@mesh, [{}, {}]> : tensor<8x16xf8E8M0FNU>
  return %2 : tensor<8x16xf8E8M0FNU>
}

// CHECK-LABEL: func @f8e8m0fnu_single_device_recv
// CHECK-SAME: (%[[TOKEN:.*]]: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME: -> (tensor<8x16xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
// CHECK-SAME:     !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
func.func @f8e8m0fnu_single_device_recv(
    %token: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
    -> (tensor<8x16xf8E8M0FNU> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
        !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>}) {
  // CHECK-NEXT: %[[RECV:.*]]:2 = "stablehlo.recv"(%[[TOKEN]])
  // CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>, <@single_dev_0, []>]>}
  // CHECK-NEXT: %[[PART_ID:.*]] = stablehlo.partition_id : tensor<ui32>
  // CHECK-NEXT: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
  // CHECK-NEXT: %[[IS_DEV0:.*]] = stablehlo.compare EQ, %[[PART_ID]], %[[C0]] : (tensor<ui32>, tensor<ui32>) -> tensor<i1>
  // CHECK-NEXT: %[[ZEROS:.*]] = stablehlo.constant dense<5.877470e-39> : tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: %[[SEL:.*]] = stablehlo.select %[[IS_DEV0]], %[[RECV]]#0, %[[ZEROS]] : tensor<i1>, tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: %[[TO_UI8:.*]] = stablehlo.bitcast_convert %[[SEL]] : (tensor<8x16xf8E8M0FNU>) -> tensor<8x16xui8>
  // CHECK-NEXT: %[[ALL_REDUCE:.*]] = sdy.all_reduce {"x"} %[[TO_UI8]] out_sharding=<@mesh, [{}, {}]> : tensor<8x16xui8>
  // CHECK-NEXT: %[[FROM_UI8:.*]] = stablehlo.bitcast_convert %[[ALL_REDUCE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : (tensor<8x16xui8>) -> tensor<8x16xf8E8M0FNU>
  // CHECK-NEXT: return %[[FROM_UI8]], %[[RECV]]#1 : tensor<8x16xf8E8M0FNU>, !stablehlo.token
  %0:2 = "stablehlo.recv"(%token) <{
    channel_handle = #stablehlo.channel_handle<handle = 2, type = 3>,
    is_host_transfer = true
  }> {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_0, []>]>
  } : (!stablehlo.token) -> (tensor<8x16xf8E8M0FNU>, !stablehlo.token)
  return %0#0, %0#1 : tensor<8x16xf8E8M0FNU>, !stablehlo.token
}
