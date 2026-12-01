// RUN: sdy_opt %s -sdy-verify-single-mesh-consistency -split-input-file -verify-diagnostics

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>
sdy.mesh @mesh_iota = <["x"=2, "y"=2]>
sdy.mesh @mesh_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func @valid_cross_mesh_replicated_pivot(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{"x"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{"a"}, {}]>}) {
  %0 = sdy.reshard %arg0 <@meshA, [{}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@meshB, [{}, {}]> : tensor<8x8xf32>
  %2 = sdy.reshard %1 <@meshB, [{"a"}, {}]> : tensor<8x8xf32>
  %3 = stablehlo.negate %2 {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{"a"}, {}]>]>} : tensor<8x8xf32>
  return %3 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_iota = <["x"=2, "y"=2]>
sdy.mesh @mesh_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>

func.func @valid_same_axes_different_device_ids_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota, [{"x"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_non_iota, [{"x"}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh_non_iota, [{"x"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_iota = <["x"=2, "y"=2]>
sdy.mesh @mesh_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>

func.func @valid_same_axes_different_device_ids_matching_unreduced_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota, [{}, {}], unreduced={"x"}>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_non_iota, [{}, {}], unreduced={"x"}>}) {
  %0 = sdy.reshard %arg0 <@mesh_non_iota, [{}, {}], unreduced={"x"}> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_iota = <["x"=2, "y"=2]>
sdy.mesh @mesh_non_iota = <["x"=2, "y"=2], device_ids=[3, 2, 1, 0]>

func.func @invalid_same_axes_different_device_ids_mismatched_unreduced(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota, [{}, {}], unreduced={"x"}>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_non_iota, [{}, {}]>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a cross-mesh transition}}
  %0 = sdy.reshard %arg0 <@mesh_non_iota, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func @valid_custom_call_conflicting_non_replicated(
    %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{"x"}, {}]>})
    -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{"a"}, {}]>}) {
  // expected-warning@+1 {{custom call @foo is unknown to SDY sharding rule registry}}
  %0 = stablehlo.custom_call @foo(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{"a"}, {}]>]>} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func @invalid_add_mixed_meshes(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // expected-error@+1 {{'stablehlo.add' op uses multiple meshes on its tensor operands and results}}
  %0 = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{}, {}]>]>} : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func @invalid_direct_cross_mesh_tiled_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{"x"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{"a"}, {}]>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a cross-mesh transition}}
  %0 = sdy.reshard %arg0 <@meshB, [{"a"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>

func.func @invalid_unannotated_to_unreduced_reshard(
    %arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-error@+1 {{'sdy.reshard' op has unannotated input but introduces unreduced axes in sdy.reshard}}
  %0 = sdy.reshard %arg0 <@meshA, [{}, {}], unreduced={"x"}> : tensor<8x8xf32>
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<@meshA, [{}, {}]> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func private @callee_b(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  return %arg0 : tensor<8x8xf32>
}

func.func @invalid_call_operand_mesh_mismatch(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // expected-error@+1 {{'func.call' op operand 0 uses mesh @meshA which does not match callee argument mesh @meshB}}
  %0 = func.call @callee_b(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{}, {}]>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func @invalid_func_return_mesh_mismatch(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // expected-error@+1 {{'func.return' op operand 0 uses mesh @meshA which does not match function result mesh @meshB}}
  return %arg0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func @invalid_while_edge_mesh_mismatch(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>},
    %arg1: tensor<i32>)
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // expected-error@+1 {{'stablehlo.while' op has data-flow edge source using mesh @meshA which does not match edge owner mesh @meshB}}
  %0:2 = stablehlo.while(%iterArg = %arg0, %iterArg_0 = %arg1) : tensor<8x8xf32>, tensor<i32>
    attributes {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{}, {}]>, <@meshB, []>]>}
  cond {
    %c = stablehlo.constant dense<10> : tensor<i32>
    %cmp = stablehlo.compare LT, %iterArg_0, %c : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    stablehlo.return %iterArg, %iterArg_0 : tensor<8x8xf32>, tensor<i32>
  }
  return %0#0 : tensor<8x8xf32>
}

// -----

sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

func.func private @callee_single_dev_0(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>}) {
  return %arg0 : tensor<8x8xf32>
}

func.func @invalid_call_single_device_operand_mesh_mismatch(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_1, []>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>}) {
  // expected-error@+1 {{'func.call' op operand 0 uses mesh @single_dev_1 which does not match callee argument mesh @single_dev_0}}
  %0 = func.call @callee_single_dev_0(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@single_dev_0, []>]>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>
sdy.mesh @meshC = <["p"=2, "q"=4]>

func.func @invalid_custom_call_conflicting_non_replicated_plus_extra_replicated(
    %arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{"x"}, {}]>},
    %arg1: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{"a"}, {}]>})
    -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@meshC, [{}, {}]>}) {
  // expected-error@+1 {{'stablehlo.custom_call' op uses multiple meshes on its tensor operands and results}}
  %0 = stablehlo.custom_call @foo(%arg0, %arg1) {
    sdy.sharding = #sdy.sharding_per_value<[<@meshC, [{}, {}]>]>,
    sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [k, l])->([m, n]) {i=4, j=8, k=4, l=8, m=4, n=8}, custom>
  } : (tensor<4x8xf32>, tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

func.func @invalid_direct_cross_single_device_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_1, []>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a direct cross-single-device transition}}
  %0 = sdy.reshard %arg0 <@single_dev_1, []> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func @invalid_single_device_to_tiled_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{"x"}, {}]>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a cross-mesh transition}}
  %0 = sdy.reshard %arg0 <@meshA, [{"x"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func @valid_single_device_to_replicated_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>}) {
  %0 = sdy.reshard %arg0 <@meshA, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_iota = <["x"=2, "y"=2]>
sdy.mesh @mesh_iota_dup = <["x"=2, "y"=2]>

func.func @invalid_same_axes_identical_device_ids_sharded_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota, [{"x"}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota_dup, [{"x"}, {}]>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a cross-mesh transition}}
  %0 = sdy.reshard %arg0 <@mesh_iota_dup, [{"x"}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @mesh_iota = <["x"=2, "y"=2]>
sdy.mesh @mesh_iota_dup = <["x"=2, "y"=2]>

func.func @invalid_same_axes_identical_device_ids_unreduced_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota, [{}, {}], unreduced={"x"}>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_iota_dup, [{}, {}], unreduced={"x"}>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a cross-mesh transition}}
  %0 = sdy.reshard %arg0 <@mesh_iota_dup, [{}, {}], unreduced={"x"}> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

func.func @valid_token_cross_single_device_reshard(
    %arg0: !stablehlo.token {sdy.sharding = #sdy.sharding<@single_dev_0, []>})
    -> (!stablehlo.token {sdy.sharding = #sdy.sharding<@single_dev_1, []>}) {
  %0 = sdy.reshard %arg0 <@single_dev_1, []> : !stablehlo.token
  return %0 : !stablehlo.token
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func @invalid_single_device_to_non_global_replicated_reshard(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single_dev_0, []>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // expected-error@+1 {{'sdy.reshard' op performs a cross-mesh transition between single-device and non-replicated or non-global mesh}}
  %0 = sdy.reshard %arg0 <@meshB, [{}, {}]> : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func private @callee_b_mixed_results(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>},
        tensor<8x8xf32>) {
  return %arg0, %arg1 : tensor<8x8xf32>, tensor<8x8xf32>
}

func.func @invalid_call_unannotated_sibling_result_mesh_mismatch(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>},
    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>},
        tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>}) {
  // expected-error@+1 {{'func.call' op result 1 uses mesh @meshA which does not match callee result mesh @meshB}}
  %0:2 = func.call @callee_b_mixed_results(%arg0, %arg1) {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{}, {}]>, <@meshA, [{}, {}]>]>} : (tensor<8x8xf32>, tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>)
  return %0#0, %0#1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

sdy.mesh @meshA = <["x"=2, "y"=4]>
sdy.mesh @meshB = <["a"=4, "b"=2]>

func.func @invalid_manual_computation_edge_mesh_mismatch(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshA, [{}, {}]>})
    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@meshB, [{}, {}]>}) {
  // expected-error@+1 {{'sdy.manual_computation' op has data-flow edge source using mesh @meshA which does not match edge owner mesh @meshB}}
  %0 = sdy.manual_computation(%arg0) in_shardings=[<@meshB, [{"a"}, {}]>] out_shardings=[<@meshB, [{"a"}, {}]>] manual_axes={"a"} (%arg1: tensor<2x8xf32>) {
    %1 = stablehlo.negate %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@meshB, [{}, {}]>]>} : tensor<2x8xf32>
    sdy.return %1 : tensor<2x8xf32>
  } : (tensor<8x8xf32>) -> tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}
