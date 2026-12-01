// RUN: sdy_opt %s -sdy-resolve-single-device-sharding -split-input-file -verify-diagnostics

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func private @boundary_multi_slot_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> tensor<*xf32> {
  %0 = stablehlo.custom_call @MakeUnranked(%arg0) : (tensor<8x16xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

func.func @error_boundary_call_unranked_tensor_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> tensor<*xf32> {
  // expected-error @+1 {{cannot promote single-device sharding on unranked tensor type 'tensor<*xf32>' onto global mesh}}
  %0 = func.call @boundary_multi_slot_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func private @boundary_tuple2_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> tuple<tensor<8x16xf32>, tensor<8x16xf32>> {
  %0 = stablehlo.tuple %arg0, %arg0 : tuple<tensor<8x16xf32>, tensor<8x16xf32>>
  return %0 : tuple<tensor<8x16xf32>, tensor<8x16xf32>>
}

func.func @error_boundary_multi_element_tuple_single_device(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> tuple<tensor<8x16xf32>, tensor<8x16xf32>> {
  // expected-error @+1 {{cannot promote single-device sharding on tuple of size 2 onto global mesh}}
  %0 = func.call @boundary_tuple2_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>]>
  } : (tensor<8x16xf32>) -> tuple<tensor<8x16xf32>, tensor<8x16xf32>>
  return %0 : tuple<tensor<8x16xf32>, tensor<8x16xf32>>
}

// -----

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func @error_reshard_unranked_tensor_single_device(
    %arg0: tensor<*xf32>) -> tensor<*xf32> {
  // expected-error @+1 {{cannot promote single-device sharding on unranked tensor type 'tensor<*xf32>' onto global mesh}}
  %0 = sdy.reshard %arg0 <@single_dev_0, []> : tensor<*xf32>
  return %0 : tensor<*xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>

func.func private @ext_mixed_callee(tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)

func.func @error_external_call_mixed_single_device_and_tiled(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  // expected-error @+1 {{cannot lower single-device op with non-replicated result sharding}}
  %0:2 = func.call @ext_mixed_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@mesh, [{"x"}, {}]>]>
  } : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  return %0#0, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @single_dev_0 = <[], device_ids=[0]>
sdy.mesh @single_dev_1 = <[], device_ids=[1]>

func.func private @ext_conflicting_callee(tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)

func.func @error_external_call_conflicting_single_device_ids(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>})
    -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  // expected-error @+1 {{has conflicting single-device result shardings}}
  %0:2 = func.call @ext_conflicting_callee(%arg0) {
    sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@single_dev_0, []>, #sdy.sharding<@single_dev_1, []>]>
  } : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>)
  return %0#0, %0#1 : tensor<8x16xf32>, tensor<8x16xf32>
}
