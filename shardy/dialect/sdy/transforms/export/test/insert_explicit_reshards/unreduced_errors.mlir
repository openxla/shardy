// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=true' -verify-diagnostics -split-input-file
// RUN: sdy_opt %s -sdy-insert-explicit-reshards='enable-full-version=false' -verify-diagnostics -split-input-file

sdy.mesh @mesh = <["x"=2, "y"=2]>

// expected-error @+1 {{function argument 0 cannot have unreduced axes}}
func.func @unreduced_argument(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) -> tensor<4x8xf32> {
  return %arg0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// expected-error @+1 {{function result 0 cannot have unreduced axes}}
func.func @unreduced_result(%arg0: tensor<4x8xf32>) -> (tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) {
  return %arg0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// expected-error @+1 {{function argument 0 cannot have unreduced axes}}
func.func private @unreduced_declaration(%arg0: tensor<4x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}], unreduced={"x"}>}) -> tensor<4x8xf32>

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_op_result(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x"}>]>} : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_reshard(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.reshard %arg0 <@mesh, [{}, {}], unreduced={"x"}> : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_manual_computation(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{"x"}], unreduced={"y"}>]
      out_shardings=[<@mesh, [{"x"}]>]
      manual_axes={"x"} (%arg1: tensor<4xf32>) {
    sdy.return %arg1 : tensor<4xf32>
  } : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_manual_computation_out_sharding(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{"x"}]>]
      out_shardings=[<@mesh, [{"x"}], unreduced={"y"}>]
      manual_axes={"x"} (%arg1: tensor<4xf32>) {
    sdy.return %arg1 : tensor<4xf32>
  } : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_sharding_constraint(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.sharding_constraint %arg0 <@mesh, [{}, {}], unreduced={"x"}> : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_named_computation(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.named_computation<"foo">(%arg0)
      in_shardings=[<@mesh, [{}, {}]>]
      out_shardings=[<@mesh, [{}, {}], unreduced={"x"}>]
      (%arg1: tensor<4x8xf32>) {
    sdy.return %arg1 : tensor<4x8xf32>
  } : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_multi_result_op(%arg0: tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0:2 = stablehlo.custom_call @foo(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>, <@mesh, [{}, {}], unreduced={"y"}>]>} : (tensor<4x8xf32>) -> (tensor<4x8xf32>, tensor<4x8xf32>)
  return %0#0, %0#1 : tensor<4x8xf32>, tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_nested_op(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{"x"}]>]
      out_shardings=[<@mesh, [{"x"}]>]
      manual_axes={"x"} (%arg1: tensor<4xf32>) {
    // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
    %1 = stablehlo.add %arg1, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}], unreduced={"y"}>]>} : tensor<4xf32>
    sdy.return %1 : tensor<4xf32>
  } : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_manual_computation_manual_axis(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh, [{}], unreduced={"x"}>]
      out_shardings=[<@mesh, [{}]>]
      manual_axes={"x"} (%arg1: tensor<8xf32>) {
    sdy.return %arg1 : tensor<8xf32>
  } : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_named_computation_in_sharding(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.named_computation<"foo">(%arg0)
      in_shardings=[<@mesh, [{}, {}], unreduced={"x"}>]
      out_shardings=[<@mesh, [{}, {}]>]
      (%arg1: tensor<4x8xf32>) {
    sdy.return %arg1 : tensor<4x8xf32>
  } : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_data_flow_edge(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = sdy.data_flow_edge %arg0 sharding=<@mesh, [{}, {}], unreduced={"x"}> : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @unreduced_while(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-error @+1 {{cannot have unreduced axes on input to sdy-insert-explicit-reshards}}
  %0 = stablehlo.while(%iterArg = %arg0) : tensor<4x8xf32>
      attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}], unreduced={"x"}>]>}
  cond {
    %c = stablehlo.constant dense<false> : tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    stablehlo.return %iterArg : tensor<4x8xf32>
  }
  return %0 : tensor<4x8xf32>
}
