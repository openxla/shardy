// RUN: sdy_opt %s -split-input-file -sdy-per-instruction-partitioning -verify-diagnostics

func.func @inlined_mesh_operand(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=2]>, [{"x"}, {}]>})
    -> tensor<8x16xf32> {
  // expected-error@+1 {{'stablehlo.add' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
  %0 = stablehlo.add %arg0, %arg0 : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

func.func @mixed_symbol_and_inlined_mesh_result(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=2]>, [{"x"}, {}]>}) {
  // expected-error@+1 {{'stablehlo.add' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{"x"}, {}]>]>} : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

func.func @trailing_conv_all_reduce_inlined_mesh(
    %arg0: tensor<1x8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {}]>},
    %arg1: tensor<8x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>})
    -> tensor<1x1x4xf32> {
  %0 = stablehlo.convolution(%arg0, %arg1)
    dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
    window = {stride = [1], pad = [[0, 0]]}
    {
      feature_group_count = 1 : i64,
      batch_group_count = 1 : i64,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {}], unreduced={"x"}>]>
    } : (tensor<1x8x4xf32>, tensor<8x4x4xf32>) -> tensor<1x1x4xf32>
  // expected-error@+1 {{'sdy.all_reduce' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
  %1 = sdy.all_reduce {"x"} %0 out_sharding=<mesh<["x"=2]>, [{}, {}, {}]> : tensor<1x1x4xf32>
  return %1 : tensor<1x1x4xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

func.func @nested_region_inlined_mesh(
    %pred: tensor<i1>,
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  %0 = "stablehlo.if"(%pred) ({
    // expected-error@+1 {{'stablehlo.add' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
    %add = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{"x"}, {}]>]>} : tensor<8x16xf32>
    stablehlo.return %add : tensor<8x16xf32>
  }, {
    stablehlo.return %arg0 : tensor<8x16xf32>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<i1>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

func.func private @callee_with_inlined_mesh(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  // expected-error@+1 {{'stablehlo.add' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{"x"}, {}]>]>} : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

func.func @call_with_inlined_mesh_in_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  %0 = func.call @callee_with_inlined_mesh(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>

// expected-error@+1 {{'func.func' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
func.func private @external_callee_with_inlined_mesh(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=2]>, [{"x"}, {}]>})

func.func @call_with_external_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
  %0 = func.call @external_callee_with_inlined_mesh(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @mesh_0 = <["x"=2], device_ids=[1, 0]>

func.func private @multi_mesh_callee_with_inlined_mesh(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_0, [{"x"}, {}]>}) {
  // expected-error@+1 {{'stablehlo.add' op unexpected inlined mesh #sdy.mesh<["x"=2]>; run -sdy-lift-inlined-meshes before export}}
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{"x"}, {}]>]>} : tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

func.func @multi_mesh_call_with_inlined_mesh_in_callee(
    %arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_0, [{"x"}, {}]>}) {
  %0 = func.call @multi_mesh_callee_with_inlined_mesh(%arg0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh_0, [{"x"}, {}]>]>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
