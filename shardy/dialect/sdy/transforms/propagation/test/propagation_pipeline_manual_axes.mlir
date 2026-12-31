// RUN: sdy_opt %s -sdy-propagation-pipeline -sdy-reshard-to-collectives -sdy-convert-global-to-local='partition-count=8' | FileCheck %s

// Flattening clones the public wrapper and its leaf. The wrappers must keep
// their callers: an unused public wrapper would survive symbol DCE and call
// the shared leaf without manual axis "y". Only the two leaves under "y"
// can share a collective permute; the direct call needs a different one.
// CHECK-LABEL: func @main(
// CHECK-NEXT:    call @[[OUTER:leaf[_0-9]*]](%arg0)
// CHECK-NEXT:    call @wrap(%arg1)
// CHECK-NEXT:    call @wrap_{{[0-9]+}}(%arg2)
// CHECK-NEXT:    return
// CHECK-DAG:   call @[[INNER:leaf[_0-9]*]](
// CHECK-DAG:   call @[[INNER]](
// CHECK-DAG:   func private @[[INNER]](
// CHECK-DAG:   func private @[[OUTER]](
// CHECK-DAG:   "stablehlo.collective_permute"
// CHECK-DAG:   "stablehlo.collective_permute"

sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>

func.func @main(%arg0: tensor<4x2xf32>, %arg1: tensor<4x4xf32>, %arg2: tensor<4x4xf32>)
    -> (tensor<4x2xf32>, tensor<4x4xf32>, tensor<4x4xf32>) {
  %0 = call @leaf(%arg0) : (tensor<4x2xf32>) -> tensor<4x2xf32>
  %1:2 = sdy.manual_computation(%arg1, %arg2)
      in_shardings=[<@mesh, [{"x"}, {"y"}]>, <@mesh, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh, [{"z"}, {"y"}]>, <@mesh, [{"z"}, {"y"}]>]
      manual_axes={"y"} (%arg3: tensor<4x2xf32>, %arg4: tensor<4x2xf32>) {
    %2 = func.call @wrap(%arg3) : (tensor<4x2xf32>) -> tensor<4x2xf32>
    %3 = func.call @wrap(%arg4) : (tensor<4x2xf32>) -> tensor<4x2xf32>
    sdy.return %2, %3 : tensor<4x2xf32>, tensor<4x2xf32>
  } : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
  return %0, %1#0, %1#1 : tensor<4x2xf32>, tensor<4x4xf32>, tensor<4x4xf32>
}

func.func private @leaf(
    %arg0: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
    -> (tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}, {}]>}) {
  %0 = sdy.reshard %arg0 <@mesh, [{"z"}, {}]> : tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

func.func @wrap(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %0 = call @leaf(%arg0) : (tensor<4x2xf32>) -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}
