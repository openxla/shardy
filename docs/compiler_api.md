# Compiler API

## Background

This document assumes familiarity with the
[sharding representation](sharding_representation.md), which describes how a
tensor sharding is expressed in Shardy. Here we show how Shardy's compiler API
operations and attributes are used in a program to constrain propagation,
express manual partitioning, or insert explicit reshards.

Sharding propagation determines a sharding for every tensor in a program given
sharding constraints on a subset of tensors. Shardy's compiler API exposes
operations and attributes to control propagation and to embed manually sharded
sub-computations.

## Objective

This document describes each API component in Shardy along with its syntax,
behavior, and verifier invariants. For how propagation works internally, see
[Propagation](propagation.md).

## Overview

*   [**Input/output shardings**](#inputoutput-shardings) - attach a sharding to
    an input or output of `@main` or a helper function to specify how tensors
    enter or leave that function.
*   [**Sharding Constraint**](#sharding-constraint) - attach a sharding to an
    intermediate tensor (or a subset of its uses).
*   [**Sharding Group**](#sharding-group) - group multiple tensors by a
    `group_id` so they receive the same sharding.
*   [**Propagation Barrier**](#propagation-barrier) - restrict the direction
    (`FORWARD`, `BACKWARD`, or `NONE`) in which sharding propagation can cross
    a tensor.
*   [**Named Computation**](#named-computation) - group operations into a named
    sub-computation with optional input and output shardings.
*   [**Custom Sharding Rules**](#custom-sharding-rules) - attach an explicit
    `sdy.sharding_rule` attribute (for example on a `stablehlo.custom_call`) to
    define how shardings propagate across an operation.
*   [**Explicit Reshards, Collectives, and Unreduced Axes**](#explicit-reshards-collectives-and-unreduced-axes) -
    force a sharding transition with `sdy.reshard`, express SDY collective ops,
    or represent deferred reductions with `unreduced` axes.
*   [**Manual Computation**](#manual-computation) - enclose a sub-computation
    that is manually partitioned over a subset of mesh axes, where tensor types
    inside the body are local with respect to those manual axes.

## Detailed Design

### Input/output shardings

Users can attach `#sdy.sharding` attributes to arguments and results of `@main`
as well as helper `func.func` definitions to constrain how tensors enter and
leave a function.

```mlir
sdy.mesh @mesh_xy = <["x"=2, "y"=2]>

// The 1st input and the output have shardings specified; the 2nd input is open.
func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"x"}, {}]>},
    %arg1: tensor<8x16xf32>)
    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{}, {"y"}]>}) {
  %0 = stablehlo.dot %arg0, %arg1 : (tensor<8x8xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
```

If an input or output has no `sdy.sharding` attribute, it is treated as a fully
open [sharding representation](sharding_representation.md) that propagation can
shard freely.

### Sharding Constraint

`sdy.sharding_constraint` attaches a sharding to an intermediate tensor, telling
propagation how that tensor (or a subset of its uses) should be sharded.

The operation takes one tensor operand, attaches a sharding attribute, and
produces a result of the same type:

*   **No uses (dangling)**: constrains how the operand tensor itself should be
    sharded.
*   **Has uses**: constrains how those uses see the tensor, while other uses of
    the original operand can receive a different sharding (with a reshard
    inserted if needed). If the original operand has no other uses, this behaves
    the same as the dangling case.

Dimensions in a sharding constraint can be open (`?`), allowing propagation to
shard them further along available axes.

```mlir
sdy.mesh @mesh_xy = <["x"=2, "y"=2]>

func.func @main(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = stablehlo.tanh %arg0 : tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh_xy, [{"x"}, {?}]> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}
```

### Sharding Group

When two or more tensors have no data dependency (or weak data dependencies),
users may still want them to be partitioned identically. The
[`sdy.sharding_group`](sdy_dialect.md#sdysharding_group-sdyshardinggroupop)
operation binds tensors together under a shared integer `group_id` so that
propagation enforces the same sharding across all members of the group.

`sdy.sharding_group` is a **resultless** operation (`sdy.sharding_group %val
group_id=<id> : <type>`). In the example below, `%arg0` and the constant `%0`
have no data dependency, so without a sharding group `%0` would stay replicated.
Placing both values in `group_id=0` propagates `#sdy.sharding<@mesh_xy, [{"x"},
{"y"}]>` from `%arg0` to `%0`:

```mlir
module @jit_zeros_like {
  sdy.mesh @mesh_xy = <["x"=2, "y"=2]>

  func.func @main(
      %arg0: tensor<8x2xi64> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"x"}, {"y"}]>})
      -> tensor<8x2xi64> {
    sdy.sharding_group %arg0 group_id=0 : tensor<8x2xi64>
    %0 = stablehlo.constant dense<0> : tensor<8x2xi64>
    sdy.sharding_group %0 group_id=0 : tensor<8x2xi64>
    return %0 : tensor<8x2xi64>
  }
}
```

In realistic models, sharding groups keep multiple tensors synchronized without
requiring the user to hard-code a concrete sharding ahead of time; propagation
chooses a single shared sharding for the entire group.

#### Invariants

*   All tensors in the same sharding group must have the same shape.
*   A sharding group cannot span across `sdy.manual_computation` boundaries:
    every member of a group must share the same enclosing
    `sdy.manual_computation` (or all lie outside any manual computation).
*   Groups unify transitively: if a tensor belongs to both `group_id=0` and
    `group_id=1`, Shardy merges those groups into one equivalence class during
    import (`-sdy-sharding-group-import`).

### Propagation Barrier

[`sdy.propagation_barrier`](sdy_dialect.md#sdypropagation_barrier-sdypropagationbarrierop)
acts as an identity op at runtime while restricting the direction in which
sharding propagation can flow across it:

*   `FORWARD`: shardings propagate only from the operand to the result.
*   `BACKWARD`: shardings propagate only from the result to the operand.
*   `NONE`: no sharding propagates across the barrier in either direction.
*   `BOTH` is invalid because such a barrier would be a no-op.

```mlir
sdy.mesh @mesh_xy = <["x"=2, "y"=2]>

func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"x"}, {}]>})
    -> tensor<8x8xf32> {
  %0 = sdy.propagation_barrier %arg0 allowed_direction=FORWARD : tensor<8x8xf32>
  %1 = stablehlo.negate %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}
```

### Named Computation

[`sdy.named_computation`](sdy_dialect.md#sdynamed_computation-sdynamedcomputationop)
groups a block of operations under a name with optional `in_shardings` and
`out_shardings`. It is `IsolatedFromAbove`, preserves operand and result types
across its region boundary, and lets propagation flow through the region as if
inlined (while optionally constraining the boundary shardings). Note that
`sdy-propagation-pipeline` also propagates through standard `func.call` ops
natively without requiring conversion to `sdy.named_computation`.

```mlir
sdy.mesh @mesh_xy = <["x"=2, "y"=2]>

func.func @main(%arg0: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %0 = sdy.named_computation<"block">(%arg0)
      in_shardings=[<@mesh_xy, [{"x"}, {?}]>]
      out_shardings=[<@mesh_xy, [{"x"}, {?}]>]
      (%arg1: tensor<8x16xf32>) {
    %1 = stablehlo.tanh %arg1 : tensor<8x16xf32>
    sdy.return %1 : tensor<8x16xf32>
  } : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
```

### Custom Sharding Rules

Operations whose sharding behavior is not built into Shardy's default rule
registry (most commonly `stablehlo.custom_call`) can carry an explicit
`sdy.sharding_rule` attribute marked `, custom` (`is_custom_rule = true`).
Custom rules describe factor mappings across operands and results, and are
preserved by `-sdy-drop-sharding-rules`. See [Propagation](propagation.md) and
[`#sdy.op_sharding_rule`](sdy_dialect.md#opshardingruleattr) for full rule
syntax and factor types.

```mlir
func.func @main(%arg0: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %0 = stablehlo.custom_call @my_elementwise(%arg0)
      {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=16}, custom>}
      : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
```

### Explicit Reshards, Collectives, and Unreduced Axes

*   [`sdy.reshard`](sdy_dialect.md#sdyreshard-sdyreshardop) explicitly reshards
    a tensor to a target sharding without propagating shardings across the
    reshard boundary in the same way a `sdy.sharding_constraint` does (export
    lowers `sdy.sharding_constraint` to `sdy.reshard` before collective
    lowering).
*   SDY also defines explicit collective operations (`sdy.all_gather`,
    `sdy.all_slice`, `sdy.all_to_all`, `sdy.collective_permute`,
    `sdy.all_reduce`, and `sdy.reduce_scatter`) for global-shape collective
    representation prior to local lowering.
*   Tensors with deferred partial reductions can carry `unreduced` axes (for
    example `unreduced={"y"}`, `unreduced=max{"y"}`, or `unreduced=min{"y"}`).
    Sharded or replicated axes can be moved to `unreduced` via
    `sdy.sharded_to_unreduced` and `sdy.replicated_to_unreduced`, and
    `unreduced` axes can be reduced explicitly via `sdy.all_reduce` or
    `sdy.reduce_scatter`.

```mlir
sdy.mesh @mesh_xy = <["x"=2, "y"=2]>

func.func @main(
    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"x"}, {}], unreduced={"y"}>})
    -> tensor<8x8xf32> {
  %0 = sdy.all_reduce {"y"} %arg0 out_sharding=<@mesh_xy, [{"x"}, {}]> : tensor<8x8xf32>
  %1 = sdy.reshard %0 <@mesh_xy, [{}, {"y"}]> : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}
```

### Manual Computation

Users sometimes want explicit control over how part of a computation is
partitioned and which collectives are issued (for example, implementing a custom
collective matmul in the frontend).
[`sdy.manual_computation`](sdy_dialect.md#sdymanual_computation-sdymanualcomputationop)
provides an escape hatch for this.

`sdy.manual_computation` has a single region for the manual sub-computation.
Users specify `in_shardings`, `out_shardings`, and a subset (possibly all) of
mesh axes in `manual_axes`. Inside the region, tensors are local (manually
partitioned) along `manual_axes` and global (still open to propagation) along
the remaining **free axes**:

```mlir
sdy.mesh @mesh_dm = <["data"=2, "model"=2]>

func.func @main(%arg0: tensor<16x32xf32>) -> tensor<16x32xf32> {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_dm, [{"data"}, {"model", ?}]>]
      out_shardings=[<@mesh_dm, [{"data"}, {?}]>]
      manual_axes={"data"}
      (%arg1: tensor<8x32xf32>) {
    %1 = stablehlo.tanh %arg1 : tensor<8x32xf32>
    sdy.return %1 : tensor<8x32xf32>
  } : (tensor<16x32xf32>) -> tensor<16x32xf32>
  return %0 : tensor<16x32xf32>
}
```

**Note**: The tensor types of the region arguments and `sdy.return` operands are
the **local shapes** with respect to `manual_axes` (the per-device shape when
all free axes are replicated). If a global dimension of size `d` is sharded
along manual axes of total size `M`, the corresponding local dimension inside
the body must have size `d / M`.

#### Invariants

1.  **Common mesh**: When `manual_axes` is non-empty, all `in_shardings` and
    `out_shardings` must refer to the same mesh (named or inlined) or an empty
    mesh `<[]>`.
2.  **Valid `manual_axes`**: `manual_axes` may contain full axes or sub-axes
    from that mesh, with no duplicates, overlaps, or mergeable consecutive
    sub-axes. During import, `-sdy-manual-axes-cleanup` sorts `manual_axes`
    with respect to the mesh and ensures every manual axis is explicitly used
    (sharded, replicated, or unreduced) in every in/out sharding.
3.  **Coexistence and ordering**: Every axis in `in_shardings` and
    `out_shardings` must coexist with `manual_axes` (no partial sub-axis overlap
    that mixes manual and free portions), and every manual axis in a dimension
    sharding must appear major to (before) any free axis (for example,
    `{"model", "data"}` is invalid when `manual_axes={"data"}`).
4.  **Exact divisibility and local shapes**: Manual axes cannot introduce
    padding. Each static global dimension size must be evenly divisible by the
    product of manual axes sharding that dimension, and the corresponding local
    dimension inside the region must equal `global_dim / manual_axes_size`.
    Unranked tensors are not allowed (non-shaped types skip shape checks).
5.  **Isolation and body shardings**: `sdy.manual_computation` is
    `IsolatedFromAbove`, and sharding attributes on operations inside its body
    cannot reference axes (or overlapping sub-axes) already bound by an
    enclosing `sdy.manual_computation`.

#### Nesting manual computations

You can nest `sdy.manual_computation` operations inside one another as long as
their `manual_axes` sets do not overlap.

## Programmatic APIs

In addition to MLIR text and passes, Shardy provides:

*   **C++ API**: Dialect types, attributes, ops, and pipeline builders under
    `shardy/dialect/sdy/ir/` and `shardy/dialect/sdy/transforms/`.
*   **C API**: MLIR C bindings for registering and constructing SDY (and MPMD)
    attributes and dialect handles under
    [`shardy/integrations/c/`](https://github.com/openxla/shardy/tree/main/shardy/integrations/c).
*   **Python API**: MLIR Python IR bindings under
    [`shardy/integrations/python/ir/`](https://github.com/openxla/shardy/tree/main/shardy/integrations/python/ir).
