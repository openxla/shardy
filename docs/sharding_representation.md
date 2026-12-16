# Sharding Representation

## Background

The purpose of the sharding representation is to specify how a tensor is sharded
with respect to a set of available devices.

Sharding representation can either be:

*   Manually specified by the user as sharding constraints on inputs, outputs,
    or intermediates.
*   Transformed per operation in the process of sharding propagation.

## Overview

### Basic structure

A logical mesh is a multi-dimensional view of devices, defined by a list of axis
names and sizes (and optionally a custom ordering of logical device IDs).

The sharding representation is bound to a specific logical mesh, either by
symbol name (`@mesh_name`) or as an inlined mesh (`mesh<...>`), and can only
reference axis names from that mesh. The sharding of a tensor specifies along
which axes each dimension of the tensor is sharded, ordered from major to minor.
Any axis that does not shard a dimension is replicated unless marked as
[unreduced](#unreduced-axes).

Let's explore the sharding representation with a simple rank 2 tensor and 4
devices.

We first reshape the 4 devices `[0, 1, 2, 3]` into a 2D array `[[0, 1], [2,
3]]` to create a mesh with 2 axes:

```mlir
sdy.mesh @mesh_dm = <["d"=2, "m"=2]>
```

Where `"d"` represents the rows of the 2D matrix, while `"m"` represents the
columns.

We can then shard the following rank 2 tensor `[[a, b], [c, d]]` as follows:

![Sharding representation of a rank 2 tensor](images/sharding_representation.png)

### Other key components

*   [**Open/Closed dimensions**](#openclosed-dimensions) - dimensions can either
    be open (available for propagation to shard further on unused axes) or
    closed (fixed so propagation cannot add more axes).
*   [**Explicitly replicated axes**](#explicitly-replicated-axes) - axes that
    do not shard a dimension and are not unreduced are implicitly replicated,
    but a sharding can mark axes as explicitly replicated so propagation cannot
    use them to shard a dimension later.
*   [**Unreduced axes**](#unreduced-axes) - axes along which a tensor holds
    partial values that still need to be reduced (for example, `sum`, `max`, or
    `min`) before reading the full tensor value.
*   [**Axis splitting and sub-axes**](#axis-splitting-and-sub-axes) - a (full)
    mesh axis can be split into multiple sub-axes that can individually shard a
    dimension, be explicitly replicated, or be unreduced.
*   [**Multiple, inlined, and single-device meshes**](#multiple-inlined-and-single-device-meshes) -
    different shardings can bind to different logical meshes (named or inlined),
    including empty placeholder meshes and single-device meshes.
*   [**Priorities**](#priorities) - to partition a program incrementally,
    priorities can be attached to dimension shardings to control the order in
    which per-dimension sharding constraints propagate across the module.
*   [**Dimension sharding divisibility**](#dimension-sharding-divisibility) - a
    dimension can be sharded on axes whose product of sizes does not divide the
    dimension size.

## Detailed Design

We expand the basic structure and each key component in this section.

### Basic structure

The dimension shardings specify, for each dimension of the tensor, which axes
(or [sub-axes](#axis-splitting-and-sub-axes)) shard it from major to minor. All
other axes that neither shard a dimension nor appear in
[unreduced axes](#unreduced-axes) are implicitly replicated (or
[explicitly replicated](#explicitly-replicated-axes)).

We will start with a simple example and extend it as we describe additional
features.

```mlir
sdy.mesh @mesh_xyz = <["x"=2, "y"=4, "z"=2]>

// The 1st tensor dimension is sharded along axis "x" and the 2nd tensor
// dimension is sharded along axis "z" then further along axis "y".
// The local shape of this tensor (the shape on a single device) is
// tensor<2x1xf32>.
#sdy.sharding<@mesh_xyz, [{"x"}, {"z", "y"}]> : tensor<4x8xf32>
```

#### Invariants

*   For a ranked tensor with a non-single-device mesh, the number of dimension
    shardings must match the rank of the tensor. (Unranked tensors cannot have
    a sharding. Non-shaped types, as well as single-device shardings, must have
    rank 0 `[]` with no replicated or unreduced axes.)
*   All axis names must exist in the referenced mesh.
*   Each axis or sub-axis can appear at most once in the sharding
    representation across dimension shardings,
    [explicitly replicated axes](#explicitly-replicated-axes), and
    [unreduced axes](#unreduced-axes).

### Open/closed dimensions

Each dimension of a tensor can either be open or closed.

#### Open

An open dimension is open for propagation to further shard it along additional
axes, i.e., the specified dimension sharding does not have to be the final
sharding of that dimension. This is similar (but not identical) to GSPMD's
`unspecified_dims`.

If a dimension is open, we add a `?` following the axes that the dimension is
already sharded on (see example below).

Note that no sharding attribute on a tensor is equivalent to a fully open tensor
sharding.

#### Closed

A closed dimension is one that is not available for propagation to add further
sharding to, i.e., the specified dimension sharding is the final sharding of
that dimension and cannot be changed. A common use case is `jax.jit`, where
user-specified `in_shardings` are fixed.

We can extend the example from above to have a closed dimension and an open
dimension.

```mlir
sdy.mesh @mesh_xyz = <["x"=2, "y"=4, "z"=2]>

// The 1st dimension is closed, so {"x"} remains its final sharding.
// The 2nd dimension is open, so propagation can shard it further (e.g. by "y").
#sdy.sharding<@mesh_xyz, [{"x"}, {"z", ?}]> : tensor<4x8xf32>
```

### Explicitly replicated axes

An explicit set of axes along which a tensor is replicated. While a tensor not
sharded (or unreduced) on an axis is implicitly replicated on it (like
[`jax.sharding.PartitionSpec`](https://docs.jax.dev/en/latest/jax.sharding.html#jax.sharding.PartitionSpec)),
marking an axis as explicitly replicated prevents propagation from using that
axis to further shard an open dimension. With implicit replication, a tensor
*can* be further partitioned. With explicit replication, propagation cannot
partition the tensor along that axis.

The order of replicated axes has no effect on how data is stored. For
consistency, replicated axes must be sorted in the order they appear in the
mesh. For example, if the mesh is:

```mlir
sdy.mesh @mesh_cab = <["c"=2, "a"=2, "b"=2]>
```

and axes `"a"` and `"c"` are explicitly replicated, they must be ordered as:

```mlir
replicated={"c", "a"}
```

Extending our example with an explicitly replicated axis:

```mlir
sdy.mesh @mesh_xyz = <["x"=2, "y"=4, "z"=2]>

// Because "y" is explicitly replicated, it cannot be used to shard the open
// 2nd dimension. However, "z" is implicitly replicated and can still be used
// to shard open dimensions. The local shape here is tensor<2x8xf32>.
#sdy.sharding<@mesh_xyz, [{"x"}, {?}], replicated={"y"}> : tensor<4x8xf32>
```

### Unreduced axes

An explicit set of axes along which a tensor holds **partial** (unreduced)
values, along with the reduction operation (`sum`, `max`, or `min`) needed to
combine those partial values across devices. For example, when contracting a
sharded dimension in a matrix multiplication, each device can compute a local
partial sum and mark the contracted axis as unreduced instead of issuing an
immediate all-reduce, allowing downstream operations to fuse or defer the
reduction.

Like `replicated`, `unreduced` axes must be sorted with respect to the mesh,
cannot overlap with any axis in `dim_shardings` or `replicated`, and cannot be
used on single-device or non-shaped shardings. The default reduction operation
is `sum` (omitted when printing); `max` and `min` are printed after `=`:

```mlir
sdy.mesh @mesh_xyz = <["x"=2, "y"=4, "z"=2]>

// Partial sum along "y" (default reduction op is sum).
#sdy.sharding<@mesh_xyz, [{"x"}, {}], unreduced={"y"}> : tensor<4x8xf32>

// Partial max along "y" and "z".
#sdy.sharding<@mesh_xyz, [{"x"}, {}], unreduced=max{"y", "z"}> : tensor<4x8xf32>
```

### Axis splitting and sub-axes

A logical mesh of `n` axes is created by reshaping a 1-dimensional array of
devices into an n-dimensional array, where each dimension forms an axis with a
user-defined name.

The compiler can split an axis of size `k` further into `m` sub-axes by
reshaping the mesh from `[..., k, ...]` into `[..., k1, ..., km, ...]`.

#### Motivation

Consider the following example:

```mlir
sdy.mesh @mesh_x = <["x"=4]>

func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh_x, [{"x"}]>})
    -> tensor<2x4xf32> {
  %0 = stablehlo.reshape %arg0 : (tensor<8xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
```

To shard the result of the reshape without communication (keeping data where it
is), we cannot place the full size-4 axis `"x"` on the size-2 first dimension.
Instead, Shardy splits `"x"` into two size-2 sub-axes (`"x":(1)2` and
`"x":(2)2`) and shards the first dimension on `"x":(1)2` and the second
dimension on `"x":(2)2`.

**Note**: User-specified shardings from frontends such as JAX typically
reference full axes; users can split an axis explicitly by defining smaller
axes in their mesh.

#### Function input/output shardings

During propagation, an input or output of a function may become sharded along a
sub-axis. Some frontends cannot represent sub-axes directly in their public
sharding types (for example,
[`jax.sharding.NamedSharding`](https://docs.jax.dev/en/latest/jax.sharding.html#jax.sharding.NamedSharding)).

By default, `sdy-export-pipeline` runs
`-sdy-update-non-divisible-input-output-shardings` and
`-sdy-remove-sub-axes-in-input-output-shardings`
(`update-non-divisible-input-output-shardings=true`), which trim non-divisible
shardings and remove sub-axes from open dimension shardings on function inputs
and outputs (closed dimension shardings keep their sub-axes). Neither pass
inserts reshards itself; downstream partitioning or explicit-reshard insertion
adds reshards as needed. Callers whose runtime or frontend supports sub-axes on
function boundaries can disable these passes by setting
`update-non-divisible-input-output-shardings=false`.

#### Representation

Just as we reference full axes from the mesh by name, we reference a sub-axis
by its size and the product of all sub-axis sizes (of the same full axis) to
its left (major to it).

To extract a sub-axis of size `k` from a full axis `"x"` of size `n`, we
effectively reshape size `n` into `[m, k, n/(m*k)]` and select the middle
dimension. We write this sub-axis as `"x":(m)k`:

*   `m >= 1` is the ***pre-size***: the product of all sub-axis sizes major to
    this sub-axis (`1` if none).
*   `k > 1` is the ***size*** of this sub-axis, with `k < n` (if `k == n`, use
    the full axis `"x"` instead).
*   `m * k` must divide `n`, so the ***post-size*** `n / (m * k)` is a positive
    integer (`1` if there are no sub-axes minor to this one).

The number of other sub-axes does not affect the notation `"x":(m)k`, and
unused sub-axes do not need to be listed.

Returning to the [Motivation](#motivation) example, the result sharding is:

```mlir
sdy.mesh @mesh_x = <["x"=4]>

func.func @main(%arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh_x, [{"x"}]>})
    -> tensor<2x4xf32> {
  %0 = stablehlo.reshape %arg0
      {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x, [{"x":(1)2}, {"x":(2)2}]>]>}
      : (tensor<8xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
```

Here is another example where only one sub-axis of `"y"` is used:

```mlir
sdy.mesh @mesh_xyz = <["x"=2, "y"=8, "z"=2]>

// Axis "y" is effectively split into "y":(1)2, "y":(2)2, "y":(4)2, but only
// "y":(2)2 shards the 2nd dimension. The local shape is tensor<2x4xf32>.
#sdy.sharding<@mesh_xyz, [{"x"}, {"y":(2)2}]> : tensor<4x8xf32>
```

Similarly, the following two shardings are semantically equivalent (thinking of
`@mesh_xy` as splitting `@mesh_full`):

```mlir
sdy.mesh @mesh_full = <["devices"=8]>
sdy.mesh @mesh_xy = <["x"=4, "y"=2]>

#sdy.sharding<@mesh_xy, [{"x"}, {"y"}]> : tensor<4x4xf32>
#sdy.sharding<@mesh_full, [{"devices":(1)4}, {"devices":(4)2}]> : tensor<4x4xf32>
```

#### Explicitly replicated and unreduced sub-axes

Sub-axes can also appear in `replicated` or `unreduced`. When a dimension is
sharded on one sub-axis of `"y"`, the remaining sub-axes of `"y"` are
implicitly replicated and can be marked explicitly replicated (or unreduced)
independently:

```mlir
sdy.mesh @mesh_xyz = <["x"=2, "y"=8, "z"=2]>

// Sub-axis "y":(1)2 is explicitly replicated and "y":(4)2 is implicitly replicated.
#sdy.sharding<@mesh_xyz, [{"x"}, {"y":(2)2}], replicated={"y":(1)2}> : tensor<4x8xf32>
```

Within `replicated` or `unreduced`, sub-axes of the same full axis must be
sorted in increasing order of `pre-size`:

```mlir
// Unsorted -> canonical sorted order
replicated={"y":(4)2, "x", "y":(1)2}  // invalid
replicated={"x", "y":(1)2, "y":(4)2}  // valid
```

#### Invariants

*   For any sub-axis `"x":(m)k` of an axis `"x"` of size `n`: `m >= 1`,
    `1 < k < n`, and `m * k` must divide `n`.
*   Sub-axes (and full axes) referenced anywhere in a tensor sharding must not
    overlap. For example, `"x":(1)4` and `"x":(2)4` overlap, and `"x"` cannot
    appear alongside any sub-axis of `"x"`.
*   Consecutive mergeable sub-axes must be merged. Specifically, if two adjacent
    entries in a dimension sharding, in `replicated`, or in `unreduced` are
    major-to-minor consecutive sub-axes of the same axis (such as `"x":(1)2`
    followed immediately by `"x":(2)4`), they must be combined into `"x":(1)8`
    (or the full axis `"x"` if `m == 1` and the combined size equals `n`).
    (Reversed order in a dimension sharding, such as `{"x":(2)4, "x":(1)2}`, is
    valid because those sub-axes are not mergeable in that order.)

### Multiple, inlined, and single-device meshes

A logical mesh is a multi-dimensional view of devices. Some programs need
multiple views of the devices, either with different axis names and shapes or
with a custom logical device ordering (`device_ids`).

#### Named meshes and custom `device_ids`

A module can define multiple `sdy.mesh` symbols at the top level. By default,
the logical device IDs are `[0, 1, ..., product(axes) - 1]` in row-major order
and `device_ids` is omitted. When a mesh uses a non-iota permutation of those
device IDs, specify `device_ids` explicitly:

```mlir
// Two meshes over the same 8 devices with default iota order [0..7].
// Here <@mesh_0, "b"> and <@mesh_1, "z"> correspond to the same device slices.
sdy.mesh @mesh_0 = <["a"=4, "b"=2]>
sdy.mesh @mesh_1 = <["x"=2, "y"=2, "z"=2]>

// A mesh with a custom (non-iota) logical device ordering.
sdy.mesh @mesh_custom = <["a"=2, "b"=2], device_ids=[0, 2, 1, 3]>
```

When `axes` is non-empty and `device_ids` is specified, `device_ids` must be a
non-sorted permutation of `0..product(axes) - 1` (if the order is already iota,
`device_ids` must be omitted). See the
[JAX sharded computation guide](https://docs.jax.dev/en/latest/sharded-computation.html)
for how meshes map to physical devices.

Each tensor sharding is bound to one mesh and only references axes from that
mesh. When a tensor sharded on one mesh flows into an operation sharded on a
different mesh, an explicit reshard bridges the two meshes.

**Note**: Sharding propagation does not currently propagate shardings across
distinct meshes with different axis structures or `device_ids`.

#### Inlined meshes

Instead of referencing a top-level `sdy.mesh` symbol, a sharding can inline the
mesh directly with `mesh<...>`:

```mlir
#sdy.sharding<mesh<["x"=2, "y"=4]>, [{"x"}, {"y"}]> : tensor<4x8xf32>
```

By default, `sdy-import-pipeline` lifts inlined meshes into top-level
`sdy.mesh` symbols (`-sdy-lift-inlined-meshes`), and `sdy-export-pipeline`
inlines them back into shardings (`inline-meshes=true` via `-sdy-inline-meshes`)
so each sharding attribute is self-contained.

#### Empty and single-device meshes

`MeshAttr` supports two special forms with an empty axis list `[]`:

*   **Empty mesh** (`<[]>`): Represents a placeholder mesh with no axes (for
    example, for maximally replicated shardings before a mesh is bound).
*   **Single-device mesh** (`<[], device_ids=[id]>`): Pins a tensor or
    operation to a single logical device `id` (non-negative integer). A
    single-device sharding must always have rank 0 (`[]`) and no `replicated`
    or `unreduced` axes, regardless of the tensor's rank:

```mlir
sdy.mesh @maximal_mesh = <[], device_ids=[0]>

// Valid even for a rank-2 tensor because @maximal_mesh is a single-device mesh.
#sdy.sharding<@maximal_mesh, []> : tensor<4x8xf32>
```

### Priorities

Priorities let users control the order in which sharding constraints propagate,
enabling incremental partitioning of a program.

Priorities are non-negative integers attached to individual dimension shardings
(`replicated` and `unreduced` axes do not have priorities). For example:

```mlir
sdy.mesh @mesh_wxyz = <["w"=6, "x"=2, "y"=4, "z"=2]>

//                                        |-> "y" has default priority p0
#sdy.sharding<@mesh_wxyz, [{"x"}p1, {"y"}, {"z", ?}p2]> : tensor<4x8x16xf32>
```

Priorities give users fine-grained control over propagation: for example,
propagating data parallelism first, then
[Megatron](https://arxiv.org/abs/1909.08053) tensor parallelism, and finally
[ZeRO](https://arxiv.org/abs/1910.02054) sharding. This makes partitioning
behavior predictable and easier to debug stage by stage.

Each dimension sharding has priority `0` by default. All shardings with
priority `< i` propagate across the entire module before shardings with
priority `i`.

Even if a sharding has an open dimension with a lower priority (such as
`{"z", ?}p2`), a higher-priority sharding will not overwrite `"z"`. That open
dimension can still be sharded further along available axes after higher
priorities finish propagating.

In other words, priorities control **when** distinct groups of dimension
shardings propagate and how conflicts on intermediate, unannotated tensors are
resolved; they do not override existing explicit dimension shardings.

#### Invariants

*   Priorities must be non-negative integers starting at `0` (highest priority)
    without leading zeros (gaps are allowed, e.g., `p0` and `p2` without `p1`).
*   An empty closed dimension sharding (`{}`) cannot have a priority, because
    it has no axes to propagate and cannot accept new ones.

### Dimension sharding divisibility

A dimension of size `d` can be sharded along axes whose product of sizes is
`n`, even when `d` is not divisible by `n`:

```mlir
sdy.mesh @mesh_xyz = <["x"=8, "y"=2, "z"=3]>

#sdy.sharding<@mesh_xyz, [{"x"}, {"y"}, {"z"}]> : tensor<7x3x8xf32>
```

During export and partitioning,
`-sdy-update-non-divisible-input-output-shardings` trims non-divisible shardings
on function inputs and outputs by default, and `-sdy-pad-for-divisibility` pads
and slices non-divisible intermediate tensors (see
[SDY export passes](sdy_export_passes.md)).

## Grammar

Each named logical mesh is defined as follows:

```
mesh_op ::= 'sdy.mesh' '@' mesh_name '=' mesh_attr

mesh_attr ::=
  '<[' (mesh_axis (',' mesh_axis)*)? ']' (',' 'device_ids' '=' '[' int (',' int)* ']')? '>'

mesh_axis ::= axis_name '=' axis_size
axis_name ::= string
axis_size ::= int
```

A tensor sharding attribute has the following structure:

```
tensor_sharding ::=
  '#sdy.sharding<' mesh_or_ref ',' dim_shardings
    (',' 'replicated' '=' axis_ref_set)?
    (',' 'unreduced' ('=' reduction_op?)? axis_ref_set)?
  '>'

mesh_or_ref ::= '@' mesh_name | 'mesh' mesh_attr

dim_shardings ::= '[' (dim_sharding (',' dim_sharding)*)? ']'

dim_sharding ::=
  '{' (axis_ref (',' axis_ref)*)? '}' ('p' int)? |              // closed dimension
  '{' (axis_ref (',' axis_ref)* ',')? '?' '}' ('p' int)?        // open dimension

axis_ref_set ::= '{' (axis_ref (',' axis_ref)*)? '}'

reduction_op ::= 'sum' | 'max' | 'min'  // 'sum' is the default and omitted when printing

axis_ref ::=
  axis_name |                                                   // full axis
  axis_name ':(' pre_size ')' size                              // sub-axis

pre_size ::= int
size ::= int
```
