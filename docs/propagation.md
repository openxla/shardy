# Propagation

## Overview

Sharding propagation uses user-specified shardings to infer the unspecified
shardings of tensors (or specific dimensions of tensors). It traverses the data
flow (use-def chains) of the computation graph in both directions until a fixed
point is reached, meaning no sharding can change further without undoing
previous sharding decisions.

Propagation can be decomposed into steps. Each step inspects a specific
operation and propagates shardings between its tensors (operands and results)
based on the characteristics of that operation. For example, on a matrix
multiplication, propagation aligns the non-contracting dimensions of the left-
or right-hand side with the corresponding result dimension, and aligns the
contracting dimensions of both operands.

The relationship between dimensions across an operation's inputs and outputs is
abstracted as a per-op [sharding rule](#operation-sharding-rule).

Without conflict resolution, a propagation step propagates only the longest
compatible major sharding axes shared across tensors, stopping at conflicts.

## Detailed Design

### Conflict resolution hierarchy

Shardy composes multiple conflict resolution strategies in a hierarchy:

1.  **User-defined priorities**. As described in
    [Sharding Representation](sharding_representation.md), priorities can be
    attached to dimension shardings for incremental partitioning (for example,
    data parallelism, then Megatron tensor parallelism, then ZeRO sharding).
    Propagation runs in iterations: at iteration `i`, it propagates all
    dimension shardings with priority `<= i` while ignoring lower-priority
    (`> i`) shardings. Lower-priority explicit shardings are preserved and
    cannot be overwritten during earlier iterations.
2.  **Operation-based priorities**. Within each user priority, Shardy runs
    propagation across a 5-stage operation schedule (`opPropagationSchedule`):
    1.  Pass-through operations (elementwise ops, `reshape`, `transpose`,
        memory-annotation custom calls, data-flow edges, and forward
        `dynamic_slice`/`dynamic_update_slice`) whose non-scalar operands each
        have a single use.
    2.  The same pass-through operations when operands have multiple uses.
    3.  Pass-through factors of all operations (such as batch and
        non-contracting dimensions of `dot` and `reduce`) and backward
        `broadcast_in_dim`, excluding non-pass-through factors and forward
        `broadcast_in_dim`.
    4.  All operations and factors except forward `broadcast_in_dim`.
    5.  All operations and factors, including forward `broadcast_in_dim`.
3.  **Aggressive propagation**. Resolves conflicts between competing operand or
    result shardings on a factor using configurable strategies
    (`-propagation-strategy`: `basic`, `aggressive`, or
    `basic-then-aggressive`). Aggressive conflict resolution can shard more
    tensors (reducing memory footprint) at the cost of potential communication.
4.  **Basic propagation**. The lowest layer in the hierarchy, which performs no
    conflict resolution and only propagates axes that are compatible across all
    operands and results.

![Propagation hierarchy, showing 4 stacks, from bottom to top, with the
following labels: Basic Propagation, Aggressive Propagation, Operation Priority
Propagation, User Priority Propagation.](images/propagation.png)

This hierarchy acts like nested loops: for each user priority, Shardy runs a
full op-priority schedule, and each stage runs the configured factor propagation
strategy (`aggressive` by default, or `basic` / `basic-then-aggressive` via
`-propagation-strategy`) to a fixed point.

### Operation sharding rule

The sharding rule abstracts an operation's dimension relationships so that the
propagation algorithm can operate uniformly without inspecting op-specific
attributes. During propagation, Shardy obtains an
[`OpShardingRuleAttr`](sdy_dialect.md#opshardingruleattr) for each operation via
`createOpShardingRule(Operation*)` / `getOrCreateShardingRule(Operation*)` (or
from [`ShardingRuleOpInterface`](sdy_op_interfaces.md#shardingruleopinterface-sdy_shardingruleopinterface)
and custom `sdy.sharding_rule` attributes):

```c++
OpShardingRuleAttr createOpShardingRule(Operation* op, ...);
OpShardingRuleAttr getOrCreateShardingRule(Operation* op, ...);
```

This lets Shardy implement propagation once against `OpShardingRuleAttr` instead
of duplicating logic across every operation.

Returning to matrix multiplication, the relationship between dimensions looks
like einsum notation:

```text
(i, k), (k, j) -> (i, j)
```

In MLIR, this rule is represented as an `#sdy.op_sharding_rule` attribute
(attached to the op as `sdy.sharding_rule`), including factor sizes and factor
types:

```mlir
#sdy.op_sharding_rule<([i, k], [k, j])->([i, j]) {i=8, j=16, k=32} reduction={k}>
```

#### Factor types

Each factor in an `OpShardingRuleAttr` belongs to one of four mutually
exclusive categories, plus an optional propagation block flag:

*   **Pass-through** (default): sharding the factor along an axis partitions
    the operation cleanly without cross-device communication (for example,
    elementwise dimensions or batch and non-contracting dimensions of `dot`).
*   **Reduction** (`reduction={...}`): contracted or reduced input-only factors
    (cannot appear in result mappings), such as `k` in `dot` or reduced axes of
    `reduce`.
*   **Need replication** (`need_replication={...}`): factors that must be
    replicated to avoid communication or because the operation requires full
    data along that factor.
*   **Permutation** (`permutation={...}`): factors whose elements are reordered,
    shifted, or windowed across devices (such as `pad`, `slice`, `reverse`,
    `concatenate`, `convolution` spatial windows, `reduce_window`, and
    `select_and_scatter`), resolved via halo exchanges or collective permutes
    during partitioning.
*   **Blocked propagation** (`blocked_propagation={...}`): orthogonal flag
    preventing propagation along the listed factors regardless of category.

Rules supplied explicitly by users or frontends (for example on
`stablehlo.custom_call`) also carry `, custom` (`is_custom_rule = true`).

**How propagation uses this mapping:** If a dimension of an operand or result
is sharded along an axis, propagation projects that sharding onto the
dimension's factors and propagates compatible axes to all other operands and
results that contain those same factors. Tensors that do not contain a given
factor are not forced to add that axis to `replicated`; axes unused by a
tensor's dimension shardings remain implicitly replicated unless explicitly
constrained.

### Compound factors: extending the rule for reshapes

In many ops (such as `dot`), each dimension maps to a single factor. Reshapes
require mapping a single dimension to multiple factors.

Consider a reshape that merges two dimensions into one:

```mlir
%out = stablehlo.reshape %in : (tensor<2x4x32xf32>) -> tensor<8x32xf32>
```

Starting with factors for the input:

```text
(i, j, k) : i=2, j=4, k=32
```

Dimension 0 of the output maps to the compound factor `ij`:

```text
([i, j, k])->([ij, k]) {i=2, j=4, k=32}
```

Similarly, a reshape that splits a dimension uses the reverse mapping:

```mlir
%out = stablehlo.reshape %in : (tensor<8x32xf32>) -> tensor<2x4x32xf32>
// #sdy.op_sharding_rule<([ij, k])->([i, j, k]) {i=2, j=4, k=32}>
```

Compound factors also handle reshapes where no single dimension equals one of
the factors:

```mlir
%out = stablehlo.reshape %in : (tensor<8x4xf32>) -> tensor<2x16xf32>
// #sdy.op_sharding_rule<([ij, k])->([i, jk]) {i=2, j=4, k=4}>
```

This is why `OpShardingRuleAttr` stores explicit factor sizes: they cannot
always be deduced from tensor dimensions alone.

### Core Propagation Algorithm

#### Propagate shardings along factors

Shardy uses a three-level hierarchy of tensors, dimensions, and factors. A
factor is a sub-dimension used internally during propagation; each dimension
maps to one or more factors via `OpShardingRuleAttr`.

![Schema showing the Shardy propagation algorithm.](images/propagation_algorithm.png)

**Shardy propagates sharding axes along factors instead of dimensions** in three
steps:

1.  Project `DimensionShardingAttr` to `FactorSharding`.
2.  Propagate sharding axes in the space of `FactorSharding`.
3.  Project the updated `FactorSharding` back to `DimensionShardingAttr`.

![Schema showing sharding propagation across FactorSharding and DimSharding.](images/projected_sharding.png)

#### Visualization of Sharding Propagation Along Factors

We can visualize a propagation step for an operation as a table:

|     | F0  | F1  | F2  | Explicitly replicated axes |
| :-- | :-- | :-- | :-- | :------------------------- |
| T0  |     |     |     |                            |
| T1  |     |     |     |                            |
| T2  |     |     |     |                            |

*   Each column represents a factor (`F0` is factor 0). Sharding axes propagate
    along columns.
*   Each row represents a tensor (`T0` is tensor 0) among the op's operands and
    results. Axes within a row cannot overlap: an axis (or sub-axis) cannot
    shard a tensor more than once, and an explicitly replicated axis cannot be
    used to shard any factor in that row.

A factor may be absent from some tensors. For `C = dot(A, B)`, cells marked `N`
indicate that the factor does not appear in that tensor (for example, `F2`
appears in `T1` and `T2`, not in `T0`):

| `C = dot(A, B)` | F0 Batching dim | F1 Non-contracting dim | F2 Non-contracting dim | F3 Contracting dim | Explicitly replicated axes |
| :-------------- | :-------------- | :--------------------- | :--------------------- | :----------------- | :------------------------- |
| T0 = A          |                 |                        | N                      |                    |                            |
| T1 = B          |                 | N                      |                        |                    |                            |
| T2 = C          |                 |                        |                        | N                  |                            |

#### Collect and propagate sharding axes

Consider the following factor table:

|     | F0       | F1       | F2  | Explicitly replicated axes |
| :-- | :------- | :------- | :-- | :------------------------- |
| T0  | "a"      |          | "f" |                            |
| T1  | "a", "b" | "c", "d" | "g" |                            |
| T2  |          | "c", "e" |     |                            |

**Step 1.** Find the longest compatible major sharding axes along each factor:
`["a", "b"]` along `F0`, `["c"]` along `F1`, and nothing along `F2` (conflict
between `"f"` and `"g"`).

**Step 2.** Expand each tensor's factor shardings:

|     | F0           | F1       | F2  | Explicitly replicated axes |
| :-- | :----------- | :------- | :-- | :------------------------- |
| T0  | "a", **"b"** | **"c"**  | "f" |                            |
| T1  | "a", "b"     | "c", "d" | "g" |                            |
| T2  | **"a", "b"** | "c", "e" |     |                            |

### Additional propagation features

*   **Conservative propagation** (`-conservative-propagation` /
    `PropagationOptions::conservativePropagation`): restricts propagation to
    avoid splitting axes into sub-axes or creating non-divisible (padded)
    dimension shardings.
*   **Sharding groups** (`sdy.sharding_group`): enforces that all tensors
    sharing a `group_id` receive the same sharding throughout propagation.
*   **Propagation barriers** (`sdy.propagation_barrier`): restricts sharding
    flow to `FORWARD`, `BACKWARD`, or `NONE` across a value.
*   **Unreduced axes**: tensors with `unreduced` axes preserve their partial
    reduction state during propagation without conflicting axes being assigned
    to their dimensions.
*   **Debugging propagation**: `-debug-sharding-origins` attaches
    `sdy.sharding_origins` attributes recording which user constraint originated
    each axis, `-debug-propagation-edge-sharding` attaches
    `sdy.propagation_edges` recording the step-by-step propagation graph, and
    `PropagationOptions::dumpDirectory` dumps intermediate MLIR modules at key
    pipeline boundaries. See [SDY propagation passes](sdy_propagation_passes.md).

### Data flow ops

Some operations (especially control-flow and region-based ops) cannot be
expressed cleanly with an `OpShardingRuleAttr`. Shardy handles these as
*data flow* ops.

A data flow edge of an op `X` bridges a set of *sources* (operands of `X` or
operands of a region terminator) and a set of *targets* (results of `X` or
region block arguments) so that all sources and targets share a sharding.
Examples include `stablehlo::OptimizationBarrierOp`, `stablehlo::WhileOp`,
`stablehlo::CaseOp`, `stablehlo::IfOp`,
[`sdy::NamedComputationOp`](sdy_dialect.md#sdynamed_computation-sdynamedcomputationop),
and
[`sdy::ManualComputationOp`](sdy_dialect.md#sdymanual_computation-sdymanualcomputationop).
Any op implementing
[`ShardableDataFlowOpInterface`](sdy_op_interfaces.md#shardabledataflowopinterface-sdy_shardabledataflowopinterface)
is treated as a data flow op.

An op can have multiple orthogonal data flow edges. For example:

```mlir
y_0, ..., y_n = while (x_0, ..., x_n)
                ((pred_arg_0, ..., pred_arg_n) { ... })
                ((body_arg_0, ..., body_arg_n) {
                  ...
                  return return_value_0, ..., return_value_n
                })
```

This `while` op has `n + 1` data flow edges: the `i`-th edge connects sources
`x_i`, `return_value_i` to targets `y_i`, `pred_arg_i`, `body_arg_i`.

Shardy propagates shardings across each data flow edge as if it were a regular
op with sources as operands, targets as results, and an identity
`#sdy.op_sharding_rule` (forward from sources to targets, backward from targets
to sources).

Ops implementing `ShardableDataFlowOpInterface` define how to retrieve the
sources and targets of each edge via its *owner* (a fixed, user-chosen target
value representing the edge) and how to get and set the owner's sharding.

For example, given the `custom_op` below:

```mlir
y_1, ..., y_n = custom_op (x_1, ..., x_n)
                ((body_arg_1, ..., body_arg_n) {
                  ...
                  return return_value_1, ..., return_value_n
                })
```

This `custom_op` has two sets of data flow edges: `n` edges between
`return_value_i` (sources) and `y_i` (targets), and `n` edges between `x_i`
(sources) and `body_arg_i` (targets), with the targets serving as the edge
owners.
