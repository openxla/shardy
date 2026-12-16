# Dialect-agnostic Sharding

A core goal of Shardy is to work with any MLIR dialect. While Shardy ships with
built-in support for StableHLO, it exposes MLIR interfaces and traits so dialect
owners can plug custom operations into both sharding propagation and SPMD
partitioning.

## Sharding Rules

A *sharding rule* encodes how shardings propagate across an operation. Shardy
defines built-in sharding rules for StableHLO ops, and provides
[`ShardingRuleOpInterface`](sdy_op_interfaces.md#shardingruleopinterface-sdy_shardingruleopinterface)
so any dialect operation can supply its own rule (directly in TableGen or via an
MLIR `ExternalModel`):

```tablegen
def Sdy_ShardingRuleOpInterface : OpInterface<"ShardingRuleOpInterface"> {
  let methods = [
    InterfaceMethod<
      /*desc=*/[{ Returns the sharding rule of the op. }],
      /*retType=*/"mlir::sdy::OpShardingRuleAttr",
      /*methodName=*/"getShardingRule"
    >,
    InterfaceMethod<
      /*desc=*/[{
        Optional: returns true if the output sharding should divide the
        dimension size to avoid padding (defaults to false).
      }],
      /*retType=*/"bool",
      /*methodName=*/"shouldKeepOutputShardingsDivisible",
      /*args=*/(ins),
      /*methodBody=*/"",
      /*defaultImplementation=*/"return false;"
    >,
  ];
}
```

## Data flow ops

Region-based and control-flow operations often cannot be described by a single
dimension-to-factor mapping across operands and results. For these ops, Shardy
provides
[`ShardableDataFlowOpInterface`](sdy_op_interfaces.md#shardabledataflowopinterface-sdy_shardabledataflowopinterface),
which lets an op expose the sources, targets, and owners of each data flow edge
along with how to read and write edge-owner shardings:

```tablegen
def Sdy_ShardableDataFlowOpInterface :
    OpInterface<"ShardableDataFlowOpInterface"> {
  // Core methods (required unless marked optional):
  //   getOpResultEdgeOwners()
  //   getEdgeSources(Value owner)
  //   getEdgeOwnerFromTarget(Value target)
  //   getEdgeOwnerFromSource(OpOperand& source)
  // Optional overrides with defaults:
  //   getBlockArgumentEdgeOwners()
  //   getBlockArgumentEdgeOwnerSharding(unsigned index)
  //   getOpResultEdgeOwnerSharding(unsigned index)
  //   setBlockArgumentEdgeOwnerShardings(ArrayRef<TensorShardingAttr>)
  //   setOpResultEdgeOwnerShardings(ArrayRef<TensorShardingAttr>)
  //   getNonEdgeOwnerTargets(Value owner)
  //   transformTargetSharding(Value target, TensorShardingAttr, ...)
  //   shouldKeepEdgeOwnerShardingsDivisible()
}
```

See [Data flow ops](propagation.md#data-flow-ops) for a high-level overview of
how data flow edges participate in propagation.

## Custom Partitioning

In addition to propagation interfaces, Shardy provides two interfaces for custom
partitioning and collective operations:

*   [`PartitioningOpInterface`](sdy_op_interfaces.md#partitioningopinterface-sdy_partitioningopinterface):
    Lets an operation override any of the three main SPMD partitioner lowering
    hooks (each method defaults to returning `std::nullopt`, which falls back to
    Shardy's generic handling):
    *   `resolvePermutationFactors`: custom halo exchange or permutation-factor
        lowering.
    *   `padForDivisibility`: custom rewrite using padded operands when sharded
        dimensions are not evenly divisible.
    *   `convertGlobalToLocal`: custom conversion from global tensor shapes to
        per-device local shapes.
*   [`CollectiveOpInterface`](sdy_op_interfaces.md#collectiveopinterface-sdy_collectiveopinterface):
    Common interface and verifier (`verifyCollectiveOp`) for global-shape
    collective ops (`getOutSharding`, `setOutShardingAttr`, `getTensor`,
    `getType`, and optional `allowDifferentMeshes` /
    `allowMissingInputSharding`).

Like `ShardingRuleOpInterface`, dialect owners can implement these interfaces
either directly on their op definitions or out-of-tree using MLIR external
interface models (`ExternalModel`).

## Supported MLIR traits and remaining gaps

### Constant splitting and elementwise traits

Most tensor programs reuse a single constant across multiple consumers. For
optimal sharding, each use of a cheap constant sub-computation should be able to
receive its own sharding without creating false dependencies across unrelated
consumers.

![Constant Splitting](images/constant_splitting.png)

Shardy already recognizes standard MLIR traits for dialect-agnostic analysis:

*   `mlir::OpTrait::Elementwise`: recognized by `isElementwise` for op-priority
    propagation and pass-through handling.
*   `mlir::OpTrait::ConstantLike`: recognized during constant/scalar merging and
    permutation-factor resolution.

To make constant splitting fully dialect-agnostic for a custom dialect, the
following pieces remain dialect-specific or planned:

*   A dialect pass that lowers `your_dialect.constant` to `sdy.constant` (so
    constant splitting can clone uses without standard CSE/folding merging them
    back together).
*   A dialect-agnostic `ConstantFoldable` trait for cheap compile-time foldable
    ops such as `slice` and `broadcast`.

### Configurable op priorities

Shardy's op-priority schedule currently classifies pass-through and broadcast
operations using MLIR's `OpTrait::Elementwise` trait plus built-in StableHLO op
checks. Allowing dialect owners to register custom op priorities for their own
dialect operations remains future work.

![Op Priorities. See GSPMD paper for why op priorities are important](images/op_priorities.png)

See the [GSPMD paper](https://arxiv.org/abs/2105.04663) for background on why
op priorities matter during propagation.
