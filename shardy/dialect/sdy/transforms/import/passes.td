/* Copyright 2024 The Shardy Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

include "mlir/Pass/PassBase.td"

def FlattenCallGraphPass : Pass<"sdy-flatten-call-graph", "ModuleOp"> {
  let summary = "Flattens the call graph so each callee has at most one caller.";
  let description = [{
    Flattens the call graph by recursively cloning functions that have multiple
    call sites so that each callee function has at most one caller, enabling
    context-sensitive sharding propagation per call site. Records the original
    symbol name in `sdy.original_func_name` for later deduplication by
    `sdy-unflatten-call-graph`.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def PropagateShardingFromFuncToCallPass : Pass<"sdy-propagate-sharding-from-func-to-call", "ModuleOp"> {
  let summary = "Sets call result shardings from callee func result shardings when empty.";
  let description = [{
     Propagates `func.func` result shardings to `func.call` result shardings if
     the call does not have result shardings and the callee function does.
     Notably, it keeps existing call result shardings even if all individual
     result shardings are empty.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def LiftInlinedMeshesPass : Pass<"sdy-lift-inlined-meshes", "ModuleOp"> {
  let summary = "Lifts inlined `MeshAttr`s into symbol `MeshOp`s.";
  let description = [{
    Replaces any inlined `MeshAttr` in a `TensorShardingAttr` or
    `stablehlo::ReplicaGroupMeshAxesAttr` (`replica_groups`) with a mesh symbol
    name, referencing either an existing or new `MeshOp` in the module, such
    that no two `MeshOp`s have an identical `MeshAttr` (existing `MeshOp`s are
    deduped as well). Also attaches discardable `stablehlo.mesh` attributes on
    `MeshOp`s for StableHLO collective interop.

    The name of each new `MeshOp` will be one of:

    * `empty_mesh`, for an empty placeholder mesh (`<[]>`),
    * `single_device_{device-id}` (or `maximal_mesh_{device-id}` if
      `use-single-device-mesh-names=false`), for a single-device mesh (i.e.,
      empty axis list and a single device ID), or
    * The first available name in [`mesh`, `mesh_0`, `mesh_1`, ...].
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  let options = [
    Option<"useSingleDeviceMeshNames", "use-single-device-mesh-names", "bool",
           /*default=*/"true",
           "Whether to name single-device meshes as `single_device_{id}` instead "
           "of `maximal_mesh_{id}`.">
  ];
}

def AddDataFlowEdgesPass : Pass<"sdy-add-data-flow-edges", "ModuleOp"> {
  let summary = "Inserts `DataFlowEdgeOp` for every data-flow edge.";
  let description = [{
    Inserts `DataFlowEdgeOp` for every value that is the owner of a data-flow
    edge, i.e., all values returned by `getBlockArgumentEdgeOwners` and
    `getOpResultEdgeOwners` on every `ShardableDataFlowOpInterface` in the
    module.

    The inserted `DataFlowEdgeOp` will take the existing sharding of the owner
    target if it exists.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def AddFuncDataFlowEdgesPass : Pass<"sdy-add-func-data-flow-edges", "ModuleOp"> {
  let summary = "Inserts `FuncDataFlowEdgeOp` for every func/call data-flow edge.";
  let description = [{
    Inserts `FuncDataFlowEdgeOp` for every static-shaped non-main `func.func`
    argument and `func.call` result (skipping `@main` arguments and non-static
    shaped types).
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def PropagateShardingToFuncDataFlowEdgesPass
    : Pass<"sdy-propagate-sharding-to-func-data-flow-edges", "ModuleOp"> {
  let summary = "Copies existing boundary shardings onto unsharded `FuncDataFlowEdgeOp`s.";
  let description = [{
    Copies existing non-placeholder, non-single-device shardings without
    unreduced axes (preserving dimension closedness, open dims, replicated axes,
    and priorities) across `func.call` boundaries onto unsharded
    `sdy.func_data_flow_edge` ops:

    * For a non-main `func.func` entry-block argument edge whose operand also
      has no non-placeholder sharding, copies the operand sharding when the
      function has at least one symbol user, all users are visible direct
      `func.call` ops to that function, and every call passes the exact same
      sharding at that argument index.
    * For a `func.call` result edge whose operand also has no non-placeholder
      sharding, copies the callee `func.return` operand sharding when the callee
      is a single-block non-external function without a non-placeholder result
      sharding at that index.

    Skips attaching a sharding onto an edge if any referenced axis overlaps the
    manual axes of an enclosing `sdy.manual_computation` or
    `sdy.func_manual_axes` on the enclosing function.

    Propagates transitively to a fixed point so chained calls and
    producer-to-consumer calls retain closedness before
    `sdy-apply-sharding-constraints` and propagation.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ApplyShardingConstraintsPass : Pass<"sdy-apply-sharding-constraints", "ModuleOp"> {
  let summary = "Applies constraints that dictate the sharding of their input.";
  let description = [{
    Copies the sharding of a `ShardingConstraintOp` to its input if it satisfies
    all of the following:

    * The input doesn't have an existing sharding.
    * The sharding of the `ShardingConstraintOp` is fully closed.
    * The input doesn't have any other users of type `ShardingConstraintOp` or
      `ManualComputationOp` with a different sharding.

    These conditions indicate that the `ShardingConstraintOp` dictates the
    sharding of its input.

    If the input is a target of a data-flow edge, then instead of setting the
    op's sharding, we replace all uses of `input` with the
    `ShardingConstraintOp`, to avoid restricting the sharding of all targets of
    the edge.

    Note that the sharding of a `ShardingConstraintOp` will propagate to its
    input or users during propagation regardless of this pass, but since the
    closed property of a dimension doesn't propagate, it's important to copy the
    sharding to fully respect the constraint in the above cases.

    In addition, if a tensor is used by a chain of `ShardingConstraintOp`s that
    satisfy all of the following:

    * The tensor isn't produced by a `ShardingConstraintOp` and doesn't have any
      other users of type `ShardingConstraintOp` or `ManualComputationOp`;
    * None of the `ShardingConstraintOp`s in the chain have more than one use
      except the last one;
    * The last `ShardingConstraintOp` in the chain doesn't have any users of
      type `ShardingConstraintOp` or `ManualComputationOp` (otherwise it's not
      the last in the chain);

    then this pass replaces all other uses of the input of the chain, that:

    * Aren't a `func.return` op of the main function;
    * Are defined after the last `ShardingConstraintOp` in the chain (and
      within the same block)

    with the result of the chain, as it should dictate the sharding of those
    uses. This pass also handles `FuncDataFlowEdgeOp` inputs and propagates
    unreduced axes backward across `stablehlo.transpose`, `stablehlo.reshape`,
    and `mhlo.copy`.

    NOTE: The `in_shardings` of a `ManualComputationOp` are in essence sharding
    constraints on the corresponding operands, so this pass will also apply
    their sharding if the above conditions are satisfied (except for the
    dangling case).
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];

  let options = [
    Option<"debugShardingOrigins", "debug-sharding-origins", "bool",
           /*default=*/"false",
           "Whether to compute the debug origin shardings for constraints. See "
           "`debug-sharding-origins` option in propagation for more info.">,
    Option<"debugPropagationEdges",
           "debug-propagation-edge-sharding", "bool",
           /*default=*/"false",
           "Whether to record debug propagation edge sharding info for "
           "constraints. See `debug-propagation-edge-sharding` option in "
           "propagation for more info.">
  ];
}

def ConstantOrScalarSplitterPass : Pass<"sdy-constant-or-scalar-splitter", "ModuleOp"> {
  let summary = "Splits constant and scalar expansions so each has a single use.";
  let description = [{
    Splits constant sub-computations and scalar expansions such that they have a
    single user, converting `stablehlo.constant` ops into `sdy.constant` ops.

    This ensures that a sharding isn't propagated between different uses of a
    constant sub-computation, as this is considered a false dependency (the uses
    of a constant shouldn't be sharded in the same way just because they use the
    same constant). In effect, each use can have a different sharding that can
    propagate in isolation to its own copy of the constant sub-computation.

    A constant sub-computation is either:
    * a constant or iota op (no operands)
    * a broadcast, reshape, slice, pure element-wise op, `stablehlo.map` (with
      a constant-preserving body), or `func.call` (to a constant-preserving
      function) whose operands are all defined by constant sub-computations
      (recursively), along with the entire sub-computations that define its
      operands.

    A scalar expansion is a broadcast of a scalar.

    Note that within a constant sub-computation, a value can have multiple uses
    within that sub-computation.

    Also note that this pass does not split scalar tensors as they don't get
    sharded (they have rank 0).

    NOTE: This pass covers the MLIR equivalent of `xla::HloConstantSplitter`,
    needed for the purpose of Shardy Propagation.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def PreOrderFuncsPass : Pass<"sdy-pre-order-funcs", "ModuleOp"> {
  let summary = "Reorders functions in the module in pre-order of the call graph.";
  let description = [{
    Reorders functions in the module in pre-order of the call graph. This is
    useful when `func.call` ops are not inlined, because propagation traverses
    blocks top-down and pre-order function ordering emulates inlined traversal.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ShardingGroupImportPass : Pass<"sdy-sharding-group-import", "ModuleOp"> {
  let summary = "Canonicalization and validation pass for sharding groups.";
  let description = [{
    Applies canonicalization and validation to sharding groups upon import.
    Namely these are:

    1. Sharding Group Unification

       Combines sharding groups using the transitive property of group
       membership. Any time that a tensor T is in a sharding group G1 *and*
       sharding group G2, then we can infer that all members in G1 and G2 should
       be sharded in the same way. Thus we can combine G1 and G2 into a single
       group and erase duplicate `ShardingGroupOp`s on the same value. The set
       of canonical group IDs after merging will be `0, 1, ..., N-1` for the
       minimum set of groups.

    2. Sharding Group Validation

       Validates that sharding groups are well formed and conform to assumptions
       within the implementation: all values in a group must have the same
       tensor shape, and if a group contains a value inside a
       `ManualComputationOp`, all values in that group must belong to the same
       enclosing `ManualComputationOp` (including across flattened calls).
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ManualAxesCleanupPass : Pass<"sdy-manual-axes-cleanup", "ModuleOp"> {
  let summary = "Cleans up the use of manual axes in `ManualComputationOp`s";
  let description = [{
    1. Replaces empty meshes in `in_shardings` and `out_shardings` with the
       common mesh of the `ManualComputationOp`.
    2. For any in/out sharding that hasn't specified a manual axis, adds that
       manual axis to its `replicated_axes` so manual axes are always fully
       specified.
    3. Sorts the manual axes in mesh axis declaration order.

    In addition, if a manual computation has no inputs or outputs, non-empty
    `manual_axes`, and a non-empty body, this pass will fail.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def RemoveSizeOneAxesPass : Pass<"sdy-remove-size-one-axes", "ModuleOp"> {
  let summary = "Removes size one axes from shardings.";
  let description = [{
    Removes axes of size one from all shardings (including `in_shardings` and
    `out_shardings` of `ManualComputationOp`s) to avoid conflicts during
    propagation caused by size-one axes. Note that size-one axes in `sdy.mesh`
    ops and `manual_axes` of `ManualComputationOp`s are not removed.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ExplicitGatherScatterBatchingPass
    : Pass<"sdy-explicit-gather-scatter-batching", "func::FuncOp"> {
  let summary = "Converts implicit batch dims in gather/scatter to "
                "explicit batching dims.";
  let description = [{
    Identifies implicit batch dimensions in `stablehlo.gather` and
    `stablehlo.scatter` operations and converts them to explicit batching
    dimensions (`operand`/`start_indices` for gather; `input`/`scatter_indices`
    for scatter). Also rewrites degenerate identity-iota gathers to
    `stablehlo.broadcast_in_dim` and degenerate identity-iota scatters to
    `stablehlo.reduce` with the combiner op.
  }];
  let dependentDialects = ["mlir::stablehlo::StablehloDialect"];
}
