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

def ShardingConstraintToReshardPass : Pass<"sdy-sharding-constraint-to-reshard", "func::FuncOp"> {
  let summary = "Converts ShardingConstraintOp into ReshardOp.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def SinkDataFlowEdgesPass : Pass<"sdy-sink-data-flow-edges", "func::FuncOp"> {
  let summary = "Sinks all `DataFlowEdgeOp` into their input.";
  let description = [{
    Moves the sharding of each `DataFlowEdgeOp` to its input (the edge owner),
    and replaces the op with its input.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  //TODO(tomnatan): consider moving the sharding to all targets that can have a sharding attached.

  let options = [
    Option<"sinkDebugShardingOrigins", "sink-debug-sharding-origins", "bool",
           /*default=*/"false",
           "Whether to sink the debug sharding origins info. See "
           "`debug-sharding-origins` option in propagation for more info.">,
    Option<"sinkDebugPropagationEdgeSharding",
           "sink-debug-propagation-edge-sharding", "bool",
           /*default=*/"false",
           "Whether to sink the debug propagation edge sharding info. See "
           "`debug-propagation-edge-sharding` option in propagation for more "
           "info.">,
  ];
}

def SinkFuncDataFlowEdgesPass : Pass<"sdy-sink-func-data-flow-edges", "func::FuncOp"> {
  let summary = "Sinks all `FuncDataFlowEdgeOp` into their input.";
  let description = [{
    Moves the sharding of each `FuncDataFlowEdgeOp` to its input (or resets the
    input sharding to fully open when the edge has no sharding) and replaces
    the op with its input.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def UpdateNonDivisibleInputOutputShardingsPass : Pass<"sdy-update-non-divisible-input-output-shardings", "ModuleOp"> {
  let summary = "Makes FuncOp inputs/outputs and divisible-required ops evenly sharded.";
  let description = [{
    Users of Shardy expect function inputs and outputs to be evenly divisible
    by their shardings to avoid requiring padding. Propagation may produce
    non-divisible shardings, so this pass truncates non-divisible dimension
    shardings to the largest evenly divisible prefix on `func.func` inputs and
    outputs, `func.call` results, `ShardableDataFlowOpInterface` edge owners
    with `shouldKeepEdgeOwnerShardingsDivisible() == true`, and
    `ShardingRuleOpInterface` results with
    `shouldKeepOutputShardingsDivisible() == true`.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def PadForDivisibilityPass : Pass<"sdy-pad-for-divisibility", "ModuleOp"> {
  let summary = "Pads tensors with non-divisible shardings to divisible shapes.";
  let description = [{
    Pads tensors whose sharded dimensions are not evenly divisible by their
    sharding factor product so that every sharded dimension becomes divisible
    before `sdy-convert-global-to-local`.

    Inserts `stablehlo.pad` and `stablehlo.slice` around ops as needed, handles
    reduction-identity padding values for operations such as `stablehlo.dot`
    and `stablehlo.reduce`, and dispatches custom-dialect ops to
    `PartitioningOpInterface::padForDivisibility`.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect", "mlir::stablehlo::StablehloDialect"];
}

def RemoveSubAxesInInputOutputShardingsPass : Pass<"sdy-remove-sub-axes-in-input-output-shardings", "ModuleOp"> {
  let summary = "Removes sub-axes in `@main` input/output shardings.";
  let description = [{
    Some users of Shardy expect the `@main` function inputs and outputs to have
    shardings without sub-axes. This pass removes sub-axes and their trailing
    axes from open dimension shardings on `@main` inputs and outputs. It
    typically runs after `sdy-update-non-divisible-input-output-shardings` so
    removing sub-axes does not introduce non-divisible shardings.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def InsertExplicitReshardsPass : Pass<"sdy-insert-explicit-reshards", "func::FuncOp"> {
  let summary = "Inserts explicit reshards to make all operations have compatible shardings.";
  let description = [{
    A compatible sharding means that the operation can accept the sharded
    operands and produce a sharded result without requiring any reshard
    communication (the operation might still require communication such as
    all-reduce or halo exchange).

    After propagation, some operations may still have incompatible shardings.

    When an axis (or sub-axis) shards non-corresponding dimensions (e.g.,
    non-contracting dimensions in a matmul) across tensors, or shards a
    dimension in one tensor without sharding the corresponding dimension in
    another, the operation has a sharding conflict. After this pass, operations
    are conflict-free.

    This pass inserts `sdy.reshard` ops (as well as `sdy.all_reduce` and
    cross-mesh or single-device pivot reshards as needed) so that corresponding
    dimensions are consistently sharded across operands and results. It also
    verifies that `func.func` inputs and outputs do not have single-device
    shardings, and rejects any input shardings that contain unreduced axes.

    Example:

    Input:
    ```mlir
    sdy.mesh @mesh = <["x"=4, "y"=2]>
    %lhs : tensor<8x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}] # "}]" # [{>}
    %rhs : tensor<32x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}] # "}]" # [{>}
    %res = stablehlo.dot %lhs, %rhs {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}] # "}]" # [{>]>}
      : (tensor<8x32xf32>, tensor<32x16xf32>) -> tensor<8x16xf32>
    ```

    Output:
    ```mlir
    sdy.mesh @mesh = <["x"=4, "y"=2]>
    %lhs : tensor<8x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}] # "}]" # [{>}
    %rhs : tensor<32x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}] # "}]" # [{>}
    %0 = sdy.reshard %rhs <@mesh, [{"y"}, {}] # "}]" # [{> : tensor<32x16xf32>
    %res = stablehlo.dot %lhs, %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}] # "}]" # [{>]>}
      : (tensor<8x32xf32>, tensor<32x16xf32>) -> tensor<8x16xf32>
    ```

    In the example above, `lhs` and `rhs` are both sharded on axis `"x"` on
    their non-contracting dimensions, which is incompatible. The pass inserts an
    explicit reshard on `rhs` before the dot operation so that the dot operation
    has compatible shardings.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  // TODO(b/402429253): delete when explicit reshards is enabled by default.
  // The non-full version allows us to insert explicit reshards on specific
  // operations for optimizations.
  let options = [
      Option<"enableFullVersion", "enable-full-version",
            "bool", /*default=*/"false",
            "If true, inserts explicit reshards for all ops. If false "
            "(default), only inserts them for `mhlo.ragged_dot`, "
            "`stablehlo.dot` / `stablehlo.dot_general` results, `func.call` "
            "operands, and `stablehlo.concatenate` with mismatched shardings "
            "(in addition to single-device reshards).">,
      Option<"markPartialResultWithUnreducedAxes",
             "mark-partial-result-with-unreduced-axes",
             "bool", /*default=*/"false",
             "Whether to mark partial reduction results with unreduced axes.">,
      Option<"shardyGeneratesDeviceCode",
             "shardy-generates-device-code",
             "bool", /*default=*/"true",
             "Whether Shardy generates device code (i.e. "
             "sdy-convert-global-to-local).">,
    ];
}

def ResolveSingleDeviceShardingPass
    : Pass<"sdy-resolve-single-device-sharding", "func::FuncOp"> {
  let summary = "Lowers single-device operations and promotes single-device boundary slots.";
  let description = [{
    Lowers single-device operations into conditional execution guarded by the
    target device ID, and promotes remaining single-device shardings on
    dataflow and call boundary operations (non-sdy `ShardableDataFlowOpInterface`
    ops such as `stablehlo.while`, `stablehlo.if`, `stablehlo.case`, and
    `stablehlo.optimization_barrier`, as well as `func.call`) to global
    replicated shardings while erasing or rewriting leftover single-device
    boundary reshards. Top-level `stablehlo.send` and `stablehlo.recv` ops are
    handled specially via `select` and `all_reduce`, preserving their
    single-device sharding.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect", "mlir::stablehlo::StablehloDialect"];
  let options = [
    Option<"replicaCount", "replica-count", "int64_t", /*default=*/"1",
           "Number of replicas (data parallelism).">,
    Option<"partitionCount", "partition-count", "int64_t", /*default=*/"1",
           "Number of partitions (model parallelism).">,
  ];
}

def VerifySingleMeshConsistencyPass
    : Pass<"sdy-verify-single-mesh-consistency", "ModuleOp"> {
  let summary = "Verifies single-mesh consistency after explicit reshard insertion.";
  let description = [{
    Verifies that after `sdy-insert-explicit-reshards` with
    `enable-full-version=true`, every regular operation and Shardy collective
    uses a single consistent mesh across its ranked-tensor operands and results,
    boundary operations (`func.call`, `func.return`, and
    `ShardableDataFlowOpInterface`) agree on the mesh per slot/edge, and
    cross-mesh `sdy.reshard` ops only represent allowed
    replicated/single-device transitions or same-axes device-order permutes
    with matching unreduced axes.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ReshardToCollectivesPass : Pass<"sdy-reshard-to-collectives", "func::FuncOp"> {
  let summary = "Converts ReshardOp into various Shardy collective ops.";
  let description = [{
    Matches reshard ops and rewrites them into various Shardy collective
    ops. By default, remaining `sdy.reshard` ops are limited to single-device
    shardings and cross-mesh ops (fully replicated reshards without unreduced
    axes, or sharded reshards across incompatible meshes). If
    `-keep-redundant-reshards` is true, intra-mesh redundant reshards are also
    kept. By default it assumes that explicit reshards have already been
    inserted (`sdy-insert-explicit-reshards`) and does not keep redundant
    reshards. It should keep redundant reshards if explicit reshards may have
    not been already inserted.

    Example:

    Input:
    ```mlir
    sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
    %arg0 : tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y", "z"}, {}] # "}]" # [{>}
    %1 = sdy.reshard %arg0 <@mesh, [{"x"}, {}] # "}]" # [{> : tensor<16x2xf32>
    ```

    Output:
    ```mlir
    sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
    %arg0 : tensor<16x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y", "z"}, {}] # "}]" # [{>}
    %1 = sdy.all_gather [{"y", "z"}, {}] # "}]" # [{ %arg0 out_sharding=<@mesh, [{"x"}, {}] # "}]" # [{> : tensor<16x2xf32>
    ```

    In the example above, the tensor `%arg0 : tensor<16x2xf32>` is sharded as
    `[{"x", "y", "z"}, {}] # "}]" # [{`. Then, there's a `reshard` op resharding it as
    `[{"x"}, {}] # "}]" # [{`. On the first axis, since the suffix `{"y", "z"}` is removed
    after the reshard, we infer that we have all-gathered `{"y", "z"}`. The
    second dimension is not changed.

  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  let options = [
      // TODO(enver): Drop keepRedundantReshard option once shardy partitioner
      // migration is complete.
      Option<"keepRedundantReshards", "keep-redundant-reshards",
            "bool", /*default=*/"false",
            "Whether to keep or remove redundant reshards.">
    ];
}

def OptimizeCollectivesPass : Pass<"sdy-optimize-collectives", "func::FuncOp"> {
  let summary = "Optimizes collective communication operations.";
  let description = [{
    Optimizes collective communication operations, including:
    - Eliminating redundant collective-permute operations preceding all-to-all
      chains by decomposing split dimensions and fusing into a combined
      all-to-all.
    - Commuting reduction-preserving binary operations (`add`, `subtract`,
      `maximum`, `minimum`) before `sdy.all_reduce` when operand/result types
      and shardings match.
  }];
  let dependentDialects = [
    "mlir::sdy::SdyDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

// Temporary compatibility pass for collective matmul V1 (b/432019089).
def RemoveAllGatherReduceScatterForCMV1Pass : Pass<"sdy-remove-all-gather-reduce-scatter-for-cmv1", "func::FuncOp"> {
  let summary = "Removes sdy.all_gather and sdy.reduce_scatter for CMV1.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  let description = [{
    Removes all-gather in the pattern all-gather + dot, and removes
    reduce-scatter in the pattern dot + reduce-scatter. This pass is for
    compatibility with collective matmul V1 (CMV1).
  }];
}

def RemoveShardingGroupsPass : Pass<"sdy-remove-sharding-groups", "ModuleOp"> {
  let summary = "Removes ShardingGroupOps after propagation.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def RemovePropagationBarriersPass : Pass<"sdy-remove-propagation-barriers", "ModuleOp"> {
  let summary = "Removes PropagationBarrierOps after propagation.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def CloseShardingsPass : Pass<"sdy-close-shardings", "ModuleOp"> {
  let summary = "Closes tensor shardings and drops replicated axes.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def DropShardingRulesPass : Pass<"sdy-drop-sharding-rules", "func::FuncOp"> {
  let summary = "Drops non-custom `OpShardingRuleAttr` from ops.";
  let description = [{
    Removes `sdy.sharding_rule` attributes from all ops except those marked
    with `is_custom_rule = true`.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def DropShardingAndMeshPass : Pass<"sdy-drop-sharding-and-mesh", "ModuleOp"> {
  let summary = "Removes unused mesh ops and sharding attributes from the program.";
  let description = [{
    Removes `sdy.sharding` attributes from operations, function arguments, and
    function results, and erases unused `sdy.mesh` ops. Preserves single-device
    shardings on `stablehlo.send` and `stablehlo.recv`, and optionally preserves
    module-level `sdy.parameters_shardings` and `sdy.output_shardings` when
    `-keep-module-sharding-metadata=true`.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  let options = [
    Option<"keepModuleShardingMetadata", "keep-module-sharding-metadata",
           "bool", /*default=*/"false",
           "Whether to keep module-level sharding metadata "
           "(sdy.parameters_shardings and sdy.output_shardings).">
  ];
}

def ConstantOrScalarMergerPass : Pass<"sdy-constant-or-scalar-merger", "func::FuncOp"> {
  let summary = "Merge identical constants and scalar expansions with matching shardings.";
  let description = [{
    Performs a lightweight CSE on constants with identical shardings.

    The import pipeline splits and duplicates the constants and scalar
    expansions such that sharding is not propagated between different uses of a
    constant sub-computation. If the constants have the same sharding after
    propagation, this pass merges them to save compilation time. See
    `-sdy-constant-or-scalar-splitter` for more info.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def RemovePropagationDebugInfoPass : Pass<"sdy-remove-propagation-debug-info", "ModuleOp"> {
  let summary = "Removes propagation debug info (propagation edges and origin shardings) during export.";
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ConvertGlobalToLocalPass : Pass<"sdy-convert-global-to-local", "ModuleOp"> {
  let summary = "Converts an SDY program from global shapes to local shapes.";
  let description = [{
    Converts an SDY program from global logical shapes to shard-local physical
    shapes using a type converter driven by `TensorShardingAttr`s.

    Lowers all SDY collective and reshard ops (`sdy.all_gather`,
    `sdy.all_slice`, `sdy.all_to_all`, `sdy.all_reduce`, `sdy.reduce_scatter`,
    `sdy.collective_permute`, and remaining `sdy.reshard`),
    `sdy.manual_computation`, and `sdy.constant` to StableHLO, dispatches
    custom-dialect ops to `PartitioningOpInterface::convertGlobalToLocal`, and
    records `@main` parameter and output shardings on `ModuleOp` as
    `sdy.parameters_shardings` and `sdy.output_shardings`. Requires that
    `replica-count > 1` and `partition-count > 1` are not both set.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect", "mlir::stablehlo::StablehloDialect"];
  let options = [
      Option<"perDimAllGather", "per-dim-all-gather",
            "bool", /*default=*/"false",
            "Keep per-dimension all-gather without combining them into a single all-gather.">,
      Option<"combineMultiDimensionReduceScatter", "combine-multi-dimension-reduce-scatter",
            "bool", /*default=*/"false",
            "Combine multi-dimension reduce-scatter into a single reduce-scatter.">,
      Option<"enableRGV3", "enable-rgv3", "bool", /*default=*/"true",
           "Use StableHLO ReplicaGroupV3 (mesh-axes based) for collectives.">,
      Option<"replicaCount", "replica-count", "int64_t", /*default=*/"1",
             "Number of replicas (data parallelism).">,
      Option<"partitionCount", "partition-count", "int64_t", /*default=*/"1",
             "Number of partitions (model parallelism).">
    ];
}

def PropagateToFuncResultsPass : Pass<"sdy-propagate-to-func-results", "ModuleOp"> {
  let summary = "Propagate shardings from the func terminator to func results.";
  let description = [{
    Copies the shardings of func terminator values to the corresponding `func.func`
    results, preserving existing shardings on the main function. Removes
    `sdy.sharding` from non-main (or unannotated main) func results when the
    terminator operand has no sharding or a single-device sharding.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def UnflattenCallGraphPass : Pass<"sdy-unflatten-call-graph", "ModuleOp"> {
  let summary = "Unflattens the call graph.";
  let description = [{
    By default, the pass redirects calls to a shared callee when functions have
    the same origin (`sdy.original_func_name`), recorded manual axes
    (`sdy.func_manual_axes`), and input and output shardings. It removes both
    helper attributes after deduplication.

    With `verify-body-equivalence`, the pass compares callees before callers.
    It requires structurally equivalent sharded bodies and matching function
    contracts: the function type, properties such as `no_inline`, and attributes
    on the function, arguments, and results. It compares origins rather than
    clone names and ignores locations and propagation debug metadata.

    In this mode, the pass also tracks manual axes inherited through `func.call`
    from enclosing `sdy.manual_computation` ops. Functions can merge only if
    they have the same unambiguous set of enclosing axes. If that set is
    nonempty, only leaf functions can merge. A wrapper that loses its last
    caller can survive symbol DCE and expose its callees to a second context
    with no inherited manual axes.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
  let options = [
    Option<"dedupFunctionsFully", "dedup-functions-fully",
        "bool", /*default=*/"false",
        "If true, deduplicates all clones of the same original function (with "
        "matching manual axes) into a single shared callee (choosing the "
        "sharding variant with the most call sites), regardless of input and "
        "output shardings. If false (default), deduplicates only functions "
        "with identical input and output shardings. Cannot be enabled "
        "together with `verify-body-equivalence`.">,
    Option<"verifyBodyEquivalence", "verify-body-equivalence",
        "bool", /*default=*/"false",
        "If true, compare function contracts and sharded bodies bottom-up, "
        "ignoring locations and propagation debug metadata. Enclosing manual "
        "axes must match. Only leaf functions can merge under nonempty manual "
        "axes. Cannot be enabled together with `dedup-functions-fully`.">,
  ];
}

def InsertFuncCallReshardsPass : Pass<"sdy-insert-func-call-reshards", "ModuleOp"> {
  let summary = "Inserts reshards for func and call sharding conflicts.";
  let description = [{
    Inserts reshards for func and call sharding conflicts on results.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect"];
}

def ShardyResolvePermutationFactorsPass : Pass<"sdy-resolve-permutation-factors", "ModuleOp"> {
  let summary = "Resolves sharded `kPermutation` factors and windowed or reshaping ops.";
  let description = [{
    Resolves sharded dimensions mapped to `kPermutation` factors (such as `pad`,
    `slice`, `reduce_window`, `reverse`, `select_and_scatter`, and
    `convolution`) that may require cross-device communication (e.g., halo
    exchange for windows or collective permutes for reverses). Also handles
    `stablehlo.reshape`, `stablehlo.rng_bit_generator`, `pad` + `slice` merging,
    `stablehlo.concatenate` (`kNeedReplication` slice-concat / rotate-right
    patterns), composite grouped `stablehlo.convolution` dimensions, and
    custom-dialect ops via `PartitioningOpInterface::resolvePermutationFactors`.

    If `-enable-halo-exchange` is true (default), the pass uses optimized
    communication logic (such as halo exchange) where available. Otherwise, it
    inserts `sdy.reshard` ops to replicate those dimensions.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect", "mlir::stablehlo::StablehloDialect"];
  let options = [
      Option<"enableHaloExchange", "enable-halo-exchange",
            "bool", /*default=*/"true",
            "Implement halo exchange logic for windowed operations.">,
      Option<"replicaCount", "replica-count", "int64_t", /*default=*/"1",
             "Number of replicas (data parallelism).">,
      Option<"partitionCount", "partition-count", "int64_t", /*default=*/"1",
             "Number of partitions (model parallelism).">,
      Option<"rngBitGeneratorUnsafe", "rng-bit-generator-unsafe",
             "bool", /*default=*/"true",
             "Whether to allow unsafe partitioning of stablehlo.rng_bit_generator.">,
      Option<"shardyGeneratesDeviceCode",
             "shardy-generates-device-code",
             "bool", /*default=*/"true",
             "Whether Shardy generates device code (i.e. "
             "sdy-convert-global-to-local).">,
    ];
}

def PerInstructionPartitioningPass : Pass<"sdy-per-instruction-partitioning", "ModuleOp"> {
  let summary = "Selectively partitions target ops inside `sdy.manual_computation`.";
  let description = [{
    For debugging and bisection purposes, selectively partitions individual
    instructions using the standalone Shardy partitioner pipeline
    (`sdy-resolve-permutation-factors`, `sdy-reshard-to-collectives`,
    `sdy-optimize-collectives`, `sdy-pad-for-divisibility`,
    `sdy-resolve-single-device-sharding`, `sdy-convert-global-to-local`, and
    `sdy-drop-sharding-and-mesh`), and wraps the resulting device-local code
    inside `sdy.manual_computation`. This keeps the rest of the global program
    intact so XLA SPMD partitions only the unwrapped global instructions.
  }];
  let dependentDialects = ["mlir::sdy::SdyDialect", "mlir::stablehlo::StablehloDialect"];
  let options = [
      Option<"filter", "filter",
            "std::string", /*default=*/"\"\"",
            "Filter string for selective partitioning. Can be empty (all sharded ops), "
            "comma-separated op name substrings (e.g. 'dot, pad'), or key-values like "
            "'selectLow=0, selectHigh=10, func=subroutine' (or 'function=subroutine').">,
      Option<"enableHaloExchange", "enable-halo-exchange",
            "bool", /*default=*/"true",
            "Implement halo exchange logic for windowed operations inside the sub-pipeline.">,
      Option<"replicaCount", "replica-count", "int64_t", /*default=*/"1",
             "Number of replicas (data parallelism).">,
      Option<"partitionCount", "partition-count", "int64_t", /*default=*/"1",
             "Number of partitions (model parallelism).">,
      Option<"rngBitGeneratorUnsafe", "rng-bit-generator-unsafe",
             "bool", /*default=*/"true",
             "Whether to allow unsafe partitioning of stablehlo.rng_bit_generator.">
    ];
}
