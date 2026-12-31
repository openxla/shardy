# Automatic partitioner

Shardy's propagation pipeline propagates user-specified sharding annotations
deterministically, without a hardware cost model. When you want a
cost-model-driven automatic partitioner to choose shardings for tensors that
remain unsharded (or partially sharded) after user propagation, Shardy provides
an extension point through `mlir::sdy::AutoPartitionerRegistry` in
`shardy/dialect/sdy/transforms/propagation/auto_partitioner_registry.h`.

## How it fits into the pipeline

Inside `mlir::sdy::addPropagationPipeline`, Shardy checks
`PropagationOptions::enableAutoPartitioning`:

1.  After import, Shardy flattens the call graph unless
    `options.dedupFunctionsFully` is `true`. It then runs
    `UserPriorityPropagationPass`, sinks function data-flow edges, and
    propagates shardings to function results.
2.  If `options.enableAutoPartitioning` is `true`, Shardy dumps
    `propagation_before_auto_partitioning.mlir` (when `dumpDirectory` is set)
    and calls `AutoPartitionerRegistry::addPasses(pm)` to append the registered
    auto-partitioning passes. With flattening enabled (the default), these
    passes see a separate callee for each call site.
3.  Shardy runs `InsertFuncCallReshardsPass` and then `addExportPipeline`.
    Export closes shardings, unflattens the call graph, and runs symbol DCE
    before [SPMD partitioning](spmd_partitioner.md).

Because user-specified shardings are propagated first, the automatic partitioner
receives a module that already reflects all user constraints and only needs to
decide how to shard the remaining open dimensions.

## Registry API

`AutoPartitionerRegistry` is a thread-safe process-wide registry that holds a
single callback:

```cpp
using AutoPartitionerCallback = std::function<void(OpPassManager&)>;

class AutoPartitionerRegistry {
 public:
  // Registers `callback` (must be called at most once unless cleared).
  static void setCallback(AutoPartitionerCallback callback);

  // Appends the callback's passes to `pm` (requires a registered callback).
  static void addPasses(OpPassManager& pm);

  // Clears the registered callback.
  static void clear();

  // Returns true if a callback is currently registered.
  static bool isRegistered();
};
```

Register your callback during compiler initialization before running
`addPropagationPipeline`:

```cpp
mlir::sdy::AutoPartitionerRegistry::setCallback(
    [](mlir::OpPassManager& pm) {
      pm.addPass(createMyAutoPartitioningPass());
    });
```

Then enable automatic partitioning in `PropagationOptions`:

```cpp
mlir::sdy::PropagationOptions options;
options.enableAutoPartitioning = true;
// Optional: avoid introducing split axes or padded dimensions during
// user propagation if your cost model expects unsplit, divisible shardings.
options.conservativePropagation = true;
mlir::sdy::addPropagationPipeline(pm, options);
```

## Contract for auto-partitioning passes

Passes added through `AutoPartitionerRegistry` operate in place on the
`mlir::ModuleOp` and must follow these rules:

-   **Annotate shardings only**: passes may add or update SDY sharding
    attributes on operations, function arguments, and function results, but
    should **not** structurally mutate the IR (for example, do not replace,
    erase, or rewrite computation ops).
-   **Respect existing shardings**: the module may already carry user-specified
    and propagated shardings on entry, and Shardy's export passes will process
    the resulting shardings afterward.
-   **Preserve call-graph metadata**: keep `sdy.original_func_name` and
    `sdy.func_manual_axes` on functions that have them. `UnflattenCallGraphPass`
    uses these attributes to identify clones of the same function with matching
    manual axes.

## Integration with XLA

In XLA's `ShardyXLA` pass, enabling `use_auto_spmd_partitioning` on the
`HloModule` automatically sets both `options.enableAutoPartitioning = true` and
`options.conservativePropagation = true` before invoking
`mlir::sdy::addPropagationPipeline`.
