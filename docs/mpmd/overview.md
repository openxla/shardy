# Shardy MPMD overview

Shardy MPMD extends Shardy beyond single-program, multiple-data (SPMD)
partitioning to support **multiple-program, multiple-data (MPMD)** execution.
With MPMD, a single computation graph is partitioned across multiple device
meshes (for example, pipeline stages, disaggregated encoder/decoder meshes, or
heterogeneous accelerator topologies), where each mesh runs its own SPMD-sharded
program fragments and exchanges tensors via explicit inter-mesh transfers.

## Core concepts

-   **Topology (`#mpmd.topology`)**: A function attribute declaring the named
    meshes available to an MPMD program, where each mesh is an `#sdy.mesh` with
    its own axes and device count. Meshes can be homogeneous (same shape) or
    heterogeneous (different device counts or axis structures).
-   **Mesh tensors (`!mpmd.mesh_tensor`)**: Values assigned to a specific mesh
    carry type `!mpmd.mesh_tensor<"mesh_name", tensor<...>, sharding=...,
    memory_kind=...>`. The optional `sharding` uses standard `#sdy.sharding`
    attributes for intra-mesh SPMD sharding, and the optional `memory_kind`
    supports memory spaces such as host offloading (`"pinned_host"`).
-   **Named computations and named tensors**: Users annotate sub-computations
    with `mpmd.named_computation` and intermediate tensors with
    `mpmd.named_tensor`, then supply a name-to-mesh (and optional pipeline
    stage) assignment map.
-   **Fragments and transfers**: During import, named computations become
    `mpmd.fragment` operations bound to a mesh, and values crossing mesh
    boundaries become `mpmd.transfer` operations (which can also represent
    intra-mesh `memory_kind` transfers).
-   **Mesh inference**: Operations without an explicit user mesh assignment are
    assigned automatically by analyzing producer (`src_set`) and consumer
    (`use_set`) meshes, optionally cloning lightweight operations, inferring
    cross-mesh reductions (`mpmd.reduce`), or inserting transfers.
-   **Pipeline scheduling and fragment optimization**: MPMD supports merging
    fragments into scheduling units, rematerializing forward fragments before
    backward passes, applying custom merge and schedule rules, and scheduling
    microbatches with built-in pipeline schedules (`none`, `1F1B`, `GPipe`,
    `Circular`, `CircularWithReversedBackward`, `GPipeBut1F1BForLastMesh`,
    `ZeroBubbleH1`, `ZeroBubbleH2ZeroTxLatency`, `ZeroBubbleH2HalfTxLatency`,
    `ZeroBubbleH2FullTxLatency`, and `ParallelPipelinesWithWrapAround`).
-   **SPMD sharding propagation**: Once fragments and transfers are in place,
    MPMD runs [SDY propagation](../propagation.md) across the fragments and
    stores the resulting `#sdy.sharding` attributes directly on
    `!mpmd.mesh_tensor` types.
-   **Export to fragment calls**: Export cleans up and validates the program
    (aliasing, donation, host offloading, reserved memory, no unintended
    parameter transfers or reshards) and outlines each `mpmd.fragment` into a
    callee `func.func` invoked via `mpmd.fragment_call`.

## Registered MPMD pipelines

Shardy registers five MPMD pipelines in `mpmd_opt`
(`shardy/dialect/mpmd/transforms/passes.cc`), ordered along the typical
compilation flow:

| Stage | CLI pipeline | Purpose |
| :--- | :--- | :--- |
| 1. Import | `mpmd-import-pipeline` | Canonicalizes input IR, unrolls `mpmd.for` loops, maps named computations/tensors and inputs/outputs to meshes, runs mesh inference, merges inferred fragments, and prepares scheduling units. CLI options: `name-to-mesh-assignment`, `merge-after-scheduling`, `enable-heterogeneous-meshes`. |
| 1a. Mesh inference (sub-pipeline) | `mpmd-infer-mesh-pipeline` | Runs the use-set and src-set analysis, validation, and rewrite passes to assign meshes to all unassigned ops (invoked inside `mpmd-import-pipeline`, also runnable standalone). CLI options: `infer-transfers`, `infer-cross-mesh-reductions`. |
| 2. Optimize | `mpmd-optimize-pipeline` | Runs pipeline scheduling or rule-based scheduling and merging, optional fragment rematerialization, stage-merging verification, and post-schedule fragment merging. CLI options: `pipeline-schedule` (`none`, `1F1B`, `Circular`), `merge-after-scheduling`. |
| 3. Sharding propagation | `mpmd-sharding-propagation-pipeline` | Runs SDY sharding propagation across MPMD fragments, enforces user shardings, extracts reshards from inter-mesh transfers, and converts SDY shardings onto `!mpmd.mesh_tensor` types. |
| 4. Export | `mpmd-export-pipeline` | Deduplicates and cleans up fragments, marks host offloading, layouts, aliasing, donation, and reserved memory, validates constraints, and lowers `mpmd.fragment` ops to `mpmd.fragment_call`. CLI options: `fail-on-reshard-only-fragments`, `fail-on-backward-deps`, `fail-on-inferred-fragments`, `fail-on-param-transfers`, `param-transfer-pattern`. |

Example invocation with `mpmd_opt`:

```bash
mpmd_opt --pass-pipeline='builtin.module(mpmd-import-pipeline{name-to-mesh-assignment=stage1@m1,stage2@m2},mpmd-optimize-pipeline{pipeline-schedule=1F1B},mpmd-sharding-propagation-pipeline,mpmd-export-pipeline)' input.mlir
```

## Reference and JAX frontend

-   Dialect reference: [MPMD dialect](mpmd_dialect.md)
-   Pass references: [import](mpmd_import_passes.md),
    [optimize](mpmd_optimize_passes.md),
    [sharding propagation](mpmd_sharding_propagation_passes.md),
    [export](mpmd_export_passes.md), and [common](mpmd_common_passes.md) passes
-   JAX integration: see the
    [JAX MPMD package](https://github.com/openxla/shardy/tree/main/shardy/integrations/python/jax/mpmd)
    (`mpmd.jit`, `mpmd.named_computation`, `mpmd.named_tensor`, and
    `mpmd.make_config`)
