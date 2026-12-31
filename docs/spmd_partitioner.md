# SPMD partitioner

Shardy includes an MLIR-based SPMD partitioner that lowers globally shaped
StableHLO and SDY IR into per-device local StableHLO programs. After
[propagation](propagation.md) attaches sharding attributes to tensors and
operations, the partitioner inserts explicit reshards, resolves permutation
factors with halo exchanges, lowers reshards to collective operations, pads
non-divisible dimensions, and converts global tensor shapes to local per-device
shapes.

The partitioner is ready for use and runs inside `sdy-export-pipeline`. Callers
can run the full pipeline to emit local device code, or stop at an earlier stage
to inspect intermediate IR or hand off explicit collectives to another
partitioner such as GSPMD.

## Partitioner stages

When `avoid-export-for-partitioning` is `false` (the default),
`sdy-export-pipeline` inserts explicit `sdy.reshard` operations
(`-sdy-insert-explicit-reshards`), optionally checks single-mesh consistency
(`-sdy-verify-single-mesh-consistency`), canonicalizes reshards, and then runs
the partitioner pipeline up to the requested `partitioner-stage`.

Each `partitioner-stage` value runs its own passes together with all earlier
stages:

| `partitioner-stage` value | Passes run | What it produces |
| :--- | :--- | :--- |
| `unspecified` (default) | Defers to legacy `enable-insert-explicit-collectives` (`-sdy-reshard-to-collectives`, `-sdy-optimize-collectives`, collective canonicalization). | Explicit collectives with global shapes if enabled, or global sharded IR with reshards otherwise. |
| `resolve-permutation-factors` | `-sdy-resolve-permutation-factors` | Resolves sharded permutation factors (for example on `slice`, `pad`, `reshape`, `concatenate`, `convolution`, `reduce_window`, `select_and_scatter`, `reverse`, `rng_bit_generator`, and `PartitioningOpInterface` ops) using halo exchanges or collective permutes. |
| `reshard-to-collectives` | Reshard canonicalization, `-sdy-reshard-to-collectives` | Lowers `sdy.reshard` ops to `sdy.all_gather`, `sdy.all_slice`, `sdy.all_to_all`, and `sdy.collective_permute`. |
| `optimize-collectives` | `-sdy-optimize-collectives`, collective canonicalization | Rewrites and fuses collectives (such as fusing `all_reduce` + `all_slice` into `sdy.reduce_scatter` and folding redundant collectives). |
| `pad-for-divisibility` | `-sdy-pad-for-divisibility` | Pads tensors whose dimensions are not evenly divisible by their sharding sizes and slices the padded results back. |
| `resolve-single-device-sharding` | `-sdy-resolve-single-device-sharding` | Rewrites shardings pinned to a single device (`mesh<[], device_ids=[id]>`) into device-guarded execution and broadcasts where needed. |
| `convert-global-to-local` | `-sdy-convert-global-to-local`, `-sdy-drop-sharding-and-mesh` (keeping module sharding metadata) | Converts global tensor types, SDY collectives, and `sdy.manual_computation` ops into per-device local StableHLO operations and drops redundant SDY shardings and meshes. |

Setting `partitioner-stage` to any value other than `unspecified` takes
precedence over `enable-insert-explicit-collectives` and automatically enables
full explicit resharding and unreduced-axis marking on partial reductions.

For pass-by-pass details, see [SDY export passes](sdy_export_passes.md). For
integrating custom dialect operations into partitioning, see
[Dialect-agnostic sharding](dialect_agnostic_sharding.md).

## Selective per-instruction partitioning

For incremental validation and debugging, `sdy-export-pipeline` also supports
partitioning only a filtered subset of operations with
`-sdy-per-instruction-partitioning`. Set
`enable-per-instruction-partitioning=true` together with
`partitioner-stage=convert-global-to-local`, and optionally narrow the target
operations with `per-instruction-partitioning-filter`:

-   Empty string (default): partitions all sharded operations in `@main`.
-   Op name substrings: comma-separated substrings such as `"dot, pad"`.
-   Index range: `"selectLow=0, selectHigh=10"` selects candidate operations in
    `[low, high]`.
-   Target function: `"func=subroutine"` selects candidates inside `@subroutine`
    instead of `@main`.
-   Combined filters: `"selectLow=0, selectHigh=10, func=subroutine, dot"`.

Selected operations are wrapped in `sdy.manual_computation` so that the rest of
the module remains globally shaped.

## Registered SDY CLI pipelines

You can run the three registered SDY pipelines directly from `sdy_opt` using
`--pass-pipeline`:

```bash
# 1. Import and normalize IR before propagation.
sdy_opt --pass-pipeline='builtin.module(sdy-import-pipeline)' input.mlir

# 2. Run import, propagation, and export in one pipeline.
sdy_opt --pass-pipeline='builtin.module(sdy-propagation-pipeline)' input.mlir

# 3. Run export and the full MLIR SPMD partitioner on an already-propagated module.
sdy_opt --pass-pipeline='builtin.module(sdy-export-pipeline{partitioner-stage=convert-global-to-local replica-count=1 partition-count=8})' propagated.mlir
```

### Pipeline summary

-   **`sdy-import-pipeline`**: Runs cleanup and normalization passes before
    propagation (symbol DCE, lifting inlined meshes, removing size-1 axes,
    propagating shardings from callees to calls, splitting constants and
    scalars, optional explicit gather/scatter batching, manual-axes cleanup, and
    adding data-flow edges). See [SDY import passes](sdy_import_passes.md).
-   **`sdy-propagation-pipeline`**: Runs `sdy-import-pipeline`, call-graph
    flattening (unless `dedup-functions-fully=true`), sharding constraint
    application, sharding group import, `UserPriorityPropagationPass`, function
    result propagation, optional
    [automatic partitioning](automatic_partitioner.md), and call reshards. It
    then runs `sdy-export-pipeline` with `unflatten-call-graph=true` so that
    export can merge callee clones that become equivalent only after closing
    shardings. On the CLI, `sdy-propagation-pipeline` exposes
    `dedup-functions-fully` (default `false`) and disables mesh inlining
    (`inlineMeshes = false`) for readability. C++ callers configure propagation
    through `mlir::sdy::PropagationOptions`. See
    [SDY propagation passes](sdy_propagation_passes.md).
-   **`sdy-export-pipeline`**: Runs post-propagation cleanup and the SPMD
    partitioner. Common CLI options in `ExportOptions`:
    -   `partitioner-stage` (default `unspecified`): target stage in the table
        above.
    -   `replica-count` / `partition-count` (default `1` / `1`): number of
        data-parallel replicas and model-parallel partitions for SPMD lowering.
    -   `enable-insert-explicit-collectives` (default `false`): legacy toggle to
        lower reshards to collectives when `partitioner-stage=unspecified`.
    -   `enable-per-instruction-partitioning` (default `false`) and
        `per-instruction-partitioning-filter` (default `""`): selective per-op
        partitioning mode.
    -   `avoid-export-for-partitioning` (default `false`): keep shardings and
        constraints suitable for another round of propagation instead of
        partitioning.
    -   `inline-meshes` (default `true`): inline `@mesh` symbol references into
        `#sdy.sharding` attributes via `-sdy-inline-meshes` (see
        [SDY common passes](sdy_common_passes.md)).
    -   `update-non-divisible-input-output-shardings` (default `true`): trim
        non-divisible and sub-axis shardings on function inputs and outputs.
    -   `unflatten-call-graph` (default `false` for standalone export): after
        closing shardings, merge clones of the same function only if their
        manual axes and input/output shardings match and their sharded bodies
        are equivalent. Export then runs symbol DCE on the entire module, which
        can remove unreferenced `private` or `nested` entry points. Setting
        `avoid-export-for-partitioning=true` does not skip either pass.
    -   `mark-partial-result-with-unreduced-axes` (default `false`): mark
        partial reduction results with `unreduced` axes instead of inserting
        immediate all-reduces (automatically enabled when `partitioner-stage` is
        set).
    -   `keep-sharding-rules` (default `false`): retain `sdy.sharding_rule`
        attributes after export.
    -   `dump-directory` (default `""`), `dump-sharding-origins` (default
        `false`), and `dump-propagation-edges` (default `false`): dump
        intermediate MLIR modules and propagation debug metadata.
    -   `avoid-reshards-on-calls` (default `false`), `rng-bit-generator-unsafe`
        (default `true`), and `verify-single-mesh-consistency` (default `true`
        in debug builds, `false` in release builds): control call reshards, RNG
        partitioning behavior, and single-mesh verification.
