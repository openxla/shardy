# MPMD Dialect

The `mpmd` dialect implements Multiple Program, Multiple Data (MPMD)
partitioning in Shardy, allowing a single MLIR computation graph to be split
across multiple SPMD device meshes (homogeneous or heterogeneous) connected by
explicit `mpmd.transfer` operations.

## Directory Layout

-   `ir/`: MPMD dialect definition, `!mpmd.mesh_tensor` type, `#mpmd.topology`
    and origin attributes, operations (`mpmd.named_computation`,
    `mpmd.named_tensor`, `mpmd.fragment`, `mpmd.fragment_call`,
    `mpmd.transfer`, `mpmd.for`, `mpmd.call`, `mpmd.broadcast`, `mpmd.reduce`,
    `mpmd.assign`, `mpmd.unassign`, `mpmd.return`), verifiers, and
    canonicalization patterns.
-   `transforms/import/`: Import pipeline (`mpmd-import-pipeline`) and mesh
    inference (`mpmd-infer-mesh-pipeline`).
-   `transforms/optimize/`: Pipeline scheduling (`mpmd-optimize-pipeline`),
    fragment rematerialization, and rule-based scheduling.
-   `transforms/sharding_propagation/`: Intra-mesh SDY sharding propagation
    (`mpmd-sharding-propagation-pipeline`).
-   `transforms/export/`: Layout/aliasing/donation/offload marking, validation,
    and lowering to `mpmd.fragment_call` (`mpmd-export-pipeline`).
-   `transforms/common/`: Shared fragment merging, DCE/dedup, call inlining,
    and transfer utilities.

## Usage and Documentation

Run MPMD passes and pipelines with `mpmd_opt` (`//shardy/tools:mpmd_opt`):

```bash
bazel run //shardy/tools:mpmd_opt -- --pass-pipeline='builtin.module(mpmd-import-pipeline{name-to-mesh-assignment=stage1@m1,stage2@m2},mpmd-optimize-pipeline{pipeline-schedule=1F1B},mpmd-sharding-propagation-pipeline,mpmd-export-pipeline)' input.mlir
```

See also:

-   Dialect and pass references: `docs/mpmd/` (published at
    <https://openxla.org/shardy/mpmd/mpmd_dialect>)
-   JAX MPMD frontend: `shardy/integrations/python/jax/mpmd/README.md`
-   Original design proposal: `rfcs/2025-06-18-mpmd-rfc.md`
