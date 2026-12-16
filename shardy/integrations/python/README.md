# Shardy Python Integrations

This directory contains two distinct Python layers:

1.  **MLIR Python IR bindings (`ir/`)**: Low-level nanobind + MLIR Python
    bindings built on top of the [C API](../c/README.md) for constructing and
    inspecting SDY and MPMD MLIR directly from Python.
2.  **JAX MPMD frontend (`jax/mpmd/`)**: High-level JAX API (`mpmd.jit`,
    `mpmd.named_computation`, `mpmd.make_config`, pipeline schedules) for
    authoring and partitioning MPMD JAX programs. See
    [`jax/mpmd/README.md`](jax/mpmd/README.md).

## MLIR Python IR bindings (`ir/`)

-   **SDY (`ir/sdy_module.cc`, `ir/sdy.py`)**: Exposes `register_dialect`,
    `CompatibilityRequirement` (`NONE`, `WEEK_4`, `WEEK_12`, `MAX`),
    `get_version_from_compatibility_requirement`, SDY enums
    (`PropagationDirection`, `EdgeNodeType`, `ReductionOp`), attribute classes
    (`MeshAxisAttr`, `MeshAttr`, `SubAxisInfoAttr`, `AxisRefAttr`,
    `DimensionShardingAttr`, `TensorShardingAttr`,
    `TensorShardingPerValueAttr`, `DimMappingAttr`, `TensorMappingAttr`,
    `OpShardingRuleAttr`, `ManualAxesAttr`), and generated op builders
    (`MeshOp`, `ShardingConstraintOp`, `ManualComputationOp`, `ReshardOp`,
    `ConstantOp`, `ReturnOp`, etc.).
-   **MPMD (`ir/mpmd/mpmd_module.cc`, `ir/mpmd/mpmd.py`)**: Exposes
    `register_dialect`, `UserOriginAttr`, and generated MPMD op builders
    (`NamedComputationOp`, `NamedTensorOp`, `ReturnOp`, etc.).

Note: standalone Bazel Python tests for the IR bindings are not yet enabled in
open-source GitHub CI.
