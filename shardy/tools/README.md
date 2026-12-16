# Shardy CLI Tools

Command-line MLIR drivers for running SDY and MPMD passes and for serializing
or deserializing SDY bytecode.

## Tools

| Bazel target | Purpose |
| :--- | :--- |
| `//shardy/tools:sdy_opt` | MLIR pass driver registering standard MLIR dialects/passes, `quant`, `func` extensions, and all SDY dialects, passes, and pipelines (`sdy-import-pipeline`, `sdy-propagation-pipeline`, `sdy-export-pipeline`). |
| `//shardy/tools:mpmd_opt` | MLIR pass driver registering everything in `sdy_opt` plus `chlo` and all MPMD dialects, passes, and pipelines (`mpmd-import-pipeline`, `mpmd-infer-mesh-pipeline`, `mpmd-optimize-pipeline`, `mpmd-sharding-propagation-pipeline`, `mpmd-export-pipeline`). |
| `//shardy/tools:sdy_translate` | MLIR translation tool for serializing and deserializing SDY bytecode artifacts (`--serialize`, `--deserialize`, `--strip-debuginfo`, `--target-version=<M.m.p>`). |

## Examples

Build all tools:

```sh
bazel build -c opt //shardy/tools/...
```

Run SDY propagation on an MLIR file:

```sh
./bazel-bin/shardy/tools/sdy_opt \
  --pass-pipeline='builtin.module(sdy-propagation-pipeline)' \
  input.mlir
```

Run the full SDY SPMD partitioner on a propagated module:

```sh
./bazel-bin/shardy/tools/sdy_opt \
  --pass-pipeline='builtin.module(sdy-export-pipeline{partitioner-stage=convert-global-to-local replica-count=1 partition-count=8})' \
  propagated.mlir
```

Run MPMD import, optimization, sharding propagation, and export:

```sh
./bazel-bin/shardy/tools/mpmd_opt \
  --pass-pipeline='builtin.module(mpmd-import-pipeline{name-to-mesh-assignment=stage1@m1,stage2@m2},mpmd-optimize-pipeline{pipeline-schedule=1F1B},mpmd-sharding-propagation-pipeline,mpmd-export-pipeline)' \
  input.mlir
```

Serialize and deserialize SDY bytecode (for compatibility testing):

```sh
./bazel-bin/shardy/tools/sdy_translate --serialize --strip-debuginfo \
  --target-version=0.0.2 input.mlir > out.mlir.bc

./bazel-bin/shardy/tools/sdy_translate --deserialize out.mlir.bc
```
