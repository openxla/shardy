# Shardy

Shardy is an MLIR-based tensor partitioning system for all dialects. Built from
the collaboration of both the [GSPMD](https://arxiv.org/abs/2105.04663) and
[PartIR](https://arxiv.org/abs/2401.11202) teams, it incorporates the best of
both systems, and the shared experience of both teams and users.

## Benefits

-   More control and predictability for users by combining GSPMD's propagation
    with PartIR's incremental partitioning.
-   New features driven by shared experience, such as sub-axis splitting for
    operations like `reshape`, which often generate extra communication unless
    users work around them manually.
-   Better usability and debuggability to increase end-user velocity, including
    an axis-based sharding representation, sharding origin tracking, and
    propagation edge tracing.
-   A clean, open-source codebase built on MLIR, with dialect-agnostic
    interfaces that let any dialect participate in sharding propagation and
    partitioning.

## Components

-   [Sharding Representation](sharding_representation.md): An axis-based
    sharding representation bound to one or more logical meshes (named,
    inlined, or single-device). It supports open and closed dimension shardings,
    sub-axes, explicit replicated and unreduced axes, and per-dimension
    priorities for incremental partitioning.
-   [Compiler APIs](compiler_api.md): Compiler operations and attributes used
    alongside the sharding representation to guide sharding propagation:
    -   Input and output shardings: attach shardings to function arguments or
        results to specify how tensors enter or leave a function.
    -   Sharding Constraint (`sdy.sharding_constraint`): attach a sharding to
        an intermediate tensor (or a subset of its uses).
    -   Sharding Group (`sdy.sharding_group`): group multiple tensors by a
        `group_id` so they receive the same sharding.
    -   Propagation Barrier (`sdy.propagation_barrier`): restrict propagation
        direction (forward, backward, or none) across a tensor boundary.
    -   Named Computation (`sdy.named_computation`): group operations into a
        named sub-computation with explicit input and output shardings.
    -   Manual Computation (`sdy.manual_computation`): enclose a manually
        partitioned sub-computation over a subset of mesh axes, where tensor
        shapes inside the body are local with respect to those manual axes.
    -   Explicit Reshard (`sdy.reshard`): explicitly reshard a tensor from its
        current sharding to a target sharding.
-   [Sharding Propagation](propagation.md): A propagation algorithm that
    combines user priorities and sharding constraints with op-based priorities
    and conflict-resolution heuristics, along with conservative propagation and
    debug metadata for inspecting sharding origins and propagation edges:
    -   User-defined priorities (for example, batch parallelism before ZeRO).
    -   Op-based priorities (for example, elementwise ops before contractions).
    -   Fine-grained conflict-resolution heuristics (for example, preferring
        larger or batch dimensions).
-   [SPMD Partitioner](spmd_partitioner.md): An MLIR-based SPMD partitioner,
    ready for use, that lowers propagated shardings into an SPMD program with
    per-device local tensor shapes. It inserts explicit reshards, resolves
    permutation factors with halo exchanges, lowers and optimizes collectives,
    pads non-divisible dimensions, resolves single-device shardings, and
    converts global shapes to local shapes. Callers can also stop at earlier
    partitioner stages to interoperate with GSPMD.
-   [Automatic Partitioner](automatic_partitioner.md): An extension hook
    (`AutoPartitionerRegistry`) for running a cost-model-driven automatic
    partitioner after user sharding propagation.
-   [Dialect-Agnostic Interfaces](dialect_agnostic_sharding.md): MLIR
    interfaces (`ShardingRuleOpInterface`, `ShardableDataFlowOpInterface`,
    `PartitioningOpInterface`, and `CollectiveOpInterface`) for integrating
    custom dialects into propagation and partitioning.
-   [Shardy MPMD](mpmd/overview.md): A multi-mesh MPMD dialect, pass pipeline
    (mesh inference, pipeline scheduling, intra-mesh SDY propagation, and
    fragment export), and JAX frontend for partitioning programs across
    multiple homogeneous or heterogeneous meshes.

## Code repository

The Shardy code is available at <https://github.com/openxla/shardy>. Report
issues or request features on
[GitHub Issues](https://github.com/openxla/shardy/issues), or join discussions
on the [OpenXLA Discord](https://discord.gg/ZKXq7b3V8A).
