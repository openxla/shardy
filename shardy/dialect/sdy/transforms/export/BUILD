# The SDY export passes and pipeline.

load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

td_library(
    name = "passes_td_files",
    srcs = [
        "passes.td",
    ],
    deps = ["@llvm-project//mlir:PassBaseTdFiles"],
)

gentbl_cc_library(
    name = "passes_inc",
    tbl_outs = {
        "passes.h.inc": [
            "-gen-pass-decls",
            "-name=SdyExport",
        ],
        "g3doc/sdy_export_passes.md": ["-gen-pass-doc"],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "passes.td",
    deps = [":passes_td_files"],
)

cc_library(
    name = "passes",
    srcs = [
        "close_shardings.cc",
        "constant_or_scalar_merger.cc",
        "convert_global_to_local.cc",
        "drop_sharding_and_mesh.cc",
        "drop_sharding_rules.cc",
        "export_pipeline.cc",
        "insert_explicit_reshards.cc",
        "insert_func_call_reshards.cc",
        "optimize_collectives.cc",
        "optimize_collectives_util.cc",
        "pad_for_divisibility.cc",
        "partitioner_pipeline.cc",
        "per_instruction_partitioning.cc",
        "propagate_to_func_results.cc",
        "remove_ag_rs_for_cmv1.cc",
        "remove_propagation_barriers.cc",
        "remove_propagation_debug_info.cc",
        "remove_sharding_groups.cc",
        "remove_sub_axes_in_input_output_shardings.cc",
        "reshard_to_collectives.cc",
        "resolve_permutation_factors.cc",
        "resolve_single_device_sharding.cc",
        "sharding_constraint_to_reshard.cc",
        "sink_data_flow_edges.cc",
        "sink_func_data_flow_edges.cc",
        "unflatten_call_graph.cc",
        "update_non_divisible_input_output_shardings.cc",
        "verify_single_mesh_consistency.cc",
        "verify_unreduced_axes.cc",
    ],
    hdrs = [
        "optimize_collectives_util.h",
        "partitioner_pipeline.h",
        "passes.h",
    ],
    deps = [
        ":explicit_reshards_util",
        ":passes_inc",
        ":utils",
        "//shardy/common:file_utils",
        "//shardy/common:logging",
        "//shardy/dialect/sdy/ir:axis_list_ref",
        "//shardy/dialect/sdy/ir:dialect",
        "//shardy/dialect/sdy/transforms/common:op_properties",
        "//shardy/dialect/sdy/transforms/common:partitioner_stage",
        "//shardy/dialect/sdy/transforms/common:passes",
        "//shardy/dialect/sdy/transforms/common:sharding_walker",
        "//shardy/dialect/sdy/transforms/common:util",
        "//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_registry",
        "//shardy/dialect/sdy/transforms/propagation:sharding_projection",
        "//shardy/dialect/sdy/transforms/propagation:utils",
        "//shardy/dialect/sdy/transforms/propagation/debugging:source_sharding",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Rewrite",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:stablehlo_type_inference",
    ],
)

cc_library(
    name = "explicit_reshards_util",
    srcs = ["explicit_reshards_util.cc"],
    hdrs = ["explicit_reshards_util.h"],
    deps = [
        ":utils",
        "//shardy/common:file_utils",
        "//shardy/common:logging",
        "//shardy/dialect/sdy/ir:axis_list_ref",
        "//shardy/dialect/sdy/ir:dialect",
        "//shardy/dialect/sdy/transforms/common:op_properties",
        "//shardy/dialect/sdy/transforms/common:sharding_walker",
        "//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_registry",
        "//shardy/dialect/sdy/transforms/propagation:sharding_projection",
        "//shardy/dialect/sdy/transforms/propagation/debugging:source_sharding",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Rewrite",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
    ],
)

cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    deps = [
        "//shardy/common:logging",
        "//shardy/dialect/sdy/ir:dialect",
        "//shardy/dialect/sdy/transforms/common:partitioner_stage",
        "//shardy/dialect/sdy/transforms/common:propagation_options",
        "//shardy/dialect/sdy/transforms/common:util",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_test(
    name = "reshard_to_collectives_optimality_test",
    size = "medium",
    srcs = ["reshard_to_collectives_optimality_test.cc"],
    shard_count = 6,
    deps = [
        ":passes",
        "//shardy/dialect/sdy/ir:dialect",
        "//shardy/dialect/sdy/ir:register",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
    ],
)

cc_test(
    name = "utils_test",
    srcs = ["utils_test.cc"],
    deps = [
        ":utils",
        "//shardy/dialect/sdy/ir:dialect",
        "//shardy/dialect/sdy/ir:testing_utils",
        "//shardy/dialect/sdy/transforms/common:partitioner_stage",
        "//shardy/dialect/sdy/transforms/common:propagation_options",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Support",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_test(
    name = "export_pipeline_test",
    srcs = ["export_pipeline_test.cc"],
    deps = [
        ":passes",
        "//shardy/dialect/sdy/ir:dialect",
        "//shardy/dialect/sdy/ir:testing_utils",
        "//shardy/dialect/sdy/transforms/common:partitioner_stage",
        "//shardy/dialect/sdy/transforms/common:propagation_options",
        "//shardy/dialect/sdy/transforms/propagation:auto_partitioner_registry",
        "//shardy/dialect/sdy/transforms/propagation:passes",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:Support",
    ],
)
