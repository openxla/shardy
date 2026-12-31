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

#ifndef SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_PASSES_H_
#define SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_PASSES_H_

// IWYU pragma: begin_keep

#include <stdbool.h>

#include <cstdint>
#include <memory>
#include <string>

#include "llvm/Support/CommandLine.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"

// IWYU pragma: end_keep

namespace mlir {
namespace sdy {

#define GEN_PASS_DECL
#define GEN_PASS_REGISTRATION
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

struct ExportOptions : public PassPipelineOptions<ExportOptions> {
  Option<int64_t> replicaCount{
      *this, "replica-count",
      llvm::cl::desc("Number of replicas (data parallelism)."),
      llvm::cl::init(1)};

  Option<int64_t> partitionCount{
      *this, "partition-count",
      llvm::cl::desc("Number of partitions (model parallelism)."),
      llvm::cl::init(1)};

  Option<std::string> dumpDirectory{
      *this, "dump-directory",
      llvm::cl::desc("Directory to dump intermediate MLIR modules."),
      llvm::cl::init("")};

  Option<bool> avoidExportForPartitioning{
      *this, "avoid-export-for-partitioning",
      llvm::cl::desc(
          "Avoid exporting the module for partitioning so that the module will "
          "be compatible for another round of propagation."),
      llvm::cl::init(false)};

  Option<bool> enableInsertExplicitCollectives{
      *this, "enable-insert-explicit-collectives",
      llvm::cl::desc("Enable inserting explicit collective ops during export."),
      llvm::cl::init(false)};

  Option<PartitionerStage> partitionerStage{
      *this, "partitioner-stage",
      llvm::cl::desc(
          "How far down the Shardy partitioner pipeline to run. Each stage "
          "also runs all earlier stages."),
      llvm::cl::init(PartitionerStage::kUnspecified),
      llvm::cl::values(
          clEnumValN(
              PartitionerStage::kUnspecified, "unspecified",
              "Delegates to legacy enable-insert-explicit-collectives flag"),
          clEnumValN(PartitionerStage::kResolvePermutationFactors,
                     "resolve-permutation-factors",
                     "Halo exchange for permutation factors"),
          clEnumValN(PartitionerStage::kReshardToCollectives,
                     "reshard-to-collectives",
                     "Full reshards and collective lowering"),
          clEnumValN(PartitionerStage::kOptimizeCollectives,
                     "optimize-collectives",
                     "Optimize collective communications"),
          clEnumValN(PartitionerStage::kPadForDivisibility,
                     "pad-for-divisibility", "Padding for divisibility"),
          clEnumValN(PartitionerStage::kResolveSingleDeviceSharding,
                     "resolve-single-device-sharding",
                     "Resolve single device sharding"),
          clEnumValN(PartitionerStage::kConvertGlobalToLocal,
                     "convert-global-to-local",
                     "Convert global shapes to local shapes"))};

  Option<bool> removeAllGatherReduceScatterForCMV1{
      *this, "remove-all-gather-reduce-scatter-for-cmv1",
      llvm::cl::desc("Remove all-gather and reduce-scatter ops for CMV1."),
      llvm::cl::init(false)};

  Option<bool> enablePerInstructionPartitioning{
      *this, "enable-per-instruction-partitioning",
      llvm::cl::desc("Enable selective per-instruction partitioning and "
                     "sdy.manual_computation wrapping."),
      llvm::cl::init(false)};

  Option<std::string> perInstructionPartitioningFilter{
      *this, "per-instruction-partitioning-filter",
      llvm::cl::desc("Filter string for selective partitioning (e.g. 'dot, "
                     "pad', 'selectLow=0, selectHigh=10, func=subroutine')."),
      llvm::cl::init("")};

  Option<bool> rngBitGeneratorUnsafe{
      *this, "rng-bit-generator-unsafe",
      llvm::cl::desc("Whether to allow unsafe partitioning of "
                     "stablehlo.rng_bit_generator."),
      llvm::cl::init(true)};

  Option<bool> keepShardingRules{
      *this, "keep-sharding-rules",
      llvm::cl::desc("Keep sdy.sharding_rule attrs."), llvm::cl::init(false)};

  Option<bool> dumpShardingOrigins{
      *this, "dump-sharding-origins",
      llvm::cl::desc("Sink sdy.sharding_origins attr."), llvm::cl::init(false)};

  Option<bool> dumpPropagationEdges{
      *this, "dump-propagation-edges",
      llvm::cl::desc("Sink sdy.propagation_edges attr."),
      llvm::cl::init(false)};

  Option<bool> avoidReshardsOnCalls{
      *this, "avoid-reshards-on-calls",
      llvm::cl::desc(
          "Avoid inserting explicit reshards/collectives for calls."),
      llvm::cl::init(false)};

  Option<bool> updateNonDivisibleInputOutputShardings{
      *this, "update-non-divisible-input-output-shardings",
      llvm::cl::desc("Update axes with non-divisible input/output shardings."),
      llvm::cl::init(true)};

  Option<bool> inlineMeshes{*this, "inline-meshes",
                            llvm::cl::desc("Inline meshes in shardings."),
                            llvm::cl::init(true)};

  Option<bool> markPartialResultWithUnreducedAxes{
      *this, "mark-partial-result-with-unreduced-axes",
      llvm::cl::desc(
          "Whether to mark partial reduction results with unreduced axes."),
      llvm::cl::init(false)};

  Option<bool> verifySingleMeshConsistency{
      *this, "verify-single-mesh-consistency",
      llvm::cl::desc("Verify single-mesh consistency after inserting "
                     "explicit reshards under full explicit resharding."),
#ifndef NDEBUG
      llvm::cl::init(true)
#else
      llvm::cl::init(false)
#endif
  };

  Option<bool> unflattenCallGraph{
      *this, "unflatten-call-graph",
      llvm::cl::desc(
          "Unflatten the call graph after closing shardings, then run "
          "whole-module symbol DCE. This can remove unreferenced private "
          "or nested entry points."),
      llvm::cl::init(false)};
};

// Adds a sequence of export passes needed as a post-processing step for SDY
// propagation.
//
// Takes the current index of the module dump, which will be included as a
// prefix in the file name, and incremented after each stage (dumped module).
void addExportPipeline(OpPassManager& pm, int& dumpIndex,
                       const ExportOptions& options = {});

// Same as above, but initializes a default dump index to 0.
void addExportPipeline(OpPassManager& pm, const ExportOptions& options = {});

// Register the sdy-export-pipeline.
void registerExportPipeline();

}  // namespace sdy
}  // namespace mlir

#endif  // SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_PASSES_H_
