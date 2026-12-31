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

#include <string>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/Passes.h"
#include "shardy/common/file_utils.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/passes.h"
#include "shardy/dialect/sdy/transforms/export/partitioner_pipeline.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"
#include "shardy/dialect/sdy/transforms/export/utils.h"

namespace mlir {
namespace sdy {

namespace {

void runShardyPartitioner(OpPassManager& pm, int& dumpIndex,
                          const ExportOptions& options) {
  InsertExplicitReshardsPassOptions passOptions;
  passOptions.enableFullVersion =
      options.enableInsertExplicitCollectives ||
      options.partitionerStage != PartitionerStage::kUnspecified;
  passOptions.markPartialResultWithUnreducedAxes =
      options.markPartialResultWithUnreducedAxes ||
      options.partitionerStage != PartitionerStage::kUnspecified;
  bool shardyGeneratesDeviceCode = sdy::shardyGeneratesDeviceCode(
      options.avoidExportForPartitioning,
      options.enablePerInstructionPartitioning, options.partitionerStage);
  passOptions.shardyGeneratesDeviceCode = shardyGeneratesDeviceCode;
  pm.addNestedPass<func::FuncOp>(createInsertExplicitReshardsPass(passOptions));
  if (passOptions.enableFullVersion && options.verifySingleMeshConsistency) {
    pm.addPass(createVerifySingleMeshConsistencyPass());
  }

  if (options.enablePerInstructionPartitioning) {
    SDY_CHECK(options.partitionerStage ==
              PartitionerStage::kConvertGlobalToLocal);
    pm.addPass(mlir::sdy::createSaveModuleOpPass(
        options.dumpDirectory, "before_per_instruction_partitioning",
        dumpIndex++));
    PerInstructionPartitioningPassOptions perInstructionOptions;
    perInstructionOptions.filter = options.perInstructionPartitioningFilter;
    perInstructionOptions.replicaCount = options.replicaCount;
    perInstructionOptions.partitionCount = options.partitionCount;
    perInstructionOptions.rngBitGeneratorUnsafe = options.rngBitGeneratorUnsafe;
    pm.addPass(createPerInstructionPartitioningPass(perInstructionOptions));
    pm.addPass(mlir::sdy::createSaveModuleOpPass(
        options.dumpDirectory, "after_per_instruction_partitioning",
        dumpIndex++));
  } else if (options.partitionerStage != PartitionerStage::kUnspecified) {
    // `partitionerStage` takes precedence over
    // `enableInsertExplicitCollectives`, which will be ignored if the former is
    // specified by user.
    pm.addPass(mlir::sdy::createSaveModuleOpPass(
        options.dumpDirectory, "after_explicit_reshards", dumpIndex++));
    addCanonicalizerPass(pm, kReshardLabel);
    PartitionerPipelineOptions pipelineOptions;
    pipelineOptions.stage = options.partitionerStage;
    pipelineOptions.replicaCount = options.replicaCount;
    pipelineOptions.partitionCount = options.partitionCount;
    pipelineOptions.rngBitGeneratorUnsafe = options.rngBitGeneratorUnsafe;
    pipelineOptions.shardyGeneratesDeviceCode = shardyGeneratesDeviceCode;
    addPartitionerPipeline(pm, pipelineOptions);
  } else if (options.enableInsertExplicitCollectives) {
    pm.addPass(mlir::sdy::createSaveModuleOpPass(
        options.dumpDirectory, "after_explicit_reshards", dumpIndex++));
    addCanonicalizerPass(pm, kReshardLabel);
    pm.addNestedPass<func::FuncOp>(createReshardToCollectivesPass());
    pm.addNestedPass<func::FuncOp>(createOptimizeCollectivesPass());
  }

  // NOTE: ReshardToCollectives pass above generates all-slice collectives,
  // which during the canonicalizer below may be converted to reduce scatters
  // by potentially fusing with preceding all-reduces, which are inserted
  // during InsertExplicitReshards pass.
  SmallVector<std::string> collectiveLabels = {kCollectiveLabel};
  // Only fold collectives on iota and constant when Shardy generates
  // device-local code, so GSPMD still sees explicit collectives (e.g., for
  // scatter/gather partitioning).
  if (shardyGeneratesDeviceCode) {
    collectiveLabels.push_back(kIotaCollectiveLabel);
    collectiveLabels.push_back(kConstantCollectiveLabel);
  }
  addCanonicalizerPass(pm, collectiveLabels);

  if (options.partitionerStage == PartitionerStage::kUnspecified &&
      options.enableInsertExplicitCollectives &&
      options.removeAllGatherReduceScatterForCMV1) {
    pm.addNestedPass<func::FuncOp>(
        createRemoveAllGatherReduceScatterForCMV1Pass());
  }
  pm.addPass(mlir::sdy::createSaveModuleOpPass(
      options.dumpDirectory, "after_partitioner_passes", dumpIndex++));
}

}  // namespace

void addExportPipeline(OpPassManager& pm, int& dumpIndex,
                       const ExportOptions& options) {
  pm.addNestedPass<func::FuncOp>(createConstantOrScalarMergerPass());
  pm.addNestedPass<func::FuncOp>(
      createSinkDataFlowEdgesPass(SinkDataFlowEdgesPassOptions{
          /*sinkDebugShardingOrigins=*/options.dumpShardingOrigins,
          /*sinkDebugPropagationEdgeSharding=*/options.dumpPropagationEdges}));
  if (!options.avoidExportForPartitioning) {
    pm.addPass(createRemoveShardingGroupsPass());
    pm.addPass(createRemovePropagationBarriersPass());
    pm.addNestedPass<func::FuncOp>(createShardingConstraintToReshardPass());
  }
  if (options.updateNonDivisibleInputOutputShardings) {
    pm.addPass(createUpdateNonDivisibleInputOutputShardingsPass());
    pm.addPass(createRemoveSubAxesInInputOutputShardingsPass());
  }
  pm.addPass(createCloseShardingsPass());
  if (options.unflattenCallGraph) {
    // Truncating non-divisible boundaries can make signatures match even
    // when the function bodies still have different shardings.
    UnflattenCallGraphPassOptions unflattenOptions;
    unflattenOptions.verifyBodyEquivalence = true;
    pm.addPass(createUnflattenCallGraphPass(unflattenOptions));
    pm.addPass(createSymbolDCEPass());
  }

  // We dump the module after propagation at this point, since the export passes
  // before are removing internal implementation details of the propagation
  // itself and make the module more readable.
  pm.addPass(mlir::sdy::createSaveModuleOpPass(
      options.dumpDirectory, "after_propagation", dumpIndex++));

  // TODO(enver, tomnatan): Consider having a pipeline specifically for
  // reshards/collectives.
  if (!options.avoidExportForPartitioning) {
    runShardyPartitioner(pm, dumpIndex, options);
  }
  if (options.dumpPropagationEdges || options.dumpShardingOrigins) {
    pm.addPass(createRemovePropagationDebugInfoPass());
  }
  if (!options.keepShardingRules) {
    pm.addNestedPass<func::FuncOp>(createDropShardingRulesPass());
  }
  if (!options.avoidExportForPartitioning && options.inlineMeshes) {
    pm.addPass(createInlineMeshesPass());
  }
}

void addExportPipeline(OpPassManager& pm, const ExportOptions& options) {
  int dumpIndex = 0;
  addExportPipeline(pm, dumpIndex, options);
}

void registerExportPipeline() {
  PassPipelineRegistration<ExportOptions>(
      "sdy-export-pipeline",
      "Run a sequence of export passes needed as a post-processing step for "
      "Shardy propagation",
      [](OpPassManager& pm, const ExportOptions& options) {
        int dumpIndex = 0;
        return addExportPipeline(pm, dumpIndex, options);
      });
}

}  // namespace sdy
}  // namespace mlir
