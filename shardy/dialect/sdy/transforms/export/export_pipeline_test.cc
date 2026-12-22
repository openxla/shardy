/* Copyright 2026 The Shardy Authors.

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

#include <cstddef>
#include <string>

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/testing_utils.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/export/partitioner_pipeline.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"
#include "shardy/dialect/sdy/transforms/propagation/passes.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace mlir {
namespace sdy {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

constexpr const char* kVerifySingleMeshPassName =
    "sdy-verify-single-mesh-consistency";

std::string getTextualPipeline(const PassManager& pm) {
  std::string pipeline;
  llvm::raw_string_ostream os(pipeline);
  pm.printAsTextualPipeline(os);
  return pipeline;
}

class ExportPipelineTest : public ShardyTestBase {};

TEST_F(ExportPipelineTest, VerifySingleMeshConsistencyDefaultMatchesBuild) {
  ExportOptions exportOptions;
  PropagationOptions propagationOptions;
#ifndef NDEBUG
  EXPECT_TRUE(exportOptions.verifySingleMeshConsistency);
  EXPECT_TRUE(propagationOptions.verifySingleMeshConsistency);
#else
  EXPECT_FALSE(exportOptions.verifySingleMeshConsistency);
  EXPECT_FALSE(propagationOptions.verifySingleMeshConsistency);
#endif
}

TEST_F(ExportPipelineTest, ExportPipelineVerifySingleMeshConsistencyGating) {
  {
    PassManager pm(&context, ModuleOp::getOperationName());
    ExportOptions options;
    options.enableInsertExplicitCollectives = true;
    options.verifySingleMeshConsistency = true;
    addExportPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm), HasSubstr(kVerifySingleMeshPassName));
  }

  {
    PassManager pm(&context, ModuleOp::getOperationName());
    ExportOptions options;
    options.partitionerStage = PartitionerStage::kReshardToCollectives;
    options.verifySingleMeshConsistency = true;
    addExportPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm), HasSubstr(kVerifySingleMeshPassName));
  }

  {
    PassManager pm(&context, ModuleOp::getOperationName());
    ExportOptions options;
    options.enableInsertExplicitCollectives = true;
    options.verifySingleMeshConsistency = false;
    addExportPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm),
                Not(HasSubstr(kVerifySingleMeshPassName)));
  }

  {
    PassManager pm(&context, ModuleOp::getOperationName());
    ExportOptions options;
    options.enableInsertExplicitCollectives = false;
    options.partitionerStage = PartitionerStage::kUnspecified;
    options.verifySingleMeshConsistency = true;
    addExportPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm),
                Not(HasSubstr(kVerifySingleMeshPassName)));
  }

  {
    PassManager pm(&context, ModuleOp::getOperationName());
    ExportOptions options;
    options.avoidExportForPartitioning = true;
    options.enableInsertExplicitCollectives = true;
    options.verifySingleMeshConsistency = true;
    addExportPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm),
                Not(HasSubstr(kVerifySingleMeshPassName)));
  }
}

TEST_F(ExportPipelineTest,
       PropagationPipelineForwardsVerifySingleMeshConsistency) {
  {
    PassManager pm(&context, ModuleOp::getOperationName());
    PropagationOptions options;
    options.enableInsertExplicitCollectives = true;
    options.verifySingleMeshConsistency = true;
    addPropagationPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm), HasSubstr(kVerifySingleMeshPassName));
  }

  {
    PassManager pm(&context, ModuleOp::getOperationName());
    PropagationOptions options;
    options.enableInsertExplicitCollectives = true;
    options.verifySingleMeshConsistency = false;
    addPropagationPipeline(pm, options);
    EXPECT_THAT(getTextualPipeline(pm),
                Not(HasSubstr(kVerifySingleMeshPassName)));
  }
}

TEST_F(ExportPipelineTest, ConstantCollectiveLabelGating) {
  auto countExport = [&](PartitionerStage stage,
                         bool explicitCollectives = false,
                         bool perInstruction = false) {
    PassManager pm(&context, ModuleOp::getOperationName());
    ExportOptions options;
    options.partitionerStage = stage;
    options.enableInsertExplicitCollectives = explicitCollectives;
    options.enablePerInstructionPartitioning = perInstruction;
    addExportPipeline(pm, options);
    return llvm::StringRef(getTextualPipeline(pm))
        .count(kConstantCollectiveLabel);
  };
  auto countPartitioner = [&](PartitionerStage stage, bool deviceCode) {
    PassManager pm(&context, ModuleOp::getOperationName());
    PartitionerPipelineOptions options;
    options.stage = stage;
    options.shardyGeneratesDeviceCode = deviceCode;
    addPartitionerPipeline(pm, options);
    return llvm::StringRef(getTextualPipeline(pm))
        .count(kConstantCollectiveLabel);
  };

  using Stage = PartitionerStage;
  EXPECT_EQ(countExport(Stage::kConvertGlobalToLocal), 2u);
  EXPECT_EQ(countExport(Stage::kUnspecified, /*explicitCollectives=*/true), 0u);
  EXPECT_EQ(countExport(Stage::kOptimizeCollectives), 0u);
  EXPECT_EQ(countExport(Stage::kConvertGlobalToLocal,
                        /*explicitCollectives=*/false,
                        /*perInstruction=*/true),
            0u);
  EXPECT_EQ(countPartitioner(Stage::kConvertGlobalToLocal, /*deviceCode=*/true),
            1u);
  EXPECT_EQ(
      countPartitioner(Stage::kConvertGlobalToLocal, /*deviceCode=*/false), 0u);
}

TEST_F(ExportPipelineTest, ExportPipelineSkipsUnflatteningByDefault) {
  PassManager pm(&context, ModuleOp::getOperationName());
  addExportPipeline(pm);
  std::string pipeline = getTextualPipeline(pm);

  EXPECT_THAT(pipeline, Not(HasSubstr("sdy-unflatten-call-graph")));
  EXPECT_THAT(pipeline, Not(HasSubstr("symbol-dce")));
}

TEST_F(ExportPipelineTest, ExportPipelineUnflattenCallGraphOrdering) {
  PassManager pm(&context, ModuleOp::getOperationName());
  ExportOptions options;
  options.unflattenCallGraph = true;
  addExportPipeline(pm, options);
  std::string pipeline = getTextualPipeline(pm);

  EXPECT_EQ(llvm::StringRef(pipeline).count("sdy-unflatten-call-graph"), 1u);
  EXPECT_THAT(pipeline, HasSubstr("verify-body-equivalence=true"));
  EXPECT_EQ(llvm::StringRef(pipeline).count("symbol-dce"), 1u);
  size_t closePos = pipeline.find("sdy-close-shardings");
  size_t unflattenPos = pipeline.find("sdy-unflatten-call-graph");
  size_t dcePos = pipeline.find("symbol-dce");
  size_t insertReshardsPos = pipeline.find("sdy-insert-explicit-reshards");
  EXPECT_NE(closePos, std::string::npos);
  EXPECT_NE(insertReshardsPos, std::string::npos);
  EXPECT_LT(closePos, unflattenPos);
  EXPECT_LT(unflattenPos, dcePos);
  EXPECT_LT(dcePos, insertReshardsPos);
}

TEST_F(ExportPipelineTest, ExportPipelineUnflattensWithoutPartitioning) {
  PassManager pm(&context, ModuleOp::getOperationName());
  ExportOptions options;
  options.unflattenCallGraph = true;
  options.avoidExportForPartitioning = true;
  addExportPipeline(pm, options);
  std::string pipeline = getTextualPipeline(pm);

  size_t unflattenPos = pipeline.find("sdy-unflatten-call-graph");
  size_t dcePos = pipeline.find("symbol-dce");
  EXPECT_LT(pipeline.find("sdy-close-shardings"), unflattenPos);
  EXPECT_THAT(pipeline, HasSubstr("verify-body-equivalence=true"));
  EXPECT_LT(unflattenPos, dcePos);
  EXPECT_NE(dcePos, std::string::npos);
  EXPECT_THAT(pipeline, Not(HasSubstr("sdy-insert-explicit-reshards")));
}

TEST_F(ExportPipelineTest, PropagationPipelineUnflattensExactlyOnce) {
  PassManager pm(&context, ModuleOp::getOperationName());
  addPropagationPipeline(pm);
  std::string pipeline = getTextualPipeline(pm);

  EXPECT_EQ(llvm::StringRef(pipeline).count("sdy-unflatten-call-graph"), 1u);
}

}  // namespace
}  // namespace sdy
}  // namespace mlir
