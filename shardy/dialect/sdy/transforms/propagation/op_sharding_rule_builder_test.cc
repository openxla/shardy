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

#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_builder.h"

#include <cstdint>

#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/testing_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace mlir {
namespace sdy {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

class OpShardingRuleBuilderTest : public ShardyTestBase {
 protected:
  Type createTensorType(llvm::ArrayRef<int64_t> shape) {
    return RankedTensorType::get(shape, Float32Type::get(&context));
  }
};

TEST_F(OpShardingRuleBuilderTest,
       UnmappedDimsSynthesizeSizeOneNeedReplicationFactors) {
  OpShardingRuleBuilder builder(
      TypeRange{createTensorType({4, 8}), createTensorType({4, 6})},
      TypeRange{createTensorType({4, 14})}, &context);
  builder.addFactor(/*dim=*/0, /*factorSize=*/4);

  OpShardingRuleAttr rule = builder.build();

  EXPECT_THAT(rule.getFactorSizes(), ElementsAre(4, 1, 1, 1));
  EXPECT_THAT(rule.getNeedReplicationFactors(), ElementsAre(1, 2, 3));
  EXPECT_THAT(rule.getReductionFactors(), IsEmpty());
  EXPECT_THAT(rule.getPermutationFactors(), IsEmpty());
  EXPECT_THAT(rule.getBlockedPropagationFactors(), IsEmpty());

  ASSERT_EQ(rule.getNumOperands(), 2);
  ASSERT_EQ(rule.getNumResults(), 1);
  ASSERT_EQ(rule.getOperandMapping(0).getRank(), 2);
  ASSERT_EQ(rule.getOperandMapping(1).getRank(), 2);
  ASSERT_EQ(rule.getResultMapping(0).getRank(), 2);

  EXPECT_THAT(rule.getOperandMapping(0).getDimMappings()[0].getFactorIndices(),
              ElementsAre(0));
  EXPECT_THAT(rule.getOperandMapping(0).getDimMappings()[1].getFactorIndices(),
              ElementsAre(1));
  EXPECT_THAT(rule.getOperandMapping(1).getDimMappings()[0].getFactorIndices(),
              ElementsAre(0));
  EXPECT_THAT(rule.getOperandMapping(1).getDimMappings()[1].getFactorIndices(),
              ElementsAre(2));
  EXPECT_THAT(rule.getResultMapping(0).getDimMappings()[0].getFactorIndices(),
              ElementsAre(0));
  EXPECT_THAT(rule.getResultMapping(0).getDimMappings()[1].getFactorIndices(),
              ElementsAre(3));
}

TEST_F(OpShardingRuleBuilderTest, BuildDoesNotMutateBuilderState) {
  OpShardingRuleBuilder builder(TypeRange{createTensorType({4, 8})},
                                TypeRange{createTensorType({4, 8})}, &context);
  builder.addFactor(/*dim=*/0, /*factorSize=*/4);

  OpShardingRuleAttr firstRule = builder.build();
  EXPECT_THAT(firstRule.getFactorSizes(), ElementsAre(4, 1, 1));
  EXPECT_THAT(firstRule.getNeedReplicationFactors(), ElementsAre(1, 2));
  ASSERT_EQ(firstRule.getOperandMapping(0).getRank(), 2);
  ASSERT_EQ(firstRule.getResultMapping(0).getRank(), 2);
  EXPECT_THAT(
      firstRule.getOperandMapping(0).getDimMappings()[1].getFactorIndices(),
      ElementsAre(1));
  EXPECT_THAT(
      firstRule.getResultMapping(0).getDimMappings()[1].getFactorIndices(),
      ElementsAre(2));

  // Map the previously unmapped dimension and rebuild. Neither factorSizes nor
  // needReplicationFactors from the first build may leak into the second rule.
  builder.addFactor(/*dim=*/1, /*factorSize=*/8);
  OpShardingRuleAttr secondRule = builder.build();

  EXPECT_THAT(secondRule.getFactorSizes(), ElementsAre(4, 8));
  EXPECT_THAT(secondRule.getNeedReplicationFactors(), IsEmpty());
  ASSERT_EQ(secondRule.getOperandMapping(0).getRank(), 2);
  ASSERT_EQ(secondRule.getResultMapping(0).getRank(), 2);
  EXPECT_THAT(
      secondRule.getOperandMapping(0).getDimMappings()[1].getFactorIndices(),
      ElementsAre(1));
  EXPECT_THAT(
      secondRule.getResultMapping(0).getDimMappings()[1].getFactorIndices(),
      ElementsAre(1));
}

TEST_F(OpShardingRuleBuilderTest,
       PreservesAscendingNeedReplicationOrderWithExistingFactors) {
  OpShardingRuleBuilder builder(TypeRange{createTensorType({2, 3, 5, 7})},
                                TypeRange{createTensorType({2, 3, 5, 7})},
                                &context);
  builder.addFactor(/*dim=*/0, /*factorSize=*/2, FactorType::kNeedReplication)
      .addFactor(/*dim=*/1, /*factorSize=*/3, FactorType::kPassThrough)
      .addFactor(/*dim=*/2, /*factorSize=*/5, FactorType::kNeedReplication);

  OpShardingRuleAttr firstRule = builder.build();
  EXPECT_THAT(firstRule.getFactorSizes(), ElementsAre(2, 3, 5, 1, 1));
  EXPECT_THAT(firstRule.getNeedReplicationFactors(), ElementsAre(0, 2, 3, 4));
  ASSERT_EQ(firstRule.getOperandMapping(0).getRank(), 4);
  ASSERT_EQ(firstRule.getResultMapping(0).getRank(), 4);
  EXPECT_THAT(
      firstRule.getOperandMapping(0).getDimMappings()[3].getFactorIndices(),
      ElementsAre(3));
  EXPECT_THAT(
      firstRule.getResultMapping(0).getDimMappings()[3].getFactorIndices(),
      ElementsAre(4));

  // Add a non-need-replication factor for dim 3 and rebuild to verify existing
  // needReplicationFactors entries are preserved while synthesized ones are
  // removed.
  builder.addFactor(/*dim=*/3, /*factorSize=*/7, FactorType::kPermutation);
  OpShardingRuleAttr secondRule = builder.build();
  EXPECT_THAT(secondRule.getFactorSizes(), ElementsAre(2, 3, 5, 7));
  EXPECT_THAT(secondRule.getNeedReplicationFactors(), ElementsAre(0, 2));
  EXPECT_THAT(secondRule.getPermutationFactors(), ElementsAre(3));
  ASSERT_EQ(secondRule.getOperandMapping(0).getRank(), 4);
  ASSERT_EQ(secondRule.getResultMapping(0).getRank(), 4);
  EXPECT_THAT(
      secondRule.getOperandMapping(0).getDimMappings()[3].getFactorIndices(),
      ElementsAre(3));
  EXPECT_THAT(
      secondRule.getResultMapping(0).getDimMappings()[3].getFactorIndices(),
      ElementsAre(3));
}

}  // namespace
}  // namespace sdy
}  // namespace mlir
