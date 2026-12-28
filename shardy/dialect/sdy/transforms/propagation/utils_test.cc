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

#include "shardy/dialect/sdy/transforms/propagation/utils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/testing_utils.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include <gtest/gtest.h>

namespace mlir {
namespace sdy {
namespace {

class PropagationUtilsTest : public ShardyTestBase {};

TEST_F(PropagationUtilsTest, GetNonPlaceholderShardingRankZeroAndArity) {
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(R"mlir(
    sdy.mesh @mesh = <["a"=2, "b"=2]>
    func.func @main(
        %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}]>},
        %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>})
        -> (tensor<8xf32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<8xf32>) {
      %0:3 = stablehlo.custom_call @multi(%arg0) {
        sdy.sharding = #sdy.sharding_per_value<[
          <@mesh, [{?}]>, <@mesh, []>, <@mesh, [], replicated={"a"}>]>
      } : (tensor<8xf32>) -> (tensor<8xf32>, tensor<f32>, tensor<f32>)
      %1 = stablehlo.negate %arg1 {
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>
      } : tensor<f32>
      %2:2 = stablehlo.while(%iter0 = %arg0, %iter1 = %arg1)
          : tensor<8xf32>, tensor<f32>
          attributes {sdy.sharding = #sdy.sharding_per_value<[
            <@mesh, [{"a"}]>, <@mesh, []>]>}
          cond {
        %cond = stablehlo.compare LT, %iter1, %iter1
            : (tensor<f32>, tensor<f32>) -> tensor<i1>
        stablehlo.return %cond : tensor<i1>
      } do {
        %add = stablehlo.add %iter0, %iter0 : tensor<8xf32>
        stablehlo.return %add, %iter1 : tensor<8xf32>, tensor<f32>
      }
      return %0#0, %0#1, %0#2, %1, %2#0 :
          tensor<8xf32>, tensor<f32>, tensor<f32>, tensor<f32>, tensor<8xf32>
    }
  )mlir",
                                                             &context);
  ASSERT_TRUE(module);
  auto mainFunc = cast<func::FuncOp>(module->lookupSymbol("main"));
  auto it = mainFunc.getBody().front().begin();
  Operation* multiOp = &(*it++);
  Operation* singleOp = &(*it++);
  auto whileOp = cast<stablehlo::WhileOp>(*it);

  EXPECT_EQ(getNonPlaceholderSharding(mainFunc.getArgument(0)), nullptr);
  EXPECT_FALSE(hasNonPlaceholderSharding(mainFunc.getArgument(0)));
  EXPECT_TRUE(hasNonPlaceholderSharding(mainFunc.getArgument(1)));
  EXPECT_EQ(getNonPlaceholderSharding(mainFunc.getArgument(1)),
            getSharding(mainFunc.getArgument(1)));

  EXPECT_EQ(getNonPlaceholderSharding(multiOp->getResult(0)), nullptr);
  EXPECT_FALSE(hasNonPlaceholderSharding(multiOp->getResult(1)));
  EXPECT_EQ(getNonPlaceholderSharding(multiOp->getResult(1)), nullptr);
  EXPECT_TRUE(hasNonPlaceholderSharding(multiOp->getResult(2)));
  EXPECT_EQ(getNonPlaceholderSharding(multiOp->getResult(2)),
            getSharding(multiOp->getResult(2)));

  EXPECT_TRUE(hasNonPlaceholderSharding(singleOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(singleOp->getResult(0)),
            getSharding(singleOp->getResult(0)));

  // A block argument forwarded to a multi-result op retains its own
  // non-OpResult classification, while the multi-result op result itself is a
  // placeholder.
  EXPECT_EQ(getNonPlaceholderSharding(whileOp.getResult(1)), nullptr);
  EXPECT_TRUE(hasNonPlaceholderSharding(whileOp.getBody().getArgument(1)));
  EXPECT_EQ(getNonPlaceholderSharding(whileOp.getBody().getArgument(1)),
            getSharding(whileOp.getResult(1)));
}

TEST_F(PropagationUtilsTest, GetNonPlaceholderShardingVariantsAndUnshardable) {
  OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(R"mlir(
    sdy.mesh @mesh = <["a"=2, "b"=2]>
    func.func @main(%arg0: tensor<8xf32>, %init: tensor<f32>) -> tensor<f32> {
      %closed = stablehlo.abs %arg0 {
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>
      } : tensor<8xf32>
      %axis = stablehlo.abs %arg0 {
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}]>]>
      } : tensor<8xf32>
      %prio = stablehlo.abs %arg0 {
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}p0]>]>
      } : tensor<8xf32>
      %repl = stablehlo.abs %arg0 {
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}], replicated={"a"}>]>
      } : tensor<8xf32>
      %unreduced = stablehlo.abs %arg0 {
        sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}], unreduced={"a"}>]>
      } : tensor<8xf32>
      %red = stablehlo.reduce(%closed init: %init)
          applies stablehlo.add across dimensions = [0]
          : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
      return %red : tensor<f32>
    }
  )mlir",
                                                             &context);
  ASSERT_TRUE(module);
  auto mainFunc = cast<func::FuncOp>(module->lookupSymbol("main"));
  auto it = mainFunc.getBody().front().begin();
  Operation* closedOp = &(*it++);
  Operation* axisOp = &(*it++);
  Operation* prioOp = &(*it++);
  Operation* replOp = &(*it++);
  Operation* unreducedOp = &(*it++);
  auto reduceOp = cast<stablehlo::ReduceOp>(*it);

  EXPECT_EQ(getNonPlaceholderSharding(mainFunc.getArgument(0)), nullptr);
  EXPECT_FALSE(hasNonPlaceholderSharding(mainFunc.getArgument(0)));
  EXPECT_TRUE(hasNonPlaceholderSharding(closedOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(closedOp->getResult(0)),
            getSharding(closedOp->getResult(0)));
  EXPECT_TRUE(hasNonPlaceholderSharding(axisOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(axisOp->getResult(0)),
            getSharding(axisOp->getResult(0)));
  EXPECT_TRUE(hasNonPlaceholderSharding(prioOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(prioOp->getResult(0)),
            getSharding(prioOp->getResult(0)));
  EXPECT_TRUE(hasNonPlaceholderSharding(replOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(replOp->getResult(0)),
            getSharding(replOp->getResult(0)));
  EXPECT_TRUE(hasNonPlaceholderSharding(unreducedOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(unreducedOp->getResult(0)),
            getSharding(unreducedOp->getResult(0)));
  EXPECT_EQ(getNonPlaceholderSharding(reduceOp.getBody().getArgument(0)),
            nullptr);
  EXPECT_FALSE(hasNonPlaceholderSharding(reduceOp.getBody().getArgument(0)));
}

}  // namespace
}  // namespace sdy
}  // namespace mlir
