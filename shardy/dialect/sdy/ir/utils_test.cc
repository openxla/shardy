/* Copyright 2025 The Shardy Authors.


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

#include "shardy/dialect/sdy/ir/utils.h"

#include <algorithm>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/testing_utils.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace mlir {
namespace sdy {

namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

using AxisRefVector = SmallVector<AxisRefAttr>;

class UtilsTest : public ShardyTestBase {
 protected:
  void SetUp() override {
    ShardyTestBase::SetUp();
    moduleOp = mlir::parseSourceString<ModuleOp>(
        "module {\n"
        "  sdy.mesh @mesh_empty = <[]>\n"
        "  sdy.mesh @mesh_empty_another = <[]>\n"
        "  sdy.mesh @mesh_ab_23 = <[\"a\"=2, \"b\"=3]>\n"
        "  sdy.mesh @mesh_xy_23 = <[\"x\"=2, \"y\"=3]>\n"
        "  sdy.mesh @mesh_xy_23_non_iota = <[\"x\"=2, \"y\"=3], "
        "device_ids=[5, 4, 3, 2, 1, 0]>\n"
        "  sdy.mesh @mesh_xy_23_non_iota_another = <[\"x\"=2, \"y\"=3], "
        "device_ids=[1, 2, 3, 4, 5, 0]>\n"
        "  sdy.mesh @mesh_single_device = #sdy.mesh<[], device_ids=[0]>\n"
        "  sdy.mesh @mesh_single_device_copy = #sdy.mesh<[], device_ids=[0]>\n"
        "  sdy.mesh @mesh_single_device_another = #sdy.mesh<[], "
        "device_ids=[1]>\n"
        "  func.func @main(%arg0: tensor<24xf32>) -> tensor<24xf32> {\n"
        "    return %arg0 : tensor<24xf32>\n"
        "  }\n"
        "}",
        &context);
  }

  TensorShardingAttr createTensorSharding(const std::string& meshName) {
    return TensorShardingAttr::get(
        &context, meshName,
        {DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
        /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  }

  const SymbolTable& getSymbolTable() {
    return symbolTableCollection.getSymbolTable(moduleOp.get());
  }

  Operation* getModuleOp() { return moduleOp.get(); }
  Operation* getNestedOp() {
    return moduleOp->lookupSymbol<func::FuncOp>("main");
  }

 private:
  OwningOpRef<ModuleOp> moduleOp;
  mlir::SymbolTableCollection symbolTableCollection;
};

TEST_F(UtilsTest, GetCommonMesh_SingleListWithOperation) {
  EXPECT_NE(getCommonMesh({createTensorSharding("mesh_ab_23")}, getModuleOp()),
            nullptr);
  EXPECT_EQ(
      getCommonMesh({createTensorSharding("mesh_ab_23")}, getModuleOp()),
      getCommonMesh({createTensorSharding("mesh_ab_23")}, getSymbolTable()));
  EXPECT_EQ(
      getCommonMesh({createTensorSharding("mesh_ab_23")}, getNestedOp()),
      getCommonMesh({createTensorSharding("mesh_ab_23")}, getSymbolTable()));
}

TEST_F(UtilsTest, GetCommonMeshName_AllSame) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_ab_23")},
                              {createTensorSharding("mesh_ab_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_ab_23");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_ab_23")},
                              {createTensorSharding("mesh_ab_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_ab_23");
}

TEST_F(UtilsTest, GetCommonMeshName_AllEmptyMeshes) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_empty")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_empty");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_empty")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_empty");
}

TEST_F(UtilsTest, GetCommonMeshName_AllIdenticalEmptyMeshesDifferentNames) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_empty_another")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_empty_another");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_empty_another")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_empty_another");
}

TEST_F(UtilsTest, GetCommonMeshName_MixOfEmptyAndNonEmptyMeshEmptyFirst) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_xy_23");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(UtilsTest, GetCommonMeshName_MixOfEmptyAndNonEmptyMeshNonEmptyFirst) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_empty")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_xy_23");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_empty")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(UtilsTest, GetCommonMeshName_MixOfEmptyAndSingleDeviceMesh) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_single_device");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_single_device");
}

TEST_F(
    UtilsTest,
    GetCommonMeshName_MixOfEmptyAndSingleDeviceAndNonEmptyNonSingleDeviceMesh) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            std::nullopt);
}

TEST_F(UtilsTest, GetCommonMeshName_AllEmptyShardings) {
  EXPECT_EQ(getCommonMeshName(TensorShardingAttr(), TensorShardingAttr(),
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName(TensorShardingAttr(), TensorShardingAttr(),
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            std::nullopt);
}

TEST_F(UtilsTest, GetCommonMeshName_AllSameIgnoringDeviceIds) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23")},
                              {createTensorSharding("mesh_xy_23_non_iota")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23")},
                              {createTensorSharding("mesh_xy_23_non_iota")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(UtilsTest,
       GetCommonMeshName_AllSameIgnoringDeviceIdsIncludingEmptyMesh) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_xy_23_non_iota")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_xy_23_non_iota")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(
    UtilsTest,
    GetCommonMeshName_AllSameIgnoringDeviceIdsIncludingEmptyMeshAndEmptyMeshIsFirst) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_xy_23")},
                              {createTensorSharding("mesh_xy_23_non_iota")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty"),
                               createTensorSharding("mesh_xy_23")},
                              {createTensorSharding("mesh_xy_23_non_iota")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(UtilsTest, GetCommonMeshName_AllSameIgnoringDeviceIdsNonIotaIsFirst) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23_non_iota")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23_non_iota")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(UtilsTest, GetCommonMeshName_DifferentMeshes) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_ab_23")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_ab_23")},
                              {createTensorSharding("mesh_xy_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            std::nullopt);
}

TEST_F(UtilsTest, GetCommonMeshName_DoesNotCreateIota) {
  EXPECT_EQ(
      getCommonMeshName({createTensorSharding("mesh_xy_23_non_iota")},
                        {createTensorSharding("mesh_xy_23_non_iota_another")},
                        getSymbolTable(), /*ignoreDeviceIds=*/false),
      std::nullopt);
  EXPECT_EQ(
      getCommonMeshName({createTensorSharding("mesh_xy_23_non_iota")},
                        {createTensorSharding("mesh_xy_23_non_iota_another")},
                        getSymbolTable(), /*ignoreDeviceIds=*/true),
      "mesh_xy_23_non_iota");
}

TEST_F(UtilsTest, GetCommonMeshName_EmptyShardingIsIgnored) {
  EXPECT_EQ(getCommonMeshName(
                {createTensorSharding("mesh_xy_23"), TensorShardingAttr()},
                {createTensorSharding("mesh_xy_23")}, getSymbolTable(),
                /*ignoreDeviceIds=*/false),
            "mesh_xy_23");
  EXPECT_EQ(getCommonMeshName(
                {createTensorSharding("mesh_xy_23"), TensorShardingAttr()},
                {createTensorSharding("mesh_xy_23_non_iota")}, getSymbolTable(),
                /*ignoreDeviceIds=*/true),
            "mesh_xy_23");
}

TEST_F(UtilsTest, GetCommonMeshName_AllSameMultipleMeshes) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_ab_23"),
                               createTensorSharding("mesh_ab_23")},
                              {createTensorSharding("mesh_ab_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_ab_23");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_ab_23"),
                               createTensorSharding("mesh_ab_23")},
                              {createTensorSharding("mesh_ab_23")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_ab_23");
}

TEST_F(UtilsTest, GetCommonMeshName_AllSameIgnoringDeviceIdsMultipleMeshes) {
  EXPECT_EQ(
      getCommonMeshName({createTensorSharding("mesh_xy_23"),
                         createTensorSharding("mesh_xy_23_non_iota")},
                        {createTensorSharding("mesh_xy_23_non_iota_another")},
                        getSymbolTable(), /*ignoreDeviceIds=*/false),
      std::nullopt);
  EXPECT_EQ(
      getCommonMeshName({createTensorSharding("mesh_xy_23"),
                         createTensorSharding("mesh_xy_23_non_iota")},
                        {createTensorSharding("mesh_xy_23_non_iota_another")},
                        getSymbolTable(), /*ignoreDeviceIds=*/true),
      "mesh_xy_23");
}

TEST_F(UtilsTest, GetCommonMeshName_AllSameSingleDeviceMeshes) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_single_device"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_single_device");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_single_device"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_single_device");
}

TEST_F(UtilsTest, GetCommonMeshName_AllIdenticalSingleDeviceMeshes) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_single_device"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_single_device_copy")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_single_device");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_single_device"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_single_device_copy")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_single_device");
}

TEST_F(UtilsTest, GetCommonMeshName_DifferentSingleDeviceMeshes) {
  EXPECT_EQ(
      getCommonMeshName({createTensorSharding("mesh_single_device"),
                         createTensorSharding("mesh_single_device_copy")},
                        {createTensorSharding("mesh_single_device_another")},
                        getSymbolTable(), /*ignoreDeviceIds=*/false),
      std::nullopt);
  EXPECT_EQ(
      getCommonMeshName({createTensorSharding("mesh_single_device"),
                         createTensorSharding("mesh_single_device_copy")},
                        {createTensorSharding("mesh_single_device_another")},
                        getSymbolTable(), /*ignoreDeviceIds=*/true),
      "mesh_single_device");
}

TEST_F(UtilsTest,
       GetCommonMeshName_MixOfSingleDeviceAndNotMajorityIsSingleDevice) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_single_device")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            std::nullopt);
}

TEST_F(UtilsTest,
       GetCommonMeshName_MixOfSingleDeviceAndNotMajorityIsNotSingleDevice) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_xy_23")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            std::nullopt);
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_xy_23"),
                               createTensorSharding("mesh_xy_23")},
                              {createTensorSharding("mesh_single_device")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            std::nullopt);
}

// TODO(enver): Should it return nullopt instead when one mesh does not exist.
TEST_F(UtilsTest,
       GetCommonMeshName_MixOfEmptyMeshAndInexistingMeshEmptyMeshFirst) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_does_not_exist")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_does_not_exist");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_empty")},
                              {createTensorSharding("mesh_does_not_exist")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_does_not_exist");
}

// TODO(enver): Should it return nullopt instead when one mesh does not exist.
TEST_F(UtilsTest,
       GetCommonMeshName_MixOfEmptyMeshAndInexistingMeshInexistingMeshFirst) {
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_does_not_exist")},
                              {createTensorSharding("mesh_empty")},
                              getSymbolTable(), /*ignoreDeviceIds=*/false),
            "mesh_empty");
  EXPECT_EQ(getCommonMeshName({createTensorSharding("mesh_does_not_exist")},
                              {createTensorSharding("mesh_empty")},
                              getSymbolTable(), /*ignoreDeviceIds=*/true),
            "mesh_empty");
}

TEST_F(UtilsTest, GetAxisSetDiff) {
  MeshAttr mesh = createMesh({{"a", 8}, {"b", 4}, {"c", 2}, {"d", 4}});

  EXPECT_THAT(getAxisSetDiff({}, {createAxis("c"), createAxis("d")}, mesh),
              IsEmpty());

  EXPECT_THAT(getAxisSetDiff({createAxis("b"), createAxis("a")}, {}, mesh),
              ElementsAre(AxisRefIs("b"), AxisRefIs("a")));

  EXPECT_THAT(getAxisSetDiff({createAxis("a"), createSubAxis("b", 1, 2)},
                             {createSubAxis("b", 1, 2), createAxis("a")}, mesh),
              IsEmpty());

  EXPECT_THAT(getAxisSetDiff({createAxis("b"), createAxis("a")},
                             {createAxis("c"), createSubAxis("d", 1, 2)}, mesh),
              ElementsAre(AxisRefIs("b"), AxisRefIs("a")));

  EXPECT_THAT(getAxisSetDiff({createAxis("b"), createAxis("a")},
                             {createAxis("b"), createAxis("d")}, mesh),
              ElementsAre(AxisRefIs("a")));

  EXPECT_THAT(getAxisSetDiff({createAxis("b"), createSubAxis("a", 1, 4)},
                             {createAxis("a"), createSubAxis("b", 2, 2)}, mesh),
              ElementsAre(SubAxisRefIs("b", 1, 2)));

  EXPECT_THAT(getAxisSetDiff({createSubAxis("a", 2, 4)},
                             {createSubAxis("a", 1, 4)}, mesh),
              ElementsAre(SubAxisRefIs("a", 4, 2)));

  EXPECT_THAT(getAxisSetDiff(
                  {createSubAxis("b", 1, 2), createAxis("a")},
                  {createSubAxis("a", 2, 2), createSubAxis("b", 2, 2)}, mesh),
              ElementsAre(SubAxisRefIs("b", 1, 2), SubAxisRefIs("a", 1, 2),
                          SubAxisRefIs("a", 4, 2)));

  EXPECT_THAT(getAxisSetDiff(
                  {createAxis("a")},
                  {createSubAxis("a", 1, 2), createSubAxis("a", 4, 2)}, mesh),
              ElementsAre(SubAxisRefIs("a", 2, 2)));
}

TEST_F(UtilsTest, SortAndMergeAxes) {
  MeshAttr mesh = createMesh({{"a", 8}, {"b", 8}, {"c", 8}, {"d", 8}});

  AxisRefVector axes = {createSubAxis("a", 1, 2), createSubAxis("a", 4, 2),
                        createSubAxis("b", 1, 2), createSubAxis("b", 2, 2),
                        createSubAxis("b", 4, 2), createAxis("c"),
                        createSubAxis("d", 2, 2), createSubAxis("d", 4, 2)};

  // Shuffle the vector
  std::random_device rd;
  std::mt19937 g(rd());
  std::shuffle(axes.begin(), axes.end(), g);

  sortAndMergeAxes(axes, mesh);

  EXPECT_THAT(axes, ElementsAre(SubAxisRefIs("a", 1, 2),
                                SubAxisRefIs("a", 4, 2), AxisRefIs("b"),
                                AxisRefIs("c"), SubAxisRefIs("d", 2, 4)));
}


TEST_F(UtilsTest, WalkCallsPostOrder) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @bar()\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> calledFuncs;
  EXPECT_TRUE(walkCalls(
      localModule.get(),
      [&](func::CallOp callOp) {
        calledFuncs.push_back(callOp.getCallee().str());
        return WalkResult::advance();
      },
      /*preOrder=*/false));
  EXPECT_THAT(calledFuncs, ElementsAre("bar", "foo"));
}

TEST_F(UtilsTest, WalkCallsPreOrder) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @bar()\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> calledFuncs;
  EXPECT_TRUE(walkCalls(
      localModule.get(),
      [&](func::CallOp callOp) {
        calledFuncs.push_back(callOp.getCallee().str());
        return WalkResult::advance();
      },
      /*preOrder=*/true));
  EXPECT_THAT(calledFuncs, ElementsAre("foo", "bar"));
}

TEST_F(UtilsTest, WalkCallsPostOrder_ThreeCalls) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @baz()\n"
      "  func.func private @bar() {\n"
      "    call @baz() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> calledFuncs;
  EXPECT_TRUE(walkCalls(
      localModule.get(),
      [&](func::CallOp callOp) {
        calledFuncs.push_back(callOp.getCallee().str());
        return WalkResult::advance();
      },
      /*preOrder=*/false));
  EXPECT_THAT(calledFuncs, ElementsAre("baz", "bar", "foo"));
}

TEST_F(UtilsTest, WalkCallsPreOrder_ThreeCalls) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @baz()\n"
      "  func.func private @bar() {\n"
      "    call @baz() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> calledFuncs;
  EXPECT_TRUE(walkCalls(
      localModule.get(),
      [&](func::CallOp callOp) {
        calledFuncs.push_back(callOp.getCallee().str());
        return WalkResult::advance();
      },
      /*preOrder=*/true));
  EXPECT_THAT(calledFuncs, ElementsAre("foo", "bar", "baz"));
}

TEST_F(UtilsTest, WalkCalls_Interrupted) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @baz()\n"
      "  func.func private @bar() {\n"
      "    call @baz() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> calledFuncs;
  EXPECT_FALSE(walkCalls(localModule.get(), [&](func::CallOp callOp) {
    calledFuncs.push_back(callOp.getCallee().str());
    return WalkResult::interrupt();
  }));
  EXPECT_THAT(calledFuncs, ElementsAre("baz"));
}

TEST_F(UtilsTest, IterateFuncs_ThreeCalls) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @bar() {\n"
      "    call @baz() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @baz() {\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> iteratedFuncs;
  iterateFuncs(localModule.get(), [&](func::FuncOp funcOp) {
    iteratedFuncs.push_back(funcOp.getName().str());
  });
  EXPECT_THAT(iteratedFuncs, ElementsAre("baz", "bar", "foo", "main"));
}

TEST_F(UtilsTest, IterateFuncs_Triangle) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @bar() {\n"
      "    call @baz() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @baz() {\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @foo() {\n"
      "    call @bar() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  std::vector<std::string> iteratedFuncs;
  iterateFuncs(localModule.get(), [&](func::FuncOp funcOp) {
    iteratedFuncs.push_back(funcOp.getName().str());
  });
  EXPECT_THAT(iteratedFuncs, ElementsAre("baz", "bar", "foo", "main"));
}

TEST_F(UtilsTest, GetShardableValue_AsyncStartOp) {
  OwningOpRef<ModuleOp> localModule =
      mlir::parseSourceString<ModuleOp>(R"mlir(module {
  func.func @main(%arg0: tensor<32xf64>) {
    %0 = "stablehlo.async_start"(%arg0) ({
    ^bb0(%arg1: tensor<32xf64>):
      %1 = "stablehlo.all_gather"(%arg1) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<32xf64>) -> tensor<64xf64>
      "stablehlo.return"(%1) : (tensor<64xf64>) -> ()
    }) {xla_shape = "(f64[32]{0}, f64[64]{0})"} : (tensor<32xf64>) -> !stablehlo.future<tensor<64xf64>>
    return
  }
})mlir",
                                        &context);
  ASSERT_TRUE(localModule);

  Value blockArg;  // %arg1
  Value operand;   // %arg0
  localModule->walk([&](Operation* op) {
    if (op->getName().getStringRef() == "stablehlo.async_start") {
      operand = op->getOperand(0);
      blockArg = op->getRegion(0).front().getArgument(0);
    }
  });
  ASSERT_TRUE(blockArg);
  ASSERT_TRUE(operand);
  EXPECT_EQ(getShardableValue(blockArg), operand);
}

TEST_F(UtilsTest, GetMainFuncOrDie_MainIsFirst) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "  func.func private @foo() {\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  SymbolTable symbolTable(localModule.get());
  EXPECT_THAT(getMainFuncOrDie(localModule.get(), symbolTable).getName(),
              "main");
}

TEST_F(UtilsTest, GetMainFuncOrDie_MainIsLast) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @foo() {\n"
      "    return\n"
      "  }\n"
      "  func.func @main() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  SymbolTable symbolTable(localModule.get());
  EXPECT_THAT(getMainFuncOrDie(localModule.get(), symbolTable).getName(),
              "main");
}

TEST_F(UtilsTest, GetMainFuncOrDie_MainIsOnly) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func @main() {\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  SymbolTable symbolTable(localModule.get());
  EXPECT_THAT(getMainFuncOrDie(localModule.get(), symbolTable).getName(),
              "main");
}

TEST_F(UtilsTest, GetMainFuncOrDie_SingleButNotMain) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func @some() {\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  SymbolTable symbolTable(localModule.get());
  ASSERT_DEATH(getMainFuncOrDie(localModule.get(), symbolTable),
               "Failed to lookup function: main");
}

TEST_F(UtilsTest, GetMainFuncOrDie_UseSingleFunc_SingleButNotMain) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func @some() {\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  SymbolTable symbolTable(localModule.get());
  EXPECT_THAT(getMainFuncOrDie(localModule.get(), symbolTable,
                               /*useSingleFunc=*/true)
                  .getName(),
              "some");
}

TEST_F(UtilsTest, GetMainFuncOrDie_UseSingleFunc_NoMain) {
  auto localModule = mlir::parseSourceString<ModuleOp>(
      "module {\n"
      "  func.func private @foo() {\n"
      "    return\n"
      "  }\n"
      "  func.func @some() {\n"
      "    call @foo() : () -> ()\n"
      "    return\n"
      "  }\n"
      "}",
      &context);
  SymbolTable symbolTable(localModule.get());
  ASSERT_DEATH(getMainFuncOrDie(localModule.get(), symbolTable,
                                /*UseSingleFunc=*/true),
               "Failed to lookup function: main");
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapes_SubAxes) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["a"=4]>
  func.func @test(
      %arg0: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(2)2}]>},
      %arg1: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
      %arg2: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(2)2}, {"a":(1)2}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto getArgSharding = [&](int idx) {
    return getSharding(func.getArgument(idx));
  };
  auto getType = [&](int idx) { return func.getArgument(idx).getType(); };

  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(1), getType(1), func));
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(1), getType(1), getArgSharding(0), getType(0), func));

  // Reversed sub-axes should not merge and should return false!
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(2), getType(2), getArgSharding(1), getType(1), func));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapes_SubAxes_MinPreSizeGT1) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["a"=8]>
  func.func @test(
      %arg0: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a":(2)4}]>},
      %arg1: tensor<2x2x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a":(2)2}, {"a":(4)2}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto getArgSharding = [&](int idx) {
    return getSharding(func.getArgument(idx));
  };
  auto getType = [&](int idx) { return func.getArgument(idx).getType(); };

  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(1), getType(1), func));
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(1), getType(1), getArgSharding(0), getType(0), func));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapes_AllowNonDivisible) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["a"=8]>
  func.func @test(
      %arg0: tensor<6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
      %arg1: tensor<2x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}]>},
      %arg2: tensor<8x24xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a"}]>},
      %arg3: tensor<2x4x4x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"a"}, {}]>},
      %arg4: tensor<4x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(2)4}]>},
      %arg5: tensor<24xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
      %arg6: tensor<4x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(2)4}, {"a":(1)2}]>},
      %arg7: tensor<2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(2)4}]>},
      %arg8: tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(2)4}]>},
      %arg9: tensor<2x12xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(2)4}]>},
      %arg10: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
      %arg11: tensor<2x2x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(2)2}, {"a":(4)2}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto getArgSharding = [&](int idx) {
    return getSharding(func.getArgument(idx));
  };
  auto getType = [&](int idx) { return func.getArgument(idx).getType(); };

  // 1. 6 -> 2x3 (transpose across non-divisible reshape): false
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(1), getType(1), func,
      /*allowNonDivisible=*/true));

  // 2. 8x24 -> 2x4x4x6 (leading unsharded reshape): true
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(2), getType(2), getArgSharding(3), getType(3), func,
      /*allowNonDivisible=*/true));

  // 3. 4x6 -> 24: false because dimSize (4) != axisSize (2) causes row
  // interleaving/device transposition.
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(4), getType(4), getArgSharding(5), getType(5), func,
      /*allowNonDivisible=*/true));

  // 3b. 2x12 -> 24 (sub-axes combining where dimSize == axisSize): true
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(9), getType(9), getArgSharding(5), getType(5), func,
      /*allowNonDivisible=*/true));

  // 4. Reversed sub-axes should not combine even when allowNonDivisible=true:
  // false
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(6), getType(6), getArgSharding(5), getType(5), func,
      /*allowNonDivisible=*/true));

  // 5. Sub-axes on both sides with different prefixSize: false
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(7), getType(7), getArgSharding(8), getType(8), func,
      /*allowNonDivisible=*/true));

  // 6. 12 -> 2x2x3 (three contiguous sub-axes merging into full axis): true
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(10), getType(10), getArgSharding(11), getType(11), func,
      /*allowNonDivisible=*/true));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapes_MultiAxisPrefixSize) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh_xy = <["x"=2, "y"=2]>
  func.func @test(
      %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"x", "y"}, {}]>},
      %arg1: tensor<2x2x4xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"x"}, {"y"}, {}]>},
      %arg2: tensor<2x2x4xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"y"}, {"x"}, {}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto getArgSharding = [&](int idx) {
    return getSharding(func.getArgument(idx));
  };
  auto getType = [&](int idx) { return func.getArgument(idx).getType(); };

  // Matching axis order and prefix sizes (x:1, y:2 -> x:1, y:2): true
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(1), getType(1), func));

  // Swapped axis order (x:1, y:2 -> y:1, x:2): false
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(2), getType(2), func));
}

TEST_F(UtilsTest,
       IsShardingEquivalentAcrossReshapes_UnreducedAxesAndReductionOp) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh_xy = <["x"=2, "y"=2]>
  func.func @test(
      %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"y"}, {}], unreduced=max{"x"}>},
      %arg1: tensor<2x8xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"y"}, {}], unreduced=max{"x"}>},
      %arg2: tensor<2x8xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"y"}, {}], unreduced=min{"x"}>},
      %arg3: tensor<2x8xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"y"}, {}], unreduced={"x"}>},
      %arg4: tensor<2x8xi32> {sdy.sharding = #sdy.sharding<@mesh_xy, [{"y"}, {}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto getArgSharding = [&](int idx) {
    return getSharding(func.getArgument(idx));
  };
  auto getType = [&](int idx) { return func.getArgument(idx).getType(); };

  // Matching unreduced=max{"x"}: true
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(1), getType(1), func));
  // Mismatched reduction_op (max vs min, max vs sum): false
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(2), getType(2), func));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(3), getType(3), func));
  // Mismatched unreduced_axes (max{"x"} vs none): false
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getArgSharding(0), getType(0), getArgSharding(4), getType(4), func));
}

TEST_F(UtilsTest, IsFullyReplicatedWithoutUnreducedAxes) {
  EXPECT_TRUE(isFullyReplicatedWithoutUnreducedAxes(TensorShardingAttr()));

  TensorShardingAttr replicated = createTensorSharding("mesh_xy_23");
  EXPECT_TRUE(isFullyReplicatedWithoutUnreducedAxes(replicated));

  TensorShardingAttr unreduced = TensorShardingAttr::get(
      &context, "mesh_xy_23",
      {DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{},
      /*unreducedAxes=*/{AxisRefAttr::get(&context, "x")});
  EXPECT_TRUE(isFullyReplicated(unreduced));
  EXPECT_FALSE(isFullyReplicatedWithoutUnreducedAxes(unreduced));

  TensorShardingAttr sharded = TensorShardingAttr::get(
      &context, "mesh_xy_23",
      {DimensionShardingAttr::get(&context,
                                  /*axes=*/{AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  EXPECT_FALSE(isFullyReplicatedWithoutUnreducedAxes(sharded));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapes_OvershardedAndMerged) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["y"=2, "x"=4, "z"=4, "w"=8]>
  func.func @test(
      %arg0: tensor<2x2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x":(1)2}, {}, {"z"}]>},
      %arg1: tensor<2x1x2x3x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}, {}, {"z"}, {}]>},
      %arg2: tensor<1x1x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
      %arg3: tensor<1x1x8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}, {}]>},
      %arg4: tensor<2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg5: tensor<2x1x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}, {}]>},
      %arg6: tensor<2x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg7: tensor<2x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}]>},
      %arg8: tensor<1x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %arg9: tensor<3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
      %arg10: tensor<4x1x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>},
      %arg11: tensor<2x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}]>},
      %arg12: tensor<2x2x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}, {}]>},
      %arg13: tensor<2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}]>},
      %arg14: tensor<4x2x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {"z"}]>},
      %arg15: tensor<2x4x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}, {"z"}, {}]>},
      %arg16: tensor<2x4x2x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}, {"z":(1)2}, {"z":(2)2}]>},
      %arg17: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"w"}, {}]>},
      %arg18: tensor<2x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"w":(1)2}, {"w":(2)4}, {}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto eq = [&](int a, int b, bool allowNonDivisible = true) {
    return isShardingEquivalentAcrossReshapes(
        getSharding(func.getArgument(a)), func.getArgument(a).getType(),
        getSharding(func.getArgument(b)), func.getArgument(b).getType(), func,
        allowNonDivisible);
  };
  EXPECT_FALSE(eq(0, 1));
  EXPECT_FALSE(eq(2, 3));
  EXPECT_FALSE(eq(4, 5));
  EXPECT_FALSE(eq(6, 7));
  EXPECT_FALSE(eq(8, 9));
  EXPECT_TRUE(eq(10, 11, /*allowNonDivisible=*/false));
  EXPECT_TRUE(eq(10, 11));
  EXPECT_TRUE(eq(12, 13));
  EXPECT_TRUE(eq(14, 15));
  EXPECT_TRUE(eq(14, 16));
  EXPECT_FALSE(eq(17, 18));
}
}  // namespace

}  // namespace sdy
}  // namespace mlir
