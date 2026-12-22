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
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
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

TEST_F(UtilsTest, GetShardableValueFunctionNonEntryBlockArg) {
  OwningOpRef<ModuleOp> localModule =
      mlir::parseSourceString<ModuleOp>(R"mlir(module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> tensor<8x8xf32> {
    return %arg0 : tensor<8x8xf32>
  ^bb1(%b0: tensor<8xf32>, %b1: tensor<8x8xf32>):
    return %b1 : tensor<8x8xf32>
  }
})mlir",
                                        &context);
  ASSERT_TRUE(localModule);

  auto funcOp = localModule->lookupSymbol<func::FuncOp>("main");
  ASSERT_TRUE(funcOp);
  ASSERT_EQ(funcOp.getBody().getBlocks().size(), 2);

  Block& entryBlock = funcOp.getBody().front();
  Block& secondBlock = *std::next(funcOp.getBody().begin());
  Value entryArg = entryBlock.getArgument(0);
  Value nonEntryArg0 = secondBlock.getArgument(0);
  Value nonEntryArg1 = secondBlock.getArgument(1);

  TensorShardingAttr entrySharding = getSharding(entryArg);
  ASSERT_TRUE(entrySharding);
  EXPECT_EQ(getShardableValue(entryArg), entryArg);

  EXPECT_FALSE(getShardableValue(nonEntryArg0));
  EXPECT_FALSE(getShardableValue(nonEntryArg1));
  EXPECT_FALSE(getSharding(nonEntryArg0));
  EXPECT_FALSE(getSharding(nonEntryArg1));

  TensorShardingAttr otherSharding =
      TensorShardingAttr::getFullyClosed(&context, /*rank=*/2, "mesh");
  setSharding(nonEntryArg0, otherSharding);
  setSharding(nonEntryArg1, otherSharding);
  EXPECT_EQ(getSharding(entryArg), entrySharding);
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

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapesOvershardedAndMerged) {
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
      %arg18: tensor<2x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"w":(1)2}, {"w":(2)4}, {}]>},
      %arg19: tensor<4x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y", "x":(1)2}, {}]>},
      %arg20: tensor<2x1x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}, {}]>},
      %arg21: tensor<3x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>},
      %arg22: tensor<4x1x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
      %arg23: tensor<3x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg24: tensor<2x2x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}, {}]>},
      %arg25: tensor<2x1x2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x":(1)2}, {}, {"z"}]>},
      %arg26: tensor<1x2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>},
      %arg27: tensor<1x2x2x3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}, {}]>},
      %arg28: tensor<2x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>},
      %arg29: tensor<3x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>},
      %arg30: tensor<2x0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg31: tensor<0x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg32: tensor<2x0xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %arg33: tensor<0x1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
      %arg34: tensor<?x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto eq = [&](int a, int b, bool allowNonDivisible = true) {
    return isShardingEquivalentAcrossReshapes(
        getSharding(func.getArgument(a)), func.getArgument(a).getType(),
        getSharding(func.getArgument(b)), func.getArgument(b).getType(), func,
        allowNonDivisible);
  };
  // Oversharded dim 0 splits onto a size-1 dim with passthrough/group mismatch:
  // false
  EXPECT_FALSE(eq(0, 1));
  // Swapped axes across leading size-1 dims in the same group: false
  EXPECT_FALSE(eq(2, 3));
  // Sub-axis x:(2)2 shards a size-1 dim inside a non-passthrough group: false
  EXPECT_FALSE(eq(4, 5));
  // Oversharded x (4 > 2) vs split sub-axes x:(1)2, x:(2)2 across dims:
  // false
  EXPECT_FALSE(eq(6, 7));
  // Sharded size-1 dim inside a passthrough group (1x3 -> 3): false
  EXPECT_FALSE(eq(8, 9));
  // Divisible reshape (4x1x2 -> 2x4) merging sub-axes x:(1)2 and x:(2)2: true
  EXPECT_TRUE(eq(10, 11, /*allowNonDivisible=*/false));
  EXPECT_TRUE(eq(10, 11));
  // Sub-axes spanning divisible passthrough and mergeable non-passthrough
  // groups: true
  EXPECT_TRUE(eq(12, 13));
  // Divisible merge group with HALO-compatible non-divisible passthrough/split
  // tail: true
  EXPECT_TRUE(eq(14, 15));
  EXPECT_TRUE(eq(14, 16));
  // Oversharded minor sub-axis w:(2)4 (4 > 2) blocks sub-axis merge: false
  EXPECT_FALSE(eq(17, 18));
  // Non-passthrough group with x:(1)2 sharding size-1 dim 1: false
  EXPECT_FALSE(eq(19, 20));
  // Non-passthrough group with axis y sharding size-1 dim 1: false
  EXPECT_FALSE(eq(21, 22));
  // Oversharded unsplit axis x (4 > 3) vs merged sub-axes x:(1)2, x:(2)2:
  // false
  EXPECT_FALSE(eq(23, 24));
  // Passthrough/split mismatch moving x:(1)2 onto size-1 dim 1: false
  EXPECT_FALSE(eq(0, 25));
  // Matching oversharded x preserved on an invariant size-1 passthrough group:
  // true
  EXPECT_TRUE(eq(26, 27));
  // Dim 0 size 2 exhausted by x=4 before trailing minor axis y: false
  EXPECT_FALSE(eq(28, 29));
  // Zero-sized tensors with fully replicated shardings on different shapes:
  // true
  EXPECT_TRUE(eq(30, 31));
  // Zero-sized tensors with non-replicated shardings on different shapes:
  // false
  EXPECT_FALSE(eq(32, 33));
  // Dynamic shape input rejected: false
  EXPECT_FALSE(eq(34, 23));
  // Mismatched total element counts (4 vs 12): false
  EXPECT_FALSE(eq(6, 12));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapesInteriorPaddingHoles) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["y"=2, "x"=4, "z"=8]>
  func.func @test(
      %arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>},
      %arg1: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
      %arg2: tensor<2x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>},
      %arg3: tensor<3x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
      %arg4: tensor<2x3x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>},
      %arg5: tensor<4x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y", "x"}]>},
      %arg6: tensor<2x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z":(1)4}, {"z":(4)2}, {}]>},
      %arg7: tensor<4x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}, {}]>},
      %arg8: tensor<1x2x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z":(1)2}, {"z":(2)2}, {"z":(4)2}]>},
      %arg9: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"z"}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto eq = [&](int a, int b, bool allowNonDivisible = false) {
    return isShardingEquivalentAcrossReshapes(
        getSharding(func.getArgument(a)), func.getArgument(a).getType(),
        getSharding(func.getArgument(b)), func.getArgument(b).getType(), func,
        allowNonDivisible);
  };

  // Interior padding on non-leading group dims (2x4 -> 4x2, 2x3 -> 3x2,
  // 2x3x2 -> 4x3) must be rejected when allowNonDivisible is false.
  EXPECT_FALSE(eq(0, 1));
  EXPECT_FALSE(eq(2, 3));
  EXPECT_FALSE(eq(4, 5));

  // Outer-only padding (padded only on leading group dim) preserves identical
  // physical layout under both allowNonDivisible=false and true.
  EXPECT_TRUE(eq(6, 7, /*allowNonDivisible=*/false));
  EXPECT_TRUE(eq(6, 7, /*allowNonDivisible=*/true));
  EXPECT_TRUE(eq(8, 9, /*allowNonDivisible=*/false));
  EXPECT_TRUE(eq(8, 9, /*allowNonDivisible=*/true));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapesScalarAndPaddedVolume) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["y"=2, "a"=2, "b"=2]>
  func.func @test(
      %arg0: tensor<1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
      %arg1: tensor<1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
      %arg2: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, []>},
      %arg3: tensor<2x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {}]>},
      %arg4: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
      %arg5: tensor<3x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>},
      %arg6: tensor<6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  auto eq = [&](int a, int b, bool allowNonDivisible = false) {
    return isShardingEquivalentAcrossReshapes(
        getSharding(func.getArgument(a)), func.getArgument(a).getType(),
        getSharding(func.getArgument(b)), func.getArgument(b).getType(), func,
        allowNonDivisible);
  };

  // Scalar / rank-0 reshapes.
  EXPECT_FALSE(eq(0, 2, /*allowNonDivisible=*/false));
  EXPECT_FALSE(eq(0, 2, /*allowNonDivisible=*/true));
  EXPECT_TRUE(eq(1, 2, /*allowNonDivisible=*/false));
  EXPECT_TRUE(eq(1, 2, /*allowNonDivisible=*/true));
  EXPECT_TRUE(eq(2, 2, /*allowNonDivisible=*/false));
  EXPECT_TRUE(eq(2, 2, /*allowNonDivisible=*/true));
  EXPECT_TRUE(eq(2, 1, /*allowNonDivisible=*/false));
  EXPECT_FALSE(eq(2, 0, /*allowNonDivisible=*/false));

  // allowNonDivisible=false padded-volume mismatches.
  EXPECT_FALSE(eq(3, 4, /*allowNonDivisible=*/false));
  EXPECT_FALSE(eq(3, 4, /*allowNonDivisible=*/true));
  EXPECT_FALSE(eq(5, 6, /*allowNonDivisible=*/false));
  EXPECT_FALSE(eq(5, 6, /*allowNonDivisible=*/true));
}

TEST_F(UtilsTest, BuildReshapeGroupInfosAndIsReshapeGroupEquivalent) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["y"=2, "x"=4, "a"=2, "b"=2]>
  func.func @test(
      %arg0: tensor<0x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<0x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {"x"}]>},
      %arg2: tensor<0x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      %arg3: tensor<0x1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>},
      %arg4: tensor<0x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg5: tensor<2x1x3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {}]>},
      %arg6: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}]>},
      %arg7: tensor<3x1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}, {}]>},
      %arg8: tensor<6x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {}]>},
      %arg9: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}]>},
      %arg10: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
      %arg11: tensor<?x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x":(1)2}, {"x":(2)2}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  Type f32Type =
      cast<RankedTensorType>(func.getArgument(0).getType()).getElementType();
  MeshAttr mesh = getSharding(func.getArgument(0)).getMesh(func);

  // buildReshapeGroupInfos checks.
  {
    auto inType = RankedTensorType::get({3, 16, 7}, f32Type);
    auto outType = RankedTensorType::get({3, 4, 4, 7}, f32Type);
    SmallVector<ReshapeGroupInfo> groups =
        buildReshapeGroupInfos(inType, outType);
    ASSERT_EQ(groups.size(), 3);
    EXPECT_TRUE(groups[0].isPassthrough());
    EXPECT_TRUE(groups[1].isSplit());
    EXPECT_EQ(groups[1].inStartDim, 1);
    EXPECT_EQ(groups[1].inLastDim, 2);
    EXPECT_EQ(groups[1].outStartDim, 1);
    EXPECT_EQ(groups[1].outLastDim, 3);
    EXPECT_TRUE(groups[2].isPassthrough());
  }
  {
    auto inScalar = RankedTensorType::get({1}, f32Type);
    auto rank0 = RankedTensorType::get({}, f32Type);
    SmallVector<ReshapeGroupInfo> scalarGroups =
        buildReshapeGroupInfos(inScalar, rank0);
    ASSERT_EQ(scalarGroups.size(), 1);
    EXPECT_TRUE(scalarGroups[0].isPassthrough());
    EXPECT_EQ(scalarGroups[0].inStartDim, 0);
    EXPECT_EQ(scalarGroups[0].inLastDim, 1);
    EXPECT_EQ(scalarGroups[0].outStartDim, 0);
    EXPECT_EQ(scalarGroups[0].outLastDim, 0);
    EXPECT_THAT(buildReshapeGroupInfos(rank0, rank0), IsEmpty());
  }
  {
    auto zeroIn = RankedTensorType::get({0, 1}, f32Type);
    auto zeroOut = RankedTensorType::get({2, 0}, f32Type);
    SmallVector<ReshapeGroupInfo> zeroGroups =
        buildReshapeGroupInfos(zeroIn, zeroOut);
    ASSERT_EQ(zeroGroups.size(), 1);
    EXPECT_EQ(zeroGroups[0].inStartDim, 0);
    EXPECT_EQ(zeroGroups[0].inLastDim, 2);
    EXPECT_EQ(zeroGroups[0].outStartDim, 0);
    EXPECT_EQ(zeroGroups[0].outLastDim, 2);
  }
  {
    auto dynTrailingOne =
        RankedTensorType::get({ShapedType::kDynamic, 1}, f32Type);
    auto dynTwo = RankedTensorType::get({ShapedType::kDynamic, 2}, f32Type);
    auto staticFour = RankedTensorType::get({4}, f32Type);
    auto mismatchedIn = RankedTensorType::get({2, 1}, f32Type);
    for (RankedTensorType badIn : {dynTrailingOne, dynTwo, mismatchedIn}) {
      SmallVector<ReshapeGroupInfo> fallbackGroups =
          buildReshapeGroupInfos(badIn, staticFour);
      ASSERT_EQ(fallbackGroups.size(), 1);
      EXPECT_EQ(fallbackGroups[0].inStartDim, 0);
      EXPECT_EQ(fallbackGroups[0].inLastDim, 2);
      EXPECT_EQ(fallbackGroups[0].outStartDim, 0);
      EXPECT_EQ(fallbackGroups[0].outLastDim, 1);
    }
  }

  // Direct isReshapeGroupEquivalent checks.
  auto allGroupsEq = [&](int a, int b, bool allowNonDivisible) {
    auto rt1 = cast<RankedTensorType>(func.getArgument(a).getType());
    auto rt2 = cast<RankedTensorType>(func.getArgument(b).getType());
    TensorShardingAttr s1 = getSharding(func.getArgument(a));
    TensorShardingAttr s2 = getSharding(func.getArgument(b));
    for (const ReshapeGroupInfo& group : buildReshapeGroupInfos(rt1, rt2)) {
      if (!isReshapeGroupEquivalent(group, s1, rt1, s2, rt2, mesh,
                                    allowNonDivisible)) {
        return false;
      }
    }
    return true;
  };

  EXPECT_FALSE(allGroupsEq(0, 1, /*allowNonDivisible=*/false));
  EXPECT_FALSE(allGroupsEq(0, 1, /*allowNonDivisible=*/true));
  EXPECT_TRUE(allGroupsEq(2, 3, /*allowNonDivisible=*/false));
  EXPECT_TRUE(allGroupsEq(2, 3, /*allowNonDivisible=*/true));
  EXPECT_TRUE(allGroupsEq(0, 0, /*allowNonDivisible=*/false));
  EXPECT_TRUE(allGroupsEq(0, 0, /*allowNonDivisible=*/true));
  EXPECT_FALSE(allGroupsEq(4, 0, /*allowNonDivisible=*/false));
  EXPECT_FALSE(allGroupsEq(4, 0, /*allowNonDivisible=*/true));
  EXPECT_FALSE(allGroupsEq(5, 6, /*allowNonDivisible=*/false));
  EXPECT_FALSE(allGroupsEq(7, 8, /*allowNonDivisible=*/false));
  EXPECT_TRUE(allGroupsEq(9, 10, /*allowNonDivisible=*/false));
  EXPECT_TRUE(allGroupsEq(9, 10, /*allowNonDivisible=*/true));

  // Invalid inputs passed directly to isReshapeGroupEquivalent.
  {
    ReshapeGroupInfo group{0, 2, 0, 1, 2, 1};
    auto rt9 = cast<RankedTensorType>(func.getArgument(9).getType());
    auto rt10 = cast<RankedTensorType>(func.getArgument(10).getType());
    auto rt11 = cast<RankedTensorType>(func.getArgument(11).getType());
    TensorShardingAttr s9 = getSharding(func.getArgument(9));
    TensorShardingAttr s10 = getSharding(func.getArgument(10));
    TensorShardingAttr s11 = getSharding(func.getArgument(11));
    auto mismatchedType = RankedTensorType::get({2, 3}, f32Type);
    EXPECT_FALSE(isReshapeGroupEquivalent(group, s11, rt11, s10, rt10, mesh));
    EXPECT_FALSE(isReshapeGroupEquivalent(group, s9, rt9, s11, rt11, mesh));
    EXPECT_FALSE(
        isReshapeGroupEquivalent(group, s9, mismatchedType, s10, rt10, mesh));
  }
}

TEST_F(UtilsTest,
       IsShardingEquivalentAcrossReshapesSingleDeviceAndRankMismatch) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @single = <[], device_ids=[0]>
  sdy.mesh @single1 = <[], device_ids=[1]>
  sdy.mesh @mesh = <["x"=2]>
  func.func @test(
      %arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@single, []>},
      %arg1: tensor<8xf32> {sdy.sharding = #sdy.sharding<@single, []>},
      %arg2: tensor<8xf32> {sdy.sharding = #sdy.sharding<@single1, []>},
      %arg3: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg4: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  TensorShardingAttr singleS0 = getSharding(func.getArgument(0));
  TensorShardingAttr singleS1 = getSharding(func.getArgument(1));
  TensorShardingAttr singleOther = getSharding(func.getArgument(2));
  auto rt2x4 = cast<RankedTensorType>(func.getArgument(0).getType());
  auto rt8 = cast<RankedTensorType>(func.getArgument(1).getType());
  MeshAttr singleMesh = singleS0.getMesh(func);

  // Verified single-device shardings have rank 0 on non-scalar tensors.
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(singleS0, rt2x4, singleS1, rt8,
                                                 func,
                                                 /*allowNonDivisible=*/false));
  EXPECT_TRUE(isShardingEquivalentAcrossReshapes(singleS0, rt2x4, singleS1, rt8,
                                                 func,
                                                 /*allowNonDivisible=*/true));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      singleS0, rt2x4, singleOther, rt8, func, /*allowNonDivisible=*/false));

  SmallVector<ReshapeGroupInfo> groups = buildReshapeGroupInfos(rt2x4, rt8);
  ASSERT_EQ(groups.size(), 1);
  EXPECT_TRUE(isReshapeGroupEquivalent(groups[0], singleS0, rt2x4, singleS1,
                                       rt8, singleMesh,
                                       /*allowNonDivisible=*/false));
  EXPECT_FALSE(isReshapeGroupEquivalent(groups[0], singleS0, rt2x4, singleOther,
                                        rt8, singleMesh,
                                        /*allowNonDivisible=*/false));

  // Rank-0 sharding on a multi-device mesh with non-scalar tensors must return
  // false rather than indexing out of bounds.
  TensorShardingAttr badRankSharding =
      TensorShardingAttr::get(&context, "mesh", /*dimShardings=*/{},
                              /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  TensorShardingAttr validS4 = getSharding(func.getArgument(4));
  MeshAttr multiMesh = validS4.getMesh(func);
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      badRankSharding, rt2x4, validS4, rt8, func, /*allowNonDivisible=*/false));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      badRankSharding, rt2x4, validS4, rt8, func, /*allowNonDivisible=*/true));
  EXPECT_FALSE(isReshapeGroupEquivalent(groups[0], badRankSharding, rt2x4,
                                        validS4, rt8, multiMesh,
                                        /*allowNonDivisible=*/false));
}

TEST_F(UtilsTest, IsShardingEquivalentAcrossReshapesLargeAxesAndOverflow) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @large32 = <["x"=65536, "y"=65536]>
  sdy.mesh @overflow64 = <["a"=4611686018427387904, "b"=4]>
  sdy.mesh @mesh16 = <["x"=16]>
  func.func @test(
      %arg0: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@large32, [{"x", "y"}, {}]>},
      %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@large32, [{"x", "y"}]>},
      %arg2: tensor<2x2xf32> {sdy.sharding = #sdy.sharding<@overflow64, [{"a", "b"}, {}]>},
      %arg3: tensor<4xf32> {sdy.sharding = #sdy.sharding<@overflow64, [{"a", "b"}]>},
      %arg4: tensor<1x1152921504606846976xf32> {sdy.sharding = #sdy.sharding<@mesh16, [{"x"}, {}]>},
      %arg5: tensor<2x576460752303423488xf32> {sdy.sharding = #sdy.sharding<@mesh16, [{"x"}, {}]>}) {
    return
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));

  // 65536 * 65536 must not truncate to 0 in 32-bit int.
  TensorShardingAttr largeS0 = getSharding(func.getArgument(0));
  TensorShardingAttr largeS1 = getSharding(func.getArgument(1));
  auto rt2x2 = cast<RankedTensorType>(func.getArgument(0).getType());
  auto rt4 = cast<RankedTensorType>(func.getArgument(1).getType());
  MeshAttr large32Mesh = largeS0.getMesh(func);
  EXPECT_EQ(getTotalAxesSize(large32Mesh.getAxes()), int64_t{4294967296});
  EXPECT_EQ(
      getTotalAxesSize(largeS0.getDimShardings()[0].getAxes(), large32Mesh),
      int64_t{4294967296});
  SmallVector<ReshapeGroupInfo> largeGroups =
      buildReshapeGroupInfos(rt2x2, rt4);
  ASSERT_EQ(largeGroups.size(), 1);
  EXPECT_TRUE(largeGroups[0].hasIndivisibility(largeS0, largeS1, large32Mesh,
                                               rt2x2, rt4));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      largeS0, rt2x2, largeS1, rt4, func, /*allowNonDivisible=*/false));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      largeS0, rt2x2, largeS1, rt4, func, /*allowNonDivisible=*/true));

  // 64-bit axis product overflow is handled conservatively without UB/SIGFPE.
  TensorShardingAttr ovfS2 = getSharding(func.getArgument(2));
  TensorShardingAttr ovfS3 = getSharding(func.getArgument(3));
  MeshAttr ovfMesh = ovfS2.getMesh(func);
  EXPECT_TRUE(
      largeGroups[0].hasIndivisibility(ovfS2, ovfS3, ovfMesh, rt2x2, rt4));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      ovfS2, rt2x2, ovfS3, rt4, func, /*allowNonDivisible=*/false));
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      ovfS2, rt2x2, ovfS3, rt4, func, /*allowNonDivisible=*/true));

  // Oversharding pushing padded group volume past INT64_MAX returns false
  // safely without signed overflow UB.
  EXPECT_FALSE(isShardingEquivalentAcrossReshapes(
      getSharding(func.getArgument(4)), func.getArgument(4).getType(),
      getSharding(func.getArgument(5)), func.getArgument(5).getType(), func,
      /*allowNonDivisible=*/false));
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

TEST_F(UtilsTest, SingleIndexEdgeOwnerSharding_ManualComputationOp) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["x"=2, "y"=2, "z"=2]>
  func.func @with_manual_axes(
      %arg0: tensor<4x4xf32>,
      %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
    %0:2 = sdy.manual_computation(%arg0, %arg1)
        in_shardings=[<@mesh, [{"x", "y"}, {}], unreduced={"z"}>,
                      <@mesh, [{"z"}, {"x"}]>]
        out_shardings=[<@mesh, [{"x"}, {"y"}]>, <@mesh, [{}, {"x", "z"}]>]
        manual_axes={"x"} (%a0: tensor<2x4xf32>, %a1: tensor<4x2xf32>) {
      sdy.return %a0, %a1 : tensor<2x4xf32>, tensor<4x2xf32>
    } : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    return %0#0, %0#1 : tensor<4x4xf32>, tensor<4x4xf32>
  }
  func.func @empty_manual_axes(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
    %0 = sdy.manual_computation(%arg0)
        in_shardings=[<@mesh, [{"x"}, {"y"}]>]
        out_shardings=[<@mesh, [{"y"}, {"x"}]>]
        manual_axes={} (%a0: tensor<4x4xf32>) {
      sdy.return %a0 : tensor<4x4xf32>
    } : (tensor<4x4xf32>) -> tensor<4x4xf32>
    return %0 : tensor<4x4xf32>
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto checkManualComp = [](ManualComputationOp op) {
    SmallVector<TensorShardingAttr> expectedIn =
        op.getBlockArgumentEdgeOwnerShardings();
    SmallVector<TensorShardingAttr> expectedOut =
        op.getOpResultEdgeOwnerShardings();
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      EXPECT_EQ(op.getBlockArgumentEdgeOwnerSharding(i), expectedIn[i]);
      EXPECT_EQ(getSharding(op.getBody().getArgument(i)), expectedIn[i]);
    }
    for (unsigned i = 0; i < op.getNumResults(); ++i) {
      EXPECT_EQ(op.getOpResultEdgeOwnerSharding(i), expectedOut[i]);
      EXPECT_EQ(getSharding(op.getResult(i)), expectedOut[i]);
    }
  };

  auto funcManual =
      cast<func::FuncOp>(module->lookupSymbol("with_manual_axes"));
  checkManualComp(cast<ManualComputationOp>(*funcManual.getOps().begin()));

  auto funcEmpty =
      cast<func::FuncOp>(module->lookupSymbol("empty_manual_axes"));
  auto emptyOp = cast<ManualComputationOp>(*funcEmpty.getOps().begin());
  checkManualComp(emptyOp);
  EXPECT_EQ(emptyOp.getBlockArgumentEdgeOwnerSharding(0),
            emptyOp.getInSharding(0));
}

TEST_F(UtilsTest,
       SingleIndexEdgeOwnerSharding_NamedComputationAndStableHloOps) {
  auto module = mlir::parseSourceString<ModuleOp>(R"mlir(
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @test(
      %arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>,
      %cond: tensor<i1>, %idx: tensor<i32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
    %0:2 = sdy.named_computation<"with_shardings">(%arg0, %arg1)
        in_shardings=[<@mesh, [{"x"}, {}]>, <@mesh, [{}, {"y"}]>]
        out_shardings=[<@mesh, [{"y"}, {}]>, <@mesh, [{}, {"x"}]>]
        (%a0: tensor<4x4xf32>, %a1: tensor<4x4xf32>) {
      sdy.return %a0, %a1 : tensor<4x4xf32>, tensor<4x4xf32>
    } : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    %1:2 = sdy.named_computation<"without_shardings">(%0#0, %0#1)
        (%a0: tensor<4x4xf32>, %a1: tensor<4x4xf32>) {
      sdy.return %a0, %a1 : tensor<4x4xf32>, tensor<4x4xf32>
    } : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    %2:2 = stablehlo.while(%w0 = %1#0, %w1 = %1#1) : tensor<4x4xf32>, tensor<4x4xf32>
        attributes {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{}, {"y"}]>]>}
        cond {
      stablehlo.return %cond : tensor<i1>
    } do {
      stablehlo.return %w0, %w1 : tensor<4x4xf32>, tensor<4x4xf32>
    }
    %3:2 = stablehlo.while(%w0 = %2#0, %w1 = %2#1) : tensor<4x4xf32>, tensor<4x4xf32>
        cond {
      stablehlo.return %cond : tensor<i1>
    } do {
      stablehlo.return %w0, %w1 : tensor<4x4xf32>, tensor<4x4xf32>
    }
    %4:2 = "stablehlo.if"(%cond) ({
      stablehlo.return %3#0, %3#1 : tensor<4x4xf32>, tensor<4x4xf32>
    }, {
      stablehlo.return %3#1, %3#0 : tensor<4x4xf32>, tensor<4x4xf32>
    }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{}, {"y"}]>]>}
        : (tensor<i1>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    %5:2 = "stablehlo.if"(%cond) ({
      stablehlo.return %4#0, %4#1 : tensor<4x4xf32>, tensor<4x4xf32>
    }, {
      stablehlo.return %4#1, %4#0 : tensor<4x4xf32>, tensor<4x4xf32>
    }) : (tensor<i1>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    %6:2 = "stablehlo.case"(%idx) ({
      stablehlo.return %5#0, %5#1 : tensor<4x4xf32>, tensor<4x4xf32>
    }, {
      stablehlo.return %5#1, %5#0 : tensor<4x4xf32>, tensor<4x4xf32>
    }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>, <@mesh, [{}, {"x"}]>]>}
        : (tensor<i32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    %7:2 = "stablehlo.case"(%idx) ({
      stablehlo.return %6#0, %6#1 : tensor<4x4xf32>, tensor<4x4xf32>
    }, {
      stablehlo.return %6#1, %6#0 : tensor<4x4xf32>, tensor<4x4xf32>
    }) : (tensor<i32>) -> (tensor<4x4xf32>, tensor<4x4xf32>)
    %8:2 = stablehlo.optimization_barrier
        {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>, <@mesh, [{}, {"y"}]>]>}
        %7#0, %7#1 : tensor<4x4xf32>, tensor<4x4xf32>
    %9:2 = stablehlo.optimization_barrier %8#0, %8#1
        : tensor<4x4xf32>, tensor<4x4xf32>
    return %9#0, %9#1 : tensor<4x4xf32>, tensor<4x4xf32>
  }
}
)mlir",
                                                  &context);
  ASSERT_TRUE(module);
  auto func = cast<func::FuncOp>(module->lookupSymbol("test"));
  SmallVector<ShardableDataFlowOpInterface> dataFlowOps;
  for (Operation& op : func.getBody().front().without_terminator()) {
    dataFlowOps.push_back(cast<ShardableDataFlowOpInterface>(&op));
  }
  ASSERT_EQ(dataFlowOps.size(), 10);

  auto checkOp = [](ShardableDataFlowOpInterface op, bool expectNullArgs,
                    bool expectNullResults) {
    SmallVector<TensorShardingAttr> expectedArgs =
        op.getBlockArgumentEdgeOwnerShardings();
    SmallVector<TensorShardingAttr> expectedResults =
        op.getOpResultEdgeOwnerShardings();
    for (unsigned i = 0; i < 2; ++i) {
      if (expectNullArgs) {
        EXPECT_EQ(op.getBlockArgumentEdgeOwnerSharding(i), nullptr);
      } else {
        EXPECT_EQ(op.getBlockArgumentEdgeOwnerSharding(i), expectedArgs[i]);
      }
      if (expectNullResults) {
        EXPECT_EQ(op.getOpResultEdgeOwnerSharding(i), nullptr);
      } else {
        EXPECT_EQ(op.getOpResultEdgeOwnerSharding(i), expectedResults[i]);
      }
    }
  };

  for (size_t i = 0; i < dataFlowOps.size(); ++i) {
    bool hasInShardings = i == 0;
    bool hasOutShardings = (i % 2 == 0);
    checkOp(dataFlowOps[i], /*expectNullArgs=*/!hasInShardings,
            /*expectNullResults=*/!hasOutShardings);
  }
}

TEST_F(UtilsTest, CanCoexistWithoutOverlap) {
  EXPECT_TRUE(canCoexistWithoutOverlap(ArrayRef<AxisRefAttr>{},
                                       ArrayRef<AxisRefAttr>{}));
  EXPECT_TRUE(canCoexistWithoutOverlap(
      ArrayRef<AxisRefAttr>{}, AxisRefVector{createSubAxis("a", 1, 2)}));
  EXPECT_TRUE(canCoexistWithoutOverlap(AxisRefVector{createSubAxis("a", 1, 2)},
                                       ArrayRef<AxisRefAttr>{}));
  EXPECT_TRUE(canCoexistWithoutOverlap(
      AxisRefVector{createSubAxis("a", 1, 2), createAxis("b")},
      AxisRefVector{createSubAxis("a", 2, 3)}));
  EXPECT_TRUE(canCoexistWithoutOverlap(
      AxisRefVector{createSubAxis("a", 1, 2)},
      AxisRefVector{createSubAxis("a", 6, 2), createAxis("b")}));
  EXPECT_FALSE(canCoexistWithoutOverlap(
      AxisRefVector{createAxis("b"), createSubAxis("a", 1, 2)},
      AxisRefVector{createSubAxis("a", 3, 2)}));
  EXPECT_FALSE(canCoexistWithoutOverlap(
      AxisRefVector{createSubAxis("a", 1, 2)},
      AxisRefVector{createAxis("b"), createSubAxis("a", 3, 2)}));
  EXPECT_FALSE(
      canCoexistWithoutOverlap(AxisRefVector{createSubAxis("a", 1, 4)},
                               AxisRefVector{createSubAxis("a", 2, 2)}));
  EXPECT_FALSE(canCoexistWithoutOverlap(
      AxisRefVector{createAxis("a")},
      AxisRefVector{createAxis("a"), createAxis("b")}));
}

TEST_F(UtilsTest, IsZerolessFloat) {
  Type f8e8m0fnu = Float8E8M0FNUType::get(&context);
  EXPECT_TRUE(isZerolessFloat(f8e8m0fnu));
  EXPECT_TRUE(isZerolessFloat(RankedTensorType::get({4, 8}, f8e8m0fnu)));

  EXPECT_FALSE(isZerolessFloat(Float32Type::get(&context)));
  EXPECT_FALSE(isZerolessFloat(BFloat16Type::get(&context)));
  EXPECT_FALSE(isZerolessFloat(Float16Type::get(&context)));
  EXPECT_FALSE(isZerolessFloat(Float8E4M3FNType::get(&context)));
  EXPECT_FALSE(isZerolessFloat(Float8E5M2Type::get(&context)));
  EXPECT_FALSE(isZerolessFloat(Float4E2M1FNType::get(&context)));
  EXPECT_FALSE(isZerolessFloat(Float8E5M3FNUType::get(&context)));
  EXPECT_FALSE(
      isZerolessFloat(RankedTensorType::get({4}, Float32Type::get(&context))));
  EXPECT_FALSE(isZerolessFloat(IntegerType::get(&context, 32)));
  EXPECT_FALSE(isZerolessFloat(ComplexType::get(Float32Type::get(&context))));
  EXPECT_FALSE(isZerolessFloat(Type()));
}

TEST_F(UtilsTest, IsUnsignedFloat) {
  Type f8e8m0fnu = Float8E8M0FNUType::get(&context);
  Type f8e5m3fnu = Float8E5M3FNUType::get(&context);
  EXPECT_TRUE(isUnsignedFloat(f8e8m0fnu));
  EXPECT_TRUE(isUnsignedFloat(RankedTensorType::get({4, 8}, f8e8m0fnu)));
  EXPECT_TRUE(isUnsignedFloat(f8e5m3fnu));
  EXPECT_TRUE(isUnsignedFloat(RankedTensorType::get({4, 8}, f8e5m3fnu)));

  EXPECT_FALSE(isUnsignedFloat(Float32Type::get(&context)));
  EXPECT_FALSE(isUnsignedFloat(BFloat16Type::get(&context)));
  EXPECT_FALSE(isUnsignedFloat(Float16Type::get(&context)));
  EXPECT_FALSE(isUnsignedFloat(Float8E4M3FNType::get(&context)));
  EXPECT_FALSE(isUnsignedFloat(Float8E5M2Type::get(&context)));
  EXPECT_FALSE(isUnsignedFloat(Float4E2M1FNType::get(&context)));
  EXPECT_FALSE(
      isUnsignedFloat(RankedTensorType::get({4}, Float32Type::get(&context))));
  EXPECT_FALSE(isUnsignedFloat(IntegerType::get(&context, 32)));
  EXPECT_FALSE(
      isUnsignedFloat(IntegerType::get(&context, 32, IntegerType::Unsigned)));
  EXPECT_FALSE(isUnsignedFloat(ComplexType::get(Float32Type::get(&context))));
  EXPECT_FALSE(isUnsignedFloat(Type()));
}
}  // namespace

}  // namespace sdy
}  // namespace mlir
