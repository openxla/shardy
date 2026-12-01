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

#include "shardy/dialect/sdy/transforms/export/utils.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/testing_utils.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "stablehlo/dialect/StablehloOps.h"
#include <gtest/gtest.h>

namespace mlir {
namespace sdy {
namespace {

class ExportUtilsTest : public ShardyTestBase {
 protected:
  void SetUp() override {
    ShardyTestBase::SetUp();
    moduleOp = mlir::parseSourceString<ModuleOp>(
        "module {\n"
        "  sdy.mesh @mesh = <[\"x\"=2, \"y\"=4]>\n"
        "}",
        &context);
    f32Type = Builder(&context).getF32Type();
  }

  const SymbolTable& getSymbolTable() {
    return symbolTableCollection.getSymbolTable(moduleOp.get());
  }

  Type f32Type;
  OwningOpRef<ModuleOp> moduleOp;

 private:
  mlir::SymbolTableCollection symbolTableCollection;
};

TEST_F(ExportUtilsTest, GetShardIndexInterleavedSubAxes) {
  // mesh = <["a"=4, "b"=2]>
  // axes = ["a":2(2), "b", "a":1(2)]
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "a", 4),
                               MeshAxisAttr::get(&context, "b", 2)});

  AxisRefAttr aLow =
      AxisRefAttr::get(&context, "a", /*subAxisPreSize=*/2, /*subAxisSize=*/2);
  AxisRefAttr b = AxisRefAttr::get(&context, "b");
  AxisRefAttr aHigh =
      AxisRefAttr::get(&context, "a", /*subAxisPreSize=*/1, /*subAxisSize=*/2);

  SmallVector<AxisRefAttr> axes = {aLow, b, aHigh};

  // Device IDs in {0..7}
  // Mesh layout: id = a * 2 + b, where a = 2 * a_high + a_low
  //   b = id % 2
  //   a_low = (id / 2) % 2
  //   a_high = id / 4
  // Shard index for axes {a_low, b, a_high}:
  //   shardIndex = 4 * a_low + 2 * b + a_high
  EXPECT_EQ(getShardIndex(0, mesh, axes), 0);
  EXPECT_EQ(getShardIndex(1, mesh, axes), 2);
  EXPECT_EQ(getShardIndex(2, mesh, axes), 4);
  EXPECT_EQ(getShardIndex(3, mesh, axes), 6);
  EXPECT_EQ(getShardIndex(4, mesh, axes), 1);
  EXPECT_EQ(getShardIndex(5, mesh, axes), 3);
  EXPECT_EQ(getShardIndex(6, mesh, axes), 5);
  EXPECT_EQ(getShardIndex(7, mesh, axes), 7);
}

TEST_F(ExportUtilsTest, GetShardIndexWithExplicitDeviceIds) {
  // mesh = <["a"=4, "b"=2], device_ids=[7, 6, 5, 4, 3, 2, 1, 0]>
  // Mapping from physical deviceId to logical device index:
  //   logicalDeviceId = 7 - deviceId
  // For axis "a" (size 4), with suffixSize = 2 (size of axis "b"):
  //   shardIndex = (logicalDeviceId / 2) % 4
  SmallVector<int64_t> deviceIds = {7, 6, 5, 4, 3, 2, 1, 0};
  MeshAttr mesh = MeshAttr::get(&context,
                                {MeshAxisAttr::get(&context, "a", 4),
                                 MeshAxisAttr::get(&context, "b", 2)},
                                deviceIds);

  AxisRefAttr a = AxisRefAttr::get(&context, "a");
  SmallVector<AxisRefAttr> axes = {a};

  EXPECT_EQ(getShardIndex(7, mesh, axes), 0);
  EXPECT_EQ(getShardIndex(6, mesh, axes), 0);
  EXPECT_EQ(getShardIndex(5, mesh, axes), 1);
  EXPECT_EQ(getShardIndex(4, mesh, axes), 1);
  EXPECT_EQ(getShardIndex(3, mesh, axes), 2);
  EXPECT_EQ(getShardIndex(2, mesh, axes), 2);
  EXPECT_EQ(getShardIndex(1, mesh, axes), 3);
  EXPECT_EQ(getShardIndex(0, mesh, axes), 3);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeAlreadyDivisible) {
  auto origType = RankedTensorType::get({8, 16}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "mesh",
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "y")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  Type paddedType =
      getDivisiblePaddedType(origType, sharding, getSymbolTable());
  EXPECT_EQ(paddedType, origType);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeIndivisible) {
  auto origType = RankedTensorType::get({7, 15}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "mesh",
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "y")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  Type paddedType =
      getDivisiblePaddedType(origType, sharding, getSymbolTable());
  EXPECT_EQ(paddedType, RankedTensorType::get({8, 16}, f32Type));
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeWithAllowedAxes) {
  auto origType = RankedTensorType::get({7, 15}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "mesh",
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "y")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  llvm::DenseSet<StringRef> allowedAxes = {"x"};
  Type paddedType = getDivisiblePaddedType(origType, sharding, getSymbolTable(),
                                           &allowedAxes);
  // Dim 0 (axis "x", size 2) is padded from 7 to 8.
  // Dim 1 (axis "y") is not in allowedAxes, so it remains 15.
  EXPECT_EQ(paddedType, RankedTensorType::get({8, 15}, f32Type));
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeReplicated) {
  auto origType = RankedTensorType::get({7, 15}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "mesh",
      {DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true),
       DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  Type paddedType =
      getDivisiblePaddedType(origType, sharding, getSymbolTable());
  EXPECT_EQ(paddedType, origType);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDynamicShape) {
  auto origType = RankedTensorType::get({ShapedType::kDynamic, 15}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "mesh",
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "y")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  Type paddedType =
      getDivisiblePaddedType(origType, sharding, getSymbolTable());
  EXPECT_EQ(paddedType,
            RankedTensorType::get({ShapedType::kDynamic, 16}, f32Type));
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeUnknownMesh) {
  auto origType = RankedTensorType::get({7, 15}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "unknown_mesh",
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "y")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  Type paddedType =
      getDivisiblePaddedType(origType, sharding, getSymbolTable());
  EXPECT_EQ(paddedType, origType);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeNonRankedType) {
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, "mesh",
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  Type paddedType = getDivisiblePaddedType(f32Type, sharding, getSymbolTable());
  EXPECT_EQ(paddedType, f32Type);
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolSymbolRef) {
  FlatSymbolRefAttr sym = FlatSymbolRefAttr::get(&context, "mesh");
  SymbolTable symbolTable(moduleOp.get());
  EXPECT_EQ(getOrCreateMeshSymbol(moduleOp.get(), sym, symbolTable), sym);
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolExistingMeshAttr) {
  MeshAttr meshAttr =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 2),
                               MeshAxisAttr::get(&context, "y", 4)});
  SymbolTable symbolTable(moduleOp.get());
  FlatSymbolRefAttr sym =
      getOrCreateMeshSymbol(moduleOp.get(), meshAttr, symbolTable);
  ASSERT_NE(sym, nullptr);
  EXPECT_EQ(sym.getValue(), "mesh");
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolNewMeshAttr) {
  MeshAttr newMeshAttr =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "z", 8)});
  SymbolTable symbolTable(moduleOp.get());
  FlatSymbolRefAttr sym =
      getOrCreateMeshSymbol(moduleOp.get(), newMeshAttr, symbolTable);
  ASSERT_NE(sym, nullptr);
  auto meshOp = symbolTable.lookup<MeshOp>(sym.getValue());
  ASSERT_NE(meshOp, nullptr);
  EXPECT_EQ(meshOp.getMesh(), newMeshAttr);
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolNullOrInvalidAttr) {
  SymbolTable symbolTable(moduleOp.get());
  EXPECT_EQ(getOrCreateMeshSymbol(moduleOp.get(), nullptr, symbolTable),
            nullptr);
  EXPECT_EQ(getOrCreateMeshSymbol(moduleOp.get(), UnitAttr::get(&context),
                                  symbolTable),
            nullptr);
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolDirectModule) {
  MeshAttr meshAttr =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 2),
                               MeshAxisAttr::get(&context, "y", 4)});
  SymbolTable symbolTable(moduleOp.get());
  FlatSymbolRefAttr sym = getOrCreateMeshSymbol(
      moduleOp.get()->getLoc(), moduleOp.get(), meshAttr, symbolTable);
  ASSERT_NE(sym, nullptr);
  EXPECT_EQ(sym.getValue(), "mesh");
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolNestedOp) {
  SymbolTable symbolTable(moduleOp.get());
  Operation* nestedOp = *moduleOp.get().getOps<MeshOp>().begin();
  FlatSymbolRefAttr sym = FlatSymbolRefAttr::get(&context, "mesh");
  EXPECT_EQ(getOrCreateMeshSymbol(nestedOp, sym, symbolTable), sym);
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolGlobalMesh) {
  // Create a global mesh (non-single-device, non-empty axes) and add it to the
  // module.
  MeshAttr globalMeshAttr =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 4)});
  SymbolTable symbolTable(moduleOp.get());

  OpBuilder builder(moduleOp.get().getBodyRegion());
  MeshOp globalMeshOp = MeshOp::create(builder, moduleOp.get().getLoc(),
                                       "global_mesh", globalMeshAttr);
  symbolTable.insert(globalMeshOp);

  // Calling getOrCreateMeshSymbol with the matching inlined MeshAttr should
  // return the global_mesh symbol ref.
  FlatSymbolRefAttr sym =
      getOrCreateMeshSymbol(moduleOp.get(), globalMeshAttr, symbolTable);
  ASSERT_NE(sym, nullptr);
  EXPECT_EQ(sym.getValue(), "global_mesh");
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolSingleDeviceMesh) {
  // Create a single-device mesh with device_ids.
  MeshAttr singleDeviceMeshAttr =
      MeshAttr::get(&context, /*axes=*/{}, /*deviceIds=*/{0});
  SymbolTable symbolTable(moduleOp.get());

  FlatSymbolRefAttr sym =
      getOrCreateMeshSymbol(moduleOp.get(), singleDeviceMeshAttr, symbolTable);
  ASSERT_NE(sym, nullptr);

  auto meshOp = symbolTable.lookup<MeshOp>(sym.getValue());
  ASSERT_NE(meshOp, nullptr);
  EXPECT_EQ(meshOp.getMesh(), singleDeviceMeshAttr);
  EXPECT_TRUE(meshOp.getMesh().isSingleDevice());
}

TEST_F(ExportUtilsTest, GetOrCreateMeshSymbolExistingSingleDeviceMesh) {
  MeshAttr singleDeviceMeshAttr =
      MeshAttr::get(&context, /*axes=*/{}, /*deviceIds=*/{0});
  SymbolTable symbolTable(moduleOp.get());

  OpBuilder builder(moduleOp.get().getBodyRegion());
  MeshOp singleDeviceMeshOp =
      MeshOp::create(builder, moduleOp.get().getLoc(), "single_device_mesh",
                     singleDeviceMeshAttr);
  symbolTable.insert(singleDeviceMeshOp);

  FlatSymbolRefAttr sym =
      getOrCreateMeshSymbol(moduleOp.get(), singleDeviceMeshAttr, symbolTable);
  ASSERT_NE(sym, nullptr);
  EXPECT_EQ(sym.getValue(), "single_device_mesh");
}

TEST_F(ExportUtilsTest, BuildReshapeGroupInfos) {
  auto inType = RankedTensorType::get({3, 16, 7}, f32Type);
  auto outType = RankedTensorType::get({3, 4, 4, 7}, f32Type);

  SmallVector<ReshapeGroupInfo> groups =
      buildReshapeGroupInfos(inType, outType);
  ASSERT_EQ(groups.size(), 3);

  // Group 0: 3 -> 3 (passthrough)
  EXPECT_EQ(groups[0].inStartDim, 0);
  EXPECT_EQ(groups[0].inLastDim, 1);
  EXPECT_EQ(groups[0].outStartDim, 0);
  EXPECT_EQ(groups[0].outLastDim, 1);
  EXPECT_TRUE(groups[0].isPassthrough());

  // Group 1: 16 -> 4x4 (split)
  EXPECT_EQ(groups[1].inStartDim, 1);
  EXPECT_EQ(groups[1].inLastDim, 2);
  EXPECT_EQ(groups[1].outStartDim, 1);
  EXPECT_EQ(groups[1].outLastDim, 3);
  EXPECT_TRUE(groups[1].isSplit());
  EXPECT_FALSE(groups[1].isPassthrough());

  // Group 2: 7 -> 7 (passthrough)
  EXPECT_EQ(groups[2].inStartDim, 2);
  EXPECT_EQ(groups[2].inLastDim, 3);
  EXPECT_EQ(groups[2].outStartDim, 3);
  EXPECT_EQ(groups[2].outLastDim, 4);
  EXPECT_TRUE(groups[2].isPassthrough());
}

TEST_F(ExportUtilsTest, GetReductionType) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @test_ops(%arg0: tensor<4xf32>, %arg1: tensor<f32>,
                            %arg2: tensor<4xi64>, %arg3: tensor<4xf32>) {
          %0 = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %1 = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.maximum across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %2 = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.minimum across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %3 = "stablehlo.reduce"(%arg0, %arg1) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.multiply %a, %b : tensor<f32>
            stablehlo.return %m : tensor<f32>
          }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %4 = "stablehlo.scatter"(%arg0, %arg2, %arg3) ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %max = stablehlo.maximum %a, %b : tensor<f32>
            stablehlo.return %max : tensor<f32>
          }) {
            scatter_dimension_numbers = #stablehlo.scatter<
              update_window_dims = [],
              inserted_window_dims = [0],
              input_batching_dims = [],
              scatter_indices_batching_dims = [],
              scatter_dims_to_operand_dims = [0],
              index_vector_dim = 1>
          } : (tensor<4xf32>, tensor<4xi64>, tensor<4xf32>) -> tensor<4xf32>
          %5 = "stablehlo.reduce"(%arg0, %arg1) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %b, %a : tensor<f32>
            stablehlo.return %s : tensor<f32>
          }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %6 = "stablehlo.reduce"(%arg0, %arg1) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.maximum %a, %b : tensor<f32>
            %d = stablehlo.subtract %a, %m : tensor<f32>
            %res = stablehlo.add %m, %d : tensor<f32>
            stablehlo.return %res : tensor<f32>
          }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %7 = "stablehlo.reduce"(%arg0, %arg1) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %dup = stablehlo.add %a, %a : tensor<f32>
            stablehlo.return %dup : tensor<f32>
          }) : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
          %8:2 = "stablehlo.reduce"(%arg0, %arg3, %arg1, %arg1) <{dimensions = array<i64: 0>}> ({
          ^bb0(%a0: tensor<f32>, %a1: tensor<f32>, %b0: tensor<f32>, %b1: tensor<f32>):
            %r0 = stablehlo.add %a0, %b0 : tensor<f32>
            %r1 = stablehlo.add %a0, %b0 : tensor<f32>
            stablehlo.return %r0, %r1 : tensor<f32>, tensor<f32>
          }) : (tensor<4xf32>, tensor<4xf32>, tensor<f32>, tensor<f32>) -> (tensor<f32>, tensor<f32>)
          return
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);
  auto funcOp = cast<func::FuncOp>(module->lookupSymbol("test_ops"));
  Block& block = funcOp.getBody().front();
  auto it = block.begin();
  Operation* reduceAdd = &*it++;
  Operation* reduceMax = &*it++;
  Operation* reduceMin = &*it++;
  Operation* reduceMul = &*it++;
  Operation* scatterMax = &*it++;
  Operation* reduceCommutedAdd = &*it++;
  Operation* reduceMultiOpAdd = &*it++;
  Operation* reduceSelfAdd = &*it++;
  Operation* reduceWrongArgIdx = &*it++;

  EXPECT_EQ(getReductionType(reduceAdd), ReductionOp::SUM);
  EXPECT_EQ(getReductionType(reduceMax), ReductionOp::MAX);
  EXPECT_EQ(getReductionType(reduceMin), ReductionOp::MIN);
  EXPECT_EQ(getReductionType(reduceMul), std::nullopt);
  EXPECT_EQ(getReductionType(scatterMax), ReductionOp::MAX);
  EXPECT_EQ(getReductionType(reduceCommutedAdd), ReductionOp::SUM);
  EXPECT_EQ(getReductionType(reduceMultiOpAdd), std::nullopt);
  EXPECT_EQ(getReductionType(reduceSelfAdd), std::nullopt);
  EXPECT_EQ(getReductionType(reduceWrongArgIdx), std::nullopt);
}

TEST_F(ExportUtilsTest, GetReductionIdentityAttr) {
  OpBuilder builder(&context);
  Type i1Type = builder.getI1Type();
  Type i32Type = builder.getI32Type();
  Type u32Type = IntegerType::get(&context, 32, IntegerType::Unsigned);
  Type f8E4M3FNType = Float8E4M3FNType::get(&context);
  Type f8E5M2FNUZType = Float8E5M2FNUZType::get(&context);
  Type f8E4M3FNUZType = Float8E4M3FNUZType::get(&context);
  Type f8E4M3B11FNUZType = Float8E4M3B11FNUZType::get(&context);
  Type f8E8M0FNUType = Float8E8M0FNUType::get(&context);
  Type f8E5M3FNUType = Float8E5M3FNUType::get(&context);
  Type f6E2M3FNType = Float6E2M3FNType::get(&context);
  Type f6E3M2FNType = Float6E3M2FNType::get(&context);
  Type f4E2M1FNType = Float4E2M1FNType::get(&context);

  // SUM
  Attribute sumF32 =
      getReductionIdentityAttr(f32Type, ReductionOp::SUM, builder);
  EXPECT_EQ(cast<FloatAttr>(sumF32).getValueAsDouble(), 0.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E5M3FNUType,
                                                     ReductionOp::SUM, builder))
                .getValueAsDouble(),
            0.0);
  EXPECT_EQ(getReductionIdentityAttr(f8E8M0FNUType, ReductionOp::SUM, builder),
            Attribute());
  EXPECT_EQ(cast<IntegerAttr>(
                getReductionIdentityAttr(i1Type, ReductionOp::SUM, builder))
                .getInt(),
            0);
  Attribute sumI32 =
      getReductionIdentityAttr(i32Type, ReductionOp::SUM, builder);
  EXPECT_EQ(cast<IntegerAttr>(sumI32).getInt(), 0);

  // MIN
  Attribute minF32 =
      getReductionIdentityAttr(f32Type, ReductionOp::MIN, builder);
  EXPECT_TRUE(cast<FloatAttr>(minF32).getValue().isInfinity());
  EXPECT_FALSE(cast<FloatAttr>(minF32).getValue().isNegative());
  Attribute minF8 =
      getReductionIdentityAttr(f8E4M3FNType, ReductionOp::MIN, builder);
  EXPECT_EQ(cast<FloatAttr>(minF8).getValueAsDouble(), 448.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E5M2FNUZType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            57344.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E4M3FNUZType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            240.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E4M3B11FNUZType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            30.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E8M0FNUType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            std::ldexp(1.0, 127));
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E5M3FNUType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            114688.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f6E2M3FNType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            7.5);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f6E3M2FNType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            28.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f4E2M1FNType,
                                                     ReductionOp::MIN, builder))
                .getValueAsDouble(),
            6.0);
  Attribute minI1 = getReductionIdentityAttr(i1Type, ReductionOp::MIN, builder);
  EXPECT_EQ(cast<IntegerAttr>(minI1).getValue().getZExtValue(), 1);
  Attribute minI32 =
      getReductionIdentityAttr(i32Type, ReductionOp::MIN, builder);
  EXPECT_EQ(cast<IntegerAttr>(minI32).getInt(),
            std::numeric_limits<int32_t>::max());
  Attribute minU32 =
      getReductionIdentityAttr(u32Type, ReductionOp::MIN, builder);
  EXPECT_EQ(cast<IntegerAttr>(minU32).getValue().getZExtValue(),
            std::numeric_limits<uint32_t>::max());

  // MAX
  Attribute maxF32 =
      getReductionIdentityAttr(f32Type, ReductionOp::MAX, builder);
  EXPECT_TRUE(cast<FloatAttr>(maxF32).getValue().isInfinity());
  EXPECT_TRUE(cast<FloatAttr>(maxF32).getValue().isNegative());
  Attribute maxF8 =
      getReductionIdentityAttr(f8E4M3FNType, ReductionOp::MAX, builder);
  EXPECT_EQ(cast<FloatAttr>(maxF8).getValueAsDouble(), -448.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E5M2FNUZType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            -57344.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E4M3FNUZType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            -240.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E4M3B11FNUZType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            -30.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E8M0FNUType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            std::ldexp(1.0, -127));
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f8E5M3FNUType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            0.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f6E2M3FNType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            -7.5);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f6E3M2FNType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            -28.0);
  EXPECT_EQ(cast<FloatAttr>(getReductionIdentityAttr(f4E2M1FNType,
                                                     ReductionOp::MAX, builder))
                .getValueAsDouble(),
            -6.0);
  Attribute maxI1 = getReductionIdentityAttr(i1Type, ReductionOp::MAX, builder);
  EXPECT_EQ(cast<IntegerAttr>(maxI1).getValue().getZExtValue(), 0);
  Attribute maxI32 =
      getReductionIdentityAttr(i32Type, ReductionOp::MAX, builder);
  EXPECT_EQ(cast<IntegerAttr>(maxI32).getInt(),
            std::numeric_limits<int32_t>::min());
  Attribute maxU32 =
      getReductionIdentityAttr(u32Type, ReductionOp::MAX, builder);
  EXPECT_EQ(cast<IntegerAttr>(maxU32).getValue().getZExtValue(), 0);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDualSharding) {
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "a", 4),
                               MeshAxisAttr::get(&context, "b", 6)});

  auto origType = RankedTensorType::get({14, 15}, f32Type);
  TensorShardingAttr inSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  TensorShardingAttr outSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "b")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  // Dim 0: inShardSize = 4 ("a"), outShardSize = 6 ("b"). LCM(4, 6) = 12.
  // 14 padded to multiple of 12 -> 24.
  // Dim 1: inShardSize = 1, outShardSize = 4 ("a"). LCM(1, 4) = 4.
  // 15 padded to multiple of 4 -> 16.
  RankedTensorType paddedType =
      getDivisiblePaddedType(origType, inSharding, outSharding, mesh);
  EXPECT_EQ(paddedType, RankedTensorType::get({24, 16}, f32Type));
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDualShardingAlreadyDivisible) {
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "a", 4),
                               MeshAxisAttr::get(&context, "b", 6)});

  auto origType = RankedTensorType::get({24, 16}, f32Type);
  TensorShardingAttr inSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  TensorShardingAttr outSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "b")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  RankedTensorType paddedType =
      getDivisiblePaddedType(origType, inSharding, outSharding, mesh);
  EXPECT_EQ(paddedType, origType);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDualShardingNullMesh) {
  auto origType = RankedTensorType::get({14, 15}, f32Type);
  TensorShardingAttr nullSharding = nullptr;
  MeshAttr nullMesh = nullptr;
  RankedTensorType paddedType =
      getDivisiblePaddedType(origType, nullSharding, nullSharding, nullMesh);
  EXPECT_EQ(paddedType, origType);
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDualShardingNullSharding) {
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "a", 4),
                               MeshAxisAttr::get(&context, "b", 6)});

  auto origType = RankedTensorType::get({14, 15}, f32Type);
  TensorShardingAttr inSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  TensorShardingAttr outSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "b")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  TensorShardingAttr nullSharding = nullptr;
  // Null inSharding: Dim 0 padded to multiple of 6 -> 18, Dim 1 padded to 4
  // -> 16.
  EXPECT_EQ(getDivisiblePaddedType(origType, nullSharding, outSharding, mesh),
            RankedTensorType::get({18, 16}, f32Type));
  // Null outSharding: Dim 0 padded to multiple of 4 -> 16, Dim 1 is unsharded
  // -> 15.
  EXPECT_EQ(getDivisiblePaddedType(origType, inSharding, nullSharding, mesh),
            RankedTensorType::get({16, 15}, f32Type));
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDualShardingDynamicShape) {
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "a", 4),
                               MeshAxisAttr::get(&context, "b", 6)});

  auto origType = RankedTensorType::get({ShapedType::kDynamic, 15}, f32Type);
  TensorShardingAttr inSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  TensorShardingAttr outSharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "b")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "a")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  RankedTensorType paddedType =
      getDivisiblePaddedType(origType, inSharding, outSharding, mesh);
  EXPECT_EQ(paddedType,
            RankedTensorType::get({ShapedType::kDynamic, 16}, f32Type));
}

TEST_F(ExportUtilsTest, GetDivisiblePaddedTypeDualShardingUnsharded) {
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "a", 4)});

  auto origType = RankedTensorType::get({7, 11}, f32Type);
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true),
       DimensionShardingAttr::get(&context, /*axes=*/{}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  RankedTensorType paddedType =
      getDivisiblePaddedType(origType, sharding, sharding, mesh);
  EXPECT_EQ(paddedType, origType);
}

TEST_F(ExportUtilsTest, ShardyGeneratesDeviceCode) {
  PropagationOptions options;
  EXPECT_FALSE(shardyGeneratesDeviceCode(options));

  options.partitionerStage = PartitionerStage::kConvertGlobalToLocal;
  EXPECT_TRUE(shardyGeneratesDeviceCode(options));

  options.avoidExportForPartitioning = true;
  EXPECT_FALSE(shardyGeneratesDeviceCode(options));
  options.avoidExportForPartitioning = false;

  options.enablePerInstructionPartitioning = true;
  EXPECT_FALSE(shardyGeneratesDeviceCode(options));
  options.enablePerInstructionPartitioning = false;

  options.partitionerStage = PartitionerStage::kResolveSingleDeviceSharding;
  EXPECT_FALSE(shardyGeneratesDeviceCode(options));
}

TEST_F(ExportUtilsTest, IsCommunicationFreeSliceDimOutSizeOne) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @slice_to_1(%arg0: tensor<512xf32>) -> tensor<1xf32> {
          %0 = stablehlo.slice %arg0 [0:1] : (tensor<512xf32>) -> tensor<1xf32>
          return %0 : tensor<1xf32>
        }
        func.func @slice_nonzero_start(%arg0: tensor<512xf32>) -> tensor<1xf32> {
          %0 = stablehlo.slice %arg0 [1:2] : (tensor<512xf32>) -> tensor<1xf32>
          return %0 : tensor<1xf32>
        }
        func.func @slice_nonunit_stride(%arg0: tensor<512xf32>) -> tensor<1xf32> {
          %0 = stablehlo.slice %arg0 [0:1:2] : (tensor<512xf32>) -> tensor<1xf32>
          return %0 : tensor<1xf32>
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);
  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 2)});
  TensorShardingAttr sharding = TensorShardingAttr::get(
      &context, mesh,
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});

  auto funcOp = cast<func::FuncOp>(module->lookupSymbol("slice_to_1"));
  auto sliceOp = *funcOp.getOps<stablehlo::SliceOp>().begin();
  EXPECT_TRUE(isCommunicationFreeSliceDim(0, sliceOp, sharding, mesh));

  auto funcOpNonzeroStart =
      cast<func::FuncOp>(module->lookupSymbol("slice_nonzero_start"));
  auto sliceOpNonzeroStart =
      *funcOpNonzeroStart.getOps<stablehlo::SliceOp>().begin();
  EXPECT_FALSE(
      isCommunicationFreeSliceDim(0, sliceOpNonzeroStart, sharding, mesh));

  auto funcOpNonunitStride =
      cast<func::FuncOp>(module->lookupSymbol("slice_nonunit_stride"));
  auto sliceOpNonunitStride =
      *funcOpNonunitStride.getOps<stablehlo::SliceOp>().begin();
  EXPECT_FALSE(
      isCommunicationFreeSliceDim(0, sliceOpNonunitStride, sharding, mesh));
}

TEST_F(ExportUtilsTest, CreateScalarIntConstant) {
  OpBuilder builder(moduleOp.get().getBodyRegion());
  Location loc = moduleOp.get().getLoc();
  Type i32Type = builder.getI32Type();
  Type u32Type = IntegerType::get(&context, 32, IntegerType::Unsigned);
  Type i64Type = builder.getI64Type();

  // Element type input (i32) with negative value.
  Value cI32 = createScalarIntConstant(loc, i32Type, -42, builder);
  auto constI32 = cI32.getDefiningOp<stablehlo::ConstantOp>();
  ASSERT_NE(constI32, nullptr);
  EXPECT_EQ(cI32.getType(), RankedTensorType::get({}, i32Type));
  EXPECT_EQ(cast<DenseIntElementsAttr>(constI32.getValue())
                .getSplatValue<APInt>()
                .getSExtValue(),
            -42);

  // 0-rank tensor type input (i32) at INT32_MIN and INT32_MAX boundaries.
  auto scalarI32TensorType = RankedTensorType::get({}, i32Type);
  Value cMinI32 = createScalarIntConstant(
      loc, scalarI32TensorType, std::numeric_limits<int32_t>::min(), builder);
  EXPECT_EQ(cast<DenseIntElementsAttr>(
                cMinI32.getDefiningOp<stablehlo::ConstantOp>().getValue())
                .getSplatValue<APInt>()
                .getSExtValue(),
            std::numeric_limits<int32_t>::min());

  // Unsigned element type input (ui32) at UINT32_MAX boundary.
  Value cMaxU32 = createScalarIntConstant(
      loc, u32Type, std::numeric_limits<uint32_t>::max(), builder);
  auto constMaxU32 = cMaxU32.getDefiningOp<stablehlo::ConstantOp>();
  ASSERT_NE(constMaxU32, nullptr);
  EXPECT_EQ(cMaxU32.getType(), RankedTensorType::get({}, u32Type));
  EXPECT_EQ(cast<DenseIntElementsAttr>(constMaxU32.getValue())
                .getSplatValue<APInt>()
                .getZExtValue(),
            std::numeric_limits<uint32_t>::max());

  // 64-bit signed integer input (i64).
  int64_t largeVal = static_cast<int64_t>(1) << 40;
  Value cI64 = createScalarIntConstant(loc, i64Type, largeVal, builder);
  EXPECT_EQ(cast<DenseIntElementsAttr>(
                cI64.getDefiningOp<stablehlo::ConstantOp>().getValue())
                .getSplatValue<APInt>()
                .getSExtValue(),
            largeVal);
}

TEST_F(ExportUtilsTest, Requires64BitOffsetAndIndex) {
  OpBuilder builder(moduleOp.get().getBodyRegion());

  EXPECT_FALSE(requires64BitOffset(0));
  EXPECT_FALSE(requires64BitOffset(std::numeric_limits<int32_t>::max()));
  EXPECT_FALSE(requires64BitOffset(std::numeric_limits<int32_t>::min()));

  EXPECT_TRUE(requires64BitOffset(
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1));
  EXPECT_TRUE(requires64BitOffset(
      static_cast<int64_t>(std::numeric_limits<int32_t>::min()) - 1));

  SmallVector<int64_t> smallValues = {0, 100, 200};
  EXPECT_FALSE(requires64BitOffset(smallValues));
  SmallVector<int64_t> largeValues = {0, 100, 4294967296};
  EXPECT_TRUE(requires64BitOffset(largeValues));

  auto smallType = RankedTensorType::get({4, 8}, builder.getI32Type());
  EXPECT_FALSE(requires64BitIndex(smallType));
  auto largeType = RankedTensorType::get({4294967296, 8}, builder.getI32Type());
  EXPECT_TRUE(requires64BitIndex(largeType));
  auto dynamicType =
      RankedTensorType::get({ShapedType::kDynamic, 8}, builder.getI32Type());
  EXPECT_FALSE(requires64BitIndex(dynamicType));
  auto dynamicLargeType = RankedTensorType::get(
      {ShapedType::kDynamic, 4294967296}, builder.getI32Type());
  EXPECT_TRUE(requires64BitIndex(dynamicLargeType));

  EXPECT_EQ(getIndexOrOffsetType(builder, /*useI64=*/false),
            builder.getI32Type());
  EXPECT_EQ(getIndexOrOffsetType(builder, /*useI64=*/true),
            builder.getI64Type());

  EXPECT_TRUE(canRepresentInt(builder.getIntegerType(8), 127));
  EXPECT_FALSE(canRepresentInt(builder.getIntegerType(8), 128));
  EXPECT_TRUE(canRepresentInt(builder.getIntegerType(8), -128));
  EXPECT_FALSE(canRepresentInt(builder.getIntegerType(8), -129));
  Type ui8 = builder.getIntegerType(8, /*isSigned=*/false);
  EXPECT_TRUE(canRepresentInt(ui8, 255));
  EXPECT_FALSE(canRepresentInt(ui8, 256));
  EXPECT_FALSE(canRepresentInt(ui8, -1));
  EXPECT_FALSE(canRepresentInt(builder.getF32Type(), 0));
  EXPECT_FALSE(canRepresentInt(builder.getIndexType(), 0));

  DenseIntElementsAttr smallAttr = create1DOffsetsAttr(builder, smallValues);
  EXPECT_EQ(smallAttr.getElementType(), builder.getI32Type());
  EXPECT_EQ(smallAttr.getNumElements(), 3);

  DenseIntElementsAttr largeAttr = create1DOffsetsAttr(builder, largeValues);
  EXPECT_EQ(largeAttr.getElementType(), builder.getI64Type());
  EXPECT_EQ(largeAttr.getNumElements(), 3);

  DenseIntElementsAttr forcedI64Attr =
      create1DOffsetsAttr(builder, smallValues, /*useI64=*/true);
  EXPECT_EQ(forcedI64Attr.getElementType(), builder.getI64Type());

  Location loc = UnknownLoc::get(builder.getContext());
  Value constOp = create1DOffsetsConstant(loc, builder, smallValues);
  EXPECT_EQ(constOp.getType(),
            RankedTensorType::get({3}, builder.getI32Type()));
  Value largeConstOp = create1DOffsetsConstant(loc, builder, largeValues);
  EXPECT_EQ(largeConstOp.getType(),
            RankedTensorType::get({3}, builder.getI64Type()));
}

TEST_F(ExportUtilsTest,
       IsCommunicationFreeDynamicUpdateSliceDimUnsignedConstants) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @test(%a256: tensor<256xf32>, %a65540: tensor<65540xf32>,
                        %a4g: tensor<4294967304xf32>, %a10: tensor<10xf32>,
                        %a16: tensor<16xf32>, %u4: tensor<4xf32>, %u2: tensor<2xf32>) {
          %c0 = sdy.constant dense<190> : tensor<ui8>
          %0 = stablehlo.dynamic_update_slice %a256, %u4, %c0 : (tensor<256xf32>, tensor<4xf32>, tensor<ui8>) -> tensor<256xf32>
          %c1 = stablehlo.constant dense<32768> : tensor<ui16>
          %1 = stablehlo.dynamic_update_slice %a65540, %u4, %c1 : (tensor<65540xf32>, tensor<4xf32>, tensor<ui16>) -> tensor<65540xf32>
          %c2 = sdy.constant dense<2147483650> : tensor<ui32>
          %2 = stablehlo.dynamic_update_slice %a4g, %u4, %c2 : (tensor<4294967304xf32>, tensor<4xf32>, tensor<ui32>) -> tensor<4294967304xf32>
          %c3 = sdy.constant dense<18446744073709551615> : tensor<ui64>
          %3 = stablehlo.dynamic_update_slice %a10, %u2, %c3 : (tensor<10xf32>, tensor<2xf32>, tensor<ui64>) -> tensor<10xf32>
          %c4 = sdy.constant dense<200> : tensor<ui8>
          %4 = stablehlo.dynamic_update_slice %a256, %u4, %c4 : (tensor<256xf32>, tensor<4xf32>, tensor<ui8>) -> tensor<256xf32>
          %5 = stablehlo.dynamic_update_slice %a16, %u2, %c3 : (tensor<16xf32>, tensor<2xf32>, tensor<ui64>) -> tensor<16xf32>
          %c6 = sdy.constant dense<-66> : tensor<i8>
          %6 = stablehlo.dynamic_update_slice %a256, %u4, %c6 : (tensor<256xf32>, tensor<4xf32>, tensor<i8>) -> tensor<256xf32>
          return
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);
  SmallVector<stablehlo::DynamicUpdateSliceOp> ops(
      cast<func::FuncOp>(module->lookupSymbol("test"))
          .getOps<stablehlo::DynamicUpdateSliceOp>());
  ASSERT_EQ(ops.size(), 7);
  auto isCommFree = [&](int64_t opIdx, StringRef axis) {
    TensorShardingAttr sharding = TensorShardingAttr::get(
        &context, "mesh",
        {DimensionShardingAttr::get(&context,
                                    {AxisRefAttr::get(&context, axis)},
                                    /*isClosed=*/true)},
        /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
    return isCommunicationFreeDynamicUpdateSliceDim(
        0, ops[opIdx], sharding, sharding.getMesh(getSymbolTable()));
  };
  EXPECT_FALSE(isCommFree(0, "y"));
  EXPECT_FALSE(isCommFree(1, "x"));
  EXPECT_FALSE(isCommFree(2, "x"));
  EXPECT_FALSE(isCommFree(3, "y"));
  EXPECT_TRUE(isCommFree(4, "y"));
  EXPECT_TRUE(isCommFree(5, "y"));
  EXPECT_TRUE(isCommFree(6, "y"));
}

TEST_F(ExportUtilsTest, ComplexReductionTypeAndIdentity) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @complex_reduces(%arg0: tensor<4xcomplex<f32>>, %init: tensor<complex<f32>>) -> (tensor<complex<f32>>, tensor<complex<f32>>, tensor<complex<f32>>) {
          %sum = stablehlo.reduce(%arg0 init: %init) applies stablehlo.add across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
          %max = stablehlo.reduce(%arg0 init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
          %min = stablehlo.reduce(%arg0 init: %init) applies stablehlo.minimum across dimensions = [0] : (tensor<4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
          return %sum, %max, %min : tensor<complex<f32>>, tensor<complex<f32>>, tensor<complex<f32>>
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);
  SmallVector<stablehlo::ReduceOp> reduces(
      cast<func::FuncOp>(module->lookupSymbol("complex_reduces"))
          .getOps<stablehlo::ReduceOp>());
  ASSERT_EQ(reduces.size(), 3);
  EXPECT_EQ(getReductionType(reduces[0]), ReductionOp::SUM);
  EXPECT_EQ(getReductionType(reduces[1]), std::nullopt);
  EXPECT_EQ(getReductionType(reduces[2]), std::nullopt);

  OpBuilder builder(&context);
  Type c64Type = ComplexType::get(builder.getF32Type());
  Attribute sumIdentity =
      getReductionIdentityAttr(c64Type, ReductionOp::SUM, builder);
  EXPECT_EQ(sumIdentity, builder.getArrayAttr({builder.getF32FloatAttr(0.0f),
                                               builder.getF32FloatAttr(0.0f)}));
  EXPECT_TRUE(
      DenseElementsAttr::get(RankedTensorType::get({}, c64Type), sumIdentity));
  EXPECT_FALSE(getReductionIdentityAttr(c64Type, ReductionOp::MAX, builder));
  EXPECT_FALSE(getReductionIdentityAttr(c64Type, ReductionOp::MIN, builder));
  EXPECT_FALSE(getReductionIdentityAttr(
      ComplexType::get(Float8E8M0FNUType::get(&context)), ReductionOp::SUM,
      builder));
}

TEST_F(ExportUtilsTest, IsAllDeviceMesh) {
  EXPECT_FALSE(isAllDeviceMesh(nullptr));
  EXPECT_FALSE(isAllDeviceMesh(MeshAttr::get(&context, /*axes=*/{})));
  EXPECT_FALSE(
      isAllDeviceMesh(MeshAttr::get(&context, /*axes=*/{}, /*deviceIds=*/{0})));
  EXPECT_TRUE(isAllDeviceMesh(
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 1)})));
  EXPECT_TRUE(isAllDeviceMesh(
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 2)})));
}

TEST_F(ExportUtilsTest, GlobalReplicatedShardingHelpers) {
  auto globalMeshOp = *moduleOp.get().getOps<MeshOp>().begin();
  MeshAttr globalMesh = globalMeshOp.getMesh();

  EXPECT_FALSE(getGlobalReplicatedSharding(/*rank=*/2, nullptr));
  TensorShardingAttr globalRepl =
      getGlobalReplicatedSharding(/*rank=*/2, globalMeshOp);
  ASSERT_TRUE(globalRepl);
  EXPECT_EQ(globalRepl, TensorShardingAttr::getFullyReplicated(
                            &context, /*rank=*/2, globalMeshOp.getName(),
                            /*isClosed=*/true));

  EXPECT_FALSE(isReplicatedOnGlobalMesh(nullptr, globalMeshOp));
  EXPECT_FALSE(isReplicatedOnGlobalMesh(globalRepl, nullptr));
  EXPECT_TRUE(isReplicatedOnGlobalMesh(globalRepl, globalMeshOp));
  EXPECT_TRUE(isReplicatedOnGlobalMesh(
      TensorShardingAttr::getFullyReplicated(&context, /*rank=*/2, globalMesh,
                                             /*isClosed=*/true),
      globalMeshOp));

  TensorShardingAttr sharded = TensorShardingAttr::get(
      &context, globalMeshOp.getName(),
      {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                  /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {}, /*isClosed=*/true)},
      /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
  EXPECT_FALSE(isReplicatedOnGlobalMesh(sharded, globalMeshOp));

  TensorShardingAttr unreduced = TensorShardingAttr::get(
      &context, globalMeshOp.getName(),
      {DimensionShardingAttr::get(&context, {}, /*isClosed=*/true),
       DimensionShardingAttr::get(&context, {}, /*isClosed=*/true)},
      /*replicatedAxes=*/{},
      /*unreducedAxes=*/{AxisRefAttr::get(&context, "x")});
  EXPECT_FALSE(isReplicatedOnGlobalMesh(unreduced, globalMeshOp));

  MeshAttr otherMesh = MeshAttr::get(&context, /*axes=*/{}, /*deviceIds=*/{0});
  EXPECT_FALSE(isReplicatedOnGlobalMesh(
      TensorShardingAttr::getFullyReplicated(&context, /*rank=*/0, otherMesh,
                                             /*isClosed=*/true),
      globalMeshOp));
  EXPECT_FALSE(isReplicatedOnGlobalMesh(
      TensorShardingAttr::getFullyReplicated(&context, /*rank=*/2, "other_mesh",
                                             /*isClosed=*/true),
      globalMeshOp));
}

TEST_F(ExportUtilsTest, GetDilatedDimSize) {
  EXPECT_EQ(getDilatedDimSize(0, 0), 0);
  EXPECT_EQ(getDilatedDimSize(0, 3), 0);
  EXPECT_EQ(getDilatedDimSize(1, 0), 1);
  EXPECT_EQ(getDilatedDimSize(1, 3), 1);
  EXPECT_EQ(getDilatedDimSize(4, 0), 4);
  EXPECT_EQ(getDilatedDimSize(4, 2), 10);
  EXPECT_EQ(getDilatedDimSize(ShapedType::kDynamic, 2), ShapedType::kDynamic);
}

TEST_F(ExportUtilsTest, GetUndilatedInputRange) {
  EXPECT_EQ(getUndilatedInputRange(0, 4, 1),
            (std::pair<int64_t, int64_t>{0, 3}));
  EXPECT_EQ(getUndilatedInputRange(0, 0, 2),
            (std::pair<int64_t, int64_t>{0, -1}));
  EXPECT_EQ(getUndilatedInputRange(3, 3, 2),
            (std::pair<int64_t, int64_t>{2, 2}));
  EXPECT_EQ(getUndilatedInputRange(1, 2, 4),
            (std::pair<int64_t, int64_t>{1, 0}));
  EXPECT_EQ(getUndilatedInputRange(-3, 5, 2),
            (std::pair<int64_t, int64_t>{-1, 0}));
  EXPECT_EQ(getUndilatedInputRange(-5, 3, 3),
            (std::pair<int64_t, int64_t>{-1, -1}));
}
}  // namespace
}  // namespace sdy
}  // namespace mlir
