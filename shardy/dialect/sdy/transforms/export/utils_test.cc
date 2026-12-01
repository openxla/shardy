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
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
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
#include "shardy/dialect/sdy/ir/utils.h"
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

  TensorShardingAttr makeSharding(MeshAttr mesh,
                                  ArrayRef<ArrayRef<StringRef>> dimAxes) {
    SmallVector<DimensionShardingAttr> dimShardings;
    for (ArrayRef<StringRef> axes : dimAxes) {
      SmallVector<AxisRefAttr> axisRefs;
      for (StringRef axis : axes) {
        axisRefs.push_back(AxisRefAttr::get(&context, axis));
      }
      dimShardings.push_back(
          DimensionShardingAttr::get(&context, axisRefs, /*isClosed=*/true));
    }
    return TensorShardingAttr::get(&context, mesh, dimShardings,
                                   /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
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

TEST_F(ExportUtilsTest, GetReductionTypeZerolessAndUnsignedFloats) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @test_ops(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>,
                            %ca: tensor<1x2x2xf32>, %cb: tensor<1x2x2xf32>,
                            %g0: tensor<4xf8E8M0FNU>, %g1: tensor<4xf8E5M3FNU>,
                            %idx: tensor<2x1xi32>) {
          %0 = stablehlo.dot %a, %b : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf8E8M0FNU>
          %1 = stablehlo.dot %a, %b : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf8E5M3FNU>
          %2 = stablehlo.dot %a, %b : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf8E4M3FN>
          %3 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf8E8M0FNU>
          %4 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf8E5M3FNU>
          %5 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf8E4M3FN>
          %6 = stablehlo.convolution(%ca, %cb) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x2xf8E8M0FNU>
          %7 = stablehlo.convolution(%ca, %cb) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x2xf8E5M3FNU>
          %8 = stablehlo.convolution(%ca, %cb) dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f], window = {stride = [1], pad = [[0, 0]]} {batch_group_count = 1 : i64, feature_group_count = 1 : i64} : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x2xf8E4M3FN>
          %9 = "stablehlo.gather"(%g0, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xf8E8M0FNU>, tensor<2x1xi32>) -> tensor<2xf8E8M0FNU>
          %10 = "stablehlo.gather"(%g1, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xf8E5M3FNU>, tensor<2x1xi32>) -> tensor<2xf8E5M3FNU>
          return
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);
  auto funcOp = cast<func::FuncOp>(module->lookupSymbol("test_ops"));
  auto it = funcOp.getBody().front().begin();
  // TODO(samginzburg): Unsigned and zeroless float contractions currently
  // return ReductionOp::SUM instead of std::nullopt. If these expectations
  // fail, the bug may now be fixed.
  constexpr const char* kTodoMsg =
      "TODO(samginzburg): unsigned or zeroless float contractions should "
      "return std::nullopt; if this fails, the bug may now be fixed.";
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM)
      << kTodoMsg;  // dot f8E8M0FNU
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM)
      << kTodoMsg;                                        // dot f8E5M3FNU
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM);  // dot f8E4M3FN
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM)
      << kTodoMsg;  // dot_general f8E8M0FNU
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM)
      << kTodoMsg;  // dot_general f8E5M3FNU
  EXPECT_EQ(getReductionType(&*it++),
            ReductionOp::SUM);  // dot_general f8E4M3FN
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM)
      << kTodoMsg;  // convolution f8E8M0FNU
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM)
      << kTodoMsg;  // convolution f8E5M3FNU
  EXPECT_EQ(getReductionType(&*it++),
            ReductionOp::SUM);                            // conv f8E4M3FN
  EXPECT_EQ(getReductionType(&*it++), std::nullopt);      // gather f8E8M0FNU
  EXPECT_EQ(getReductionType(&*it++), ReductionOp::SUM);  // gather f8E5M3FNU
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
        func.func @slice_remote_shard(%arg0: tensor<512xf32>) -> tensor<1xf32> {
          %0 = stablehlo.slice %arg0 [256:257] : (tensor<512xf32>) -> tensor<1xf32>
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
  EXPECT_TRUE(
      isCommunicationFreeSliceDim(0, sliceOpNonzeroStart, sharding, mesh));

  auto funcOpNonunitStride =
      cast<func::FuncOp>(module->lookupSymbol("slice_nonunit_stride"));
  auto sliceOpNonunitStride =
      *funcOpNonunitStride.getOps<stablehlo::SliceOp>().begin();
  EXPECT_TRUE(
      isCommunicationFreeSliceDim(0, sliceOpNonunitStride, sharding, mesh));

  auto funcOpRemote =
      cast<func::FuncOp>(module->lookupSymbol("slice_remote_shard"));
  auto sliceOpRemote = *funcOpRemote.getOps<stablehlo::SliceOp>().begin();
  EXPECT_FALSE(isCommunicationFreeSliceDim(0, sliceOpRemote, sharding, mesh));
}

TEST_F(ExportUtilsTest, IsCommunicationFreeSliceDimGeneralized) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @strided_indivisible(%arg0: tensor<8xi32>) -> tensor<3xi32> {
          %0 = stablehlo.slice %arg0 [1:7:2] : (tensor<8xi32>) -> tensor<3xi32>
          return %0 : tensor<3xi32>
        }
        func.func @strided_uniform(%arg0: tensor<8xi32>) -> tensor<4xi32> {
          %0 = stablehlo.slice %arg0 [0:8:2] : (tensor<8xi32>) -> tensor<4xi32>
          return %0 : tensor<4xi32>
        }
        func.func @non_uniform_neg_delta(%arg0: tensor<8xi32>) -> tensor<6xi32> {
          %0 = stablehlo.slice %arg0 [1:7] : (tensor<8xi32>) -> tensor<6xi32>
          return %0 : tensor<6xi32>
        }
        func.func @non_uniform_pos_delta(%arg0: tensor<10xi32>) -> tensor<4xi32> {
          %0 = stablehlo.slice %arg0 [0:10:3] : (tensor<10xi32>) -> tensor<4xi32>
          return %0 : tensor<4xi32>
        }
        func.func @empty_slice(%arg0: tensor<8xi32>) -> tensor<0xi32> {
          %0 = stablehlo.slice %arg0 [5:5:2] : (tensor<8xi32>) -> tensor<0xi32>
          return %0 : tensor<0xi32>
        }
        func.func @crosses_shard(%arg0: tensor<8xi32>) -> tensor<4xi32> {
          %0 = stablehlo.slice %arg0 [1:5] : (tensor<8xi32>) -> tensor<4xi32>
          return %0 : tensor<4xi32>
        }
        func.func @indivisible_limit_oob(%arg0: tensor<12xi32>) -> tensor<2xi32> {
          %0 = stablehlo.slice %arg0 [1:6:4] : (tensor<12xi32>) -> tensor<2xi32>
          return %0 : tensor<2xi32>
        }
        func.func @single_elem_large_stride(%arg0: tensor<8xi32>) -> tensor<1xi32> {
          %0 = stablehlo.slice %arg0 [1:2:3] : (tensor<8xi32>) -> tensor<1xi32>
          return %0 : tensor<1xi32>
        }
        func.func @zero_in_dim(%arg0: tensor<0xi32>) -> tensor<0xi32> {
          %0 = stablehlo.slice %arg0 [0:0] : (tensor<0xi32>) -> tensor<0xi32>
          return %0 : tensor<0xi32>
        }
        func.func @indivisible_in_and_out(%arg0: tensor<15xi32>) -> tensor<3xi32> {
          %0 = stablehlo.slice %arg0 [0:12:4] : (tensor<15xi32>) -> tensor<3xi32>
          return %0 : tensor<3xi32>
        }
        func.func @indivisible_stride_overflow(%arg0: tensor<8000000000000000000xi32>) -> tensor<2xi32> {
          %0 = stablehlo.slice %arg0 [0:2000000000000000000:1999999999999999999] : (tensor<8000000000000000000xi32>) -> tensor<2xi32>
          return %0 : tensor<2xi32>
        }
        func.func @padded_dim_overflow(%arg0: tensor<9223372036854775807xi32>) -> tensor<9223372036854775807xi32> {
          %0 = stablehlo.slice %arg0 [0:9223372036854775807] : (tensor<9223372036854775807xi32>) -> tensor<9223372036854775807xi32>
          return %0 : tensor<9223372036854775807xi32>
        }
        func.func @dynamic_input(%arg0: tensor<?xi32>) -> tensor<4xi32> {
          %0 = stablehlo.slice %arg0 [0:4] : (tensor<?xi32>) -> tensor<4xi32>
          return %0 : tensor<4xi32>
        }
        func.func @non_uniform_inactive_shard(%arg0: tensor<12xi32>) -> tensor<4xi32> {
          %0 = stablehlo.slice %arg0 [2:6] : (tensor<12xi32>) -> tensor<4xi32>
          return %0 : tensor<4xi32>
        }
        func.func @partial_last_shard_penultimate_oob(%arg0: tensor<9xi32>) -> tensor<5xi32> {
          %0 = stablehlo.slice %arg0 [0:9:2] : (tensor<9xi32>) -> tensor<5xi32>
          return %0 : tensor<5xi32>
        }
        func.func @large_shard_count(%arg0: tensor<1048576xi32>) -> tensor<524288xi32> {
          %0 = stablehlo.slice %arg0 [0:1048576:2] : (tensor<1048576xi32>) -> tensor<524288xi32>
          return %0 : tensor<524288xi32>
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);

  auto makeSharding = [&](int64_t size) {
    MeshAttr mesh =
        MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", size)});
    TensorShardingAttr sharding = TensorShardingAttr::get(
        &context, mesh,
        {DimensionShardingAttr::get(&context, {AxisRefAttr::get(&context, "x")},
                                    /*isClosed=*/true)},
        /*replicatedAxes=*/{}, /*unreducedAxes=*/{});
    return std::pair{sharding, mesh};
  };

  auto check = [&](StringRef name, int64_t shards) {
    auto [sharding, mesh] = makeSharding(shards);
    auto funcOp = cast<func::FuncOp>(module->lookupSymbol(name));
    auto sliceOp = *funcOp.getOps<stablehlo::SliceOp>().begin();
    return isCommunicationFreeSliceDim(0, sliceOp, sharding, mesh);
  };

  EXPECT_TRUE(check("strided_indivisible", 4));
  EXPECT_TRUE(check("strided_uniform", 4));
  EXPECT_TRUE(check("non_uniform_neg_delta", 2));
  EXPECT_TRUE(check("non_uniform_pos_delta", 2));
  EXPECT_TRUE(check("empty_slice", 4));
  EXPECT_FALSE(check("crosses_shard", 2));
  EXPECT_FALSE(check("indivisible_limit_oob", 4));
  EXPECT_TRUE(check("single_elem_large_stride", 4));
  EXPECT_TRUE(check("zero_in_dim", 2));
  EXPECT_TRUE(check("indivisible_in_and_out", 4));
  EXPECT_FALSE(check("indivisible_stride_overflow", 8));
  EXPECT_FALSE(check("padded_dim_overflow", 2));
  EXPECT_FALSE(check("dynamic_input", 2));
  EXPECT_TRUE(check("non_uniform_inactive_shard", 3));
  EXPECT_FALSE(check("partial_last_shard_penultimate_oob", 3));
  EXPECT_TRUE(check("large_shard_count", 524288));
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
  // Inlined MeshAttr is not treated as a symbol reference to globalMeshOp.
  EXPECT_FALSE(isReplicatedOnGlobalMesh(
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

TEST_F(ExportUtilsTest, ZeroMaskedSumTypeAndBitcastToType) {
  OpBuilder builder(moduleOp.get().getBodyRegion());
  Location loc = moduleOp.get().getLoc();
  Type f8E8M0Type = Float8E8M0FNUType::get(&context);
  Type ui8Type = builder.getIntegerType(8, /*isSigned=*/false);

  auto f8Tensor = RankedTensorType::get({4, 8}, f8E8M0Type);
  auto ui8Tensor = RankedTensorType::get({4, 8}, ui8Type);
  auto f32Tensor = RankedTensorType::get({4, 8}, f32Type);
  auto i32Tensor = RankedTensorType::get({4, 8}, builder.getI32Type());

  EXPECT_EQ(getZeroMaskedSumType(f8Tensor, builder), ui8Tensor);
  EXPECT_EQ(getZeroMaskedSumType(f32Tensor, builder), f32Tensor);
  EXPECT_EQ(getZeroMaskedSumType(i32Tensor, builder), i32Tensor);

  Value zeroF8 = createZeroConstant(loc, f8Tensor, builder);
  TensorShardingAttr sharding = TensorShardingAttr::getFullyReplicated(
      &context, /*rank=*/2, "mesh", /*isClosed=*/true);

  // Same type is a no-op and does not attach sharding.
  Value unchanged = bitcastToType(loc, zeroF8, f8Tensor, builder, sharding);
  EXPECT_EQ(unchanged, zeroF8);
  EXPECT_FALSE(getSharding(unchanged));

  // Different type emits a BitcastConvertOp without sharding when null.
  Value toUi8 = bitcastToType(loc, zeroF8, ui8Tensor, builder);
  ASSERT_NE(toUi8.getDefiningOp<stablehlo::BitcastConvertOp>(), nullptr);
  EXPECT_EQ(toUi8.getType(), ui8Tensor);
  EXPECT_FALSE(getSharding(toUi8));

  // Different type attaches sharding when non-null.
  Value backToF8 = bitcastToType(loc, toUi8, f8Tensor, builder, sharding);
  ASSERT_NE(backToF8.getDefiningOp<stablehlo::BitcastConvertOp>(), nullptr);
  EXPECT_EQ(backToF8.getType(), f8Tensor);
  EXPECT_EQ(getSharding(backToF8), sharding);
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

TEST_F(ExportUtilsTest, IsCommunicationFreeWindowDim) {
  // Unsharded dimension is always communication-free.
  EXPECT_TRUE(isCommunicationFreeWindowDim(
      /*shardCount=*/1, /*inDimSize=*/8, /*outDimSize=*/8, /*windowDimSize=*/3,
      /*stride=*/1, /*winDilation=*/1, /*baseDilation=*/1, /*padLow=*/1));
  // Zero-sized input, output, or window is communication-free.
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 0, 4, 2, 1, 1, 2, 3));
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 4, 0, 2, 1, 1, 1, 0));
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 8, 8, 0, 1, 1, 1, 0));
  // Dynamic shapes return false conservatively.
  EXPECT_FALSE(
      isCommunicationFreeWindowDim(2, ShapedType::kDynamic, 4, 1, 1, 1, 1, 0));
  EXPECT_FALSE(
      isCommunicationFreeWindowDim(2, 4, ShapedType::kDynamic, 1, 1, 1, 1, 0));
  EXPECT_FALSE(
      isCommunicationFreeWindowDim(2, 4, 4, ShapedType::kDynamic, 1, 1, 1, 0));
  // Unit window with base dilation 3: shard 0 -> [0, 1], shard 1 -> [2, 3].
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 4, 10, 1, 1, 1, 3, 0));
  // Unit window with window dilation 2 stays local.
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 8, 8, 1, 1, 2, 1, 0));
  // Non-unit window with window dilation > 1: dilated window size is
  // 2 + (2 - 1) * (winDilation - 1). With winDilation = 2 (size 3), shard 0
  // reads [0, 2] and shard 1 reads [4, 6] (local). With winDilation = 4
  // (size 5), shard 0 reads [0, 4], crossing into shard 1.
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 8, 2, 2, 4, 2, 1, 0));
  EXPECT_FALSE(isCommunicationFreeWindowDim(2, 8, 2, 2, 4, 4, 1, 0));
  // Stride 2, window 3, baseDilation 3 on 4 -> 4 across 2 shards stays local.
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 4, 4, 3, 2, 1, 3, 0));
  // Adding padLow = 1 and window = 4 causes shard 1 to read index 1 (shard 0).
  EXPECT_FALSE(isCommunicationFreeWindowDim(2, 4, 4, 4, 2, 1, 3, 1));
  // Indivisible input/output with trailing inactive shard stays local.
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 7, 3, 1, 3, 1, 1, 0));
  EXPECT_TRUE(isCommunicationFreeWindowDim(3, 7, 7, 2, 2, 1, 2, 1));
  // Standard overlapping window=3, stride=1, padLow=1 crosses shards.
  EXPECT_FALSE(isCommunicationFreeWindowDim(2, 8, 8, 3, 1, 1, 1, 1));
  // Negative padLow (low-side cropping) shifts window starts right.
  // Shard 0 reads [1, 1] and shard 1 reads [5, 5] (local to 4-element shards).
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 8, 2, 1, 4, 1, 1, -1));
  // Shard 0 reads [2, 3] and shard 1 reads [4, 5].
  EXPECT_TRUE(isCommunicationFreeWindowDim(2, 8, 4, 1, 1, 1, 1, -2));
  // Shard 0 reads [3, 4], crossing into shard 1.
  EXPECT_FALSE(isCommunicationFreeWindowDim(2, 8, 4, 1, 1, 1, 1, -3));
  // Upper-boundary check at inDimSize - 1: sIn = 2, shard 0 owns [0, 1],
  // shard 1 owns [2], and shard 0 reads [0, 2], crossing into shard 1 solely
  // at index inDimSize - 1.
  EXPECT_FALSE(isCommunicationFreeWindowDim(
      /*shardCount=*/2, /*inDimSize=*/3, /*outDimSize=*/1, /*windowDimSize=*/3,
      /*stride=*/1, /*winDilation=*/1, /*baseDilation=*/1, /*padLow=*/0));
}

TEST_F(ExportUtilsTest, IsCommunicationFreeReduceWindowDim) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @rw_default_attrs(%arg0: tensor<8xi32>) -> tensor<8xi32> {
          %init = stablehlo.constant dense<0> : tensor<i32>
          %0 = "stablehlo.reduce_window"(%arg0, %init) <{
            window_dimensions = array<i64: 1>
          }> ({
          ^bb0(%a: tensor<i32>, %b: tensor<i32>):
            %s = stablehlo.add %a, %b : tensor<i32>
            stablehlo.return %s : tensor<i32>
          }) : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
          return %0 : tensor<8xi32>
        }

        func.func @rw_empty_optional_attrs(%arg0: tensor<8xi32>) -> tensor<8xi32> {
          %init = stablehlo.constant dense<0> : tensor<i32>
          %0 = "stablehlo.reduce_window"(%arg0, %init) <{
            base_dilations = array<i64>,
            padding = dense<> : tensor<0x2xi64>,
            window_dilations = array<i64>,
            window_dimensions = array<i64: 1>,
            window_strides = array<i64>
          }> ({
          ^bb0(%a: tensor<i32>, %b: tensor<i32>):
            %s = stablehlo.add %a, %b : tensor<i32>
            stablehlo.return %s : tensor<i32>
          }) : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
          return %0 : tensor<8xi32>
        }

        func.func @rw_overlapping(%arg0: tensor<8xi32>) -> tensor<8xi32> {
          %init = stablehlo.constant dense<0> : tensor<i32>
          %0 = "stablehlo.reduce_window"(%arg0, %init) <{
            padding = dense<[[1, 1]]> : tensor<1x2xi64>,
            window_dimensions = array<i64: 3>
          }> ({
          ^bb0(%a: tensor<i32>, %b: tensor<i32>):
            %s = stablehlo.add %a, %b : tensor<i32>
            stablehlo.return %s : tensor<i32>
          }) : (tensor<8xi32>, tensor<i32>) -> tensor<8xi32>
          return %0 : tensor<8xi32>
        }

        func.func @rw_variadic(%arg0: tensor<4x7xf32>, %arg1: tensor<4x7xi32>)
            -> (tensor<4x7xf32>, tensor<4x7xi32>) {
          %init0 = stablehlo.constant dense<0.0> : tensor<f32>
          %init1 = stablehlo.constant dense<0> : tensor<i32>
          %0, %1 = "stablehlo.reduce_window"(%arg0, %arg1, %init0, %init1) <{
            base_dilations = array<i64: 1, 2>,
            padding = dense<[[0, 0], [1, 0]]> : tensor<2x2xi64>,
            window_dimensions = array<i64: 1, 2>,
            window_strides = array<i64: 1, 2>
          }> ({
          ^bb0(%a0: tensor<f32>, %a1: tensor<i32>,
               %b0: tensor<f32>, %b1: tensor<i32>):
            %s0 = stablehlo.add %a0, %b0 : tensor<f32>
            %s1 = stablehlo.add %a1, %b1 : tensor<i32>
            stablehlo.return %s0, %s1 : tensor<f32>, tensor<i32>
          }) : (tensor<4x7xf32>, tensor<4x7xi32>, tensor<f32>, tensor<i32>)
            -> (tensor<4x7xf32>, tensor<4x7xi32>)
          return %0, %1 : tensor<4x7xf32>, tensor<4x7xi32>
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);

  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 2),
                               MeshAxisAttr::get(&context, "y", 4),
                               MeshAxisAttr::get(&context, "z", 1)});

  TensorShardingAttr sharding1dX = makeSharding(mesh, {{"x"}});
  TensorShardingAttr sharding1dUnsharded = makeSharding(mesh, {{}});
  TensorShardingAttr scalarSharding = makeSharding(mesh, {});

  auto getRwOp = [&](StringRef name) {
    auto funcOp = cast<func::FuncOp>(module->lookupSymbol(name));
    return *funcOp.getOps<stablehlo::ReduceWindowOp>().begin();
  };

  // Omitted optional attrs (strides, dilations, padding) with sharded and
  // unsharded dims, plus inShardings containing trailing init-value shardings.
  stablehlo::ReduceWindowOp defaultOp = getRwOp("rw_default_attrs");
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(0, defaultOp, {sharding1dX},
                                                 {sharding1dX}, mesh));
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      0, defaultOp, {sharding1dX, scalarSharding}, {sharding1dX}, mesh));
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      0, defaultOp, {sharding1dUnsharded}, {sharding1dUnsharded}, mesh));
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      0, defaultOp, {TensorShardingAttr()}, {TensorShardingAttr()}, mesh));
  EXPECT_FALSE(isCommunicationFreeReduceWindowDim(0, defaultOp, {},
                                                  {sharding1dX}, mesh));
  EXPECT_FALSE(isCommunicationFreeReduceWindowDim(0, defaultOp, {sharding1dX},
                                                  {}, mesh));
  // Null mesh returns true when unsharded and false when sharded.
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      0, defaultOp, {sharding1dUnsharded}, {sharding1dUnsharded}, MeshAttr()));
  EXPECT_FALSE(isCommunicationFreeReduceWindowDim(0, defaultOp, {sharding1dX},
                                                  {sharding1dX}, MeshAttr()));

  // Present but empty optional window attributes fall back to defaults.
  stablehlo::ReduceWindowOp emptyAttrsOp = getRwOp("rw_empty_optional_attrs");
  ASSERT_TRUE(emptyAttrsOp.getWindowStrides().has_value());
  EXPECT_TRUE(emptyAttrsOp.getWindowStrides()->empty());
  ASSERT_TRUE(emptyAttrsOp.getPadding().has_value());
  EXPECT_TRUE(emptyAttrsOp.getPadding()->empty());
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(0, emptyAttrsOp, {sharding1dX},
                                                 {sharding1dX}, mesh));

  // Overlapping window with omitted strides/dilations crosses shards when
  // sharded, but is communication-free when unsharded or sharded on a size-1
  // mesh axis.
  stablehlo::ReduceWindowOp overlapOp = getRwOp("rw_overlapping");
  EXPECT_FALSE(isCommunicationFreeReduceWindowDim(0, overlapOp, {sharding1dX},
                                                  {sharding1dX}, mesh));
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      0, overlapOp, {sharding1dUnsharded}, {sharding1dUnsharded}, mesh));
  TensorShardingAttr sharding1dZ = makeSharding(mesh, {{"z"}});
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(0, overlapOp, {sharding1dZ},
                                                 {sharding1dZ}, mesh));

  // Variadic reduce_window with 2 inputs, 2 init-value shardings, 2 results.
  stablehlo::ReduceWindowOp variadicOp = getRwOp("rw_variadic");
  TensorShardingAttr sharding2dX = makeSharding(mesh, {{}, {"x"}});
  TensorShardingAttr sharding2dY = makeSharding(mesh, {{}, {"y"}});
  TensorShardingAttr sharding2dUnsharded = makeSharding(mesh, {{}, {}});
  // Matching axes across both inputs and both results (with trailing init
  // shardings in inShardings).
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      0, variadicOp, {sharding2dX, sharding2dX, scalarSharding, scalarSharding},
      {sharding2dX, sharding2dX}, mesh));
  EXPECT_TRUE(isCommunicationFreeReduceWindowDim(
      1, variadicOp, {sharding2dX, sharding2dX, scalarSharding, scalarSharding},
      {sharding2dX, sharding2dX}, mesh));
  // Mismatched input axes along dim 1.
  EXPECT_FALSE(isCommunicationFreeReduceWindowDim(
      1, variadicOp,
      {sharding2dX, sharding2dUnsharded, scalarSharding, scalarSharding},
      {sharding2dX, sharding2dX}, mesh));
  // Mismatched result axes along dim 1.
  EXPECT_FALSE(isCommunicationFreeReduceWindowDim(
      1, variadicOp, {sharding2dX, sharding2dX, scalarSharding, scalarSharding},
      {sharding2dX, sharding2dY}, mesh));
}

TEST_F(ExportUtilsTest, IsCommunicationFreeConvolutionSpatialDim) {
  OwningOpRef<ModuleOp> module = mlir::parseSourceString<ModuleOp>(
      R"mlir(
        func.func @conv_nontrivial_dims(%lhs: tensor<6x1x1xf32>,
                                        %rhs: tensor<1x1x1xf32>)
            -> tensor<1x1x3xf32> {
          %0 = stablehlo.convolution(%lhs, %rhs)
            dim_numbers = [0, b, f]x[i, o, 0]->[f, b, 0],
            window = {stride = [2]} {
              batch_group_count = 1 : i64,
              feature_group_count = 1 : i64
            } : (tensor<6x1x1xf32>, tensor<1x1x1xf32>) -> tensor<1x1x3xf32>
          return %0 : tensor<1x1x3xf32>
        }

        func.func @conv_omitted_window_comm_free(%lhs: tensor<1x8x1xf32>,
                                                 %rhs: tensor<1x1x1xf32>)
            -> tensor<1x8x1xf32> {
          %0 = stablehlo.convolution(%lhs, %rhs)
            dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
            window = {} {
              batch_group_count = 1 : i64,
              feature_group_count = 1 : i64
            } : (tensor<1x8x1xf32>, tensor<1x1x1xf32>) -> tensor<1x8x1xf32>
          return %0 : tensor<1x8x1xf32>
        }

        func.func @conv_empty_optional_attrs(%lhs: tensor<1x8x1xf32>,
                                             %rhs: tensor<1x1x1xf32>)
            -> tensor<1x8x1xf32> {
          %0 = "stablehlo.convolution"(%lhs, %rhs) <{
            batch_group_count = 1 : i64,
            dimension_numbers = #stablehlo.conv<[b, 0, f]x[0, i, o]->[b, 0, f]>,
            feature_group_count = 1 : i64,
            lhs_dilation = array<i64>,
            padding = dense<> : tensor<0x2xi64>,
            rhs_dilation = array<i64>,
            window_strides = array<i64>
          }> : (tensor<1x8x1xf32>, tensor<1x1x1xf32>) -> tensor<1x8x1xf32>
          return %0 : tensor<1x8x1xf32>
        }

        func.func @conv_omitted_window_overlap(%lhs: tensor<1x8x1xf32>,
                                               %rhs: tensor<3x1x1xf32>)
            -> tensor<1x6x1xf32> {
          %0 = stablehlo.convolution(%lhs, %rhs)
            dim_numbers = [b, 0, f]x[0, i, o]->[b, 0, f],
            window = {} {
              batch_group_count = 1 : i64,
              feature_group_count = 1 : i64
            } : (tensor<1x8x1xf32>, tensor<3x1x1xf32>) -> tensor<1x6x1xf32>
          return %0 : tensor<1x6x1xf32>
        }
      )mlir",
      &context);
  ASSERT_TRUE(module);

  MeshAttr mesh =
      MeshAttr::get(&context, {MeshAxisAttr::get(&context, "x", 2),
                               MeshAxisAttr::get(&context, "y", 4),
                               MeshAxisAttr::get(&context, "z", 1)});

  auto getConvOp = [&](StringRef name) {
    auto funcOp = cast<func::FuncOp>(module->lookupSymbol(name));
    return *funcOp.getOps<stablehlo::ConvolutionOp>().begin();
  };

  // Non-trivial dim_numbers mapping spatialIdx=0 to lhsDim=0, rhsDim=2,
  // outDim=2, with omitted pad/lhs_dilate/rhs_dilate attrs.
  stablehlo::ConvolutionOp nontrivialOp = getConvOp("conv_nontrivial_dims");
  TensorShardingAttr lhsSharded = makeSharding(mesh, {{"x"}, {"y"}, {}});
  TensorShardingAttr rhsKernelUnsharded = makeSharding(mesh, {{"y"}, {}, {}});
  TensorShardingAttr rhsKernelSharded = makeSharding(mesh, {{}, {}, {"y"}});
  TensorShardingAttr outSharded = makeSharding(mesh, {{}, {"y"}, {"x"}});
  TensorShardingAttr outMismatched = makeSharding(mesh, {{}, {}, {"y"}});
  TensorShardingAttr unsharded3d = makeSharding(mesh, {{}, {}, {}});

  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, lhsSharded, rhsKernelUnsharded, outSharded, mesh));
  // Sharded kernel spatial dim (rhsDim=2) must return false.
  EXPECT_FALSE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, lhsSharded, rhsKernelSharded, outSharded, mesh));
  EXPECT_FALSE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, unsharded3d, rhsKernelSharded, unsharded3d, mesh));
  // Mismatched LHS (dim 0) and output (dim 2) spatial axes must return false.
  EXPECT_FALSE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, lhsSharded, rhsKernelUnsharded, outMismatched, mesh));
  EXPECT_FALSE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, lhsSharded, rhsKernelUnsharded, unsharded3d, mesh));
  // Unsharded spatial dim is communication-free.
  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, unsharded3d, rhsKernelUnsharded, unsharded3d, mesh));
  // Null mesh returns true when unsharded and false when sharded.
  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, unsharded3d, rhsKernelUnsharded, unsharded3d,
      MeshAttr()));
  EXPECT_FALSE(isCommunicationFreeConvolutionSpatialDim(
      0, nontrivialOp, lhsSharded, rhsKernelUnsharded, outSharded, MeshAttr()));

  // Omitted optional window attrs (strides, padding, lhs/rhs dilations).
  TensorShardingAttr dim1X = makeSharding(mesh, {{}, {"x"}, {}});
  stablehlo::ConvolutionOp omittedCommFree =
      getConvOp("conv_omitted_window_comm_free");
  EXPECT_FALSE(omittedCommFree.getWindowStrides().has_value());
  EXPECT_FALSE(omittedCommFree.getPadding().has_value());
  EXPECT_FALSE(omittedCommFree.getLhsDilation().has_value());
  EXPECT_FALSE(omittedCommFree.getRhsDilation().has_value());
  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, omittedCommFree, dim1X, unsharded3d, dim1X, mesh));

  // Present but empty optional window attributes fall back to defaults.
  stablehlo::ConvolutionOp emptyAttrsConv =
      getConvOp("conv_empty_optional_attrs");
  ASSERT_TRUE(emptyAttrsConv.getWindowStrides().has_value());
  EXPECT_TRUE(emptyAttrsConv.getWindowStrides()->empty());
  ASSERT_TRUE(emptyAttrsConv.getPadding().has_value());
  EXPECT_TRUE(emptyAttrsConv.getPadding()->empty());
  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, emptyAttrsConv, dim1X, unsharded3d, dim1X, mesh));

  stablehlo::ConvolutionOp omittedOverlap =
      getConvOp("conv_omitted_window_overlap");
  EXPECT_FALSE(isCommunicationFreeConvolutionSpatialDim(
      0, omittedOverlap, dim1X, unsharded3d, dim1X, mesh));
  TensorShardingAttr dim1Z = makeSharding(mesh, {{}, {"z"}, {}});
  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, omittedOverlap, dim1Z, unsharded3d, dim1Z, mesh));
  EXPECT_TRUE(isCommunicationFreeConvolutionSpatialDim(
      0, omittedOverlap, TensorShardingAttr(), TensorShardingAttr(),
      TensorShardingAttr(), mesh));
}

TEST_F(ExportUtilsTest, MakeWindowPaddingAttr) {
  OpBuilder builder(moduleOp.get().getBodyRegion());

  DenseIntElementsAttr attr = makeWindowPaddingAttr(builder, {1, -2, 0, 3});
  EXPECT_EQ(attr.getType(),
            RankedTensorType::get({2, 2}, builder.getI64Type()));
  EXPECT_EQ(llvm::to_vector(attr.getValues<int64_t>()),
            (SmallVector<int64_t>{1, -2, 0, 3}));

  DenseIntElementsAttr emptyAttr = makeWindowPaddingAttr(builder, {});
  EXPECT_EQ(emptyAttr.getType(),
            RankedTensorType::get({0, 2}, builder.getI64Type()));
  EXPECT_EQ(emptyAttr.getNumElements(), 0);
}
}  // namespace
}  // namespace sdy
}  // namespace mlir
