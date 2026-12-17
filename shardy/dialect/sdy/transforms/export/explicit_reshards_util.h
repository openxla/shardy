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

#ifndef SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_EXPLICIT_RESHARDS_UTIL_H_
#define SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_EXPLICIT_RESHARDS_UTIL_H_

#include <cassert>
#include <cstdint>
#include <optional>

#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_projection.h"

namespace mlir {
namespace sdy {

// Returns the MeshOp associated with sharding, or defaultMesh if sharding is
// null or references an unknown mesh symbol.
MeshOp getMeshOpOrDefault(TensorShardingAttr sharding,
                          const SymbolTable& symbolTable, MeshOp defaultMesh);

// Returns true if `inSharding` and `outSharding` are on different meshes
// (excluding single-device meshes and meshes that differ only in device order).
bool isCrossMeshTransition(TensorShardingAttr inSharding,
                           TensorShardingAttr outSharding,
                           const SymbolTable& symbolTable);

// Inserts reshards to transition `input` from `inSharding` on MeshA to
// `targetSharding` on MeshB via the 3-step replicated pivot:
//   Tiled(MeshA) -> Replicated(MeshA) -> Replicated(MeshB) -> Tiled(MeshB).
Value insertCrossMeshReshardPivot(Value input, TensorShardingAttr inSharding,
                                  TensorShardingAttr targetSharding,
                                  const SymbolTable& symbolTable,
                                  IRRewriter& rewriter);

// Returns the factor sharding of `factorIndex` if present, or std::nullopt
// otherwise.
std::optional<ArrayRef<AxisRefAttr>> getFactorSharding(
    const TensorFactorShardings& factorShardings, int64_t factorIndex);

// Returns the common axes if all operands and results have the same sharding at
// `factorIndex`. A tensor is ignored if it does not contain the factor.
// Otherwise, returns std::nullopt.
std::optional<ArrayRef<AxisRefAttr>> getCompatibleFactorSharding(
    const ShardingProjection& shardingProjection, int64_t factorIndex);

// Returns unreduced axes of given `sharding`. If `sharding` is null, returns
// empty axes.
ArrayRef<AxisRefAttr> getUnreducedAxes(TensorShardingAttr sharding);

// Returns unreduced axes of given `value`. If its sharding is null, returns
// empty axes.
ArrayRef<AxisRefAttr> getUnreducedAxes(Value value);

// Returns a concatenated array of operand and result tensor sizes.
SmallVector<int64_t> getTensorSizes(Operation* op);

// Insert explicit reshards for operands and results that change by
// the given `shardingProjection` for a given `op`. The reshards are inserted
// only to make the given operation compatible.
//
// For example,
//
// ```mlir
//   %arg0: tensor<8x32xf32> { sdy.sharding = @mesh, [{}, {"y"}]>}
//   %arg1: tensor<32x16xf32> { sdy.sharding = <@mesh, [{"y"}, {"x"}]>}
//   %0 = stablehlo.dot %arg0, %arg1 { sdy.sharding = <@mesh, [{"x"}, {}]>,
//     sdy.sharding_rule = <([i, k], [k, j])->([i, j])> }
//   %1 = stablehlo.negate %0 {sdy.sharding = <@mesh, [{"x"}, {}]>
//   return %1
// ```
//
// after a call on the stablehlo.dot operation, by the sharding projection,
// i: {}, j: {}, k: {"y"}, the module becomes:
//
// ```mlir
//   %arg0: tensor<8x32xf32> { sdy.sharding = @mesh, [{}, {"y"}]>}
//   %arg1: tensor<32x16xf32> { sdy.sharding = <@mesh, [{"y"}, {"x"}]>}
//   %0 = stablehlo.reshard %arg1 {sdy.sharding = <@mesh, [{"y"}, {}]>}
//   %1 = stablehlo.dot %arg0, %0 { sdy.sharding = <@mesh, [{}, {}]>,
//     sdy.sharding_rule = <([i, k], [k, j])->([i, j])> }
//   %2 = stablehlo.reshard %1 {sdy.sharding = <@mesh, [{"x"}, {}]>}
//   %3 = stablehlo.negate %2 {sdy.sharding = <@mesh, [{"x"}, {}]>
//   return %3
// ```
//
// In the above example, note that the operand and result shardings for
// stablehlo.negate op remained unchanged.
//
// Assumes factor shardings do not have overflow axes.
//
// Assumes all tensor shardings have the same mesh as `mesh` on axes but may be
// different on device order. When 'enableFullVersion' is true, also reshards
// fully replicated shardings onto 'meshOp' if they reference a different mesh.
void insertExplicitReshards(Operation* op,
                            ArrayRef<TensorShardingAttr> inShardings,
                            ArrayRef<TensorShardingAttr> outShardings,
                            const ShardingProjection& shardingProjection,
                            UpdateTensorShardings updateTensorShardings,
                            IRRewriter& rewriter,
                            OpShardingRuleAttr shardingRule,
                            const SymbolTable& symbolTable, MeshOp meshOp,
                            bool enableFullVersion = false);

// Inserts an sdy.all_reduce for each result of op along the axes that shard
// its reduction factors.
//
// Assumes the following:
// - All op results have the same mesh as meshOp ignoring device id orders, and
//   have empty unreduced axes on entry.
// - commonAxesPerFactor has size equal to shardingRule.getNumFactors().
void insertAllReducesForReductionFactors(
    Operation* op, const AxesPerFactor& commonAxesPerFactor,
    OpShardingRuleAttr shardingRule, MeshOp meshOp, IRRewriter& rewriter,
    bool markPartialResultWithUnreducedAxes = false,
    bool shardyGeneratesDeviceCode = false);

// Finds common factor axes on the operands and results of `op` so that the
// sharding of `op` is compatible with its sharding rule.
//
// Refer to the documentation of `InsertExplicitReshardsPass` for more details.
//
// Assume the following:
// - Operand and result meshes are the same ignoring device id order.
// - There are no overflow axes.
// - Some shardings are not compatible.
//
// Guarantees to return a non-empty AxesPerFactor.
AxesPerFactor findCommonAxes(const ShardingProjection& shardingProjection,
                             OpShardingRuleAttr shardingRule,
                             ArrayRef<int64_t> tensorSizes, MeshOp meshOp);

}  // namespace sdy
}  // namespace mlir

#endif  // SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_EXPLICIT_RESHARDS_UTIL_H_
