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

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>  // IWYU pragma: keep
#include <optional>
#include <string_view>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/explicit_reshards_util.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_projection.h"
#include "shardy/dialect/sdy/transforms/propagation/utils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_INSERTEXPLICITRESHARDSPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {

using func::CallOp;
using func::FuncOp;

bool hasDifferentMesh(TensorShardingAttr lhs, TensorShardingAttr rhs) {
  return lhs && rhs && lhs.getMeshOrRef() != rhs.getMeshOrRef();
}

bool hasDifferentMesh(TensorShardingAttr sharding, MeshOp meshOp) {
  return sharding &&
         sharding.getMeshOrRef() !=
             FlatSymbolRefAttr::get(sharding.getContext(), meshOp.getName());
}

bool hasSameMeshAndEquivalentSharding(TensorShardingAttr lhs,
                                      TensorShardingAttr rhs) {
  return !hasDifferentMesh(lhs, rhs) && isEquivalent(lhs, rhs);
}

bool isAllDeviceMesh(TensorShardingAttr sharding,
                     const SymbolTable& symbolTable) {
  return sharding && isAllDeviceMesh(sharding.getMesh(symbolTable));
}

bool isSameAxesDifferentDeviceIdsMatchingUnreduced(
    TensorShardingAttr lhs, TensorShardingAttr rhs,
    const SymbolTable& symbolTable) {
  return hasDifferentMesh(lhs, rhs) &&
         !isCrossMeshTransition(lhs, rhs, symbolTable) &&
         isAllDeviceMesh(lhs, symbolTable) &&
         isAllDeviceMesh(rhs, symbolTable) &&
         lhs.getMesh(symbolTable).getDeviceIds() !=
             rhs.getMesh(symbolTable).getDeviceIds() &&
         !lhs.getUnreducedAxes().empty() &&
         lhs.getUnreducedAxes() == rhs.getUnreducedAxes() &&
         lhs.getReductionOp() == rhs.getReductionOp();
}

std::optional<MeshOp> lookupAllDeviceMeshOp(TensorShardingAttr sharding,
                                            const SymbolTable& symbolTable) {
  if (!sharding) {
    return std::nullopt;
  }
  MeshOp meshOp = getMeshOpOrDefault(sharding, symbolTable, nullptr);
  if (meshOp && isAllDeviceMesh(meshOp.getMesh())) {
    return meshOp;
  }
  return std::nullopt;
}

bool isReplicatedOnGlobalMesh(TensorShardingAttr sharding,
                              MeshOp globalMeshOp) {
  if (!isFullyReplicatedWithoutUnreducedAxes(sharding)) {
    return false;
  }
  Attribute meshOrRef = sharding.getMeshOrRef();
  if (auto symRef = dyn_cast<FlatSymbolRefAttr>(meshOrRef)) {
    return symRef.getValue() == globalMeshOp.getName();
  }
  return meshOrRef == globalMeshOp.getMesh();
}

// Inserts an explicit reshard chain from operand (with inSharding) to
// targetSharding. Under enableFullVersion, whenever either side is
// single-device, pivots through a closed replicated sharding on globalMeshOp
// unless the other side is already replicated on globalMeshOp or both sides
// share the same single-device mesh.
Value insertReshardWithSingleDevicePivot(Value operand,
                                         TensorShardingAttr inSharding,
                                         TensorShardingAttr targetSharding,
                                         ModuleOp moduleOp,
                                         const SymbolTable& symbolTable,
                                         IRRewriter& rewriter,
                                         bool enableFullVersion) {
  auto rankedType = dyn_cast<RankedTensorType>(operand.getType());
  if (!enableFullVersion || !rankedType) {
    return insertCrossMeshReshardPivot(operand, inSharding, targetSharding,
                                       symbolTable, rewriter);
  }

  bool inSingleDev = isSingleDeviceSharding(inSharding, symbolTable);
  bool outSingleDev = isSingleDeviceSharding(targetSharding, symbolTable);
  if (!inSingleDev && !outSingleDev) {
    return insertCrossMeshReshardPivot(operand, inSharding, targetSharding,
                                       symbolTable, rewriter);
  }

  MeshOp globalMeshOp = moduleOp ? getGlobalMeshOp(moduleOp) : nullptr;
  if (!globalMeshOp) {
    return insertCrossMeshReshardPivot(operand, inSharding, targetSharding,
                                       symbolTable, rewriter);
  }

  TensorShardingAttr replGlobal = TensorShardingAttr::getFullyReplicated(
      rewriter.getContext(), rankedType.getRank(), globalMeshOp.getName(),
      /*isClosed=*/true);

  if (inSingleDev && outSingleDev) {
    if (inSharding.getMeshOrRef() != targetSharding.getMeshOrRef()) {
      operand =
          ReshardOp::create(rewriter, operand.getLoc(), operand, replGlobal);
    }
    return ReshardOp::create(rewriter, operand.getLoc(), operand,
                             targetSharding);
  }

  if (inSingleDev) {
    if (isReplicatedOnGlobalMesh(targetSharding, globalMeshOp)) {
      return ReshardOp::create(rewriter, operand.getLoc(), operand,
                               targetSharding);
    }
    Value repl =
        ReshardOp::create(rewriter, operand.getLoc(), operand, replGlobal);
    return insertCrossMeshReshardPivot(repl, replGlobal, targetSharding,
                                       symbolTable, rewriter);
  }

  // Only targetSharding is single-device.
  if (!inSharding || isReplicatedOnGlobalMesh(inSharding, globalMeshOp)) {
    return ReshardOp::create(rewriter, operand.getLoc(), operand,
                             targetSharding);
  }
  Value repl = insertCrossMeshReshardPivot(operand, inSharding, replGlobal,
                                           symbolTable, rewriter);
  return ReshardOp::create(rewriter, operand.getLoc(), repl, targetSharding);
}

void insertExplicitReshardsToTargetSharding(OpOperand& opOperand,
                                            TensorShardingAttr targetSharding,
                                            IRRewriter& rewriter,
                                            const SymbolTable& symbolTable,
                                            const bool insertAfterOperand,
                                            const bool onFullVersion,
                                            const bool enableFullVersion) {
  Value operand = opOperand.get();
  TensorShardingAttr operandSharding = getSharding(operand);

  if (insertAfterOperand) {
    rewriter.setInsertionPointAfterValue(operand);
  }

  const bool enforceCrossMesh =
      enableFullVersion && isa<RankedTensorType>(operand.getType());
  const bool crossMesh =
      enforceCrossMesh && hasDifferentMesh(operandSharding, targetSharding);
  const bool sameAxesMatchingUnreduced =
      enforceCrossMesh && isSameAxesDifferentDeviceIdsMatchingUnreduced(
                              operandSharding, targetSharding, symbolTable);

  if (operandSharding && !sameAxesMatchingUnreduced) {
    // If 'operandSharding' has unreduced axes, insert an all-reduce if any of
    // the axes isn't unreduced in the target sharding. On cross-mesh boundaries
    // under 'enableFullVersion', always all-reduce all unreduced axes on the
    // source mesh first (except same-axes device-order permutes with matching
    // unreduced axes and reduction ops).
    operandSharding = insertAllReduceIfUnreducedToReplicated(
        opOperand, operandSharding,
        crossMesh ? TensorShardingAttr() : targetSharding, symbolTable,
        rewriter);
    if (insertAfterOperand) {
      rewriter.setInsertionPointAfterValue(opOperand.get());
    }
  }

  if (enforceCrossMesh && !sameAxesMatchingUnreduced &&
      (crossMesh || !operandSharding) &&
      !getUnreducedAxes(targetSharding).empty()) {
    // Move operand (or materialize an explicit replicated sharding when
    // unannotated) onto 'targetSharding''s mesh before calling
    // 'insertUnreducedCollectives' so 'inSharding' is present and
    // 'inMesh.equals(outMesh)' holds.
    Value current = opOperand.get();
    if (!isCrossMeshTransition(operandSharding, targetSharding, symbolTable) &&
        isAllDeviceMesh(operandSharding, symbolTable) &&
        isAllDeviceMesh(targetSharding, symbolTable)) {
      TensorShardingAttr movedSharding = TensorShardingAttr::get(
          rewriter.getContext(), targetSharding.getMeshOrRef(),
          operandSharding.getDimShardings(), /*replicated_axes=*/{},
          /*unreduced_axes=*/{});
      auto movedReshard =
          ReshardOp::create(rewriter, current.getLoc(), current, movedSharding);
      opOperand.set(movedReshard);
    } else if (auto rankedType =
                   dyn_cast<RankedTensorType>(current.getType())) {
      TensorShardingAttr replTarget = TensorShardingAttr::getFullyClosed(
          rewriter.getContext(), rankedType.getRank(),
          targetSharding.getMeshOrRef());
      Value pivoted = insertReshardWithSingleDevicePivot(
          current, operandSharding, replTarget,
          opOperand.getOwner()->getParentOfType<ModuleOp>(), symbolTable,
          rewriter, enableFullVersion);
      opOperand.set(pivoted);
    }
    operandSharding = getSharding(opOperand.get());
    if (insertAfterOperand) {
      rewriter.setInsertionPointAfterValue(opOperand.get());
    }
  }

  if (!sameAxesMatchingUnreduced) {
    if (TensorShardingAttr newSharding = insertUnreducedCollectives(
            opOperand, targetSharding, symbolTable, rewriter)) {
      operandSharding = newSharding;
      if (insertAfterOperand) {
        rewriter.setInsertionPointAfterValue(opOperand.get());
      }
    }
  }

  const bool matchesTarget =
      enforceCrossMesh
          ? hasSameMeshAndEquivalentSharding(operandSharding, targetSharding)
          : isEquivalent(operandSharding, targetSharding);
  if (onFullVersion && !matchesTarget) {
    operand = opOperand.get();
    TensorShardingAttr target =
        targetSharding
            ? targetSharding
            // Since operand and target shardings are not equivalent and
            // `targetSharding` is empty, `operandSharding` is guaranteed to be
            // nonempty.
            : TensorShardingAttr::getFullyClosedLike(operandSharding);
    opOperand.set(insertReshardWithSingleDevicePivot(
        operand, operandSharding, target,
        opOperand.getOwner()->getParentOfType<ModuleOp>(), symbolTable,
        rewriter, enableFullVersion));
  }
}

void insertExplicitReshardsOnFuncReturn(FuncOp funcOp, IRRewriter& rewriter,
                                        const SymbolTable& symbolTable,
                                        const bool enableFullVersion) {
  Operation* returnOp = getBodyTerminator(funcOp);
  rewriter.setInsertionPoint(returnOp);
  for (const auto& [index, opOperand] :
       llvm::enumerate(returnOp->getOpOperands())) {
    insertExplicitReshardsToTargetSharding(
        opOperand, /*targetSharding=*/getFuncResultSharding(funcOp, index),
        rewriter, symbolTable, /*insertAfterOperand=*/false, enableFullVersion,
        enableFullVersion);
  }
}

void insertExplicitReshardsOnDataFlowOp(ShardableDataFlowOpInterface op,
                                        IRRewriter& rewriter,
                                        const SymbolTable& symbolTable,
                                        const bool onFullVersion,
                                        const bool enableFullVersion) {
  for (Value owner : llvm::concat<Value>(op.getOpResultEdgeOwners(),
                                         op.getBlockArgumentEdgeOwners())) {
    TensorShardingAttr ownerSharding = op.transformTargetSharding(
        owner, op.getEdgeOwnerSharding(owner),
        DataFlowShardingTransformType::kBeforeEdgePropagation);
    for (OpOperand* sourceOpOperand : op.getEdgeSources(owner)) {
      insertExplicitReshardsToTargetSharding(
          *sourceOpOperand,
          /*targetSharding=*/ownerSharding, rewriter, symbolTable,
          /*insertAfterOperand=*/true, onFullVersion, enableFullVersion);
    }
  }
}

// Resolves expected closed target shardings for callee argument or result
// slots. Annotated callee slots keep their sharding and unannotated sibling
// slots are closed onto the callee's mesh; if no callee slot has a
// non-single-device sharding, returns getFallbackShardings().
template <typename RawSlotShardingFn, typename FallbackShardingsFn>
SmallVector<TensorShardingAttr> getClosedCalleeSlotShardings(
    TypeRange slotTypes, const SymbolTable& symbolTable,
    RawSlotShardingFn getRawCalleeSharding,
    FallbackShardingsFn getFallbackShardings) {
  if (Attribute meshOrRef =
          getMeshOrRef(slotTypes.size(), symbolTable, getRawCalleeSharding)) {
    SmallVector<TensorShardingAttr> shardings;
    shardings.reserve(slotTypes.size());
    for (auto [index, type] : llvm::enumerate(slotTypes)) {
      TensorShardingAttr rawSharding = getRawCalleeSharding(index);
      shardings.push_back(
          rawSharding ? rawSharding
                      : TensorShardingAttr::getFullyClosed(
                            type.getContext(), getTensorRank(type), meshOrRef));
    }
    return shardings;
  }
  return getFallbackShardings();
}

void insertExplicitReshardsOnCallResults(CallOp callOp, FuncOp funcOp,
                                         IRRewriter& rewriter,
                                         const SymbolTable& symbolTable) {
  TensorShardingPerValueAttr callResultShardings = getShardingPerValue(callOp);
  SmallVector<TensorShardingAttr> calleeResultShardings =
      getClosedCalleeSlotShardings(
          funcOp.getResultTypes(), symbolTable,
          [&](int64_t i) { return getFuncResultSharding(funcOp, i); },
          [&]() -> SmallVector<TensorShardingAttr> {
            return callResultShardings
                       ? llvm::to_vector(getFullyClosedLike(callResultShardings)
                                             .getShardings())
                       : SmallVector<TensorShardingAttr>{};
          });
  if (calleeResultShardings.empty()) {
    return;
  }

  SmallVector<TensorShardingAttr> newCallShardings(callOp.getNumResults());
  SmallVector<TensorShardingAttr> postCallTargets(callOp.getNumResults());
  bool modifiedCallShardings = false;
  for (int i = 0; i < static_cast<int>(callOp.getNumResults()); ++i) {
    TensorShardingAttr calleeSharding = calleeResultShardings[i];
    TensorShardingAttr callResultSharding =
        callResultShardings ? callResultShardings.getSharding(i)
                            : TensorShardingAttr();
    // Skip non-RankedTensorType results (e.g. tokens): cross-mesh reshards are
    // only inserted on ranked tensors.
    if (!isa<RankedTensorType>(callOp.getResult(i).getType())) {
      newCallShardings[i] =
          callResultSharding ? callResultSharding : calleeSharding;
      continue;
    }
    if (!callResultSharding ||
        !hasSameMeshAndEquivalentSharding(calleeSharding, callResultSharding)) {
      newCallShardings[i] = calleeSharding;
      postCallTargets[i] = callResultSharding;
      modifiedCallShardings = true;
    } else {
      newCallShardings[i] = callResultSharding;
    }
  }

  // Materialize all updated result shardings in one pass before inserting
  // post-call reshards, so setting a single slot on an initially unannotated
  // CallOp does not synthesize open shardings onto sibling slots.
  if (modifiedCallShardings) {
    setShardings(callOp, newCallShardings);
  }

  for (int i = static_cast<int>(callOp.getNumResults()) - 1; i >= 0; --i) {
    TensorShardingAttr postCallTarget = postCallTargets[i];
    if (!postCallTarget) {
      continue;
    }
    Value callResult = callOp.getResult(i);
    rewriter.setInsertionPointAfter(callOp);
    // Anchor a temporary reshard so insertExplicitReshardsToTargetSharding
    // can chain ops on an OpOperand, then bypass it if its new input already
    // satisfies postCallTarget.
    auto tmpReshard = ReshardOp::create(rewriter, callResult.getLoc(),
                                        callResult, postCallTarget);
    rewriter.replaceAllUsesExcept(callResult, tmpReshard.getResult(),
                                  tmpReshard);
    rewriter.setInsertionPoint(tmpReshard);
    insertExplicitReshardsToTargetSharding(
        tmpReshard.getOperation()->getOpOperand(0), postCallTarget, rewriter,
        symbolTable, /*insertAfterOperand=*/false, /*onFullVersion=*/true,
        /*enableFullVersion=*/true);
    Value newInput = tmpReshard.getInput();
    TensorShardingAttr newInputSharding = getSharding(newInput);
    if (newInput != callResult && newInputSharding &&
        hasSameMeshAndEquivalentSharding(newInputSharding, postCallTarget)) {
      rewriter.replaceAllUsesWith(tmpReshard.getResult(), newInput);
      rewriter.eraseOp(tmpReshard);
    }
  }
}

void insertExplicitReshardsOnCallOp(CallOp callOp, IRRewriter& rewriter,
                                    const SymbolTable& symbolTable,
                                    const bool onFullVersion,
                                    const bool enableFullVersion) {
  FuncOp funcOp = symbolTable.lookup<FuncOp>(callOp.getCallee());
  SmallVector<TensorShardingAttr> calleeArgShardings =
      getClosedCalleeSlotShardings(
          funcOp.getArgumentTypes(), symbolTable,
          [&](int64_t i) {
            return funcOp.getArgAttrOfType<TensorShardingAttr>(i,
                                                               kShardingAttr);
          },
          [&]() -> SmallVector<TensorShardingAttr> {
            if (Attribute meshOrRef = getMeshOrRef(
                    callOp.getNumOperands(), symbolTable, [&](int64_t i) {
                      return getSharding(callOp.getOperand(i));
                    })) {
              return llvm::to_vector(
                  getFullyClosedLike(callOp.getOperands(), meshOrRef)
                      .getShardings());
            }
            return {};
          });
  if (!calleeArgShardings.empty()) {
    rewriter.setInsertionPoint(callOp);
    for (auto [calleeArgSharding, sourceOpOperand] :
         llvm::zip_equal(calleeArgShardings, callOp->getOpOperands())) {
      insertExplicitReshardsToTargetSharding(
          sourceOpOperand,
          /*targetSharding=*/calleeArgSharding, rewriter, symbolTable,
          /*insertAfterOperand=*/true, onFullVersion, enableFullVersion);
    }
  }

  if (enableFullVersion && callOp.getNumResults() > 0) {
    insertExplicitReshardsOnCallResults(callOp, funcOp, rewriter, symbolTable);
  }
}

// Reshard the result of a dot operation if all the following hold:
//
// 1. LHS and RHS have fully compatible shardings.
// 2. The result has exactly one dim (batching or non-contracting) that
//    conflicts with either LHS or RHS.
// 3. The result is smaller or equal in size to the conflicting operand.
// 4. The conflicting LHS/RHS sharding isn't empty, otherwise this is a common
//    reduce-scatter pattern.
// 5. The conflicting result sharding match the reduction axes in order (i.e.,
//    the axes that shard the contracting dimensions of LHS and RHS).
//
// In which case, we are getting a more sharded matmul and a reshard on a
// smaller tensor (result instead of LHS or RHS), while doing an all-reduce
// instead of a reduce-scatter on a bigger tensor.
//
// For example:
//
// ```mlir
// %arg0: tensor<4x32xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {"x"}]>}
// %arg1: tensor<32x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}]>}
//
// %result = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
//  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} :
//  (tensor<4x32xf32>, tensor<32x8xf32>) -> tensor<4x8xf32>
//
// return %result : tensor<4x8xf32>
// ```
//
// ~>
//
// ```mlir
// %arg0: tensor<4x32xf32> {sdy.sharding=#sdy.sharding<@mesh, [{}, {"x"}]>}
// %arg1: tensor<32x8xf32> {sdy.sharding=#sdy.sharding<@mesh, [{"x"}, {"y"}]>}
//
// %result = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
//  {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}]>]>} :
//  (tensor<4x32xf32>, tensor<32x8xf32>) -> tensor<4x8xf32>
//
// %reshard = sdy.reshard %result <@mesh, [{}, {"x"}]>
//
// return %reshard  : tensor<4x8xf32>
// ```
template <class OpTy>
void processDot(OpTy op, ShardingProjection& shardingProjection,
                ArrayRef<TensorShardingAttr> outShardings, IRRewriter& rewriter,
                OpShardingRuleAttr shardingRule, MeshOp meshOp) {
  if (outShardings.empty()) {
    // Result doesn't have a sharding.
    return;
  }
  const TensorFactorShardings& lhsSharding = shardingProjection.getOperand(0);
  const TensorFactorShardings& rhsSharding = shardingProjection.getOperand(1);
  TensorFactorShardings& resultSharding =
      shardingProjection.getMutableResult(0);

  int64_t lhsSize = op.getLhs().getType().getNumElements();
  int64_t rhsSize = op.getRhs().getType().getNumElements();
  int64_t resultSize = op.getType().getNumElements();

  std::optional<int64_t> conflictingFactor;
  ArrayRef<AxisRefAttr> conflictingOperandAxes;
  SmallVector<AxisRefAttr> reductionAxes;
  SmallVector<AxisRefAttr> seenAxesAlongNonContractingDim;
  for (int64_t factorIndex = 0; factorIndex < shardingRule.getNumFactors();
       ++factorIndex) {
    std::optional<ArrayRef<AxisRefAttr>> lhsAxes =
        getFactorSharding(lhsSharding, factorIndex);
    std::optional<ArrayRef<AxisRefAttr>> rhsAxes =
        getFactorSharding(rhsSharding, factorIndex);
    ArrayRef<AxisRefAttr> operandAxes;
    int64_t maxOperandSize;

    if (lhsAxes && rhsAxes) {
      // Batching or contracting dim.
      operandAxes = *lhsAxes;
      maxOperandSize = std::max(lhsSize, rhsSize);
      if (lhsAxes != rhsAxes) {
        // Conflict between lhs and rhs.
        return;
      }
      if (shardingRule.isReductionFactor(factorIndex)) {
        // Contracting dim.
        reductionAxes.append(operandAxes.begin(), operandAxes.end());
        continue;
      }
    } else {
      // LHS or RHS non-contracting dim.
      operandAxes = lhsAxes ? *lhsAxes : *rhsAxes;
      maxOperandSize = lhsAxes ? lhsSize : rhsSize;
      for (AxisRefAttr axis : operandAxes) {
        if (llvm::any_of(seenAxesAlongNonContractingDim,
                         [&](AxisRefAttr a) { return a.overlaps(axis); })) {
          // Conflict between lhs and rhs non-contracting.
          return;
        }
        seenAxesAlongNonContractingDim.push_back(axis);
      }
    }

    // Safe to dereference since we skipped contracting dims above.
    if (*getFactorSharding(resultSharding, factorIndex) != operandAxes) {
      if (operandAxes.empty()) {
        // Conflicting LHS/RHS sharding is empty.
        return;
      }
      if (conflictingFactor) {
        // Multiple conflicting factors.
        return;
      }
      if (resultSize > maxOperandSize) {
        // Result is larger than operand with conflicting factor.
        return;
      }
      // Conflict between result and lhs/rhs.
      conflictingFactor = factorIndex;
      conflictingOperandAxes = operandAxes;
    }
  }

  if (!conflictingFactor) {
    // No conflicts.
    return;
  }

  SmallVector<AxisRefAttr>& resAxes =
      resultSharding.factorIndexToSharding[*conflictingFactor].axisRefs;
  if (resAxes.empty() || resAxes != reductionAxes) {
    // Result conflicting sharding doesn't match reduction axes.
    return;
  }

  // We can reshard the result to make it compatible with the sharding of the
  // LHS and RHS.
  resAxes.assign(conflictingOperandAxes.begin(), conflictingOperandAxes.end());
  setSharding(
      op.getResult(),
      resultSharding.createTensorShardingAttr(
          op.getContext(), shardingRule.getResultMapping(0),
          shardingRule.getFactorSizes(), meshOp.getName(), meshOp.getMesh()));
  rewriter.setInsertionPointAfter(op);
  auto reshardOp = ReshardOp::create(rewriter, op.getLoc(), op.getResult(),
                                     outShardings.front());
  rewriter.replaceAllUsesExcept(op.getResult(), reshardOp, reshardOp);
}

MeshOp getMostCommonMesh(ArrayRef<TensorShardingAttr> inShardings,
                         ArrayRef<TensorShardingAttr> outShardings,
                         const SymbolTable& symbolTable, MeshOp defaultMesh) {
  int64_t maxMeshCount = 0;
  llvm::SmallDenseMap<StringRef, int64_t> meshCounts;
  MeshOp mostCommonMesh = defaultMesh;
  for (const TensorShardingAttr sharding :
       llvm::concat<const TensorShardingAttr>(inShardings, outShardings)) {
    if (!isFullyReplicatedWithoutUnreducedAxes(sharding)) {
      MeshOp meshOfSharding =
          getMeshOpOrDefault(sharding, symbolTable, defaultMesh);
      const int64_t meshCount = ++meshCounts[meshOfSharding.getName()];
      if (meshCount > maxMeshCount) {
        maxMeshCount = meshCount;
        mostCommonMesh = meshOfSharding;
      }
    }
  }
  return mostCommonMesh;
}

// Returns the most common mesh. When 'enableFullVersion' is false, returns
// nullopt if any of the following holds:
//  1. There is no tensor with a sharding attribute.
//  2. Tensors have different meshes (ignoring device ids).
//  3. Some tensors have single-device meshes.
// When 'enableFullVersion' is true, falls back to voting over non-empty
// multi-device meshes (preferring non-replicated shardings first, then
// replicated shardings, then non-single-device empty meshes).
std::optional<MeshOp> getMesh(ArrayRef<TensorShardingAttr> inShardings,
                              ArrayRef<TensorShardingAttr> outShardings,
                              const SymbolTable& symbolTable,
                              const bool enableFullVersion) {
  Attribute commonMeshOrRef = getCommonMeshOrRef(
      inShardings, outShardings, symbolTable, /*ignoreDeviceIds=*/true);
  if (auto meshNameAttr =
          dyn_cast_or_null<FlatSymbolRefAttr>(commonMeshOrRef)) {
    MeshOp meshOp = getMeshOp(symbolTable, meshNameAttr.getValue());
    SDY_CHECK(meshOp) << "unknown mesh: "
                      << std::string_view(meshNameAttr.getValue());
    if (!meshOp.getMesh().isSingleDevice()) {
      // Return the mesh with the most common device id.
      return getMostCommonMesh(inShardings, outShardings, symbolTable,
                               /*defaultMesh=*/meshOp);
    }
  }
  if (!enableFullVersion) {
    return std::nullopt;
  }

  auto voteBestMesh = [&](const bool includeReplicated) -> MeshOp {
    int64_t maxMeshCount = 0;
    MeshOp bestMesh = nullptr;
    llvm::SmallDenseMap<StringRef, int64_t> meshCounts;
    for (const TensorShardingAttr sharding :
         llvm::concat<const TensorShardingAttr>(inShardings, outShardings)) {
      if (!sharding) {
        continue;
      }
      if (!includeReplicated &&
          isFullyReplicatedWithoutUnreducedAxes(sharding)) {
        continue;
      }
      std::optional<MeshOp> candidate =
          lookupAllDeviceMeshOp(sharding, symbolTable);
      if (!candidate) {
        continue;
      }
      const int64_t count = ++meshCounts[candidate->getName()];
      if (count > maxMeshCount) {
        maxMeshCount = count;
        bestMesh = *candidate;
      }
    }
    return bestMesh;
  };

  if (MeshOp best = voteBestMesh(/*includeReplicated=*/false)) {
    return best;
  }
  if (MeshOp best = voteBestMesh(/*includeReplicated=*/true)) {
    return best;
  }
  for (const TensorShardingAttr sharding :
       llvm::concat<const TensorShardingAttr>(inShardings, outShardings)) {
    if (!sharding) {
      continue;
    }
    MeshOp candidate = getMeshOpOrDefault(sharding, symbolTable, nullptr);
    if (candidate && !candidate.getMesh().isSingleDevice()) {
      return candidate;
    }
  }
  return std::nullopt;
}

bool needsPrePivot(TensorShardingAttr sharding, MeshOp targetMeshOp,
                   const SymbolTable& symbolTable) {
  if (!sharding || !hasDifferentMesh(sharding, targetMeshOp)) {
    return false;
  }
  MeshAttr shardingMesh = sharding.getMesh(symbolTable);
  // Keep same-axes different-device-id (or inline equivalent) shardings for
  // 1-step resharding in 'insertExplicitReshards'. Pre-pivot incompatible axes,
  // identical-device-id distinct symbols, empty meshes, or single-device meshes
  // onto 'targetMeshOp'.
  if (isAllDeviceMesh(shardingMesh) &&
      shardingMesh.equals(targetMeshOp.getMesh(), /*ignoreDeviceOrder=*/true) &&
      shardingMesh.getDeviceIds() != targetMeshOp.getMesh().getDeviceIds()) {
    return false;
  }
  return true;
}

// Pre-pivots incompatible foreign-mesh (or inline/single-device/empty-mesh)
// operands and results onto 'Replicated(targetMeshOp)' so 'ShardingProjection'
// and 'processOp' only see compatible meshes.
void prePivotForeignMeshes(Operation* op, MeshOp targetMeshOp,
                           const SymbolTable& symbolTable,
                           IRRewriter& rewriter) {
  rewriter.setInsertionPoint(op);
  for (OpOperand& opOperand : op->getOpOperands()) {
    Value operand = opOperand.get();
    TensorShardingAttr operandSharding = getSharding(operand);
    if (!needsPrePivot(operandSharding, targetMeshOp, symbolTable)) {
      continue;
    }
    auto rankedType = dyn_cast<RankedTensorType>(operand.getType());
    if (!rankedType) {
      continue;
    }
    TensorShardingAttr replTargetSharding =
        TensorShardingAttr::getFullyReplicated(
            rewriter.getContext(), rankedType.getRank(), targetMeshOp.getName(),
            /*isClosed=*/true);
    operandSharding = insertAllReduceIfUnreducedToReplicated(
        opOperand, operandSharding, replTargetSharding, symbolTable, rewriter);
    Value pivoted = insertReshardWithSingleDevicePivot(
        opOperand.get(), operandSharding, replTargetSharding,
        op->getParentOfType<ModuleOp>(), symbolTable, rewriter,
        /*enableFullVersion=*/true);
    opOperand.set(pivoted);
  }

  for (OpResult res : llvm::reverse(op->getResults())) {
    TensorShardingAttr origOutSharding = getSharding(res);
    if (!needsPrePivot(origOutSharding, targetMeshOp, symbolTable)) {
      continue;
    }
    auto rankedType = dyn_cast<RankedTensorType>(res.getType());
    if (!rankedType) {
      continue;
    }
    TensorShardingAttr replTargetSharding =
        TensorShardingAttr::getFullyReplicated(
            rewriter.getContext(), rankedType.getRank(), targetMeshOp.getName(),
            /*isClosed=*/true);
    rewriter.setInsertionPointAfter(op);
    TensorShardingAttr replOrigOutSharding =
        TensorShardingAttr::getFullyReplicated(
            rewriter.getContext(), rankedType.getRank(),
            origOutSharding.getMeshOrRef(), /*isClosed=*/true);
    auto replOutReshard =
        ReshardOp::create(rewriter, res.getLoc(), res, replOrigOutSharding);
    rewriter.replaceAllUsesExcept(res, replOutReshard.getResult(),
                                  replOutReshard);

    if (!isEquivalent(replOrigOutSharding, origOutSharding) ||
        !origOutSharding.getUnreducedAxes().empty()) {
      rewriter.setInsertionPointAfter(replOutReshard);
      auto finalReshard = ReshardOp::create(
          rewriter, res.getLoc(), replOutReshard.getResult(), origOutSharding);
      rewriter.replaceAllUsesExcept(replOutReshard.getResult(),
                                    finalReshard.getResult(), finalReshard);
      if (!origOutSharding.getUnreducedAxes().empty()) {
        convertReshardToUnreducedCollectives(finalReshard, rewriter,
                                             symbolTable);
      }
    }
    setSharding(res, replTargetSharding);
  }
}

// All-reduces operand unreduced axes before 'op' when they are not preserved
// by a compatible result sharding. Returns true if operands were force-reduced
// (due to mismatched result meshes/unreduced axes or foreign-mesh unreduced
// operands) and at least one operand actually had an all-reduce inserted.
bool insertAllReduceOnOpIfUnreducedToReplicated(
    Operation* op, IRRewriter& rewriter, const SymbolTable& symbolTable,
    const bool enableFullVersion = false) {
  if (op->getResults().empty()) {
    auto operandHasUnreducedAxes = [&](OpOperand& operand) {
      TensorShardingAttr sharding = getSharding(operand.get());
      return sharding && !sharding.getUnreducedAxes().empty();
    };
    SDY_CHECK(!llvm::any_of(op->getOpOperands(), operandHasUnreducedAxes))
        << "Some operands have unreduced axes but the operation has no "
           "results. ";
    return false;
  }

  TensorShardingAttr firstResultSharding = getSharding(op->getResult(0));
  ArrayRef<AxisRefAttr> firstResultUnreducedAxes =
      getUnreducedAxes(firstResultSharding);
  bool allResultsMatchFirst = llvm::all_of(op->getResults(), [&](OpResult res) {
    TensorShardingAttr resSharding = getSharding(res);
    return !hasDifferentMesh(firstResultSharding, resSharding) &&
           firstResultUnreducedAxes == getUnreducedAxes(resSharding);
  });
  bool forceReduceAllOperands = false;
  if (enableFullVersion) {
    auto isForeignUnreducedOperand = [&](OpOperand& operand) {
      TensorShardingAttr inSharding = getSharding(operand.get());
      return inSharding && !inSharding.getUnreducedAxes().empty() &&
             hasDifferentMesh(inSharding, firstResultSharding);
    };
    forceReduceAllOperands =
        !allResultsMatchFirst ||
        llvm::any_of(op->getOpOperands(), isForeignUnreducedOperand);
  } else {
    for (OpResult result : op->getResults().drop_front()) {
      SDY_CHECK(firstResultUnreducedAxes == getUnreducedAxes(result))
          << "Unreduced axes mismatch between results for multi-result op.";
    }
  }

  // For each operand that has unreduced axes, insert an all-reduce if
  // any of the unreduced axes isn't unreduced in the target sharding.
  //
  // When 'forceReduceAllOperands' is true under 'enableFullVersion', all
  // operands must be reduced before the op rather than leaving a subset
  // partial while another operand or result was already reduced.
  bool anyOperandForceReduced = false;
  rewriter.setInsertionPoint(op);
  for (OpOperand& operand : op->getOpOperands()) {
    if (TensorShardingAttr inSharding = getSharding(operand.get())) {
      TensorShardingAttr targetSharding =
          forceReduceAllOperands ? TensorShardingAttr() : firstResultSharding;
      TensorShardingAttr newSharding = insertAllReduceIfUnreducedToReplicated(
          operand, inSharding, targetSharding, symbolTable, rewriter);
      if (forceReduceAllOperands && newSharding != inSharding) {
        anyOperandForceReduced = true;
      }
    }
  }
  return anyOperandForceReduced;
}

// Clears non-reduction-factor unreduced axes from 'op''s results and restores
// them right after 'op' via sdy.replicated_to_unreduced when operand unreduced
// axes were force-reduced before 'op', preventing downstream double-counting.
void restoreResultUnreducedAxesAfterForceReduce(
    Operation* op, ArrayRef<AxisRefAttr> reductionAxes,
    const SymbolTable& symbolTable, IRRewriter& rewriter) {
  for (OpResult res : llvm::reverse(op->getResults())) {
    TensorShardingAttr curSharding = getSharding(res);
    if (!curSharding || curSharding.getUnreducedAxes().empty()) {
      continue;
    }
    MeshAttr mesh = curSharding.getMesh(symbolTable);
    if (!mesh) {
      continue;
    }
    ArrayRef<AxisRefAttr> curUnreducedAxes = curSharding.getUnreducedAxes();
    SmallVector<AxisRefAttr> restoreAxes =
        getAxisSetDiff(curUnreducedAxes, reductionAxes, mesh);
    if (restoreAxes.empty()) {
      continue;
    }
    SmallVector<AxisRefAttr> keptAxes =
        getAxisSetDiff(curUnreducedAxes, restoreAxes, mesh);
    setSharding(res, curSharding.replaceUnreducedAxes(keptAxes));
    rewriter.setInsertionPointAfter(op);
    auto restoreReshard =
        ReshardOp::create(rewriter, res.getLoc(), res, curSharding);
    rewriter.replaceAllUsesExcept(res, restoreReshard, restoreReshard);
    convertReshardToUnreducedCollectives(restoreReshard, rewriter, symbolTable);
  }
}

bool isOnFullVersion(Operation* op, const bool enableFullVersion) {
  if (enableFullVersion) {
    return true;
  }

  // The full version is disabled globally. We enable it for the following ops.
  if (op->getName().getStringRef() == "mhlo.ragged_dot") {
    return true;
  }
  // To avoid copies of the same functions with mismatching shardings on the
  // arguments onto multiple callsites.
  if (isa<func::CallOp>(op)) {
    return true;
  }

  // For a concatenate op, we only insert explicit reshards if any of the
  // operands has a different sharding from the result.
  //
  // We still need to insert explicit reshards if the operands and results share
  // the same sharding if concat dim is partitioned. We do not insert explicit
  // reshards in this case to avoid potential issues like b/393584711#comment3.
  if (isa<stablehlo::ConcatenateOp>(op) &&
      llvm::any_of(op->getOperands(), [&](Value operand) {
        return getSharding(operand) != getSharding(op->getResult(0));
      })) {
    return true;
  }

  return false;
}

// A wrapper that iterates over all dimensions in a tensor mapping and calls
// the generalized distributeAxesAcrossFactors utility for batching factors.
void redistributeAxes(TensorFactorShardings& tfs, TensorMappingAttr mapping,
                      OpShardingRuleAttr shardingRule, MeshAttr mesh,
                      ArrayRef<AxisRefAttr> allAxes) {
  SmallVector<FactorSharding> flattenedShardings;
  SmallVector<int64_t> flattenedFactorSizes;
  SmallVector<int64_t> factorIndices;

  // Flatten batching factors from all dimensions. Once a dimension encounters a
  // non batching factor, later factors in that dimension cannot be sharded
  // without introducing a strided view.
  for (auto [dimIdx, dimMapping] : llvm::enumerate(mapping.getDimMappings())) {
    bool skip = false;
    for (int64_t fIdx : dimMapping.getFactorIndices()) {
      auto it = tfs.factorIndexToSharding.find(fIdx);
      if (it == tfs.factorIndexToSharding.end()) {
        // The presence of overflow axes causes all remaining factors not
        // present in dimMapping in buildTensorFactorShardings. We can
        // break from the dimMapping loop, but we continue to the next iteration
        // instead to be more robust to potential future changes.
        continue;
      }
      FactorSharding& fs = it->second;
      fs.axisRefs.clear();
      fs.overflowAxes.clear();
      if (!shardingRule.isBatchingFactor(fIdx)) {
        skip = true;
      }
      if (skip) {
        continue;
      }
      FactorSharding localFs = fs;

      flattenedShardings.push_back(localFs);
      flattenedFactorSizes.push_back(shardingRule.getFactorSizes()[fIdx]);
      factorIndices.push_back(fIdx);
    }
  }

  // Perform Axis-First redistribution.
  distributeAxesAcrossFactors(flattenedShardings, flattenedFactorSizes, allAxes,
                              mesh);

  // Map aligned results back to factors.
  for (size_t i = 0; i < factorIndices.size(); ++i) {
    FactorSharding& fs = tfs.factorIndexToSharding.at(factorIndices[i]);
    fs.axisRefs = std::move(flattenedShardings[i].axisRefs);
    fs.overflowAxes = std::move(flattenedShardings[i].overflowAxes);
  }
}

AxesPerFactor processReshapeWithOverflowAxes(
    stablehlo::ReshapeOp op, ShardingProjection& shardingProjection,
    ArrayRef<TensorShardingAttr> outShardings, IRRewriter& rewriter,
    const SymbolTable& symbolTable, OpShardingRuleAttr shardingRule,
    MeshOp meshOp, const bool enableFullVersion) {
  MeshAttr mesh = meshOp.getMesh();
  MLIRContext* ctx = op.getContext();

  // Determine preferred side.
  int64_t inSize = shardingProjection.getOperand(0).getShardingSize(mesh);
  int64_t outSize = shardingProjection.getResult(0).getShardingSize(mesh);
  bool preferInput = inSize >= outSize;

  // Collect all axes from the preferred side.
  SmallVector<AxisRefAttr> allAxes;
  const TensorFactorShardings& bestTfs = preferInput
                                             ? shardingProjection.getOperand(0)
                                             : shardingProjection.getResult(0);
  for (int64_t f = 0; f < shardingRule.getNumFactors(); ++f) {
    if (auto it = bestTfs.factorIndexToSharding.find(f);
        it != bestTfs.factorIndexToSharding.end()) {
      allAxes.append(it->second.axisRefs.begin(), it->second.axisRefs.end());
      allAxes.append(it->second.overflowAxes.begin(),
                     it->second.overflowAxes.end());
    }
  }
  // Redistribute axes on both sides independently.
  redistributeAxes(shardingProjection.getMutableOperand(0),
                   shardingRule.getOperandMapping(0),
                   /*shardingRule=*/shardingRule, mesh, allAxes);
  redistributeAxes(shardingProjection.getMutableResult(0),
                   shardingRule.getResultMapping(0),
                   /*shardingRule=*/shardingRule, mesh, allAxes);

  // Synchronize projection factors.
  auto createInSharding = [&]() {
    return shardingProjection.getOperand(0).createTensorShardingAttr(
        ctx, shardingRule.getOperandMapping(0), shardingRule.getFactorSizes(),
        meshOp.getName(), mesh);
  };
  auto createOutSharding = [&]() {
    return shardingProjection.getResult(0).createTensorShardingAttr(
        ctx, shardingRule.getResultMapping(0), shardingRule.getFactorSizes(),
        meshOp.getName(), mesh);
  };
  ShardingProjection legalProj = ShardingProjection::build(
      {createInSharding()}, {createOutSharding()}, shardingRule, mesh);

  // Find common axes supported by the sharding projection on batching factors.
  AxesPerFactor commonAxes =
      legalProj.getGreatestCommonPrefixAxes(shardingRule.getNumFactors());
  for (int64_t f = 0; f < shardingRule.getNumFactors(); ++f) {
    if (!shardingRule.isBatchingFactor(f)) {
      commonAxes[f].clear();
    }
    shardingProjection.updateSharding(f, commonAxes[f], {});
  }

  TensorShardingAttr newInSharding = createInSharding();
  TensorShardingAttr resSharding = createOutSharding();

  // Enforce sharding consistency for reshape op, which is an invariant
  // expected by resolve permutation factors.
  if (!isShardingEquivalentAcrossReshapes(
          newInSharding, op.getOperand().getType(), resSharding, op.getType(),
          op, /*allowNonDivisible=*/true)) {
    for (int64_t f = 0; f < shardingRule.getNumFactors(); ++f) {
      commonAxes[f].clear();
      shardingProjection.updateSharding(f, {}, {});
    }
    newInSharding = createInSharding();
    resSharding = createOutSharding();
  }

  // Calculate update bits and use it to insert reshards.
  UpdateTensorShardings finalUpdate(shardingRule.getNumOperands(),
                                    shardingRule.getNumResults());
  if (!isEquivalent(getSharding(op.getOperand()), newInSharding)) {
    finalUpdate.updateOperands.set(0);
  }
  if (!isEquivalent(resSharding, outShardings[0])) {
    finalUpdate.updateResults.set(0);
  }
  insertExplicitReshards(op, getShardings(op->getOperands()), outShardings,
                         shardingProjection, finalUpdate, rewriter,
                         shardingRule, symbolTable, meshOp, enableFullVersion);
  // The contract of processOp requires returning AxesPerFactor representing the
  // operation's sharding.
  return commonAxes;
}

// Inserts explicit reshards on the operands and results of `op` such that the
// sharding of `op` is compatible with its sharding rule.
//
// Refer to the documentation of `InsertExplicitReshardsPass` for more
// details.
//
// Assume the followings:
// - All op results have the same unreduced axes when enableFullVersion is
//   false.
// - If the op has no results, none of the operands has unreduced axes.
// - Operand and result meshes are the same ignoring device id order.
// - There are no overflow axes.
//
// Returns the union of axes along all the reduction factors which may not be
// canonicalized.
//
// Guarantees to return non-empty `AxesPerFactor` if `onFullVersion` is true.
AxesPerFactor processOp(Operation* op, ShardingProjection& shardingProjection,
                        ArrayRef<TensorShardingAttr> inShardings,
                        ArrayRef<TensorShardingAttr> outShardings,
                        IRRewriter& rewriter, const SymbolTable& symbolTable,
                        OpShardingRuleAttr shardingRule, MeshOp meshOp,
                        const bool onFullVersion,
                        const bool enableFullVersion) {
  // Checks if factors are sharded the same way across operands and results.
  if (onFullVersion) {
    UpdateTensorShardings updateTensorShardings =
        shardingProjection.tensorsContainOverflowAxes();
    if (updateTensorShardings.updateOperands.any() ||
        updateTensorShardings.updateResults.any()) {
      if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(op)) {
        // Preserve non-divisible sharding when equivalent across reshape so
        // that sdy-resolve-permutation-factors can perform HALO exchange
        // instead of stripping overflow axes below.
        if (!inShardings.empty() && !outShardings.empty() &&
            isShardingEquivalentAcrossReshapes(
                inShardings[0], reshapeOp.getOperand().getType(),
                outShardings[0], reshapeOp.getType(), reshapeOp,
                /*allowNonDivisible=*/true)) {
          return shardingProjection.getGreatestCommonPrefixAxes(
              shardingRule.getNumFactors());
        }
        return processReshapeWithOverflowAxes(
            reshapeOp, shardingProjection, outShardings, rewriter, symbolTable,
            shardingRule, meshOp, enableFullVersion);
      }
    }

    AxesPerFactor commonAxesPerFactor = findCommonAxes(
        shardingProjection, shardingRule, getTensorSizes(op), meshOp);
    for (const auto& [index, axes] : llvm::enumerate(commonAxesPerFactor)) {
      updateTensorShardings |=
          shardingProjection.updateSharding(index, axes, /*overflowAxes=*/{});
    }
    insertExplicitReshards(op, inShardings, outShardings, shardingProjection,
                           updateTensorShardings, rewriter, shardingRule,
                           symbolTable, meshOp, enableFullVersion);
    return commonAxesPerFactor;
  }

  TypeSwitch<Operation*>(op)
      .Case([&](stablehlo::DotOp dotOp) {
        processDot(dotOp, shardingProjection, outShardings, rewriter,
                   shardingRule, meshOp);
      })
      .Case([&](stablehlo::DotGeneralOp dotGeneralOp) {
        processDot(dotGeneralOp, shardingProjection, outShardings, rewriter,
                   shardingRule, meshOp);
      });
  return AxesPerFactor();
}

// Returns true if any of the result shardings is single-device sharded, which
// indicates that the operation needs to be guarded by a device ID check.
bool isSingleDeviceOperation(ArrayRef<TensorShardingAttr> outShardings,
                             const SymbolTable& symbolTable) {
  return llvm::any_of(outShardings, [&](TensorShardingAttr sharding) {
    return isSingleDeviceSharding(sharding, symbolTable);
  });
}

// Reports an error and returns failure if the result shardings have conflicting
// single-device meshes. Otherwise, returns the name of the single-device mesh.
FailureOr<StringRef> getSingleDeviceMeshInfo(
    Operation* op, ArrayRef<TensorShardingAttr> outShardings,
    const SymbolTable& symbolTable) {
  std::optional<int64_t> singleDeviceId;
  StringRef singleDeviceMeshName;
  for (TensorShardingAttr sharding : outShardings) {
    if (isSingleDeviceSharding(sharding, symbolTable)) {
      MeshOp meshOp = getMeshOpOrDefault(sharding, symbolTable, nullptr);
      int64_t devId = meshOp.getMesh().getDeviceIds().front();
      if (singleDeviceId.has_value() && *singleDeviceId != devId) {
        op->emitOpError("has conflicting single-device result shardings");
        return failure();
      }
      singleDeviceId = devId;
      singleDeviceMeshName = meshOp.getName();
    }
  }
  SDY_CHECK(singleDeviceId.has_value());
  return singleDeviceMeshName;
}

// Returns the source sharding for an operand of a single-device operation, or
// global fully-replicated sharding if missing.
TensorShardingAttr getSourceShardingForSingleDeviceOperand(
    Value operand, MeshOp globalMeshOp, RankedTensorType rankedType,
    MLIRContext* ctx) {
  TensorShardingAttr operandSharding = getSharding(operand);
  if (!operandSharding) {
    return TensorShardingAttr::getFullyReplicated(
        ctx, rankedType.getRank(), globalMeshOp.getName(), /*isClosed=*/true);
  }
  return operandSharding;
}

// Broadcasts any single-device operands of a non-single-device operation onto
// a replicated sharding on the global multi-device mesh. Returns true if any
// operand was broadcast.
bool broadcastSingleDeviceOperands(Operation* op,
                                   ArrayRef<TensorShardingAttr> inShardings,
                                   const SymbolTable& symbolTable,
                                   IRRewriter& rewriter) {
  if (isa<ReshardOp>(op) ||
      llvm::none_of(inShardings, [&](TensorShardingAttr sharding) {
        return isSingleDeviceSharding(sharding, symbolTable);
      })) {
    return false;
  }
  MeshOp globalMeshOp = getGlobalMeshOp(op->getParentOfType<ModuleOp>());
  if (!globalMeshOp) {
    return false;
  }
  rewriter.setInsertionPoint(op);
  bool inserted = false;
  for (OpOperand& opOperand : op->getOpOperands()) {
    Value operand = opOperand.get();
    auto rankedType = dyn_cast<RankedTensorType>(operand.getType());
    if (!rankedType) {
      continue;
    }
    TensorShardingAttr operandSharding = getSharding(operand);
    if (!isSingleDeviceSharding(operandSharding, symbolTable)) {
      continue;
    }
    TensorShardingAttr replTarget = TensorShardingAttr::getFullyReplicated(
        rewriter.getContext(), rankedType.getRank(), globalMeshOp.getName(),
        /*isClosed=*/true);
    opOperand.set(
        ReshardOp::create(rewriter, operand.getLoc(), operand, replTarget));
    inserted = true;
  }
  return inserted;
}

// Normalizes fully-replicated foreign-mesh operands and results of custom or
// un-ruled operations onto a single target multi-device mesh. Conflicting
// non-replicated shardings on custom ops are intentionally left untouched.
void normalizeCustomOpReplicatedMeshes(
    Operation* op, ArrayRef<TensorShardingAttr> inShardings,
    ArrayRef<TensorShardingAttr> outShardings, const SymbolTable& symbolTable,
    IRRewriter& rewriter) {
  if (isa<ReshardOp>(op)) {
    return;
  }
  std::optional<MeshOp> targetMeshOp = getMesh(
      inShardings, outShardings, symbolTable, /*enableFullVersion=*/true);
  if (!targetMeshOp.has_value()) {
    return;
  }
  rewriter.setInsertionPoint(op);
  for (OpOperand& opOperand : op->getOpOperands()) {
    Value operand = opOperand.get();
    auto rankedType = dyn_cast<RankedTensorType>(operand.getType());
    TensorShardingAttr operandSharding = getSharding(operand);
    if (!rankedType || !operandSharding ||
        !hasDifferentMesh(operandSharding, *targetMeshOp) ||
        !isFullyReplicatedWithoutUnreducedAxes(operandSharding)) {
      continue;
    }
    TensorShardingAttr replTarget = TensorShardingAttr::getFullyReplicated(
        rewriter.getContext(), rankedType.getRank(), targetMeshOp->getName(),
        /*isClosed=*/true);
    opOperand.set(
        ReshardOp::create(rewriter, operand.getLoc(), operand, replTarget));
  }
  rewriter.setInsertionPointAfter(op);
  for (OpResult res : llvm::reverse(op->getResults())) {
    auto rankedType = dyn_cast<RankedTensorType>(res.getType());
    TensorShardingAttr origOutSharding = getSharding(res);
    if (!rankedType || !origOutSharding ||
        !hasDifferentMesh(origOutSharding, *targetMeshOp) ||
        !isFullyReplicatedWithoutUnreducedAxes(origOutSharding)) {
      continue;
    }
    TensorShardingAttr replTarget = TensorShardingAttr::getFullyReplicated(
        rewriter.getContext(), rankedType.getRank(), targetMeshOp->getName(),
        /*isClosed=*/true);
    auto reshardOp =
        ReshardOp::create(rewriter, res.getLoc(), res, origOutSharding);
    rewriter.replaceAllUsesExcept(res, reshardOp, reshardOp);
    setSharding(res, replTarget);
  }
}

// Inserts explicit reshards to convert all operands of the given single-device
// operation to the single-device sharding, except for tokens, which can only
// have global replicated sharding.
void insertSingleDeviceOperandReshards(Operation* op,
                                       TensorShardingAttr singleDevSharding,
                                       const SymbolTable& symbolTable,
                                       MeshOp globalMeshOp,
                                       IRRewriter& rewriter,
                                       const bool enableFullVersion) {
  rewriter.setInsertionPoint(op);
  for (OpOperand& opOperand : op->getOpOperands()) {
    Value operand = opOperand.get();
    auto rankedType = dyn_cast<RankedTensorType>(operand.getType());
    if (!rankedType) {
      continue;
    }

    TensorShardingAttr operandSharding =
        getSourceShardingForSingleDeviceOperand(
            operand, globalMeshOp, rankedType, rewriter.getContext());

    MeshOp singleDevMeshOp =
        getMeshOpOrDefault(singleDevSharding, symbolTable, nullptr);
    MeshOp operandMeshOp =
        getMeshOpOrDefault(operandSharding, symbolTable, nullptr);

    bool isSameShardingAndMesh =
        isEquivalent(operandSharding, singleDevSharding) &&
        operandMeshOp == singleDevMeshOp;
    if (isSameShardingAndMesh) {
      continue;
    }

    Value input = operand;
    bool isReplicatedOnGlobalMesh =
        isFullyReplicatedWithoutUnreducedAxes(operandSharding) &&
        operandMeshOp == globalMeshOp;
    if (!isReplicatedOnGlobalMesh) {
      // Tiled / Single-Device A / Replicated on other mesh -> Replicated on
      // globalMeshOp -> Single-Device B
      TensorShardingAttr replicatedSharding =
          TensorShardingAttr::getFullyReplicated(
              rewriter.getContext(), rankedType.getRank(),
              globalMeshOp.getName(), /*isClosed=*/true);
      if (enableFullVersion) {
        input = insertCrossMeshReshardPivot(operand, operandSharding,
                                            replicatedSharding, symbolTable,
                                            rewriter);
      } else {
        input = ReshardOp::create(rewriter, operand.getLoc(), input,
                                  replicatedSharding);
      }
    }
    auto reshardSingle =
        ReshardOp::create(rewriter, operand.getLoc(), input, singleDevSharding);
    opOperand.set(reshardSingle);
  }
}

// Returns the target non-single-device sharding required for a result of a
// single-device operation.
//
// If origOutSharding is non-single-device, it is returned directly. Otherwise,
// returns global fully-replicated sharding on globalMeshOp.
TensorShardingAttr getTargetShardingForSingleDeviceResult(
    TensorShardingAttr origOutSharding, MeshOp globalMeshOp,
    const SymbolTable& symbolTable, RankedTensorType rankedType,
    MLIRContext* ctx) {
  if (origOutSharding &&
      !isSingleDeviceSharding(origOutSharding, symbolTable)) {
    return origOutSharding;
  }
  return TensorShardingAttr::getFullyReplicated(
      ctx, rankedType.getRank(), globalMeshOp.getName(), /*isClosed=*/true);
}

// Inserts explicit reshards to convert results of the given single-device
// operation to their target non-single-device shardings.
void insertSingleDeviceResultReshards(Operation* op,
                                      ArrayRef<TensorShardingAttr> outShardings,
                                      TensorShardingAttr singleDevSharding,
                                      const SymbolTable& symbolTable,
                                      MeshOp globalMeshOp, IRRewriter& rewriter,
                                      const bool enableFullVersion) {
  Operation* lastInsertedOp = op;
  for (auto [index, res] : llvm::enumerate(op->getResults())) {
    auto rankedType = dyn_cast<RankedTensorType>(res.getType());
    if (!rankedType) {
      continue;
    }

    rewriter.setInsertionPointAfter(lastInsertedOp);

    TensorShardingAttr targetSharding = getTargetShardingForSingleDeviceResult(
        outShardings[index], globalMeshOp, symbolTable, rankedType,
        rewriter.getContext());
    MeshOp targetMeshOp =
        getMeshOpOrDefault(targetSharding, symbolTable, nullptr);
    SDY_CHECK(targetMeshOp && !targetMeshOp.getMesh().isSingleDevice());

    TensorShardingAttr replicatedSharding =
        TensorShardingAttr::getFullyReplicated(
            rewriter.getContext(), rankedType.getRank(), globalMeshOp.getName(),
            /*isClosed=*/true);
    auto reshardRepl =
        ReshardOp::create(rewriter, op->getLoc(), res, replicatedSharding);
    if (targetSharding == replicatedSharding) {
      rewriter.replaceAllUsesExcept(res, reshardRepl, reshardRepl);
      lastInsertedOp = reshardRepl;
      continue;
    }

    if (!enableFullVersion) {
      auto reshardTiled = ReshardOp::create(rewriter, op->getLoc(), reshardRepl,
                                            targetSharding);
      rewriter.replaceAllUsesExcept(res, reshardTiled, reshardRepl);
      lastInsertedOp = reshardTiled;
      continue;
    }

    if (!targetSharding.getUnreducedAxes().empty()) {
      TensorShardingAttr replTargetMesh =
          TensorShardingAttr::getFullyReplicated(
              rewriter.getContext(), rankedType.getRank(),
              targetSharding.getMeshOrRef(), /*isClosed=*/true);
      Value pivoted = reshardRepl;
      if (hasDifferentMesh(replicatedSharding, replTargetMesh)) {
        pivoted =
            insertCrossMeshReshardPivot(reshardRepl, replicatedSharding,
                                        replTargetMesh, symbolTable, rewriter);
      }
      auto finalReshard =
          ReshardOp::create(rewriter, op->getLoc(), pivoted, targetSharding);
      rewriter.replaceAllUsesExcept(res, finalReshard, reshardRepl);
      Block::iterator nextIt = std::next(finalReshard->getIterator());
      convertReshardToUnreducedCollectives(finalReshard, rewriter, symbolTable);
      lastInsertedOp = &*std::prev(nextIt);
      continue;
    }

    Value finalVal = insertCrossMeshReshardPivot(
        reshardRepl, replicatedSharding, targetSharding, symbolTable, rewriter);
    rewriter.replaceAllUsesExcept(res, finalVal, reshardRepl);
    lastInsertedOp = finalVal.getDefiningOp();
  }
}

// Sets the single-device sharding on all tensor results of a single-device
// operation, except for token results of non-send/recv operations which can
// only have global replicated sharding. The current XLA compilation pipeline
// requires the partitioner to preserve single-device sharding on send/recv,
// including the token results.
void updateSingleDeviceOpResultShardings(Operation* op,
                                         TensorShardingAttr singleDevSharding,
                                         MeshOp globalMeshOp) {
  for (OpResult res : op->getResults()) {
    if (isa<RankedTensorType>(res.getType()) ||
        isa<stablehlo::SendOp, stablehlo::RecvOp>(op)) {
      setSharding(res, singleDevSharding);
    } else if (isa<TokenType>(res.getType())) {
      TensorShardingAttr tokenSharding = TensorShardingAttr::getFullyReplicated(
          op->getContext(), /*rank=*/0, globalMeshOp.getName(),
          /*isClosed=*/true);
      setSharding(res, tokenSharding);
    }
  }
}

// Processes a Category 1 (leaf computation or IO) operation that produces
// single-device sharding results.
//
// Operation categories for single-device sharding when a multi-device
// globalMeshOp exists:
// - Category 1 (atomic leaf ops, handled here by processSingleDeviceOperation):
//   if any result of op is single-device sharded (isSingleDeviceOperation), all
//   single-device results must agree on device ID, and the entire op executes
//   on that single device. All RankedTensorType operands and results directly
//   on op are normalized to that single-device sharding, while any pre-op or
//   post-op tiled/foreign-mesh/unreduced transitions are moved to explicit
//   sdy.reshard chains via replicated globalMeshOp. Non-tensor operands (such
//   as !stablehlo.token) remain untouched, and token results are set to
//   replicated globalMeshOp (except stablehlo.send/recv, which keep
//   single-device token shardings).
// - Category 2 (control-flow, call, and dataflow boundaries): handled
//   per-slot/per-edge rather than running processSingleDeviceOperation on the
//   whole op, so a single op (e.g., stablehlo.while) may mix single-device and
//   multi-device slots:
//   * ShardableDataFlowOpInterface (stablehlo.while, stablehlo.if,
//     stablehlo.case, stablehlo.optimization_barrier, plus sdy.* dataflow
//     ops such as sdy.manual_computation): handled per-slot/per-edge by
//     insertExplicitReshardsOnDataFlowOp, keeping single-device shardings on
//     individual boundary slots.
//   * func.call: handled by insertExplicitReshardsOnCallOp (under
//     enableFullVersion, insertExplicitReshardsOnCallResults normalizes call
//     result shardings to non-single-device callee signatures and inserts
//     post-call reshards back to single-device targets).
//   * func.func: signatures disallow single-device shardings directly via
//     verifyNoSingleDeviceSharding, and return edges are handled per-slot by
//     insertExplicitReshardsOnFuncReturn.
//
// Design choice on Category 2 single-device slots (Option A vs Option B):
// - Option A (chosen here): do not run processSingleDeviceOperation on
//   Category 2 ops, and leave single-device shardings per-slot on
//   ShardableDataFlowOpInterface boundaries. Matching single-device edges
//   pass through without forced broadcasts, while non-single-device consumers
//   still get explicit reshards via broadcastSingleDeviceOperands. Downstream
//   ResolveSingleDeviceShardingPass likewise handles StableHLO dataflow ops
//   and func.call as boundary ops rather than single-device computations.
// - Option B (not chosen): confine single-device shardings strictly to Category
//   1 by promoting any single-device slot on Category 2 boundaries to
//   replicated on globalMeshOp in this pass and inserting SingleDevice <->
//   Replicated sdy.reshard ops at the boundary.
// - Why Option A is chosen over Option B: in the Shardy + GSPMD handoff
//   (enableInsertExplicitCollectives = true, partitionerStage = kUnspecified),
//   XLA ExportOpsPass erases SingleDevice <-> Replicated sdy.reshard ops as
//   no-ops without altering shardings on stablehlo.while, stablehlo.if,
//   stablehlo.case, or stablehlo.optimization_barrier. If Option B rewrote
//   those Category 2 slots to replicated, ExportStablehloShardingsPass would
//   export them to XLA as replicated while upstream producers and downstream
//   consumers remain maximal/single-device, forcing GSPMD SpmdPartitioner
//   (HandleWhile, HandleConditional, HandleOptimizationBarrier) to insert
//   Broadcast (select + all-reduce) collectives on passthrough loop-carried,
//   branch, or barrier values. Keeping Option A preserves single-device
//   shardings across Category 2 boundaries so Shardy + GSPMD is unaffected, and
//   defers Category 2 normalization to ResolveSingleDeviceShardingPass. Once
//   GSPMD handoff is retired, Category 2 normalization can be moved here
//   (Option B).
//
// Additional invariants:
// - Replicated <-> replicated transitions across different all-device meshes
//   (without unreduced axes) are zero-communication no-ops erased downstream,
//   so anchoring single-device bridges on the single canonical globalMeshOp
//   works uniformly across multi-mesh modules.
// - Non-single-device ops never retain single-device operands under
//   enableFullVersion (via broadcastSingleDeviceOperands or
//   prePivotForeignMeshes). Note: if !globalMeshOp exists, or if a 0-result op
//   carries a single-device sharding attribute (outShardings is empty),
//   isSingleDeviceOperation does not apply.
//
// Steps:
// 1. Reshards ranked tensor operands to the single-device sharding.
// 2. Reshards ranked tensor results to their target non-single-device
//    shardings (or global replicated).
// 3. Updates result sharding attributes on the operation itself.
LogicalResult processSingleDeviceOperation(
    Operation* op, ArrayRef<TensorShardingAttr> outShardings,
    const SymbolTable& symbolTable, IRRewriter& rewriter,
    bool enableFullVersion) {
  FailureOr<StringRef> singleDeviceMeshName =
      getSingleDeviceMeshInfo(op, outShardings, symbolTable);
  if (failed(singleDeviceMeshName)) {
    return failure();
  }

  MeshOp globalMeshOp = getGlobalMeshOp(op->getParentOfType<ModuleOp>());
  if (!globalMeshOp) {
    return success();
  }

  TensorShardingAttr singleDevSharding = TensorShardingAttr::getFullyReplicated(
      rewriter.getContext(), /*rank=*/0, *singleDeviceMeshName,
      /*isClosed=*/true);

  insertSingleDeviceOperandReshards(op, singleDevSharding, symbolTable,
                                    globalMeshOp, rewriter, enableFullVersion);

  insertSingleDeviceResultReshards(op, outShardings, singleDevSharding,
                                   symbolTable, globalMeshOp, rewriter,
                                   enableFullVersion);

  updateSingleDeviceOpResultShardings(op, singleDevSharding, globalMeshOp);

  return success();
}

struct InsertExplicitReshardsPass
    : public impl::InsertExplicitReshardsPassBase<InsertExplicitReshardsPass> {
  using InsertExplicitReshardsPassBase::InsertExplicitReshardsPassBase;

  void runOnOperation() final {
    func::FuncOp funcOp = getOperation();
    IRRewriter rewriter(funcOp);
    SymbolTable symbolTable(funcOp->getParentOfType<ModuleOp>());

    // Disallow single-device sharding on function inputs and outputs.
    auto verifyNoSingleDeviceSharding = [&](TensorShardingAttr sharding,
                                            StringRef type,
                                            int index) -> LogicalResult {
      if (isSingleDeviceSharding(sharding, symbolTable)) {
        return funcOp.emitOpError("function ")
               << type << " " << index
               << " cannot have a single-device sharding attribute";
      }
      return success();
    };

    for (int i = 0; i < funcOp.getNumArguments(); ++i) {
      if (failed(verifyNoSingleDeviceSharding(
              getSharding(funcOp.getArgument(i)), "argument", i))) {
        return signalPassFailure();
      }
    }
    for (int i = 0; i < funcOp.getNumResults(); ++i) {
      if (failed(verifyNoSingleDeviceSharding(getFuncResultSharding(funcOp, i),
                                              "result", i))) {
        return signalPassFailure();
      }
    }

    funcOp->walk([&](Operation* op) {
      if (op->hasTrait<OpTrait::IsTerminator>()) {
        return;
      }

      const bool onFullVersion = isOnFullVersion(op, enableFullVersion);

      // Do not treat Category 2 ops (ShardableDataFlowOpInterface and
      // func.call) as Category 1 single-device ops or force-promote their slots
      // to global replicated here: keeping per-slot single-device shardings on
      // ShardableDataFlowOpInterface boundaries is needed for Shardy + GSPMD
      // handoff. Category 2 boundary normalization is handled downstream in
      // ResolveSingleDeviceShardingPass, and can be moved here once GSPMD
      // handoff is retired.
      if (auto shardableDataFlowOp =
              dyn_cast<ShardableDataFlowOpInterface>(op)) {
        // TODO(enver): Prefer resharding the owner when multiple sources are
        // sharded in the same way.
        insertExplicitReshardsOnDataFlowOp(shardableDataFlowOp, rewriter,
                                           symbolTable, onFullVersion,
                                           enableFullVersion);
        return;
      }

      if (CallOp callOp = dyn_cast<CallOp>(op)) {
        insertExplicitReshardsOnCallOp(callOp, rewriter, symbolTable,
                                       onFullVersion, enableFullVersion);
        return;
      }

      if (auto reshardOp = dyn_cast<ReshardOp>(op)) {
        TensorShardingAttr inSharding = getSharding(reshardOp.getInput());
        TensorShardingAttr outSharding = reshardOp.getSharding();
        bool hasSingleDev = isSingleDeviceSharding(inSharding, symbolTable) ||
                            isSingleDeviceSharding(outSharding, symbolTable);
        if (hasSingleDev) {
          if (enableFullVersion && isa<RankedTensorType>(reshardOp.getType()) &&
              !hasSameMeshAndEquivalentSharding(inSharding, outSharding)) {
            rewriter.setInsertionPoint(reshardOp);
            if (inSharding && !inSharding.getUnreducedAxes().empty()) {
              inSharding = insertAllReduceIfUnreducedToReplicated(
                  reshardOp->getOpOperand(0), inSharding, TensorShardingAttr(),
                  symbolTable, rewriter);
            }
            ModuleOp moduleOp = reshardOp->getParentOfType<ModuleOp>();
            MeshOp globalMeshOp =
                moduleOp ? getGlobalMeshOp(moduleOp) : nullptr;
            bool inSingleDev = isSingleDeviceSharding(inSharding, symbolTable);
            bool outSingleDev =
                isSingleDeviceSharding(outSharding, symbolTable);
            bool alreadyMinimalSingleDevBridge =
                globalMeshOp && outSharding.getUnreducedAxes().empty() &&
                ((!inSingleDev && outSingleDev &&
                  (!inSharding ||
                   isReplicatedOnGlobalMesh(inSharding, globalMeshOp))) ||
                 (inSingleDev && !outSingleDev &&
                  isReplicatedOnGlobalMesh(outSharding, globalMeshOp)));
            if (globalMeshOp && !alreadyMinimalSingleDevBridge) {
              if (!outSharding.getUnreducedAxes().empty()) {
                auto rankedType = cast<RankedTensorType>(reshardOp.getType());
                TensorShardingAttr replTarget =
                    TensorShardingAttr::getFullyClosed(
                        rewriter.getContext(), rankedType.getRank(),
                        outSharding.getMeshOrRef());
                Value pivoted = insertReshardWithSingleDevicePivot(
                    reshardOp.getInput(), inSharding, replTarget, moduleOp,
                    symbolTable, rewriter, enableFullVersion);
                reshardOp->setOperand(0, pivoted);
                convertReshardToUnreducedCollectives(op, rewriter, symbolTable);
              } else {
                Value pivot = insertReshardWithSingleDevicePivot(
                    reshardOp.getInput(), inSharding, outSharding, moduleOp,
                    symbolTable, rewriter, enableFullVersion);
                rewriter.replaceOp(reshardOp, pivot);
              }
            }
          }
          // Standalone sdy.reshard is not an executable single-device op.
          return;
        }
        if (enableFullVersion &&
            isCrossMeshTransition(inSharding, outSharding, symbolTable)) {
          if (!isFullyReplicatedWithoutUnreducedAxes(inSharding) ||
              !isFullyReplicatedWithoutUnreducedAxes(outSharding)) {
            if (inSharding && !inSharding.getUnreducedAxes().empty()) {
              rewriter.setInsertionPoint(reshardOp);
              insertAllReduceIfUnreducedToReplicated(
                  reshardOp->getOpOperand(0), inSharding, TensorShardingAttr(),
                  symbolTable, rewriter);
            }
            inSharding = getSharding(reshardOp.getInput());
            rewriter.setInsertionPoint(reshardOp);
            Value pivot =
                insertCrossMeshReshardPivot(reshardOp.getInput(), inSharding,
                                            outSharding, symbolTable, rewriter);
            rewriter.replaceAllUsesWith(reshardOp.getResult(), pivot);
            rewriter.eraseOp(reshardOp);
            if (Operation* pivotOp = pivot.getDefiningOp()) {
              convertReshardToUnreducedCollectives(pivotOp, rewriter,
                                                   symbolTable);
            }
            return;
          }
        } else if (enableFullVersion &&
                   isSameAxesDifferentDeviceIdsMatchingUnreduced(
                       inSharding, outSharding, symbolTable)) {
          // Keep 1-step same-axes different-device-ids permutes with matching
          // unreduced axes and reduction ops for ReshardToCollectivesPass.
          return;
        } else if (enableFullVersion &&
                   (hasDifferentMesh(inSharding, outSharding) || !inSharding) &&
                   (!getUnreducedAxes(inSharding).empty() ||
                    !getUnreducedAxes(outSharding).empty())) {
          rewriter.setInsertionPoint(reshardOp);
          if (inSharding && !inSharding.getUnreducedAxes().empty()) {
            inSharding = insertAllReduceIfUnreducedToReplicated(
                reshardOp->getOpOperand(0), inSharding, TensorShardingAttr(),
                symbolTable, rewriter);
          }
          if (!outSharding.getUnreducedAxes().empty()) {
            if (auto rankedType =
                    dyn_cast<RankedTensorType>(reshardOp.getType())) {
              TensorShardingAttr movedSharding =
                  isAllDeviceMesh(inSharding, symbolTable) &&
                          isAllDeviceMesh(outSharding, symbolTable)
                      ? TensorShardingAttr::get(rewriter.getContext(),
                                                outSharding.getMeshOrRef(),
                                                inSharding.getDimShardings(),
                                                /*replicated_axes=*/{},
                                                /*unreduced_axes=*/{})
                      : TensorShardingAttr::getFullyClosed(
                            rewriter.getContext(), rankedType.getRank(),
                            outSharding.getMeshOrRef());
              auto movedReshard =
                  ReshardOp::create(rewriter, reshardOp.getLoc(),
                                    reshardOp.getInput(), movedSharding);
              reshardOp->setOperand(0, movedReshard);
            }
          }
        }
      }

      if (convertReshardToUnreducedCollectives(op, rewriter, symbolTable)) {
        return;
      }

      const bool operandsForceReduced =
          insertAllReduceOnOpIfUnreducedToReplicated(op, rewriter, symbolTable,
                                                     enableFullVersion);

      SmallVector<TensorShardingAttr> inShardings =
          getShardings(op->getOperands());
      SmallVector<TensorShardingAttr> outShardings =
          getShardings(op->getResults());

      if (isSingleDeviceOperation(outShardings, symbolTable)) {
        if (failed(processSingleDeviceOperation(op, outShardings, symbolTable,
                                                rewriter, enableFullVersion))) {
          return signalPassFailure();
        }
        return;
      }

      // NOTE: Creating a sharding rule requires data flow edges are present.
      OpShardingRuleAttr shardingRule = getOrCreateShardingRule(
          op, /*conservativePropagation=*/false, /*setShardingRuleOnOp=*/false,
          shardyGeneratesDeviceCode);

      // TODO(b/434668939): Enable explicit reshards on custom sharding rules.
      if (!shardingRule || shardingRule.isCustom()) {
        if (enableFullVersion) {
          if (broadcastSingleDeviceOperands(op, inShardings, symbolTable,
                                            rewriter)) {
            inShardings = getShardings(op->getOperands());
          }
          normalizeCustomOpReplicatedMeshes(op, inShardings, outShardings,
                                            symbolTable, rewriter);
          if (operandsForceReduced) {
            restoreResultUnreducedAxesAfterForceReduce(op, /*reductionAxes=*/{},
                                                       symbolTable, rewriter);
          }
        }
        // Insert explicit reshards only on operations with sharding rules,
        // since all the operations of interest got their sharding rules.
        return;
      }

      std::optional<MeshOp> meshOp =
          getMesh(inShardings, outShardings, symbolTable, enableFullVersion);
      if (!meshOp.has_value()) {
        if (enableFullVersion) {
          broadcastSingleDeviceOperands(op, inShardings, symbolTable, rewriter);
        }
        if (operandsForceReduced) {
          restoreResultUnreducedAxesAfterForceReduce(op, /*reductionAxes=*/{},
                                                     symbolTable, rewriter);
        }
        return;
      }

      if (enableFullVersion) {
        prePivotForeignMeshes(op, *meshOp, symbolTable, rewriter);
        inShardings = getShardings(op->getOperands());
        outShardings = getShardings(op->getResults());
      }

      ShardingProjection shardingProjection = ShardingProjection::build(
          inShardings, outShardings, shardingRule, meshOp->getMesh(),
          /*closedIfMissing=*/true);
      AxesPerFactor commonAxesPerFactor = processOp(
          op, shardingProjection, inShardings, outShardings, rewriter,
          symbolTable, shardingRule, *meshOp, onFullVersion, enableFullVersion);
      if (operandsForceReduced) {
        SmallVector<AxisRefAttr> reductionAxes;
        for (int64_t reductionFactor : shardingRule.getReductionFactors()) {
          if (static_cast<size_t>(reductionFactor) <
              commonAxesPerFactor.size()) {
            llvm::append_range(reductionAxes,
                               commonAxesPerFactor[reductionFactor]);
          }
        }
        restoreResultUnreducedAxesAfterForceReduce(op, reductionAxes,
                                                   symbolTable, rewriter);
      }
      // TODO(b/440055868): Insert a reshard from unreduced to replicated axes.
      insertAllReducesForReductionFactors(
          op, shardingProjection, commonAxesPerFactor, shardingRule, *meshOp,
          rewriter, onFullVersion, markPartialResultWithUnreducedAxes,
          shardyGeneratesDeviceCode);

      // TODO(enver): Remove sharding rules from ops.
    });

    insertExplicitReshardsOnFuncReturn(funcOp, rewriter, symbolTable,
                                       enableFullVersion);
  }
};

}  // namespace

}  // namespace sdy
}  // namespace mlir
