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

#include "shardy/dialect/sdy/transforms/propagation/basic_propagation.h"

#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/debugging/source_sharding.h"
#include "shardy/dialect/sdy/transforms/propagation/factor_propagation.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_builder.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_group_map.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_projection.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_BASICPROPAGATIONPASS
#include "shardy/dialect/sdy/transforms/propagation/passes.h.inc"

namespace {

using func::CallOp;
using func::FuncOp;

// Sets the sharding of a tensor at a given index to the given
// `TensorShardingAttr`.
using SetShardingPerTensorCallback =
    std::function<void(TensorShardingAttr, int64_t)>;

// Sets the sharding of a tensor to the given `TensorShardingAttr`.
using SetTensorShardingCallback = std::function<void(TensorShardingAttr)>;

using NotifyOpModifiedCallback = std::function<void(Operation*)>;
using DirectionAlongFactorRef =
    llvm::function_ref<PropagationDirection(int64_t)>;

// Per-invocation state for `runOnOperation`; direct `propagate` callers fall
// back to `userMap` and `symbolTable`.
struct ActiveRunState {
  const SymbolUserMap* placeholderUserMap = nullptr;
  const SymbolTable* symbolTable = nullptr;
  llvm::DenseMap<Operation*, SmallVector<CallOp>> funcCallers;
  FlatSymbolRefAttr meshRef;
  MeshAttr mesh;
};
thread_local ActiveRunState* activeRunState = nullptr;

// Indexes `func.call` ops in `SymbolUserMap`'s exact LIFO region order.
void collectFuncCallers(
    ModuleOp moduleOp, SymbolTableCollection& tables,
    llvm::DenseMap<Operation*, SmallVector<CallOp>>& callers) {
  SmallVector<Region*, 4> worklist;
  SymbolTable::walkSymbolTables(
      moduleOp, !moduleOp->getBlock(), [&](Operation* symTableOp, bool) {
        const SymbolTable* st = nullptr;
        auto record = [&](Operation& op) {
          if (auto call = dyn_cast<CallOp>(op)) {
            if (!st) st = &tables.getSymbolTable(symTableOp);
            if (auto fn = st->lookup<FuncOp>(call.getCalleeAttr().getAttr())) {
              callers[fn.getOperation()].push_back(call);
            }
          }
        };
        for (Operation& top : symTableOp->getRegion(0).getOps()) {
          record(top);
          if (top.hasTrait<OpTrait::SymbolTable>()) continue;
          for (Region& r : top.getRegions()) worklist.push_back(&r);
          while (!worklist.empty()) {
            for (Operation& op : worklist.pop_back_val()->getOps()) {
              record(op);
              if (!op.hasTrait<OpTrait::SymbolTable>()) {
                for (Region& r : op.getRegions()) worklist.push_back(&r);
              }
            }
          }
        }
      });
}

template <typename Fn>
void forEachFuncCaller(FuncOp funcOp, const SymbolUserMap& userMap, Fn&& fn) {
  if (activeRunState && activeRunState->placeholderUserMap == &userMap) {
    if (auto it = activeRunState->funcCallers.find(funcOp.getOperation());
        it != activeRunState->funcCallers.end()) {
      llvm::for_each(it->second, fn);
    }
    return;
  }
  for (Operation* funcUser : userMap.getUsers(funcOp)) {
    if (CallOp callOp = dyn_cast<CallOp>(funcUser)) fn(callOp);
  }
}

void notifyUsersModified(Value value, const SymbolTable& symbolTable,
                         const SymbolUserMap& userMap,
                         NotifyOpModifiedCallback notifyOpModified);

void notifyUsersModifiedOnTerminator(
    Operation* user, const OpOperand& use, const SymbolTable& symbolTable,
    const SymbolUserMap& userMap, NotifyOpModifiedCallback notifyOpModified) {
  SDY_CHECK(user->hasTrait<OpTrait::IsTerminator>());
  // Do not notify parent `FuncOp` or region ops: no propagation pattern matches
  // them, and `modifyOpInPlace` triggers O(N) `DeadnessCache` region walks.
  if (!isa<func::ReturnOp>(user)) {
    return;
  }
  FuncOp funcOp = user->getParentOfType<func::FuncOp>();
  // Iterates over all callers of `funcOp` (empty for `@main` or uncalled
  // functions). Thus supports non-flat graphs.
  forEachFuncCaller(funcOp, userMap, [&](CallOp callOp) {
    Value callOpResult = callOp.getResult(use.getOperandNumber());
    notifyUsersModified(callOpResult, symbolTable, userMap, notifyOpModified);
  });
}

void notifyFuncOpArgumentUsersModified(
    CallOp callOp, const OpOperand& use, const SymbolTable& symbolTable,
    const SymbolUserMap& userMap, NotifyOpModifiedCallback notifyOpModified) {
  FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
  Value funcOpArgument = funcOp.getArgument(use.getOperandNumber());
  notifyUsersModified(funcOpArgument, symbolTable, userMap, notifyOpModified);
}

// Calls `notifyOpModified` on all users of `value`, so they will be added back
// to the worklist.
//
// Special cases:
// - If a use is a source of an `sdy.data_flow_edge` (e.g. while operand), add
//   the latter back to the worklist.
// - If a user is a `func.return` of a called function, notify the users of the
//   corresponding `func.call` result.
void notifyUsersModified(Value value, const SymbolTable& symbolTable,
                         const SymbolUserMap& userMap,
                         NotifyOpModifiedCallback notifyOpModified) {
  for (OpOperand& use : value.getUses()) {
    Operation* user = use.getOwner();
    if (auto dataFlowEdge = DataFlowEdgeOp::lookup(use)) {
      notifyOpModified(dataFlowEdge);
      continue;
    }
    if (user->hasTrait<OpTrait::IsTerminator>()) {
      notifyUsersModifiedOnTerminator(user, use, symbolTable, userMap,
                                      notifyOpModified);
      continue;
    }
    if (CallOp callOp = dyn_cast<CallOp>(user)) {
      notifyFuncOpArgumentUsersModified(callOp, use, symbolTable, userMap,
                                        notifyOpModified);
      continue;
    }
    notifyOpModified(user);
  }
}

// Calls `notifyOpModified` on all ops that are affected by changing the
// sharding of `value`, so that they will be added back to the worklist.
void notifyShardingModified(Value value, const SymbolTable& symbolTable,
                            const SymbolUserMap& userMap,
                            NotifyOpModifiedCallback notifyOpModified) {
  if (auto dataFlowEdge = value.getDefiningOp<DataFlowEdgeOp>()) {
    for (Value nonEdgeOwnerTarget : dataFlowEdge.getNonOwnerTargets()) {
      notifyUsersModified(nonEdgeOwnerTarget, symbolTable, userMap,
                          notifyOpModified);
    }
  }

  if (auto opResult = dyn_cast<OpResult>(value)) {
    // If the value has a defining op, add it back to the worklist.
    notifyOpModified(opResult.getOwner());
  }
  // Block arguments skip notifying parent `FuncOp`/region ops: no pattern
  // matches them, and `modifyOpInPlace` triggers O(N) `DeadnessCache` walks.

  // Notify that all users of `value` are being modified, so they will be
  // added back to the worklist as well.
  notifyUsersModified(value, symbolTable, userMap, notifyOpModified);
}

// Struct to hold common parameters for sharding propagation.
struct PropagationSharedParams {
  const ShardingGroupMap& shardingGroupMap;
  StringRef meshName;
  MeshAttr mesh;
  std::optional<NotifyOpModifiedCallback> notifyOpModified;
};

struct PropagationTensorParams {
  ValueRange tensors;
  ArrayRef<TensorShardingAttr> shardings;
  SetShardingPerTensorCallback setShardingCallback;
  bool isFuncResult = false;

  PropagationTensorParams(ValueRange tensors,
                          ArrayRef<TensorShardingAttr> shardings,
                          SetShardingPerTensorCallback setShardingCallback,
                          bool isFuncResult = false)
      : tensors(tensors),
        shardings(shardings),
        setShardingCallback(setShardingCallback),
        isFuncResult(isFuncResult) {}
};

// Update the sharding of `value` to the sharding in `tensorFactorShardings`.
//
// Returns true if it's possible to update the sharding, i.e., if strided view
// isn't needed and all non-minor-most factors are divisible by sharding axes.
bool updateTensorSharding(Value modifiedValue, const SymbolTable& symbolTable,
                          const SymbolUserMap& userMap,
                          TensorShardingAttr oldTensorSharding,
                          SetTensorShardingCallback setTensorShardingCallback,
                          const TensorFactorShardings& tensorFactorShardings,
                          TensorMappingAttr tensorMapping,
                          ArrayRef<int64_t> factorSizes,
                          const PropagationSharedParams& params,
                          bool isFuncResult) {
  // We can assume `modifiedValue` exists since we are updating its sharding.
  assert(modifiedValue && "modified value should exist");
  TensorShardingAttr newSharding =
      tensorFactorShardings.createTensorShardingAttr(
          params.mesh.getContext(), tensorMapping, factorSizes, params.meshName,
          params.mesh);
  // `oldTensorSharding` may be null if there is no sharding, in which case we
  // check if `newSharding` is empty.
  // TODO(tomnatan): remove this checking if the new sharding equals the old
  // sharding once strides is supported and divisibility is checked when finding
  // the compatible axes.
  if ((!oldTensorSharding && newSharding.emptyAxes()) ||
      newSharding == oldTensorSharding) {
    // This means no update can be done to the sharding.
    return false;
  }

  setTensorShardingCallback(newSharding);

  if (isFuncResult) {
    // Nothing more to do for a func result as it doesn't affect any tensor
    // other than the return value and can't be part of a sharding group.
    return true;
  }

  if (params.notifyOpModified) {
    notifyShardingModified(modifiedValue, symbolTable, userMap,
                           *params.notifyOpModified);
  }

  // Set the sharding of all values in the same sharding group to be equivalent
  // (skipping the modified value which has already been updated).
  for (Value groupValue :
       params.shardingGroupMap.getGroupMembers(modifiedValue)) {
    if (groupValue == modifiedValue) {
      continue;
    }
    TensorShardingAttr oldGroupSharding = getSharding(groupValue);
    if ((!oldGroupSharding && newSharding.emptyAxes()) ||
        newSharding == oldGroupSharding) {
      continue;
    }
    setSharding(groupValue, newSharding);
    if (params.notifyOpModified) {
      notifyShardingModified(groupValue, symbolTable, userMap,
                             *params.notifyOpModified);
    }
  }

  return true;
}

// Updates the sharding of all tensors according to `tensorFactorShardings`.
//
// Skips tensors for which `updateTensor` is set to false.
//
// If an operand or result couldn't be updated to the corresponding sharding in
// `tensorFactorShardings`, e.g., if strided view is required, sets the
// respective bit in `updateTensor` or `updateResult` to false.
void updateTensorShardings(
    const PropagationTensorParams& tensorParams, const SymbolTable& symbolTable,
    const SymbolUserMap& userMap,
    ArrayRef<TensorFactorShardings> tensorFactorShardings,
    ArrayRef<TensorMappingAttr> tensorMappings, ArrayRef<int64_t> factorSizes,
    BitVector& updateTensor, const PropagationSharedParams& params) {
  for (int64_t index : updateTensor.set_bits()) {
    if (!updateTensorSharding(
            getShardableValue(tensorParams.tensors[index]), symbolTable,
            userMap, tensorParams.shardings[index],
            std::bind(tensorParams.setShardingCallback, std::placeholders::_1,
                      index),
            tensorFactorShardings[index], tensorMappings[index], factorSizes,
            params, tensorParams.isFuncResult)) {
      updateTensor.reset(index);
    }
  }
}

// Same as the overload above, except operates on both operands and results.
void updateTensorShardings(const PropagationTensorParams& operandsParams,
                           const PropagationTensorParams& resultsParams,
                           const SymbolTable& symbolTable,
                           const SymbolUserMap& userMap,
                           OpShardingRuleAttr shardingRule,
                           const ShardingProjection& shardingProjection,
                           BitVector& updateOperand, BitVector& updateResult,
                           const PropagationSharedParams& params) {
  updateTensorShardings(operandsParams, symbolTable, userMap,
                        shardingProjection.getOperands(),
                        shardingRule.getOperandMappings(),
                        shardingRule.getFactorSizes(), updateOperand, params);
  updateTensorShardings(resultsParams, symbolTable, userMap,
                        shardingProjection.getResults(),
                        shardingRule.getResultMappings(),
                        shardingRule.getFactorSizes(), updateResult, params);
}

LogicalResult noFactorUpdate(Operation* op, PatternRewriter* rewriter) {
  if (!rewriter) return failure();
  return rewriter->notifyMatchFailure(op, [](Diagnostic& d) {
    d << "Couldn't update any of the factor shardings";
  });
}
bool fillDirs(OpShardingRuleAttr rule, DirectionAlongFactorRef dirFn,
              SmallVectorImpl<PropagationDirection>& dirs, bool& hasFwd,
              bool& hasBwd) {
  dirs.resize_for_overwrite(rule.getNumFactors());
  hasFwd = hasBwd = false;
  for (int64_t i = 0, n = dirs.size(); i < n; ++i) {
    auto d = rule.isBlockedPropagationFactor(i) ? PropagationDirection::NONE
                                                : dirFn(i);
    dirs[i] = d;
    hasFwd |=
        d != PropagationDirection::NONE && d != PropagationDirection::BACKWARD;
    hasBwd |=
        d != PropagationDirection::NONE && d != PropagationDirection::FORWARD;
  }
  return hasFwd || hasBwd;
}

std::optional<std::pair<StringRef, MeshAttr>> resolveCommonMesh(
    ArrayRef<TensorShardingAttr> opSh, ArrayRef<TensorShardingAttr> resSh,
    const SymbolTable& symbolTable) {
  FlatSymbolRefAttr commonRef;
  bool singleRef = true;
  for (TensorShardingAttr s :
       llvm::concat<const TensorShardingAttr>(opSh, resSh)) {
    if (!s) continue;
    auto ref = dyn_cast<FlatSymbolRefAttr>(s.getMeshOrRef());
    if (!ref || (commonRef && ref != commonRef)) {
      singleRef = false;
      break;
    }
    commonRef = ref;
  }
  if (singleRef && !commonRef) return std::nullopt;
  if (singleRef && activeRunState &&
      activeRunState->symbolTable == &symbolTable) {
    StringRef name = commonRef.getValue();
    if (activeRunState->meshRef != commonRef) {
      activeRunState->meshRef = commonRef;
      activeRunState->mesh = getMeshAttr(symbolTable, name);
    }
    SDY_CHECK(activeRunState->mesh)
        << "unknown mesh: " << std::string_view(name);
    return std::make_pair(name, activeRunState->mesh);
  }
  std::optional<StringRef> name =
      singleRef ? std::optional<StringRef>(commonRef.getValue())
                : getCommonMeshName(opSh, resSh, symbolTable, false);
  if (!name.has_value()) return std::nullopt;
  MeshAttr mesh = getMeshAttr(symbolTable, *name);
  SDY_CHECK(mesh) << "unknown mesh: " << std::string_view(*name);
  return std::make_pair(*name, mesh);
}

bool canSkipProjection(ArrayRef<TensorShardingAttr> opSh,
                       ArrayRef<TensorShardingAttr> resSh,
                       OpShardingRuleAttr shardingRule, bool hasForward,
                       bool hasBackward) {
  auto hasAxis = [](ArrayRef<TensorShardingAttr> sh) {
    return llvm::any_of(
        sh, [](TensorShardingAttr s) { return s && !s.isFullyReplicated(); });
  };
  if ((!hasForward || !hasAxis(opSh)) && (!hasBackward || !hasAxis(resSh))) {
    return true;
  }
  ArrayRef<TensorMappingAttr> opMap = shardingRule.getOperandMappings();
  ArrayRef<TensorMappingAttr> resMap = shardingRule.getResultMappings();
  auto hasOpen = [](ArrayRef<TensorShardingAttr> sh,
                    ArrayRef<TensorMappingAttr> mp) {
    return llvm::any_of(llvm::zip_equal(sh, mp), [](auto p) {
      return !std::get<1>(p).empty() &&
             (!std::get<0>(p) || !std::get<0>(p).isFullyClosed());
    });
  };
  bool opOpen = hasOpen(opSh, opMap), resOpen = hasOpen(resSh, resMap);
  if ((!opOpen && !resOpen) || (!hasBackward && opSh.size() <= 1 && !resOpen) ||
      (!hasForward && resSh.size() <= 1 && !opOpen)) {
    return true;
  }
  TensorShardingAttr commonSh;
  TensorMappingAttr commonMp;
  for (auto [s, m] :
       llvm::zip_equal(llvm::concat<const TensorShardingAttr>(opSh, resSh),
                       llvm::concat<const TensorMappingAttr>(opMap, resMap))) {
    if (m.empty()) continue;
    if (!s || (commonSh && (s != commonSh || m != commonMp))) return false;
    commonSh = s;
    commonMp = m;
  }
  if (!commonSh) return false;
  llvm::SmallBitVector seen(shardingRule.getNumFactors());
  for (DimMappingAttr dm : commonMp.getDimMappings()) {
    for (int64_t f : dm.getFactorIndices()) {
      if (seen.test(f)) return false;
      seen.set(f);
    }
  }
  return true;
}

// Propagates tensor shardings of the given `operands` and `results` according
// to `shardingRule`.
//
// NOTE: the `operands`/`results` can be any sort of ValueRange associated to
// the Operation. For example, for CaseOp, an op with no operands, it's called
// with the return values of each branch/region.
LogicalResult propagateTensorShardings(
    const PropagationTensorParams& operandsParams,
    const PropagationTensorParams& resultsParams, const SymbolUserMap& userMap,
    OpShardingRuleAttr shardingRule,
    DirectionAlongFactorRef directionAlongFactor,
    const FactorPropagation& factorPropagation, bool conservativePropagation,
    Operation* op, const SymbolTable& symbolTable, PatternRewriter* rewriter,
    const ShardingGroupMap& shardingGroupMap,
    ArrayRef<PropagationDirection> precomputedDirs = {}, bool hasForward = true,
    bool hasBackward = true) {
  std::optional<std::pair<StringRef, MeshAttr>> resolvedMesh =
      resolveCommonMesh(operandsParams.shardings, resultsParams.shardings,
                        symbolTable);
  if (!resolvedMesh.has_value()) {
    // This means none of the operands or results have a sharding attribute or
    // the sharding attributes use different meshes.
    if (rewriter) {
      return rewriter->notifyMatchFailure(
          op, [](Diagnostic& diag) { diag << "no common mesh name found"; });
    }
    return failure();
  }
  auto [meshName, mesh] = *resolvedMesh;
  if (mesh.isSingleDevice()) {
    // Single-device meshes and shardings are usually a placeholder for special
    // operations, such as send and recv. We do not propagate single-device
    // shardings to their operands or users.
    if (rewriter) {
      return rewriter->notifyMatchFailure(op, [](Diagnostic& diag) {
        diag << "Shardy does not propagate single-device shardings.";
      });
    }
    return failure();
  }

  MLIRContext* context = op->getContext();
  bool hasAction = context->hasActionHandler();
  SmallVector<PropagationDirection, 8> localDirs;
  if (precomputedDirs.empty()) {
    if (!fillDirs(shardingRule, directionAlongFactor, localDirs, hasForward,
                  hasBackward) &&
        !hasAction) {
      return noFactorUpdate(op, rewriter);
    }
    precomputedDirs = localDirs;
  }
  if (!hasAction &&
      canSkipProjection(operandsParams.shardings, resultsParams.shardings,
                        shardingRule, hasForward, hasBackward)) {
    return noFactorUpdate(op, rewriter);
  }

  std::optional<NotifyOpModifiedCallback> notifyOpModified = std::nullopt;
  if (rewriter) {
    notifyOpModified = [op, rewriter](Operation* modifiedOp) {
      // We don't want to add `op` itself back to the worklist since we have
      // just propagated through it, i.e., applying this method again on the
      // same op, without additional sharding changes, wouldn't do anything
      // other than redundant work.
      if (modifiedOp != op) {
        rewriter->modifyOpInPlace(modifiedOp, []() {});
      }
    };
  }

  ShardingProjection shardingProjection = ShardingProjection::build(
      operandsParams.shardings, resultsParams.shardings, shardingRule, mesh);
  bool anyUpdated = false;
  auto updateShardings = [&]() {
    auto [updateOperand, updateResult] =
        factorPropagation.propagateFactorShardings(
            shardingProjection,
            [precomputedDirs](int64_t i) { return precomputedDirs[i]; },
            shardingRule.getFactorSizes(), mesh, conservativePropagation, op);
    PropagationSharedParams params{shardingGroupMap, meshName, mesh,
                                   notifyOpModified};

    updateTensorShardings(operandsParams, resultsParams, symbolTable, userMap,
                          shardingRule, shardingProjection, updateOperand,
                          updateResult, params);

    anyUpdated = updateOperand.any() || updateResult.any();
  };

  if (hasAction) {
    context->executeAction<SourceShardingAction>(
        updateShardings,
        /*IRUnits=*/{op}, op, operandsParams.tensors, resultsParams.tensors,
        mesh, shardingRule, shardingProjection, anyUpdated);
  } else {
    updateShardings();
  }

  if (rewriter && !anyUpdated) return noFactorUpdate(op, rewriter);
  return success(anyUpdated);
}

// Same as the overload above, except the operand and result shardings are
// extracted using `getSharding` and set using `setSharding`.
LogicalResult propagateTensorShardings(
    ValueRange operands, ValueRange results, const SymbolUserMap& userMap,
    OpShardingRuleAttr shardingRule, Operation* op,
    const SymbolTable& symbolTable, PatternRewriter& rewriter,
    DirectionAlongFactorRef directionAlongFactor,
    const FactorPropagation& factorPropagation,
    const ShardingGroupMap& shardingGroupMap,
    bool conservativePropagation = false) {
  SmallVector<PropagationDirection, 8> dirs;
  bool hasForward = false, hasBackward = false;
  if (!op->getContext()->hasActionHandler() &&
      !fillDirs(shardingRule, directionAlongFactor, dirs, hasForward,
                hasBackward)) {
    return noFactorUpdate(op, &rewriter);
  }
  SmallVector<TensorShardingAttr> operandsShardings = getShardings(operands);
  SmallVector<TensorShardingAttr> resultsShardings = getShardings(results);
  PropagationTensorParams operandsParams = PropagationTensorParams(
      /*tensors=*/operands,
      /*shardings=*/operandsShardings,
      /*setShardingCallback=*/[&](TensorShardingAttr sharding, int64_t index) {
        setSharding(operands[index], sharding);
      });
  PropagationTensorParams resultsParams = PropagationTensorParams(
      /*tensors=*/results,
      /*shardings=*/resultsShardings,
      /*setShardingCallback=*/[&](TensorShardingAttr sharding, int64_t index) {
        setSharding(results[index], sharding);
      });

  return propagateTensorShardings(
      operandsParams, resultsParams, userMap, shardingRule,
      directionAlongFactor, factorPropagation, conservativePropagation, op,
      symbolTable, &rewriter, shardingGroupMap, dirs, hasForward, hasBackward);
}

// Propagates the shardings between the operands of the `funcOp`'s terminator
// and the `funcOp`'s result type attrs.
void propagateFuncResults(FuncOp funcOp, const SymbolUserMap& userMap,
                          const SymbolTable& symbolTable,
                          const FactorPropagation& factorPropagation,
                          const ShardingGroupMap& shardingGroupMap) {
  for (OpOperand& returnOperand : getBodyTerminatorOpOperands(funcOp)) {
    Value returnValue = returnOperand.get();
    auto tensorType = dynCastStaticShapedType(returnValue.getType());
    if (!tensorType) {
      // Skip non-static-shaped tensors, e.g., tokens.
      continue;
    }
    int64_t resNum = returnOperand.getOperandNumber();
    // NOTE: we void the returned `LogicalResult` since function updates aren't
    // done through a rewriter, can ignore whether operands/results were
    // updated.
    // The operand/result function arguments are used to:
    // - invoke the rewriter (if specified) that a value was updated. But
    //   a rewriter isn't used here.
    // - log warnings on the defining op. In this case it would either be on
    //   the defining op of `returnValue` or `funcOp` if it's a function
    //   argument. Here it will be okay to log the warning on the defining
    //   op of `returnValue`.
    // As such, we pass `returnValue` as both the operand and result.
    TensorShardingAttr operandShardingRef = getSharding(returnValue);
    TensorShardingAttr resultsShardingRef =
        getFuncResultSharding(funcOp, resNum);
    PropagationTensorParams operandsParams = PropagationTensorParams(
        /*tensors=*/returnValue,
        /*shardings=*/operandShardingRef,
        /*setShardingCallback=*/[&](TensorShardingAttr sharding, int64_t) {
          setSharding(returnValue, sharding);
        });
    PropagationTensorParams resultsParams = PropagationTensorParams(
        /*tensors=*/returnValue,
        /*shardings=*/resultsShardingRef,
        /*setShardingCallback=*/
        [&](TensorShardingAttr sharding, int64_t) {
          setFuncResultSharding(funcOp, resNum, sharding);
        },
        /*isFuncResult=*/true);

    (void)propagateTensorShardings(
        operandsParams, resultsParams, userMap,
        // Treat the sharding data flow b/w the `funcOp` terminator and func
        // result attrs as an identity op. Create an equivalent sharding rule.
        createIdentityShardingRule(tensorType),
        [](int64_t) { return PropagationDirection::BOTH; }, factorPropagation,
        /*conservativePropagation=*/false, funcOp, symbolTable,
        /*rewriter=*/nullptr, shardingGroupMap);
  }
}

// Overload of `propagateFuncResults` to propagate operand/result shardings of
// every `FuncOp` in `moduleOp`.
void propagateFuncResults(ModuleOp moduleOp, const SymbolUserMap& userMap,
                          const SymbolTable& symbolTable,
                          const FactorPropagation& factorPropagation,
                          const ShardingGroupMap& shardingGroupMap) {
  propagateFuncResults(
      getMainFuncOrDie(moduleOp, symbolTable, /*useSingleFunc=*/true), userMap,
      symbolTable, factorPropagation, shardingGroupMap);
}

// Propagates the sharding of an operation (between operands and results) that
// has a registered or custom `OpShardingRuleAttr`.
class PropagateRegisteredOp : public RewritePattern {
 public:
  explicit PropagateRegisteredOp(
      MLIRContext* context, const SymbolTable& symbolTable,
      const SymbolUserMap& userMap,
      GetDirectionToPropagateFn getDirectionToPropagate,
      const FactorPropagation& factorPropagation, bool conservativePropagation,
      bool shardyGeneratesDeviceCode, const ShardingGroupMap& shardingGroupMap)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, context),
        symbolTable(symbolTable),
        userMap(userMap),
        getDirectionToPropagate(getDirectionToPropagate),
        factorPropagation(factorPropagation),
        conservativePropagation(conservativePropagation),
        shardyGeneratesDeviceCode(shardyGeneratesDeviceCode),
        shardingGroupMap(shardingGroupMap) {}

  LogicalResult matchAndRewrite(Operation* op,
                                PatternRewriter& rewriter) const override {
    OpShardingRuleAttr shardingRule = getOrCreateShardingRule(
        op, conservativePropagation, /*setShardingRuleOnOp=*/true,
        shardyGeneratesDeviceCode);
    if (!shardingRule) {
      // Rule doesn't exist for ops that aren't known/registered.
      return rewriter.notifyMatchFailure(op, [](Diagnostic& diag) {
        diag << "op doesn't have a registered sharding rule";
      });
    }

    return propagateTensorShardings(
        op->getOperands(), op->getResults(), userMap, shardingRule, op,
        symbolTable, rewriter,
        [&](int64_t factor) { return getDirectionToPropagate(op, factor); },
        factorPropagation, shardingGroupMap, conservativePropagation);
  }

 private:
  const SymbolTable& symbolTable;
  const SymbolUserMap& userMap;
  GetDirectionToPropagateFn getDirectionToPropagate;
  const FactorPropagation& factorPropagation;
  bool conservativePropagation;
  bool shardyGeneratesDeviceCode;
  const ShardingGroupMap& shardingGroupMap;
};

// Propagates shardings between the sources and targets of an
// `sdy.data_flow_edge`.
//
// The `sdy.data_flow_edge` holds the updateable sharding of all targets.
class PropagateDataFlowEdgeOp : public OpRewritePattern<DataFlowEdgeOp> {
 public:
  explicit PropagateDataFlowEdgeOp(
      MLIRContext* context, const SymbolTable& symbolTable,
      const SymbolUserMap& userMap,
      GetDirectionToPropagateFn getDirectionToPropagate,
      const FactorPropagation& factorPropagation,
      const ShardingGroupMap& shardingGroupMap)
      : OpRewritePattern<DataFlowEdgeOp>(context),
        symbolTable(symbolTable),
        userMap(userMap),
        getDirectionToPropagate(getDirectionToPropagate),
        factorPropagation(factorPropagation),
        shardingGroupMap(shardingGroupMap) {}

  LogicalResult matchAndRewrite(DataFlowEdgeOp dataFlowEdgeOp,
                                PatternRewriter& rewriter) const override {
    // Skip non-shaped types (e.g., tokens), as we cannot create a sharding
    // rule for them.
    auto shapedType = dynCastStaticShapedType(dataFlowEdgeOp.getType());
    if (!shapedType) {
      return rewriter.notifyMatchFailure(dataFlowEdgeOp, [](Diagnostic& diag) {
        diag << "non-shaped type (e.g., token)";
      });
    }

    SmallVector<Value> sources = dataFlowEdgeOp.getSources();
    SmallVector<TensorShardingAttr> operandShardingRef = getShardings(sources);
    PropagationTensorParams operandsParams = PropagationTensorParams(
        /*tensors=*/sources,
        /*shardings=*/operandShardingRef,
        /*setShardingCallback=*/
        [&sources](TensorShardingAttr sharding, int64_t index) {
          setSharding(sources[index], sharding);
        });

    Value result = dataFlowEdgeOp.getResult();
    // The sharding of `result` is the sharding of all targets.
    TensorShardingAttr resultsShardingRef =
        dataFlowEdgeOp.transformTargetSharding(
            dataFlowEdgeOp.getShardingAttr(),
            DataFlowShardingTransformType::kBeforeEdgePropagation);
    PropagationTensorParams resultsParams = PropagationTensorParams(
        /*tensors=*/result,
        /*shardings=*/resultsShardingRef,
        /*setShardingCallback=*/
        [&dataFlowEdgeOp](TensorShardingAttr sharding, int64_t) {
          dataFlowEdgeOp.setShardingAttr(dataFlowEdgeOp.transformTargetSharding(
              sharding, DataFlowShardingTransformType::kAfterEdgePropagation));
        });

    auto directionAlongFactor = [&](int64_t factorIndex) {
      return getDirectionToPropagate(dataFlowEdgeOp, factorIndex);
    };
    return propagateTensorShardings(
        operandsParams, resultsParams, userMap,
        createIdentityShardingRule(shapedType, sources.size()),
        directionAlongFactor, factorPropagation,
        /*conservativePropagation=*/false, dataFlowEdgeOp, symbolTable,
        &rewriter, shardingGroupMap);
  }

 private:
  const SymbolTable& symbolTable;
  const SymbolUserMap& userMap;
  GetDirectionToPropagateFn getDirectionToPropagate;
  const FactorPropagation& factorPropagation;
  const ShardingGroupMap& shardingGroupMap;
};

// Propagates shardings between:
// 1. The func arguments and values on the corresponding callers.
// 2. The call results and their users.
//
// Operates through `sdy.func_data_flow_edge`s.
// Assumes a flat call graph.
class PropagateFuncDataFlowEdgeOp
    : public OpRewritePattern<FuncDataFlowEdgeOp> {
 public:
  explicit PropagateFuncDataFlowEdgeOp(
      MLIRContext* context, const SymbolTable& symbolTable,
      const SymbolUserMap& userMap,
      GetDirectionToPropagateFn getDirectionToPropagate,
      const FactorPropagation& factorPropagation,
      const ShardingGroupMap& shardingGroupMap)
      : OpRewritePattern<FuncDataFlowEdgeOp>(context),
        symbolTable(symbolTable),
        userMap(userMap),
        getDirectionToPropagate(getDirectionToPropagate),
        factorPropagation(factorPropagation),
        shardingGroupMap(shardingGroupMap) {}

  LogicalResult matchAndRewrite(FuncDataFlowEdgeOp funcEdgeOp,
                                PatternRewriter& rewriter) const override {
    // Skip non-shaped types (e.g., tokens), as we cannot create a sharding
    // rule for them.
    auto shapedType = dynCastStaticShapedType(funcEdgeOp.getType());
    if (!shapedType) {
      return rewriter.notifyMatchFailure(funcEdgeOp, [](Diagnostic& diag) {
        diag << "non-shaped type (e.g., token)";
      });
    }

    SmallVector<Value> sources;
    Value operand = funcEdgeOp.getOperand();
    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      FuncOp funcOp = funcEdgeOp->getParentOfType<func::FuncOp>();
      forEachFuncCaller(funcOp, userMap, [&](CallOp callOp) {
        sources.push_back(callOp.getOperand(blockArg.getArgNumber()));
      });
      // The sources can be empty if a func is never called, such as called
      // computations on custom calls.
      if (sources.empty()) {
        return success();
      }
    } else {
      OpResult callOpResult = cast<OpResult>(funcEdgeOp.getOperand());
      CallOp callOp = callOpResult.getDefiningOp<CallOp>();
      FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
      SDY_CHECK(!funcOp.isExternal());
      if (func::ReturnOp returnOp = dyn_cast<func::ReturnOp>(
              funcOp.getBody().front().getTerminator())) {
        sources.push_back(returnOp.getOperand(callOpResult.getResultNumber()));
      }
    }

    SmallVector<TensorShardingAttr> operandShardingRef = getShardings(sources);
    PropagationTensorParams operandsParams = PropagationTensorParams(
        /*tensors=*/sources,
        /*shardings=*/operandShardingRef,
        /*setShardingCallback=*/
        [&sources](TensorShardingAttr sharding, int64_t index) {
          setSharding(sources[index], sharding);
        });

    Value result = funcEdgeOp.getResult();
    // The sharding of `result` is the sharding of all targets.
    TensorShardingAttr resultsShardingRef = getSharding(funcEdgeOp);
    PropagationTensorParams resultsParams = PropagationTensorParams(
        /*tensors=*/result,
        /*shardings=*/resultsShardingRef,
        /*setShardingCallback=*/
        [&result](TensorShardingAttr sharding, int64_t) {
          setSharding(result, sharding);
        });

    auto directionAlongFactor = [&](int64_t factorIndex) {
      return getDirectionToPropagate(funcEdgeOp, factorIndex);
    };
    return propagateTensorShardings(
        operandsParams, resultsParams, userMap,
        createIdentityShardingRule(funcEdgeOp.getType(), sources.size()),
        directionAlongFactor, factorPropagation,
        /*conservativePropagation=*/false, funcEdgeOp, symbolTable, &rewriter,
        shardingGroupMap);
  }

 private:
  const SymbolTable& symbolTable;
  const SymbolUserMap& userMap;
  GetDirectionToPropagateFn getDirectionToPropagate;
  const FactorPropagation& factorPropagation;
  const ShardingGroupMap& shardingGroupMap;
};

// Propagates through a `PropagationBarrierOp` accounting for the direction in
// which it blocks propagation.
class PropagatePropagationBarrier
    : public OpRewritePattern<PropagationBarrierOp> {
 public:
  explicit PropagatePropagationBarrier(
      MLIRContext* context, const SymbolTable& symbolTable,
      const SymbolUserMap& userMap, const FactorPropagation& factorPropagation,
      const ShardingGroupMap& shardingGroupMap)
      : OpRewritePattern<PropagationBarrierOp>(context),
        symbolTable(symbolTable),
        userMap(userMap),
        factorPropagation(factorPropagation),
        shardingGroupMap(shardingGroupMap) {}

  LogicalResult matchAndRewrite(PropagationBarrierOp propagationBarrierOp,
                                PatternRewriter& rewriter) const override {
    return propagateTensorShardings(
        propagationBarrierOp.getInput(), propagationBarrierOp.getResult(),
        userMap,
        createIdentityShardingRule(
            cast<RankedTensorType>(propagationBarrierOp.getType())),
        propagationBarrierOp, symbolTable, rewriter,
        [&](int64_t) { return propagationBarrierOp.getAllowedDirection(); },
        factorPropagation, shardingGroupMap);
  }

 private:
  const SymbolTable& symbolTable;
  const SymbolUserMap& userMap;
  const FactorPropagation& factorPropagation;
  const ShardingGroupMap& shardingGroupMap;
};

// The basic propagation pass that uses the default implementation of
// `BasicPropagationPassImpl`.
struct BasicPropagationPass
    : public impl::BasicPropagationPassBase<BasicPropagationPass> {
  using BasicPropagationPassBase::BasicPropagationPassBase;

  explicit BasicPropagationPass(const PropagationOptions& options) {
    setPropagationOptions(options);
  }
};

// Verifies that all shapes are static and there aren't any tuple types.
bool allValidShapes(ModuleOp moduleOp) {
  return !moduleOp
              .walk([](Operation* op) {
                for (Type type : op->getResultTypes()) {
                  if (auto tensorType = dyn_cast<ShapedType>(type);
                      tensorType && !tensorType.hasStaticShape()) {
                    op->emitError(
                        "Shardy propagation only supports ranked tensors with "
                        "a static shape. type: ")
                        << tensorType;
                    return WalkResult::interrupt();
                  }
                  if (auto tupleType = dyn_cast<TupleType>(type)) {
                    op->emitError("Shardy propagation doesn't support tuples: ")
                        << tupleType
                        << ". Please flatten or canonicalize tuples before "
                           "running Shardy propagation.";
                    return WalkResult::interrupt();
                  }
                }
                return WalkResult::advance();
              })
              .wasInterrupted();
}

}  // namespace

PropagationDirection propagateAny(Operation*, int64_t) {
  return PropagationDirection::BOTH;
}

LogicalResult BasicPropagationPassImpl::propagate(
    ModuleOp moduleOp, const SymbolTable& symbolTable,
    const SymbolUserMap& userMap, const ShardingGroupMap& shardingGroupMap,
    const FactorPropagation& factorPropagation,
    GetDirectionToPropagateFn getDirectionToPropagate) {
  // Pushes any shardings that exist on the `funcOp` result type attrs to the
  // corresponding values returned in the terminator of the body of `funcOp`,
  // for the main function.
  propagateFuncResults(moduleOp, userMap, symbolTable, factorPropagation,
                       shardingGroupMap);
  MLIRContext* context = moduleOp.getContext();

  RewritePatternSet patterns(context);
  patterns.add<PropagatePropagationBarrier>(
      context, symbolTable, userMap, factorPropagation, shardingGroupMap);
  patterns.add<PropagateDataFlowEdgeOp>(context, symbolTable, userMap,
                                        getDirectionToPropagate,
                                        factorPropagation, shardingGroupMap);
  patterns.add<PropagateFuncDataFlowEdgeOp>(
      context, symbolTable, userMap, getDirectionToPropagate, factorPropagation,
      shardingGroupMap);
  patterns.add<PropagateRegisteredOp>(
      context, symbolTable, userMap, getDirectionToPropagate, factorPropagation,
      conservativePropagation, shardyGeneratesDeviceCode, shardingGroupMap);
  // We only need a single iteration (and another to confirm convergence), since
  // we make sure ops whose sharding changes are added back to the worklist.
  // Only issue a warning if failed to converge in debug builds, otherwise we
  // set the max iterations to 1, to avoid the redundant iteration to check
  // convergence.
  GreedyRewriteConfig config;
  config.setUseTopDownTraversal(true)
      .setRegionSimplificationLevel(mlir::GreedySimplifyRegionLevel::Disabled)
      .enableFolding(false)
      .enableConstantCSE(false)
      .setMaxIterations(1);
#ifndef NDEBUG
  config.setMaxIterations(2);
#endif
  if (failed(applyPatternsGreedily(moduleOp, std::move(patterns), config)) &&
      config.getMaxIterations() > 1) {
    // We should always converge in 2 iterations, otherwise something is wrong.
    emitWarning(moduleOp->getLoc(), "Failed to converge after ")
        << config.getMaxIterations() << " iterations, this shouldn't happen. "
        << "please contact the Shardy team.";
  }

  // Pushes any shardings from the values returned in the terminator of the body
  // of `funcOp` to the corresponding `funcOp` result type attrs, for the main
  // function.
  propagateFuncResults(moduleOp, userMap, symbolTable, factorPropagation,
                       shardingGroupMap);
  return success();
}

LogicalResult BasicPropagationPassImpl::propagate(
    ModuleOp moduleOp, const SymbolTable& symbolTable,
    const SymbolUserMap& userMap, const ShardingGroupMap& shardingGroupMap,
    GetDirectionToPropagateFn getDirectionToPropagate) {
  return propagate(moduleOp, symbolTable, userMap, shardingGroupMap,
                   basicFactorPropagation, getDirectionToPropagate);
}

void BasicPropagationPassImpl::runOnOperation() {
  ModuleOp moduleOp = getOperation();

  // Prepare debugging handler for sharding origins and edge sources.
  ShardingDebugMappings mappings(debugShardingOrigins,
                                 debugPropagationEdgeSharding);
  SourceShardingHandler handler(&mappings);
  handler.prepareHandler(moduleOp);

  if (!allValidShapes(moduleOp)) {
    return signalPassFailure();
  }

  // Build sharding group mappings to link values to other members within their
  // group. These maps are passed through the propagation methods so that
  // `updateTensorShardings` can enforce the sharding group constraints.
  ShardingGroupMap shardingGroupMap(moduleOp);
  shardingGroupMap.syncGroupMemberShardings(moduleOp);
  // Index `func.call` users directly; pass an empty `SymbolUserMap` to preserve
  // protected `propagate` signatures for external subclasses.
  SymbolTableCollection tables;
  const SymbolTable& symbolTable = tables.getSymbolTable(moduleOp);
  OwningOpRef<ModuleOp> empty =
      ModuleOp::create(UnknownLoc::get(moduleOp.getContext()));
  SymbolUserMap placeholder(tables, *empty);
  ActiveRunState state{&placeholder, &symbolTable, {}, {}, {}};
  collectFuncCallers(moduleOp, tables, state.funcCallers);
  ActiveRunState* prev = std::exchange(activeRunState, &state);
  llvm::scope_exit guard([prev] { activeRunState = prev; });
  if (failed(propagate(moduleOp, symbolTable, placeholder, shardingGroupMap))) {
    signalPassFailure();
    return;
  }
  if (!keepShardingRules) {
    removeShardingRules(moduleOp);
  }

  handler.saveOnModule(moduleOp);
}

void BasicPropagationPassImpl::setPropagationOptions(
    const PropagationOptions& options) {
  keepShardingRules = options.keepShardingRules;
  dumpDirectory = options.dumpDirectory.str();
  conservativePropagation = options.conservativePropagation;
  debugShardingOrigins = options.debugShardingOrigins;
  debugPropagationEdgeSharding = options.debugPropagationEdgeSharding;
  shardyGeneratesDeviceCode = sdy::shardyGeneratesDeviceCode(options);
}

std::unique_ptr<Pass> createBasicPropagationPass(
    const PropagationOptions& options) {
  return std::make_unique<BasicPropagationPass>(options);
}

}  // namespace sdy
}  // namespace mlir
