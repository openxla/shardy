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
#include <cstdint>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/import/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/propagation/utils.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_PROPAGATESHARDINGTOFUNCDATAFLOWEDGESPASS
#include "shardy/dialect/sdy/transforms/import/passes.h.inc"

namespace {

using func::CallOp;
using func::FuncOp;
using func::ReturnOp;

// Returns true if `value` (or the outer value forwarded by `getShardableValue`)
// is a non-entry `BlockArgument` of a `FunctionOpInterface`. `getSharding`
// assumes entry-block argument indices and does not guard `isEntryBlock()`.
bool isNonEntryFuncBlockArg(Value value) {
  auto blockArg = dyn_cast_or_null<BlockArgument>(getShardableValue(value));
  return blockArg &&
         isa_and_nonnull<FunctionOpInterface>(
             blockArg.getOwner()->getParentOp()) &&
         !blockArg.getOwner()->isEntryBlock();
}

// Returns true if `sharding` references any axis overlapping the manual axes
// of an enclosing `ManualComputationOp` (which `verifyTensorShardingAttr`
// forbids) or `sdy.func_manual_axes` on the enclosing `FuncOp`.
bool overlapsParentManualAxes(Operation* op, TensorShardingAttr sharding) {
  auto overlapsAny = [&](auto manualAxes) {
    return !manualAxes.empty() && sharding.anyOfAxisRef([&](AxisRefAttr axis) {
      return llvm::any_of(manualAxes, [&](AxisRefAttr manualAxis) {
        return axis.overlaps(manualAxis);
      });
    });
  };
  if (auto funcOp = op->getParentOfType<FuncOp>()) {
    if (auto funcManualAxes =
            funcOp->getAttrOfType<ManualAxesAttr>(kFuncManualAxes);
        funcManualAxes && overlapsAny(funcManualAxes.getValue())) {
      return true;
    }
  }
  for (auto parent = op->getParentOfType<ManualComputationOp>(); parent;
       parent = parent->getParentOfType<ManualComputationOp>()) {
    if (overlapsAny(parent.getManualAxes())) {
      return true;
    }
  }
  return false;
}

// Returns `value`'s sharding if it is a non-placeholder, non-single-device
// sharding without unreduced axes, or null otherwise.
TensorShardingAttr getPropagatableSharding(Value value,
                                           const SymbolTable& symbolTable) {
  if (isNonEntryFuncBlockArg(value)) {
    return nullptr;
  }
  TensorShardingAttr sharding = getNonPlaceholderSharding(value);
  if (!sharding || !sharding.getUnreducedAxes().empty() ||
      isSingleDeviceSharding(sharding, symbolTable)) {
    return nullptr;
  }
  return sharding;
}

// Collects `FuncDataFlowEdgeOp`s in direct top-level `FuncOp`s whose operand
// and edge result are both unsharded or placeholder-annotated (single-device
// shardings on multi-result calls are pruned separately using `SymbolTable`).
SmallVector<FuncDataFlowEdgeOp> collectCandidateEdges(ModuleOp moduleOp) {
  SmallVector<FuncDataFlowEdgeOp> candidateEdges;
  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    funcOp.walk([&](FuncDataFlowEdgeOp edgeOp) {
      Value operand = edgeOp.getOperand();
      if (isNonEntryFuncBlockArg(operand) ||
          hasNonPlaceholderSharding(operand)) {
        return;
      }
      // `AddFuncDataFlowEdgesPass` copies a multi-result `func.call`
      // placeholder (including rank-0 `<@mesh, []>`) onto the single-result
      // `FuncDataFlowEdgeOp`, where `getNonPlaceholderSharding(edgeOp)` treats
      // rank-0 shardings as non-placeholders. Treat that copied placeholder as
      // unsharded (single-device shardings are pruned below using
      // `symbolTable`).
      TensorShardingAttr edgeSharding = getNonPlaceholderSharding(edgeOp);
      if (!edgeSharding ||
          (isa<OpResult>(operand) && edgeSharding == getSharding(operand))) {
        candidateEdges.push_back(edgeOp);
      }
    });
  }
  return candidateEdges;
}

// Filters out single-device shardings on multi-result `func.call` operands:
// single-device shardings always have rank 0 regardless of tensor rank, so
// `hasNonPlaceholderSharding` treats them as rank-0 placeholders on
// multi-result ops, yet they are explicit and must not be overwritten.
void filterSingleDeviceOperandEdges(
    const SmallVector<FuncDataFlowEdgeOp>& candidateEdges,
    const SymbolTable& symbolTable,
    SmallVector<FuncDataFlowEdgeOp>& unshardedEdges,
    llvm::SmallDenseSet<Value>& unshardedEdgeValues) {
  unshardedEdges.reserve(candidateEdges.size());
  for (FuncDataFlowEdgeOp edgeOp : candidateEdges) {
    if (isSingleDeviceSharding(getSharding(edgeOp.getOperand()), symbolTable)) {
      continue;
    }
    unshardedEdges.push_back(edgeOp);
    unshardedEdgeValues.insert(edgeOp.getResult());
  }
}

// Tracks incremental resolution of a non-main function entry-block argument
// `FuncDataFlowEdgeOp` across all direct `func.call` sites of its parent func.
struct ArgEdgeState {
  FuncDataFlowEdgeOp edgeOp;
  TensorShardingAttr commonSharding;
  int64_t pendingOperands = 0;
  bool poisoned = false;
};

struct BoundaryPropagationState {
  SmallVector<ArgEdgeState> argStates;
  llvm::SmallDenseMap<Value, SmallVector<size_t>> argDependents;
  llvm::SmallDenseMap<Value, SmallVector<FuncDataFlowEdgeOp>> returnDependents;
  SmallVector<std::pair<FuncDataFlowEdgeOp, TensorShardingAttr>> worklist;

  void resolveEdge(FuncDataFlowEdgeOp edgeOp, TensorShardingAttr sharding) {
    if (overlapsParentManualAxes(edgeOp, sharding) ||
        llvm::any_of(edgeOp.getResult().getUsers(), [](Operation* user) {
          return isa<CollectiveOpInterface>(user);
        })) {
      return;
    }
    setShardings(edgeOp, {sharding});
    worklist.emplace_back(edgeOp, sharding);
  }
};

// Builds dependency edges in a single linear pass over `unshardedEdges`,
// dropping permanently unpropagatable edges up front and seeding
// `state.worklist` with immediately ready edges.
void buildPropagationDependencies(
    SymbolTableCollection& symbolTableCollection,
    const SymbolTable& symbolTable, const SymbolUserMap& userMap,
    FuncOp mainFuncOp, const SmallVector<FuncDataFlowEdgeOp>& unshardedEdges,
    const llvm::SmallDenseSet<Value>& unshardedEdgeValues,
    BoundaryPropagationState& state) {
  // Cache whether every symbol user of `funcOp` is visible (guarding against
  // opaque/unregistered region ops; top-level public `FuncOp`s remain eligible,
  // matching `AddFuncDataFlowEdgesPass` and `PropagateFuncDataFlowEdgeOp`) and
  // is a direct `func.call` to `funcOp` (with at least one user).
  llvm::SmallDenseMap<Operation*, bool> hasOnlyDirectCallUsers;
  auto checkOnlyDirectCallUsers = [&](FuncOp funcOp) -> bool {
    auto [it, inserted] = hasOnlyDirectCallUsers.try_emplace(funcOp, false);
    if (!inserted) {
      return it->second;
    }
    if (!userMap.areAllUsesVisible(funcOp) ||
        userMap.getUsers(funcOp).empty()) {
      return false;
    }
    for (Operation* user : userMap.getUsers(funcOp)) {
      auto callOp = dyn_cast<CallOp>(user);
      if (!callOp || symbolTableCollection.lookupNearestSymbolFrom<FuncOp>(
                         callOp, callOp.getCalleeAttr()) != funcOp) {
        return false;
      }
    }
    it->second = true;
    return true;
  };

  for (FuncDataFlowEdgeOp edgeOp : unshardedEdges) {
    Value operand = edgeOp.getOperand();
    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      auto funcOp =
          dyn_cast_or_null<FuncOp>(blockArg.getOwner()->getParentOp());
      if (!funcOp || funcOp == mainFuncOp ||
          !blockArg.getOwner()->isEntryBlock() ||
          !checkOnlyDirectCallUsers(funcOp)) {
        continue;
      }
      int64_t argNum = blockArg.getArgNumber();
      TensorShardingAttr commonSharding;
      SmallVector<Value> pendingSources;
      bool valid = true;
      for (Operation* user : userMap.getUsers(funcOp)) {
        Value callOperand = cast<CallOp>(user).getOperand(argNum);
        if (unshardedEdgeValues.contains(callOperand)) {
          pendingSources.push_back(callOperand);
        } else if (TensorShardingAttr sharding =
                       getPropagatableSharding(callOperand, symbolTable)) {
          if (!commonSharding) {
            commonSharding = sharding;
          } else if (commonSharding != sharding) {
            valid = false;
            break;
          }
        } else {
          valid = false;
          break;
        }
      }
      if (!valid) {
        continue;
      }
      if (pendingSources.empty()) {
        state.resolveEdge(edgeOp, commonSharding);
      } else {
        size_t stateIdx = state.argStates.size();
        state.argStates.push_back(ArgEdgeState{
            edgeOp, commonSharding, static_cast<int64_t>(pendingSources.size()),
            /*poisoned=*/false});
        for (Value src : pendingSources) {
          state.argDependents[src].push_back(stateIdx);
        }
      }
    } else if (auto callOp = operand.getDefiningOp<CallOp>()) {
      auto callee = symbolTableCollection.lookupNearestSymbolFrom<FuncOp>(
          callOp, callOp.getCalleeAttr());
      if (!callee || callee.isExternal() || !callee.getBody().hasOneBlock()) {
        continue;
      }
      int64_t resNum = cast<OpResult>(operand).getResultNumber();
      if (isNonPlaceholderSharding(getFuncResultSharding(callee, resNum))) {
        continue;
      }
      auto returnOp =
          dyn_cast_or_null<ReturnOp>(callee.getBody().front().getTerminator());
      if (!returnOp) {
        continue;
      }
      Value retVal = returnOp.getOperand(resNum);
      if (unshardedEdgeValues.contains(retVal)) {
        state.returnDependents[retVal].push_back(edgeOp);
      } else if (TensorShardingAttr sharding =
                     getPropagatableSharding(retVal, symbolTable)) {
        state.resolveEdge(edgeOp, sharding);
      }
    }
  }
}

// Drains `state.worklist`: each resolved edge notifies only its direct
// dependent edges, visiting every call/return operand at most once.
void drainWorklist(BoundaryPropagationState& state) {
  while (!state.worklist.empty()) {
    auto [resolvedEdge, sharding] = state.worklist.pop_back_val();
    Value resolvedVal = resolvedEdge.getResult();
    if (auto it = state.returnDependents.find(resolvedVal);
        it != state.returnDependents.end()) {
      for (FuncDataFlowEdgeOp depEdge : it->second) {
        state.resolveEdge(depEdge, sharding);
      }
    }
    if (auto it = state.argDependents.find(resolvedVal);
        it != state.argDependents.end()) {
      for (size_t stateIdx : it->second) {
        ArgEdgeState& argState = state.argStates[stateIdx];
        if (argState.poisoned) {
          continue;
        }
        if (!argState.commonSharding) {
          argState.commonSharding = sharding;
        } else if (argState.commonSharding != sharding) {
          argState.poisoned = true;
          continue;
        }
        if (--argState.pendingOperands == 0) {
          state.resolveEdge(argState.edgeOp, argState.commonSharding);
        }
      }
    }
  }
}

struct PropagateShardingToFuncDataFlowEdgesPass
    : public impl::PropagateShardingToFuncDataFlowEdgesPassBase<
          PropagateShardingToFuncDataFlowEdgesPass> {
  using PropagateShardingToFuncDataFlowEdgesPassBase::
      PropagateShardingToFuncDataFlowEdgesPassBase;

 protected:
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    SmallVector<FuncDataFlowEdgeOp> candidateEdges =
        collectCandidateEdges(moduleOp);
    if (candidateEdges.empty()) {
      return;
    }

    SymbolTableCollection symbolTableCollection;
    const SymbolTable& symbolTable =
        symbolTableCollection.getSymbolTable(moduleOp);

    SmallVector<FuncDataFlowEdgeOp> unshardedEdges;
    llvm::SmallDenseSet<Value> unshardedEdgeValues;
    filterSingleDeviceOperandEdges(candidateEdges, symbolTable, unshardedEdges,
                                   unshardedEdgeValues);
    if (unshardedEdges.empty()) {
      return;
    }

    SymbolUserMap userMap(symbolTableCollection, moduleOp);
    auto funcOps = moduleOp.getOps<FuncOp>();
    FuncOp mainFuncOp = llvm::hasSingleElement(funcOps)
                            ? *funcOps.begin()
                            : symbolTable.lookup<FuncOp>(kMainFuncName);

    BoundaryPropagationState state;
    buildPropagationDependencies(symbolTableCollection, symbolTable, userMap,
                                 mainFuncOp, unshardedEdges,
                                 unshardedEdgeValues, state);
    drainWorklist(state);
  }
};

}  // namespace

}  // namespace sdy
}  // namespace mlir
