/* Copyright 2026 The OpenXLA Authors.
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
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_UNFLATTENCALLGRAPHPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {

using func::CallOp;
using func::FuncOp;

constexpr int kCycleLevel = -1;

using ComputationKey =
    std::tuple<StringAttr /*name*/, ManualAxesAttr /*manualAxes*/,
               TensorShardingPerValueAttr /*inShardings*/,
               TensorShardingPerValueAttr /*outShardings*/
               >;

TensorShardingPerValueAttr maybeGetFuncArgShardings(
    FuncOp funcOp, const SymbolTable& symbolTable, bool ignoreShardings) {
  if (ignoreShardings) {
    return TensorShardingPerValueAttr();
  }
  return getFuncArgShardings(funcOp, symbolTable);
}

TensorShardingPerValueAttr maybeGetFuncResultShardings(
    FuncOp funcOp, const SymbolTable& symbolTable, bool ignoreShardings) {
  if (ignoreShardings) {
    return TensorShardingPerValueAttr();
  }
  return getFuncResultShardings(funcOp, symbolTable);
}

ManualAxesAttr getManualAxesAttr(FuncOp funcOp) {
  return funcOp->getAttrOfType<ManualAxesAttr>(kFuncManualAxes);
}

ComputationKey getComputationKey(FuncOp funcOp, const SymbolTable& symbolTable,
                                 bool ignoreShardings = false) {
  return {getOriginalFuncName(funcOp), getManualAxesAttr(funcOp),
          maybeGetFuncArgShardings(funcOp, symbolTable, ignoreShardings),
          maybeGetFuncResultShardings(funcOp, symbolTable, ignoreShardings)};
}

bool isPropagationDebugAttr(StringRef attrName) {
  static constexpr std::array<StringRef, 7> kPropagationDebugAttrs = {
      kPropagationEdgesAttr,        kBlockArgPropagationEdgesAttr,
      kResultPropagationEdgesAttr,  kShardingOriginsAttr,
      kBlockArgShardingOriginsAttr, kResultShardingOriginsAttr,
      kShardingOriginNameAttr};
  return llvm::is_contained(kPropagationDebugAttrs, attrName);
}

// Compares discardable attributes on `lhs` and `rhs`, ignoring propagation
// debug metadata so debug dumping does not alter call-graph deduplication.
// Relies on MLIR's `DictionaryAttr` storing entries canonically sorted by name.
bool haveEquivalentDiscardableAttrs(Operation* lhs, Operation* rhs) {
  DictionaryAttr lhsAttrs = lhs->getRawDictionaryAttrs();
  DictionaryAttr rhsAttrs = rhs->getRawDictionaryAttrs();
  if (lhsAttrs == rhsAttrs) {
    return true;
  }
  ArrayRef<NamedAttribute> lhsRange =
      lhsAttrs ? lhsAttrs.getValue() : ArrayRef<NamedAttribute>();
  ArrayRef<NamedAttribute> rhsRange =
      rhsAttrs ? rhsAttrs.getValue() : ArrayRef<NamedAttribute>();
  const auto* lhsIt = lhsRange.begin();
  const auto* rhsIt = rhsRange.begin();
  auto skipDebugAttrs = [](auto& it, auto end) {
    while (it != end && isPropagationDebugAttr(it->getName().getValue())) {
      ++it;
    }
  };
  while (true) {
    skipDebugAttrs(lhsIt, lhsRange.end());
    skipDebugAttrs(rhsIt, rhsRange.end());
    if (lhsIt == lhsRange.end() || rhsIt == rhsRange.end()) {
      return lhsIt == lhsRange.end() && rhsIt == rhsRange.end();
    }
    if (*lhsIt != *rhsIt) {
      return false;
    }
    ++lhsIt;
    ++rhsIt;
  }
}

// Compares discardable attributes across regions in lockstep, returning false
// on any block, op, nested-region count, or non-debug attribute mismatch.
bool haveEquivalentRegionDiscardableAttrs(Region& lhs, Region& rhs) {
  return llvm::all_of_zip(lhs, rhs, [](Block& lhsBlock, Block& rhsBlock) {
    return llvm::all_of_zip(
        lhsBlock, rhsBlock, [](Operation& lhsOp, Operation& rhsOp) {
          if (!haveEquivalentDiscardableAttrs(&lhsOp, &rhsOp)) {
            return false;
          }
          return llvm::all_of_zip(lhsOp.getRegions(), rhsOp.getRegions(),
                                  [](Region& lhsRegion, Region& rhsRegion) {
                                    return haveEquivalentRegionDiscardableAttrs(
                                        lhsRegion, rhsRegion);
                                  });
        });
  });
}

// Computes a structural hash of `funcOp`'s body and non-debug discardable
// attributes that is guaranteed to match for any two functions accepted by
// `haveEquivalentShardedBodies`.
size_t hashShardedBody(FuncOp funcOp) {
  llvm::hash_code hash = llvm::hash_combine(funcOp.getFunctionType());
  funcOp.getBody().walk([&](Operation* op) {
    llvm::hash_code opHash = OperationEquivalence::computeHash(
        op, /*hashOperands=*/OperationEquivalence::ignoreHashValue,
        /*hashResults=*/OperationEquivalence::ignoreHashValue,
        OperationEquivalence::IgnoreLocations |
            OperationEquivalence::IgnoreDiscardableAttrs |
            OperationEquivalence::IgnoreCommutativity);
    llvm::hash_code attrHash = 0;
    size_t nonDebugAttrCount = 0;
    if (DictionaryAttr attrs = op->getRawDictionaryAttrs()) {
      for (NamedAttribute attr : attrs.getValue()) {
        if (!isPropagationDebugAttr(attr.getName().getValue())) {
          attrHash = llvm::hash_combine(attrHash, attr);
          ++nonDebugAttrCount;
        }
      }
    }
    hash = llvm::hash_combine(hash, opHash, attrHash, nonDebugAttrCount);
  });
  size_t result = static_cast<size_t>(hash);
  // Avoid upstream LLVM DenseMap empty/tombstone sentinel keys (~0, ~0 - 1).
  if (result >= std::numeric_limits<size_t>::max() - 1) {
    return 0;
  }
  return result;
}

bool haveEquivalentShardedBodies(FuncOp lhs, FuncOp rhs) {
  if (lhs == rhs) {
    return true;
  }
  if (lhs.getFunctionType() != rhs.getFunctionType()) {
    return false;
  }
  // Check discardable attributes first: clones with the same signature almost
  // always share identical IR structure and differ only in body shardings, so
  // checking attributes before `isRegionEquivalentTo` rejects mismatches
  // without allocating `ValueEquivalenceCache`.
  if (!haveEquivalentRegionDiscardableAttrs(lhs.getBody(), rhs.getBody())) {
    return false;
  }
  return OperationEquivalence::isRegionEquivalentTo(
      &lhs.getBody(), &rhs.getBody(),
      OperationEquivalence::IgnoreLocations |
          OperationEquivalence::IgnoreDiscardableAttrs |
          OperationEquivalence::IgnoreCommutativity);
}

// Records each called function's first-seen call-site index in module walk
// order so canonical callee selection stays deterministic.
llvm::DenseMap<FuncOp, size_t> collectFirstCallOrder(
    ModuleOp moduleOp, const SymbolTable& symbolTable) {
  llvm::DenseMap<FuncOp, size_t> firstCallOrder;
  size_t order = 0;
  moduleOp.walk([&](CallOp callOp) {
    FuncOp callee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    if (firstCallOrder.try_emplace(callee, order).second) {
      ++order;
    }
  });
  return firstCallOrder;
}

// Computes the bottom-up call-graph level of each function in `moduleOp`
// iteratively via reverse-call-graph Kahn's algorithm. Leaf functions (with no
// `func.call` ops) get level 0; a non-recursive caller gets
// `1 + max(level(callee))`. Functions in or reaching a call cycle remain at
// `kCycleLevel`.
llvm::DenseMap<FuncOp, int> computeCallGraphLevels(
    ModuleOp moduleOp, const SymbolTable& symbolTable) {
  llvm::DenseMap<FuncOp, int> funcLevel;
  llvm::DenseMap<FuncOp, int> outDegree;
  llvm::DenseMap<FuncOp, int> maxCalleeLevel;
  llvm::DenseMap<FuncOp, SmallVector<FuncOp>> callers;
  SmallVector<FuncOp> worklist;

  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    funcLevel[funcOp] = kCycleLevel;
    llvm::SmallDenseSet<FuncOp, 4> callees;
    funcOp.walk([&](CallOp callOp) {
      FuncOp callee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
      if (callees.insert(callee).second) {
        callers[callee].push_back(funcOp);
      }
    });
    int degree = static_cast<int>(callees.size());
    outDegree[funcOp] = degree;
    if (degree == 0) {
      funcLevel[funcOp] = 0;
      worklist.push_back(funcOp);
    }
  }

  for (size_t i = 0; i < worklist.size(); ++i) {
    FuncOp callee = worklist[i];
    int calleeLevel = funcLevel[callee];
    if (auto callersIt = callers.find(callee); callersIt != callers.end()) {
      for (FuncOp caller : callersIt->second) {
        int& maxLevel = maxCalleeLevel[caller];
        maxLevel = std::max(maxLevel, calleeLevel);
        if (--outDegree[caller] == 0) {
          funcLevel[caller] = maxLevel + 1;
          worklist.push_back(caller);
        }
      }
    }
  }
  return funcLevel;
}

void rewriteCalls(Operation* root, const SymbolTable& symbolTable,
                  const llvm::DenseMap<FuncOp, FuncOp>& representative) {
  if (representative.empty()) {
    return;
  }
  root->walk([&](CallOp callOp) {
    FuncOp callee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    if (auto it = representative.find(callee); it != representative.end()) {
      FuncOp rep = it->second;
      callOp.setCallee(rep.getName());
    }
  });
}

llvm::SmallSetVector<FuncOp, 8> unflattenWithBodyEquivalence(
    ModuleOp moduleOp, const SymbolTable& symbolTable) {
  llvm::SmallSetVector<FuncOp, 8> replacedFuncs;
  // Without `sdy.original_func_name`, every function's computation key uses its
  // unique symbol name, so no two functions can deduplicate.
  if (!llvm::any_of(moduleOp.getOps<FuncOp>(), [](FuncOp funcOp) {
        return funcOp->hasAttr(kOriginalFuncName);
      })) {
    return replacedFuncs;
  }

  llvm::DenseMap<FuncOp, size_t> firstCallOrder =
      collectFirstCallOrder(moduleOp, symbolTable);
  llvm::DenseMap<FuncOp, int> funcLevel =
      computeCallGraphLevels(moduleOp, symbolTable);

  int maxLevel = -1;
  for (const auto& [funcOp, level] : funcLevel) {
    maxLevel = std::max(maxLevel, level);
  }

  SmallVector<SmallVector<FuncOp>> funcsByLevel(maxLevel + 1);
  SmallVector<FuncOp> cyclicFuncs;
  // Preserve module order for deterministic traversal within each level.
  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    int level = funcLevel.lookup(funcOp);
    if (level == kCycleLevel) {
      cyclicFuncs.push_back(funcOp);
    } else {
      funcsByLevel[level].push_back(funcOp);
    }
  }

  llvm::DenseMap<FuncOp, FuncOp> representative;
  for (ArrayRef<FuncOp> levelFuncs : funcsByLevel) {
    // Rewrite inner calls first so body comparisons see canonical callees.
    for (FuncOp funcOp : levelFuncs) {
      rewriteCalls(funcOp, symbolTable, representative);
    }

    // Group called functions at this level by signature key first so singleton
    // buckets skip body hashing and equivalence checks entirely.
    llvm::SmallDenseMap<ComputationKey, SmallVector<std::pair<FuncOp, size_t>>>
        signatureBuckets;
    for (FuncOp funcOp : levelFuncs) {
      auto orderIt = firstCallOrder.find(funcOp);
      if (orderIt == firstCallOrder.end()) {
        continue;
      }
      ComputationKey key =
          getComputationKey(funcOp, symbolTable, /*ignoreShardings=*/false);
      signatureBuckets[key].push_back({funcOp, orderIt->second});
    }

    // Split multi-function signature buckets by structural body hash and exact
    // body equivalence. Each equivalence class selects the member with the
    // earliest call site in module walk order.
    struct EquivClass {
      SmallVector<FuncOp> members;
      FuncOp canonicalRep;
      size_t minCallOrder;
    };
    for (const auto& [key, funcs] : signatureBuckets) {
      if (funcs.size() <= 1) {
        continue;
      }
      llvm::SmallDenseMap<size_t, SmallVector<EquivClass>> hashBuckets;
      for (const std::pair<FuncOp, size_t>& entry : funcs) {
        FuncOp funcOp = entry.first;
        size_t callOrder = entry.second;
        SmallVector<EquivClass>& classes = hashBuckets[hashShardedBody(funcOp)];
        auto* matchIt = llvm::find_if(classes, [&](const EquivClass& equiv) {
          return haveEquivalentShardedBodies(funcOp, equiv.canonicalRep);
        });
        if (matchIt != classes.end()) {
          matchIt->members.push_back(funcOp);
          if (callOrder < matchIt->minCallOrder) {
            matchIt->canonicalRep = funcOp;
            matchIt->minCallOrder = callOrder;
          }
        } else {
          classes.push_back(EquivClass{{funcOp}, funcOp, callOrder});
        }
      }

      for (const auto& [bodyHash, classes] : hashBuckets) {
        for (const EquivClass& equivClass : classes) {
          for (FuncOp member : equivClass.members) {
            if (member != equivClass.canonicalRep) {
              representative[member] = equivClass.canonicalRep;
              replacedFuncs.insert(member);
            }
          }
        }
      }
    }
  }

  // Rewrite any calls from cyclic functions and non-FuncOp module ops to
  // deduplicated acyclic callees.
  for (FuncOp funcOp : cyclicFuncs) {
    rewriteCalls(funcOp, symbolTable, representative);
  }
  for (Operation& op : moduleOp.getOps()) {
    if (!isa<FuncOp>(op)) {
      rewriteCalls(&op, symbolTable, representative);
    }
  }
  return replacedFuncs;
}

// Erases private functions in `replacedFuncs` that have no remaining symbol
// uses, along with any private functions orphaned solely by erasing those
// clones. Never touches unrelated unreferenced `private`, `nested`, or `public`
// symbols. Cascading erasure uses reference counting and therefore only
// collects acyclic callee subgraphs; orphaned recursive private cycles (only
// possible under `dedup-functions-fully`) are conservatively retained.
void eraseDeadReplacedFuncs(ModuleOp moduleOp, ArrayRef<FuncOp> replacedFuncs) {
  if (replacedFuncs.empty()) {
    return;
  }

  SymbolTableCollection symbolTables;
  SymbolUserMap userMap(symbolTables, moduleOp);
  auto canErase = [&](FuncOp funcOp) {
    return funcOp && funcOp.isPrivate() && userMap.areAllUsesVisible(funcOp);
  };

  SmallVector<FuncOp> worklist;
  llvm::SmallDenseSet<Operation*> queuedForErase;
  for (FuncOp funcOp : replacedFuncs) {
    if (canErase(funcOp) && userMap.useEmpty(funcOp) &&
        queuedForErase.insert(funcOp).second) {
      worklist.push_back(funcOp);
    }
  }

  SmallVector<FuncOp> toErase;
  llvm::DenseMap<Operation*, size_t> remainingUsers;
  while (!worklist.empty()) {
    FuncOp deadFunc = worklist.pop_back_val();
    toErase.push_back(deadFunc);

    // Decrement user counts for private functions referenced inside `deadFunc`
    // so callees orphaned solely by erasing replaced clones are also removed.
    if (std::optional<SymbolTable::UseRange> uses =
            SymbolTable::getSymbolUses(deadFunc)) {
      // `SymbolUserMap` stores unique user ops per symbol, so deduplicate
      // `(userOp, symbolOp)` pairs within `deadFunc`.
      llvm::SmallDenseSet<std::pair<Operation*, Operation*>> seenUses;
      SmallVector<Operation*, 4> symbols;
      for (const SymbolTable::SymbolUse& use : *uses) {
        symbols.clear();
        if (failed(symbolTables.lookupSymbolIn(moduleOp, use.getSymbolRef(),
                                               symbols))) {
          continue;
        }
        for (Operation* sym : symbols) {
          if (queuedForErase.contains(sym) ||
              !seenUses.insert({use.getUser(), sym}).second) {
            continue;
          }
          auto calleeFunc = dyn_cast<FuncOp>(sym);
          if (!canErase(calleeFunc)) {
            continue;
          }
          auto it =
              remainingUsers.try_emplace(sym, userMap.getUsers(sym).size())
                  .first;
          if (it->second > 0 && --it->second == 0 &&
              queuedForErase.insert(sym).second) {
            worklist.push_back(calleeFunc);
          }
        }
      }
    }
  }

  for (FuncOp deadFunc : toErase) {
    deadFunc.erase();
  }
}

llvm::SmallDenseMap<ComputationKey, FuncOp> populateFuncCacheForFullDedup(
    ModuleOp moduleOp, const SymbolTable& symbolTable) {
  llvm::SmallDenseMap<ComputationKey, FuncOp> funcCache;
  moduleOp.walk([&](CallOp callOp) {
    FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    ComputationKey funcCacheKey =
        getComputationKey(funcOp, symbolTable, /*ignoreShardings=*/true);
    // Keep the attribute for the original func name as other calls to the
    // same function would still need it to deduplicate.
    funcCache.try_emplace(funcCacheKey, funcOp);
  });

  // Count the call sites and pick the funcOp with the largest call count.
  llvm::SmallDenseMap<ComputationKey, int64_t> callCounts;
  moduleOp.walk([&](CallOp callOp) {
    FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    ComputationKey funcCacheKey =
        getComputationKey(funcOp, symbolTable, /*ignoreShardings=*/true);

    // Increment the call count of `funcOp`.
    ComputationKey funcOpKey = getComputationKey(funcOp, symbolTable);
    callCounts[funcOpKey]++;

    // Update `funcCache` with `funcOp` if it has a larger call count.
    auto cachedFuncOpIt = funcCache.find(funcCacheKey);
    ComputationKey cachedFuncOpKey =
        getComputationKey(cachedFuncOpIt->second, symbolTable);
    if (callCounts[funcOpKey] > callCounts[cachedFuncOpKey]) {
      cachedFuncOpIt->second = funcOp;
    }
  });
  return funcCache;
}

struct UnflattenCallGraphPass
    : public impl::UnflattenCallGraphPassBase<UnflattenCallGraphPass> {
  using UnflattenCallGraphPassBase::UnflattenCallGraphPassBase;

  // Unflattens the graph. By default (`dedupFunctionsFully` is false), it
  // deduplicates functions bottom-up that share the same origin
  // (`sdy.original_func_name`), manual axes (`sdy.func_manual_axes`),
  // input/output shardings, and equivalent sharded bodies (ignoring locations
  // and propagation debug metadata).
  //
  // However, when `dedupFunctionsFully` is enabled it disregards input/output
  // and body shardings and deduplicates all functions on the same origin. This
  // means it needs to pick one of the input/output shardings, and copy
  // operations before and after some calls in order to match the input/output
  // shardings the selected function expects.
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    SymbolTable symbolTable(moduleOp);
    llvm::SmallSetVector<FuncOp, 8> replacedFuncs;

    if (dedupFunctionsFully) {
      llvm::SmallDenseMap<ComputationKey, FuncOp> funcCache =
          populateFuncCacheForFullDedup(moduleOp, symbolTable);
      moduleOp.walk([&](CallOp callOp) {
        FuncOp oldCallee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
        ComputationKey funcCacheKey =
            getComputationKey(oldCallee, symbolTable, /*ignoreShardings=*/true);
        FuncOp funcOp = funcCache[funcCacheKey];
        if (oldCallee != funcOp) {
          replacedFuncs.insert(oldCallee);
          callOp.setCallee(funcOp.getName());
        }
      });
    } else {
      replacedFuncs = unflattenWithBodyEquivalence(moduleOp, symbolTable);
    }

    moduleOp.walk([&](FuncOp funcOp) {
      funcOp->removeAttr(kOriginalFuncName);
      funcOp->removeAttr(kFuncManualAxes);
    });

    eraseDeadReplacedFuncs(moduleOp, replacedFuncs.getArrayRef());
  }
};
}  // namespace

}  // namespace sdy
}  // namespace mlir
