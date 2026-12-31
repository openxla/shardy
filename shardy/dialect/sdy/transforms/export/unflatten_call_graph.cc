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
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/TypeID.h"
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

// Compare discardable attributes separately so we can ignore propagation debug
// metadata. Hashing and exact comparison must use the same equivalence rules.
constexpr OperationEquivalence::Flags kBodyEquivalenceFlags =
    OperationEquivalence::IgnoreLocations |
    OperationEquivalence::IgnoreDiscardableAttrs |
    OperationEquivalence::IgnoreCommutativity;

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

ComputationKey getComputationKey(CallOp callOp, const SymbolTable& symbolTable,
                                 bool ignoreShardings) {
  return getComputationKey(getFuncOpOrDie(callOp.getCallee(), symbolTable),
                           symbolTable, ignoreShardings);
}

bool isPropagationDebugAttr(StringRef name) {
  static constexpr std::array<StringRef, 7> kPropagationDebugAttrs = {
      kPropagationEdgesAttr,        kBlockArgPropagationEdgesAttr,
      kResultPropagationEdgesAttr,  kShardingOriginsAttr,
      kBlockArgShardingOriginsAttr, kResultShardingOriginsAttr,
      kShardingOriginNameAttr};
  return llvm::is_contained(kPropagationDebugAttrs, name);
}

// DictionaryAttr stores attributes in canonical name order, so filtering out
// debug metadata leaves a stable sequence for both hashing and comparison.
auto nonDebugAttrs(DictionaryAttr attrs) {
  ArrayRef<NamedAttribute> entries =
      attrs ? attrs.getValue() : ArrayRef<NamedAttribute>();
  return llvm::make_filter_range(entries, [](NamedAttribute attr) {
    return !isPropagationDebugAttr(attr.getName().getValue());
  });
}

// Same as `nonDebugAttrs`, also excluding `sdy.original_func_name` which
// differs between an original function and its flattened clones.
auto nonDebugFuncAttrs(DictionaryAttr attrs) {
  ArrayRef<NamedAttribute> entries =
      attrs ? attrs.getValue() : ArrayRef<NamedAttribute>();
  return llvm::make_filter_range(entries, [](NamedAttribute attr) {
    StringRef name = attr.getName().getValue();
    return name != kOriginalFuncName && !isPropagationDebugAttr(name);
  });
}

template <typename RangeT>
llvm::hash_code hashAttrRange(RangeT&& attrs) {
  llvm::hash_code hash = 0;
  size_t count = 0;
  for (NamedAttribute attr : attrs) {
    hash = llvm::hash_combine(hash, attr);
    ++count;
  }
  return llvm::hash_combine(hash, count);
}

// Compares discardable attributes across regions in lockstep, returning false
// on any block, op, nested-region count, or non-debug attribute mismatch.
bool haveEquivalentRegionDiscardableAttrs(Region& lhs, Region& rhs) {
  return llvm::all_of_zip(lhs, rhs, [](Block& lhsBlock, Block& rhsBlock) {
    return llvm::all_of_zip(
        lhsBlock, rhsBlock, [](Operation& lhsOp, Operation& rhsOp) {
          DictionaryAttr lhsAttrs = lhsOp.getRawDictionaryAttrs();
          DictionaryAttr rhsAttrs = rhsOp.getRawDictionaryAttrs();
          if (lhsAttrs != rhsAttrs &&
              !llvm::equal(nonDebugAttrs(lhsAttrs), nonDebugAttrs(rhsAttrs))) {
            return false;
          }
          return llvm::all_of_zip(lhsOp.getRegions(), rhsOp.getRegions(),
                                  haveEquivalentRegionDiscardableAttrs);
        });
  });
}

size_t sanitizeHashKey(llvm::hash_code hash) {
  size_t result = static_cast<size_t>(hash);
  // Avoid upstream LLVM DenseMap empty/tombstone sentinel keys (~0, ~0 - 1).
  if (result >= std::numeric_limits<size_t>::max() - 1) {
    return 0;
  }
  return result;
}

FuncOp::Properties normalizedFuncProperties(FuncOp funcOp) {
  FuncOp::Properties props = funcOp.getProperties();
  props.sym_name = nullptr;
  props.arg_attrs = nullptr;
  props.res_attrs = nullptr;
  return props;
}

// Hashes a function's observable contract (inherent properties excluding
// `sym_name`, plus non-debug function, argument, and result attributes) without
// synthesizing missing shardings, which avoids querying tensor ranks and
// distinguishes single-device shardings from missing ones.
size_t hashFunctionContract(FuncOp funcOp) {
  FuncOp::Properties props = normalizedFuncProperties(funcOp);
  llvm::hash_code hash = llvm::hash_combine(
      funcOp->getName().hashOpProperties(
          PropertyRef(TypeID::get<FuncOp::Properties>(), &props)),
      hashAttrRange(nonDebugFuncAttrs(funcOp->getDiscardableAttrDictionary())));
  for (unsigned i = 0; i < funcOp.getNumArguments(); ++i) {
    hash = llvm::hash_combine(
        hash, hashAttrRange(nonDebugAttrs(funcOp.getArgAttrDict(i))));
  }
  for (unsigned i = 0; i < funcOp.getNumResults(); ++i) {
    hash = llvm::hash_combine(
        hash, hashAttrRange(nonDebugAttrs(funcOp.getResultAttrDict(i))));
  }
  return sanitizeHashKey(hash);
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
        kBodyEquivalenceFlags);
    hash = llvm::hash_combine(
        hash, opHash,
        hashAttrRange(nonDebugAttrs(op->getRawDictionaryAttrs())));
  });
  return sanitizeHashKey(hash);
}

// Verifies exact equivalence of inherent function properties (excluding symbol
// name) and non-debug function, argument, and result attributes.
bool haveSameFunctionContract(FuncOp lhs, FuncOp rhs) {
  if (normalizedFuncProperties(lhs) != normalizedFuncProperties(rhs)) {
    return false;
  }
  DictionaryAttr lhsFuncAttrs = lhs->getDiscardableAttrDictionary();
  DictionaryAttr rhsFuncAttrs = rhs->getDiscardableAttrDictionary();
  if (lhsFuncAttrs != rhsFuncAttrs &&
      !llvm::equal(nonDebugFuncAttrs(lhsFuncAttrs),
                   nonDebugFuncAttrs(rhsFuncAttrs))) {
    return false;
  }
  if (lhs.getAllArgAttrs() != rhs.getAllArgAttrs()) {
    for (unsigned i = 0; i < lhs.getNumArguments(); ++i) {
      DictionaryAttr lhsArg = lhs.getArgAttrDict(i);
      DictionaryAttr rhsArg = rhs.getArgAttrDict(i);
      if (lhsArg != rhsArg &&
          !llvm::equal(nonDebugAttrs(lhsArg), nonDebugAttrs(rhsArg))) {
        return false;
      }
    }
  }
  if (lhs.getAllResultAttrs() != rhs.getAllResultAttrs()) {
    for (unsigned i = 0; i < lhs.getNumResults(); ++i) {
      DictionaryAttr lhsRes = lhs.getResultAttrDict(i);
      DictionaryAttr rhsRes = rhs.getResultAttrDict(i);
      if (lhsRes != rhsRes &&
          !llvm::equal(nonDebugAttrs(lhsRes), nonDebugAttrs(rhsRes))) {
        return false;
      }
    }
  }
  return true;
}

bool haveEquivalentShardedBodies(FuncOp lhs, FuncOp rhs) {
  // Reject mismatched contracts before allocating MLIR's SSA value mapping.
  return haveSameFunctionContract(lhs, rhs) &&
         haveEquivalentRegionDiscardableAttrs(lhs.getBody(), rhs.getBody()) &&
         OperationEquivalence::isRegionEquivalentTo(
             &lhs.getBody(), &rhs.getBody(), kBodyEquivalenceFlags);
}

// A walk can enter nested symbol tables where the same name refers to a
// different function. Leave their calls and clone metadata for their own pass.
bool isInModuleScope(Operation* op, ModuleOp moduleOp) {
  return SymbolTable::getNearestSymbolTable(op) == moduleOp.getOperation();
}

// Assign levels bottom-up from the leaves. Functions in or reaching a call
// cycle never become ready and are excluded from deduplication.
llvm::DenseMap<FuncOp, size_t> computeCallGraphLevels(
    ModuleOp moduleOp, const SymbolTable& symbolTable) {
  llvm::DenseMap<FuncOp, size_t> levels;
  llvm::DenseMap<FuncOp, size_t> remainingCallees;
  llvm::DenseMap<FuncOp, SmallVector<FuncOp>> callers;
  SmallVector<FuncOp> worklist;

  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    llvm::SmallDenseSet<FuncOp, 4> callees;
    funcOp.walk([&](CallOp callOp) {
      if (!isInModuleScope(callOp, moduleOp)) {
        return;
      }
      FuncOp callee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
      if (callees.insert(callee).second) {
        callers[callee].push_back(funcOp);
      }
    });
    if (callees.empty()) {
      levels[funcOp] = 0;
      worklist.push_back(funcOp);
    } else {
      remainingCallees[funcOp] = callees.size();
    }
  }

  // FIFO order visits callees in nondecreasing level order, so the last
  // callee processed for each caller has its maximum callee level.
  for (size_t i = 0; i < worklist.size(); ++i) {
    FuncOp callee = worklist[i];
    auto it = callers.find(callee);
    if (it == callers.end()) {
      continue;
    }
    size_t callerLevel = levels.lookup(callee) + 1;
    for (FuncOp caller : it->second) {
      if (--remainingCallees[caller] == 0) {
        levels[caller] = callerLevel;
        worklist.push_back(caller);
      }
    }
  }
  return levels;
}

// Collects sorted manual axes from enclosing `sdy.manual_computation` ops
// within `moduleOp`, returning null if none are non-empty.
ManualAxesAttr getLocalEnclosingManualAxes(CallOp callOp, ModuleOp moduleOp) {
  SmallVector<AxisRefAttr> axes;
  for (Operation* parent = callOp->getParentOp();
       parent && parent != moduleOp.getOperation();
       parent = parent->getParentOp()) {
    if (auto manualOp = dyn_cast<ManualComputationOp>(parent)) {
      llvm::append_range(axes, manualOp.getManualAxes());
    }
  }
  if (axes.empty()) {
    return ManualAxesAttr();
  }
  llvm::sort(axes);
  return ManualAxesAttr::get(callOp.getContext(), axes);
}

ManualAxesAttr combineManualAxes(ManualAxesAttr inherited,
                                 ManualAxesAttr local) {
  if (!local) {
    return inherited;
  }
  if (!inherited) {
    return local;
  }
  SmallVector<AxisRefAttr> axes(inherited.getValue());
  llvm::append_range(axes, local.getValue());
  llvm::sort(axes);
  return ManualAxesAttr::get(inherited.getContext(), axes);
}

// Propagates enclosing `sdy.manual_computation` axes across module-scope calls.
// Returns `std::nullopt` when no call in `moduleOp` sits under non-empty manual
// axes. Otherwise maps each function to its unique sorted enclosing manual axes
// (null when empty), or `std::nullopt` when reached from conflicting or
// indeterminate call contexts.
std::optional<llvm::DenseMap<FuncOp, std::optional<ManualAxesAttr>>>
computeEnclosingManualAxes(ModuleOp moduleOp, const SymbolTable& symbolTable) {
  struct CallEdge {
    FuncOp callee;
    ManualAxesAttr localAxes;
  };

  llvm::DenseMap<FuncOp, SmallVector<CallEdge, 2>> outgoingEdges;
  SmallVector<CallEdge> topLevelEdges;
  llvm::DenseSet<FuncOp> hasCaller;
  bool hasManualCall = false;

  moduleOp.walk([&](CallOp callOp) {
    if (!isInModuleScope(callOp, moduleOp)) {
      return;
    }
    FuncOp callee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    ManualAxesAttr localAxes = getLocalEnclosingManualAxes(callOp, moduleOp);
    if (localAxes) {
      hasManualCall = true;
    }
    hasCaller.insert(callee);
    if (FuncOp caller = callOp->getParentOfType<FuncOp>();
        caller && caller->getParentOp() == moduleOp.getOperation()) {
      outgoingEdges[caller].push_back({callee, localAxes});
    } else {
      topLevelEdges.push_back({callee, localAxes});
    }
  });

  if (!hasManualCall) {
    return std::nullopt;
  }

  llvm::DenseMap<FuncOp, std::optional<ManualAxesAttr>> contexts;
  SmallVector<FuncOp> worklist;
  auto recordContext = [&](FuncOp funcOp,
                           std::optional<ManualAxesAttr> incoming) {
    auto [it, inserted] = contexts.try_emplace(funcOp, incoming);
    if (inserted) {
      worklist.push_back(funcOp);
      return;
    }
    if (!it->second.has_value()) {
      return;
    }
    if (!incoming.has_value() || *it->second != *incoming) {
      it->second = std::nullopt;
      worklist.push_back(funcOp);
    }
  };

  auto drainWorklist = [&]() {
    for (size_t i = 0; i < worklist.size(); ++i) {
      FuncOp caller = worklist[i];
      std::optional<ManualAxesAttr> callerContext = contexts.lookup(caller);
      auto edgesIt = outgoingEdges.find(caller);
      if (edgesIt == outgoingEdges.end()) {
        continue;
      }
      for (const CallEdge& edge : edgesIt->second) {
        if (!callerContext.has_value()) {
          recordContext(edge.callee, std::nullopt);
        } else {
          recordContext(edge.callee,
                        combineManualAxes(*callerContext, edge.localAxes));
        }
      }
    }
    worklist.clear();
  };

  // Seed module-level calls and zero-caller entry functions first so reachable
  // call cycles inherit their callers' enclosing manual axes.
  for (const CallEdge& edge : topLevelEdges) {
    recordContext(edge.callee, edge.localAxes);
  }
  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    if (!hasCaller.contains(funcOp)) {
      recordContext(funcOp, ManualAxesAttr());
    }
  }
  drainWorklist();

  // Public self-recursive or mutually recursive entry points may have in-module
  // callers; seed any still-unvisited public functions next.
  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    if (!funcOp.isPrivate() && !contexts.contains(funcOp)) {
      recordContext(funcOp, ManualAxesAttr());
    }
  }
  drainWorklist();

  // Remaining unvisited functions belong to unreachable private cycles whose
  // entry context is indeterminate. Mark them ambiguous so their callees are
  // not merged across potentially conflicting contexts.
  for (FuncOp funcOp : moduleOp.getOps<FuncOp>()) {
    if (!contexts.contains(funcOp)) {
      recordContext(funcOp, std::nullopt);
    }
  }
  drainWorklist();

  return contexts;
}

void unflattenWithBodyEquivalence(ModuleOp moduleOp,
                                  const SymbolTable& symbolTable) {
  llvm::DenseMap<FuncOp, size_t> levels =
      computeCallGraphLevels(moduleOp, symbolTable);
  std::optional<llvm::DenseMap<FuncOp, std::optional<ManualAxesAttr>>>
      enclosingManualAxes = computeEnclosingManualAxes(moduleOp, symbolTable);
  llvm::DenseMap<FuncOp, SmallVector<CallOp, 1>> callSites;
  SmallVector<SmallVector<FuncOp>> funcsByLevel;

  // Record callees in first-call order, including calls from cyclic functions
  // and non-function ops. Only the callee needs to be eligible for merging.
  moduleOp.walk([&](CallOp callOp) {
    if (!isInModuleScope(callOp, moduleOp)) {
      return;
    }
    FuncOp callee = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    auto it = levels.find(callee);
    if (it == levels.end()) {
      return;
    }
    SmallVector<CallOp, 1>& calls = callSites[callee];
    if (calls.empty()) {
      size_t level = it->second;
      if (funcsByLevel.size() <= level) {
        funcsByLevel.resize(level + 1);
      }
      funcsByLevel[level].push_back(callee);
    }
    calls.push_back(callOp);
  });

  using StrictSignatureKey =
      std::tuple<StringAttr /*name*/, ManualAxesAttr /*manualAxes*/,
                 ManualAxesAttr /*enclosingManualAxes*/,
                 FunctionType /*funcType*/, size_t /*contractHash*/>;

  // Redirect calls as soon as their callee is matched. By the time we compare
  // callers at the next level, their bodies already refer to canonical callees.
  for (auto [level, levelFuncs] : llvm::enumerate(funcsByLevel)) {
    llvm::SmallDenseMap<StrictSignatureKey, SmallVector<FuncOp>>
        signatureBuckets;
    for (FuncOp funcOp : levelFuncs) {
      // Declarations lack both a body to compare and entry block arguments.
      if (funcOp.isDeclaration()) {
        continue;
      }
      ManualAxesAttr enclosingAxes;
      if (enclosingManualAxes.has_value()) {
        auto it = enclosingManualAxes->find(funcOp);
        if (it == enclosingManualAxes->end() || !it->second.has_value()) {
          continue;
        }
        enclosingAxes = *it->second;
        // A wrapper that loses its last call can survive symbol DCE. Lowering
        // then treats it as an entry point, so its callees would also inherit
        // an empty set of manual axes. Only merge leaves in a manual context.
        if (level != 0 && enclosingAxes) {
          continue;
        }
      }
      StrictSignatureKey key{
          getOriginalFuncName(funcOp), getManualAxesAttr(funcOp), enclosingAxes,
          funcOp.getFunctionType(), hashFunctionContract(funcOp)};
      signatureBuckets[key].push_back(funcOp);
    }
    for (const auto& [key, funcs] : signatureBuckets) {
      if (funcs.size() == 1) {
        continue;
      }
      // The first callee in each equivalence class wins. A hash match alone
      // is insufficient, since the hash ignores SSA operand identities.
      llvm::SmallDenseMap<size_t, SmallVector<FuncOp, 1>> hashBuckets;
      for (FuncOp funcOp : funcs) {
        SmallVector<FuncOp, 1>& reps = hashBuckets[hashShardedBody(funcOp)];
        auto* match = llvm::find_if(reps, [&](FuncOp rep) {
          return haveEquivalentShardedBodies(funcOp, rep);
        });
        if (match == reps.end()) {
          reps.push_back(funcOp);
          continue;
        }
        for (CallOp callOp : callSites[funcOp]) {
          callOp.setCallee(match->getName());
        }
      }
    }
  }
}

llvm::SmallDenseMap<ComputationKey, FuncOp> populateFuncCache(
    ModuleOp moduleOp, const SymbolTable& symbolTable,
    bool dedupFunctionsFully) {
  llvm::SmallDenseMap<ComputationKey, FuncOp> funcCache;
  moduleOp.walk([&](CallOp callOp) {
    FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    ComputationKey funcCacheKey = getComputationKey(
        funcOp, symbolTable, /*ignoreShardings=*/dedupFunctionsFully);
    // Keep the attribute for the original func name as other calls to the
    // same function would still need it to deduplicate.
    funcCache.try_emplace(funcCacheKey, funcOp);
  });

  // Count the calls sites and pick the funcOp with the largest calls.
  if (dedupFunctionsFully) {
    llvm::SmallDenseMap<ComputationKey, int64_t> callCounts;
    moduleOp.walk([&](CallOp callOp) {
      FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
      ComputationKey funcCacheKey =
          getComputationKey(funcOp, symbolTable, /*ignoreShardings=*/true);

      // Increment the call count of `funcOp`.
      ComputationKey funcOpKey = getComputationKey(funcOp, symbolTable);
      callCounts[funcOpKey]++;

      // Update `funcCache` with `funcOp` if it has larger call count.
      auto cachedFuncOpIt = funcCache.find(funcCacheKey);
      ComputationKey cachedFuncOpKey =
          getComputationKey(cachedFuncOpIt->second, symbolTable);
      if (callCounts[funcOpKey] > callCounts[cachedFuncOpKey]) {
        cachedFuncOpIt->second = funcOp;
      }
    });
  }
  return funcCache;
}

struct UnflattenCallGraphPass
    : public impl::UnflattenCallGraphPassBase<UnflattenCallGraphPass> {
  using UnflattenCallGraphPassBase::UnflattenCallGraphPassBase;

 protected:
  // All modes require matching origins and manual axes. By default, compare
  // input/output shardings. Full deduplication ignores those shardings, while
  // body verification additionally requires equivalent sharded bodies.
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    if (dedupFunctionsFully && verifyBodyEquivalence) {
      moduleOp.emitError(
          "`dedup-functions-fully` and `verify-body-equivalence` cannot both "
          "be true");
      return signalPassFailure();
    }

    // Without `sdy.original_func_name`, every function's computation key uses
    // its unique symbol name, so no two functions can deduplicate.
    bool hasOriginalFuncName = llvm::any_of(
        moduleOp.getOps<FuncOp>(),
        [](FuncOp funcOp) { return funcOp->hasAttr(kOriginalFuncName); });
    if (hasOriginalFuncName) {
      SymbolTable symbolTable(moduleOp);
      if (verifyBodyEquivalence) {
        unflattenWithBodyEquivalence(moduleOp, symbolTable);
      } else {
        llvm::SmallDenseMap<ComputationKey, FuncOp> funcCache =
            populateFuncCache(moduleOp, symbolTable, dedupFunctionsFully);
        moduleOp.walk([&](CallOp callOp) {
          ComputationKey funcCacheKey = getComputationKey(
              callOp, symbolTable, /*ignoreShardings=*/dedupFunctionsFully);
          FuncOp funcOp = funcCache[funcCacheKey];
          callOp.setCallee(funcOp.getName());
        });
      }
    }

    moduleOp.walk([&](FuncOp funcOp) {
      if (verifyBodyEquivalence && !isInModuleScope(funcOp, moduleOp)) {
        return;
      }
      funcOp->removeAttr(kOriginalFuncName);
      funcOp->removeAttr(kFuncManualAxes);
    });
  }
};
}  // namespace

}  // namespace sdy
}  // namespace mlir
