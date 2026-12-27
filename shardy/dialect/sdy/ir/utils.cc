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

#include "shardy/dialect/sdy/ir/utils.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Analysis/CallGraph.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

namespace {

using func::CallOp;
using func::FuncOp;

template <typename T>
std::string mlirToString(T* mlirVal) {
  std::string out;
  {
    llvm::raw_string_ostream os(out);
    mlirVal->print(os, OpPrintingFlags().enableDebugInfo());
  }
  return out;
}

}  // namespace

void replaceShardingAtIndex(Operation* op, unsigned index,
                            TensorShardingAttr sharding) {
  if (TensorShardingPerValueAttr shardingPerResult = getShardingPerValue(op)) {
    setShardings(op, shardingPerResult.replaceValueSharding(index, sharding));
  } else {
    setShardings(op,
                 TensorShardingPerValueAttr::getOpenWithShardingAtIndex(
                     op->getContext(), op->getResultTypes(), index, sharding));
  }
}

void emitOpWarningOnce(llvm::once_flag& flag, Operation* op, StringRef msg) {
  llvm::call_once(flag, [=]() {
    InFlightDiagnostic diag = emitWarning(op->getLoc(), msg);
    if (op->getContext()->shouldPrintOpOnDiagnostic()) {
      diag.attachNote().appendOp(*op, OpPrintingFlags().assumeVerified());
    }
  });
}

std::string attributeToString(Attribute attr) {
  std::string out;
  llvm::raw_string_ostream os(out);
  attr.print(os);
  return out;
}

std::string operationToString(Operation* op) { return mlirToString(op); }

std::string valueToString(Value value) { return mlirToString(&value); }

ShapedType dynCastStaticShapedType(Type type) {
  if (auto shapedType = dyn_cast<ShapedType>(type);
      shapedType && shapedType.hasStaticShape()) {
    return shapedType;
  }
  return nullptr;
}

bool isStaticShapedType(Type type) {
  return dynCastStaticShapedType(type) != nullptr;
}

ArrayRef<int64_t> getTensorShape(Value value) {
  if (auto tensorType = dyn_cast<ShapedType>(value.getType())) {
    return tensorType.getShape();
  }
  return {};
}

int64_t getTensorRank(Type type) {
  if (auto tensorType = dyn_cast<ShapedType>(type)) {
    return tensorType.getRank();
  }
  return 0;
}

int64_t getTensorRank(Value value) { return getTensorRank(value.getType()); }

bool isScalar(Value value) {
  if (auto tensorType = dyn_cast<ShapedType>(value.getType());
      tensorType && tensorType.hasRank()) {
    return tensorType.getRank() == 0;
  }
  return false;
}

int64_t getTotalAxesSize(ArrayRef<MeshAxisAttr> axes) {
  return llvm::accumulate(axes, int64_t{1}, [](int64_t cur, MeshAxisAttr axis) {
    return cur * axis.getSize();
  });
}

int64_t getTotalAxesSize(ArrayRef<AxisRefAttr> axes, MeshAttr mesh) {
  return llvm::accumulate(axes, int64_t{1},
                          [mesh](int64_t cur, AxisRefAttr axis) {
                            return cur * axis.getSize(mesh);
                          });
}

MeshOp getMeshOp(Operation* op, SymbolRefAttr meshSymName) {
  return SymbolTable::lookupNearestSymbolFrom<sdy::MeshOp>(op, meshSymName);
}

MeshOp getMeshOp(Operation* op, StringRef meshName) {
  return getMeshOp(op, SymbolRefAttr::get(op->getContext(), meshName));
}

MeshOp getMeshOp(const SymbolTable& symbolTable, StringRef meshName) {
  return symbolTable.lookup<MeshOp>(meshName);
}

MeshAttr getMeshOrLookup(const SymbolTable& symbolTable, Attribute meshOrRef) {
  if (auto mesh = dyn_cast<MeshAttr>(meshOrRef)) {
    return mesh;
  }
  return getMeshAttr(symbolTable, cast<FlatSymbolRefAttr>(meshOrRef));
}

MeshAttr getMeshOrLookup(Operation* op, Attribute meshOrRef) {
  if (auto mesh = dyn_cast<MeshAttr>(meshOrRef)) {
    return mesh;
  }
  return getMeshAttr(op, cast<FlatSymbolRefAttr>(meshOrRef));
}

MeshAttr getMeshAttr(const SymbolTable& symbolTable, StringRef meshName) {
  if (MeshOp meshOp = getMeshOp(symbolTable, meshName)) {
    return meshOp.getMesh();
  }

  return nullptr;
}

MeshAttr getMeshAttr(const SymbolTable& symbolTable,
                     SymbolRefAttr meshSymName) {
  return getMeshAttr(symbolTable, meshSymName.getLeafReference());
}

MeshAttr getMeshAttr(Operation* op, StringRef meshName) {
  return getMeshAttr(op, SymbolRefAttr::get(op->getContext(), meshName));
}

MeshAttr getMeshAttr(Operation* op, SymbolRefAttr meshSymName) {
  if (MeshOp meshOp = getMeshOp(op, meshSymName)) {
    return meshOp.getMesh();
  }

  return nullptr;
}

TensorShardingAttr inlineMesh(const SymbolTable& symbolTable,
                              TensorShardingAttr sharding) {
  if (auto name = dyn_cast<FlatSymbolRefAttr>(sharding.getMeshOrRef())) {
    MeshAttr mesh = getMeshAttr(symbolTable, name);
    SDY_CHECK(mesh) << "unknown mesh: " << std::string_view(name.getValue());
    return TensorShardingAttr::get(
        sharding.getContext(), mesh, sharding.getDimShardings(),
        sharding.getReplicatedAxes(), sharding.getUnreducedAxes(),
        sharding.getReductionOp());
  }
  return sharding;
}

TensorShardingPerValueAttr inlineMesh(
    const SymbolTable& symbolTable,
    TensorShardingPerValueAttr shardingPerValue) {
  if (!shardingPerValue) {
    return shardingPerValue;
  }
  SmallVector<TensorShardingAttr> inlinedShardings;
  inlinedShardings.reserve(shardingPerValue.getShardings().size());
  for (TensorShardingAttr shardingAttr : shardingPerValue.getShardings()) {
    inlinedShardings.push_back(inlineMesh(symbolTable, shardingAttr));
  }
  return TensorShardingPerValueAttr::get(shardingPerValue.getContext(),
                                         inlinedShardings);
}

namespace {

template <typename SymbolTableOrOp>
std::pair<Attribute, MeshAttr> getCommonMeshAndRef(
    ArrayRef<TensorShardingAttr> operandShardings,
    ArrayRef<TensorShardingAttr> resultsShardings,
    const SymbolTableOrOp& symbolTableOrOp, const bool ignoreDeviceIds) {
  Attribute meshOrRef;
  MeshAttr mesh;
  for (TensorShardingAttr sharding : llvm::concat<const TensorShardingAttr>(
           operandShardings, resultsShardings)) {
    if (!sharding || sharding.getMeshOrRef() == meshOrRef) {
      continue;
    }
    MeshAttr otherMesh = sharding.getMesh(symbolTableOrOp);
    if (!mesh || mesh.empty()) {
      mesh = otherMesh;
      meshOrRef = sharding.getMeshOrRef();
      continue;
    }
    if (!otherMesh || otherMesh.empty()) {
      continue;
    }
    if (!otherMesh.equals(mesh, ignoreDeviceIds)) {
      // Found more than one mesh name.
      return {nullptr, nullptr};
    }
    // Prefer iota device id over non-iota.
    if (ignoreDeviceIds && otherMesh.getDeviceIds().empty()) {
      mesh = otherMesh;
      meshOrRef = sharding.getMeshOrRef();
    }
  }

  return {meshOrRef, mesh};
}

}  // namespace

Attribute getCommonMeshOrRef(ArrayRef<TensorShardingAttr> operandShardings,
                             ArrayRef<TensorShardingAttr> resultsShardings,
                             const SymbolTable& symbolTable,
                             const bool ignoreDeviceIds) {
  return getCommonMeshAndRef(operandShardings, resultsShardings, symbolTable,
                             ignoreDeviceIds)
      .first;
}

MeshAttr getCommonMesh(ArrayRef<TensorShardingAttr> shardings,
                       const SymbolTable& symbolTable) {
  return getCommonMesh(shardings, {}, symbolTable);
}

MeshAttr getCommonMesh(ArrayRef<TensorShardingAttr> shardings, Operation* op) {
  return getCommonMesh(shardings, {}, op);
}

MeshAttr getCommonMesh(ArrayRef<TensorShardingAttr> operandShardings,
                       ArrayRef<TensorShardingAttr> resultsShardings,
                       const SymbolTable& symbolTable) {
  return getCommonMeshAndRef(operandShardings, resultsShardings, symbolTable,
                             /*ignoreDeviceIds=*/false)
      .second;
}

MeshAttr getCommonMesh(ArrayRef<TensorShardingAttr> operandShardings,
                       ArrayRef<TensorShardingAttr> resultsShardings,
                       Operation* op) {
  return getCommonMeshAndRef(operandShardings, resultsShardings, op,
                             /*ignoreDeviceIds=*/false)
      .second;
}

std::optional<StringRef> getCommonMeshName(
    ArrayRef<TensorShardingAttr> operandShardings,
    ArrayRef<TensorShardingAttr> resultsShardings,
    const SymbolTable& symbolTable, const bool ignoreDeviceIds) {
  Attribute meshOrRef = getCommonMeshOrRef(operandShardings, resultsShardings,
                                           symbolTable, ignoreDeviceIds);

  // We assume that if there is a common mesh, then there can only be a unique
  // symbol name referencing that mesh.
  return meshOrRef
             ? std::make_optional(cast<FlatSymbolRefAttr>(meshOrRef).getValue())
             : std::nullopt;
}

std::string factorSymbolString(int64_t factor) {
  if (factor <= kStartAtZ) {
    return std::string(1, 'i' + factor);
  }
  return "z_" + std::to_string(factor - kStartAtZ);
}

void sortAndMergeAxes(SmallVector<AxisRefAttr>& axes, MeshAttr mesh) {
  if (axes.empty()) {
    return;
  }

  llvm::sort(axes, AxisRefAttr::getMeshComparator(mesh));

  auto* current = axes.begin();
  for (auto* next = current + 1; next != axes.end(); ++next) {
    assert(!current->overlaps(*next) && "Axes should not overlap");
    if (current->canMerge(*next)) {
      *current = current->merge(*next, mesh);
    } else {
      current++;
      *current = *next;
    }
  }
  axes.erase(current + 1, axes.end());
}

Operation* getOwningOp(Value value) {
  if (Operation* op = value.getDefiningOp()) {
    return op;
  }
  // If there is no defining op, then that means the value is a block arg.
  // Get the op that owns this block.
  return value.getParentBlock()->getParentOp();
}

Value getShardableValue(Value value) {
  if (auto op = DataFlowEdgeOp::lookup(value)) {
    return op.getResult();
  }

  if (isa<OpResult>(value)) {
    return value;
  }

  return TypeSwitch<Operation*, Value>(getOwningOp(value))
      .Case([&](FunctionOpInterface) {
        return cast<BlockArgument>(value).getOwner()->isEntryBlock() ? value
                                                                     : nullptr;
      })
      .Case([&](ShardableDataFlowOpInterface shardableRegionOp) {
        return shardableRegionOp.getEdgeOwnerFromTarget(value);
      })
      .Case([&](stablehlo::AsyncStartOp asyncStartOp) {
        return asyncStartOp.getOperand(
            cast<BlockArgument>(value).getArgNumber());
      })
      .Default([&](Operation*) {
        // Block argument of a region op that doesn't implement
        // `ShardableDataFlowOpInterface` and isn't otherwise handled above.
        // There is no place to attach a sharding to such a value (no per-arg
        // attribute mechanism), so treat it as unshardable: `getSharding`
        // returns null sharding, `setSharding` is a no-op (see the matching
        // null check there). This covers both the original scalar
        // reduction-arg case (e.g. `stablehlo.reduce`) and non-scalar bodies
        // such as `mhlo.scan`, where the body operates on per-iteration
        // slices whose shardings don't directly correspond to any outer
        // edge owner.
        return nullptr;
      });
}

TensorShardingAttr getSharding(Value value) {
  value = getShardableValue(value);
  if (!value) {
    // The value is a block argument of a region op that doesn't expose it as
    // an outer-world edge owner (scalar reduction arg, `mhlo.scan` body arg,
    // etc.). It can't be sharded.
    return TensorShardingAttr();
  }
  return TypeSwitch<Operation*, TensorShardingAttr>(getOwningOp(value))
      .Case([value](FunctionOpInterface funcOp) {
        return funcOp.getArgAttrOfType<TensorShardingAttr>(
            cast<BlockArgument>(value).getArgNumber(), kShardingAttr);
      })
      .Case([](DataFlowEdgeOp dataFlowEdgeOp) {
        return dataFlowEdgeOp.getShardingAttr();
      })
      .Case([](ShardingConstraintOp shardingConstraint) {
        return shardingConstraint.getSharding();
      })
      .Case([](ReshardOp reshardOp) { return reshardOp.getSharding(); })
      .Case([](CollectiveOpInterface collectiveOp) {
        return collectiveOp.getOutSharding();
      })
      // TODO: b/360076171 - Add tests for ShardableDataFlowOpInterface,
      // potentially with a test dialect.
      .Case([value](ShardableDataFlowOpInterface shardableRegionOp) {
        return shardableRegionOp.getEdgeOwnerSharding(value);
      })
      .Default([value](Operation* op) {
        if (TensorShardingPerValueAttr shardingPerResult =
                getShardingPerValue(op)) {
          return shardingPerResult
              .getShardings()[cast<OpResult>(value).getResultNumber()];
        }
        return TensorShardingAttr();
      });
}

TensorShardingAttr getOrCreateSharding(Value value, Attribute meshOrRef,
                                       const bool closedIfMissing) {
  if (TensorShardingAttr sharding = getSharding(value)) {
    return sharding;
  }
  return TensorShardingAttr::getFullyReplicated(
      value.getContext(), getTensorRank(value), meshOrRef, closedIfMissing);
}

TensorShardingAttr getOrCreateSharding(Value value, StringRef meshName,
                                       const bool closedIfMissing) {
  return getOrCreateSharding(
      value, FlatSymbolRefAttr::get(value.getContext(), meshName),
      closedIfMissing);
}

void setSharding(Value value, TensorShardingAttr sharding) {
  value = getShardableValue(value);
  if (!value) {
    // Block arg of a region op without an outer edge owner (see
    // `getShardableValue`). There's no place to attach a sharding, so silently
    // drop the update — the body arg stays unsharded, which is safe.
    return;
  }
  TypeSwitch<Operation*>(getOwningOp(value))
      .Case([&](FunctionOpInterface funcOp) {
        funcOp.setArgAttr(cast<BlockArgument>(value).getArgNumber(),
                          kShardingAttr, sharding);
      })
      .Case([&](DataFlowEdgeOp dataFlowEdgeOp) {
        dataFlowEdgeOp.setShardingAttr(sharding);
      })
      .Case([&](ShardingConstraintOp shardingConstraint) {
        shardingConstraint.setShardingAttr(sharding);
      })
      .Case([&](ReshardOp reshardOp) { reshardOp.setShardingAttr(sharding); })
      .Case([&](CollectiveOpInterface collectiveOp) {
        collectiveOp.setOutShardingAttr(sharding);
      })
      .Case([&](ShardableDataFlowOpInterface shardableRegionOp) {
        shardableRegionOp.setEdgeOwnerSharding(value, sharding);
      })
      .Default([&](Operation* op) {
        replaceShardingAtIndex(op, cast<OpResult>(value).getResultNumber(),
                               sharding);
      });
}

TensorShardingAttr getFuncResultSharding(FuncOp funcOp, int64_t resNum) {
  return funcOp.getResultAttrOfType<TensorShardingAttr>(resNum, kShardingAttr);
}

void setFuncResultSharding(FuncOp funcOp, int64_t resNum,
                           TensorShardingAttr sharding) {
  funcOp.setResultAttr(resNum, kShardingAttr, sharding);
}

SmallVector<AxisRefAttr> getGreatestCommonPrefix(ArrayRef<AxisRefAttr> first,
                                                 ArrayRef<AxisRefAttr> second) {
  SmallVector<AxisRefAttr> result;
  for (auto [firstAxisRef, secondAxisRef] : llvm::zip(first, second)) {
    if (firstAxisRef == secondAxisRef) {
      result.push_back(firstAxisRef);
      continue;
    }
    if (auto prefix = firstAxisRef.getGreatestCommonPrefix(secondAxisRef)) {
      result.push_back(*prefix);
    }
    break;
  }
  return result;
}

SmallVector<TensorShardingAttr> getShardings(ValueRange values) {
  return llvm::to_vector(
      llvm::map_range(values, [](Value value) { return getSharding(value); }));
}

ArrayRef<TensorShardingAttr> getShardings(Operation* op) {
  if (auto shardingPerResult = getShardingPerValue(op)) {
    return shardingPerResult.getShardings();
  }
  return {};
}

TensorShardingPerValueAttr getShardingPerValue(Operation* op) {
  return op->getAttrOfType<TensorShardingPerValueAttr>(kShardingAttr);
}

void setShardings(Operation* op, ArrayRef<TensorShardingAttr> shardings) {
  if (shardings.empty()) {
    return;
  }
  setShardings(op,
               TensorShardingPerValueAttr::get(op->getContext(), shardings));
}

void setShardings(Operation* op, TensorShardingPerValueAttr shardingPerValue) {
  op->setAttr(kShardingAttr, shardingPerValue);
}

void removeShardingRules(Operation* rootOp) {
  rootOp->walk([](Operation* op) {
    if (auto shardingRule =
            op->getAttrOfType<OpShardingRuleAttr>(kShardingRuleAttr)) {
      if (!shardingRule.isCustom()) {
        op->removeAttr(kShardingRuleAttr);
      }
    }
  });
}

namespace {

SmallVector<TensorShardingAttr> getFullyReplicatedShardings(
    MLIRContext* context, TypeRange types, Attribute meshOrRef, bool isClosed) {
  SmallVector<TensorShardingAttr> shardings;
  shardings.reserve(types.size());
  for (Type type : types) {
    int64_t rank = 0;
    if (auto tensorType = dyn_cast<ShapedType>(type)) {
      assert(tensorType.hasStaticShape());
      rank = tensorType.getRank();
    }
    shardings.push_back(TensorShardingAttr::getFullyReplicated(
        context, rank, meshOrRef, isClosed));
  }
  return shardings;
}

}  // namespace

SmallVector<TensorShardingAttr> getFullyOpenShardings(MLIRContext* context,
                                                      TypeRange types,
                                                      StringRef meshName) {
  return getFullyOpenShardings(context, types,
                               FlatSymbolRefAttr::get(context, meshName));
}

SmallVector<TensorShardingAttr> getFullyOpenShardings(MLIRContext* context,
                                                      TypeRange types,
                                                      Attribute meshOrRef) {
  return getFullyReplicatedShardings(context, types, meshOrRef,
                                     /*isClosed=*/false);
}

SmallVector<TensorShardingAttr> getFullyClosedShardings(MLIRContext* context,
                                                        TypeRange types,
                                                        StringRef meshName) {
  return getFullyClosedShardings(context, types,
                                 FlatSymbolRefAttr::get(context, meshName));
}

SmallVector<TensorShardingAttr> getFullyClosedShardings(MLIRContext* context,
                                                        TypeRange types,
                                                        Attribute meshOrRef) {
  return getFullyReplicatedShardings(context, types, meshOrRef,
                                     /*isClosed=*/true);
}

SmallVector<TensorShardingAttr> getOpenShardingsWithShardingAtIndex(
    MLIRContext* context, TypeRange types, int64_t index,
    TensorShardingAttr sharding) {
  assert(index >= 0 && index < types.size());
  SmallVector<TensorShardingAttr> shardings =
      getFullyOpenShardings(context, types, sharding.getMeshOrRef());
  shardings[index] = sharding;
  return shardings;
}

namespace {

// Callback that removes free (non-manual) axes from a
// `dimSharding` in a `ManualComputationOp` at `firstFreeAxisIndex`.
//
// Some use cases are removing all axes up to `firstFreeAxisIndex` or removing
// all axes from `firstFreeAxisIndex`. This needs to happen on many different
// `DimShardingAttr`s in the `in_shardings` and `out_shardings` of a
// `ManualComputationOp`.
using ManualComputationShardingEraserFn = std::function<DimensionShardingAttr(
    DimensionShardingAttr dimSharding, int64_t firstFreeAxisIndex)>;

// Calls a dimension sharding erasing callback on the first free axis in
// a dimension. This uses the invariant that shardings are prefixed with any
// manual axes.
TensorShardingAttr eraseAxesFromManualComputationSharding(
    TensorShardingAttr outerManualSharding, ArrayRef<AxisRefAttr> manualAxes,
    MeshAttr mesh, ManualComputationShardingEraserFn shardingEraser) {
  SmallVector<DimensionShardingAttr> newDimShardings;
  newDimShardings.reserve(outerManualSharding.getRank());
  for (DimensionShardingAttr dimSharding :
       outerManualSharding.getDimShardings()) {
    ArrayRef<AxisRefAttr> dimAxes = dimSharding.getAxes();
    newDimShardings.push_back(shardingEraser(
        dimSharding,
        getFirstFreeAxisIter(dimAxes, manualAxes) - dimAxes.begin()));
  }
  SmallVector<AxisRefAttr> newReplicatedAxes =
      getAxisSetDiff(outerManualSharding.getReplicatedAxes(), manualAxes, mesh);
  SmallVector<AxisRefAttr> newUnreducedAxes =
      getAxisSetDiff(outerManualSharding.getUnreducedAxes(), manualAxes, mesh);
  return TensorShardingAttr::get(
      outerManualSharding.getContext(), outerManualSharding.getMeshOrRef(),
      newDimShardings, newReplicatedAxes, newUnreducedAxes,
      newUnreducedAxes.empty() ? ReductionOp::SUM
                               : outerManualSharding.getReductionOp());
}

}  // namespace

TensorShardingAttr eraseManualAxes(TensorShardingAttr outerManualSharding,
                                   ArrayRef<AxisRefAttr> manualAxes,
                                   MeshAttr mesh) {
  if (manualAxes.empty()) {
    return outerManualSharding;
  }
  if (!mesh) {
    mesh = dyn_cast<MeshAttr>(outerManualSharding.getMeshOrRef());
  }
  return eraseAxesFromManualComputationSharding(
      outerManualSharding, manualAxes, mesh,
      [&](DimensionShardingAttr dimSharding, int64_t firstFreeAxisIndex) {
        ArrayRef<AxisRefAttr> dimAxes = dimSharding.getAxes();
        if (firstFreeAxisIndex < static_cast<int64_t>(dimAxes.size())) {
          AxisRefAttr firstFreeAxis = dimAxes[firstFreeAxisIndex];
          for (AxisRefAttr manualAxis : manualAxes) {
            if (std::optional<AxisRefAttr> overlap =
                    firstFreeAxis.getOverlap(manualAxis);
                overlap && overlap->strictPrefixOf(firstFreeAxis)) {
              if (std::optional<AxisRefAttr> suffix =
                      firstFreeAxis.getSuffixWithoutOverlap(*overlap, mesh)) {
                SmallVector<AxisRefAttr> newAxes;
                newAxes.reserve(dimAxes.size() - firstFreeAxisIndex);
                newAxes.push_back(*suffix);
                newAxes.append(dimAxes.begin() + firstFreeAxisIndex + 1,
                               dimAxes.end());
                return DimensionShardingAttr::get(
                    dimSharding.getContext(), newAxes,
                    dimSharding.getIsClosed(), dimSharding.getPriority());
              }
            }
          }
        }
        return dimSharding.dropFrontShardingAxes(firstFreeAxisIndex);
      });
}

TensorShardingAttr eraseFreeAxes(TensorShardingAttr outerManualSharding,
                                 ArrayRef<AxisRefAttr> manualAxes) {
  MeshAttr mesh = dyn_cast<MeshAttr>(outerManualSharding.getMeshOrRef());
  return eraseAxesFromManualComputationSharding(
      outerManualSharding, manualAxes, mesh,
      [&](DimensionShardingAttr dimSharding, int64_t firstFreeAxisIndex) {
        ArrayRef<AxisRefAttr> dimAxes = dimSharding.getAxes();
        if (firstFreeAxisIndex < static_cast<int64_t>(dimAxes.size())) {
          AxisRefAttr firstFreeAxis = dimAxes[firstFreeAxisIndex];
          for (AxisRefAttr manualAxis : manualAxes) {
            if (std::optional<AxisRefAttr> overlap =
                    firstFreeAxis.getOverlap(manualAxis);
                overlap && overlap->strictPrefixOf(firstFreeAxis)) {
              SmallVector<AxisRefAttr> newAxes(
                  dimAxes.begin(), dimAxes.begin() + firstFreeAxisIndex);
              newAxes.push_back(*overlap);
              return DimensionShardingAttr::get(
                  dimSharding.getContext(), newAxes, dimSharding.getIsClosed(),
                  dimSharding.getPriority());
            }
          }
        }
        return dimSharding.takeFrontShardingAxes(firstFreeAxisIndex);
      });
}

ArrayRef<AxisRefAttr>::const_iterator getFirstFreeAxisIter(
    ArrayRef<AxisRefAttr> dimAxes, ArrayRef<AxisRefAttr> manualAxes) {
  return llvm::partition_point(dimAxes, [&manualAxes](AxisRefAttr axis) {
    return llvm::any_of(manualAxes, [axis](AxisRefAttr manualAxis) {
      return manualAxis.contains(axis);
    });
  });
}

SmallVector<AxisRefAttr> getAxisSetDiff(ArrayRef<AxisRefAttr> axesA,
                                        ArrayRef<AxisRefAttr> axesB,
                                        MeshAttr mesh) {
  if (axesA.empty() || axesA == axesB) {
    return {};
  }
  if (axesB.empty()) {
    return llvm::to_vector(axesA);
  }

  SmallVector<AxisRefAttr> setB(axesB.begin(), axesB.end());
  llvm::sort(setB);

  SmallVector<AxisRefAttr> result;
  result.reserve(axesA.size() - std::min(axesA.size(), axesB.size()));
  for (AxisRefAttr axisA : axesA) {
    while (axisA) {
      auto* bIt = axisA.getFirstOverlapping(setB);
      if (bIt == setB.end()) {
        result.push_back(axisA);
        break;
      }

      if (auto prefix = axisA.getPrefixWithoutOverlap(*bIt)) {
        result.push_back(*prefix);
      }
      // Continue with the suffix if it exists.
      axisA = axisA.getSuffixWithoutOverlap(*bIt, mesh).value_or(nullptr);
    }
  }
  return result;
}

void truncateAxesByRemovingOverlaps(SmallVector<AxisRefAttr>& axes,
                                    ArrayRef<AxisRefAttr> otherAxisRefs) {
  for (const auto [axisIndex, curAxis] : llvm::enumerate(axes)) {
    std::optional<AxisRefAttr> newAxis =
        getPrefixWithoutOverlap(curAxis, otherAxisRefs);
    if (!newAxis) {
      axes.truncate(axisIndex);
      return;
    }
    if (axes[axisIndex] != *newAxis) {
      axes[axisIndex] = *newAxis;
      axes.truncate(axisIndex + 1);
      return;
    }
  }
}

bool overlaps(ArrayRef<AxisRefAttr> axisRefs,
              ArrayRef<AxisRefAttr> otherAxisRefs) {
  for (AxisRefAttr axisRef : axisRefs) {
    for (AxisRefAttr otherAxisRef : otherAxisRefs) {
      if (axisRef.overlaps(otherAxisRef)) {
        return true;
      }
    }
  }
  return false;
}

bool canCoexistWithoutOverlap(ArrayRef<AxisRefAttr> axisRefs,
                              ArrayRef<AxisRefAttr> otherAxisRefs) {
  return llvm::all_of(axisRefs, [&](AxisRefAttr axisRef) {
    return llvm::all_of(otherAxisRefs, [&](AxisRefAttr otherAxisRef) {
      return !axisRef.overlaps(otherAxisRef) &&
             axisRef.canCoexist(otherAxisRef);
    });
  });
}

namespace {

// Implements an N-dimensional array with dynamic shape and data, which is
// similar to `xla::Array`, to support the conversion of V2 replica groups to
// V1.
template <typename T>
class NDArray {
 public:
  explicit NDArray(llvm::ArrayRef<int64_t> shape)
      : shape(shape.begin(), shape.end()) {
    int64_t totalElements = 1;
    for (int64_t dim : shape) totalElements *= dim;
    data.resize(totalElements);
  }

  // Fills the array with sequentially increasing values.
  void fillIota(T startValue) {
    std::iota(data.begin(), data.end(), startValue);
  }

  // Sets values from a flat buffer.
  void setValues(llvm::ArrayRef<T> values) {
    SDY_CHECK(static_cast<int64_t>(values.size()) ==
              static_cast<int64_t>(data.size()));
    std::copy(values.begin(), values.end(), data.begin());
  }

  // Modifies dimensions without changing underlying data.
  void reshape(llvm::ArrayRef<int64_t> newShape) {
    int64_t newSize = 1;
    for (int64_t dim : newShape) newSize *= dim;
    SDY_CHECK(newSize == static_cast<int64_t>(data.size()));
    shape.assign(newShape.begin(), newShape.end());
  }

  // Permutes dimensions and rearranges data accordingly.
  void transpose(llvm::ArrayRef<int64_t> permutation) {
    SDY_CHECK(permutation.size() == shape.size());

    llvm::SmallVector<int64_t> newShape(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      newShape[i] = shape[permutation[i]];
    }

    std::vector<T> newData(data.size());
    auto strides = getStrides(shape);
    auto newStrides = getStrides(newShape);

    // Iterate through all indices of the current array.
    llvm::SmallVector<int64_t> index(shape.size(), 0);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
      // Map current index to the new linear index in transposed space.
      int64_t newLinearIndex = 0;
      for (size_t j = 0; j < permutation.size(); ++j) {
        newLinearIndex += index[permutation[j]] * newStrides[j];
      }
      newData[newLinearIndex] = data[i];

      // Standard multi-dimensional index increment.
      for (int j = static_cast<int>(shape.size()) - 1; j >= 0; --j) {
        if (++index[j] < shape[j]) break;
        index[j] = 0;
      }
    }

    data = std::move(newData);
    shape = std::move(newShape);
  }

  auto begin() { return data.begin(); }
  auto end() { return data.end(); }
  auto begin() const { return data.begin(); }
  auto end() const { return data.end(); }

 private:
  static llvm::SmallVector<int64_t> getStrides(llvm::ArrayRef<int64_t> shape) {
    llvm::SmallVector<int64_t> strides(shape.size());
    if (shape.empty()) return strides;
    strides.back() = 1;
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
      strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
  }

  llvm::SmallVector<int64_t> shape;
  std::vector<T> data;
};

}  // namespace

SmallVector<AxisRefAttr> getOrderedAxisRefs(Attribute shardingOrAxisList,
                                            MeshAttr mesh) {
  // We use a map vector to maintain the order of mesh axes.
  llvm::MapVector<StringRef, SmallVector<int64_t>> axisNameToPreSizes;
  axisNameToPreSizes.reserve(mesh.getAxes().size());
  for (MeshAxisAttr meshAxis : mesh.getAxes()) {
    SmallVector<int64_t>& preSizes = axisNameToPreSizes[meshAxis.getName()];
    preSizes.push_back(1);
    preSizes.push_back(meshAxis.getSize());
  }

  auto consumeAxisRefList = [&](ArrayRef<AxisRefAttr> axisRefs) {
    for (AxisRefAttr axisRef : axisRefs) {
      // Add sub-axis pre-sizes to `axisNameToPreSizes`. We'll dedup later.
      if (axisRef.getSubAxisInfo()) {
        SmallVector<int64_t>& preSizes = axisNameToPreSizes[axisRef.getName()];
        preSizes.push_back(axisRef.getSubAxisInfo().getPreSize());
        preSizes.push_back(axisRef.getSubAxisInfo().getNextPreSize());
      }
    }
  };

  if (auto sharding = dyn_cast<TensorShardingAttr>(shardingOrAxisList)) {
    for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
      consumeAxisRefList(dimSharding.getAxes());
    }
    consumeAxisRefList(sharding.getUnreducedAxes());
  } else {
    consumeAxisRefList(cast<AxisRefListAttr>(shardingOrAxisList).getValue());
  }

  SmallVector<AxisRefAttr> axisRefs;
  MLIRContext* ctx = mesh.getContext();
  for (auto& [axisName, preSizes] : axisNameToPreSizes) {
    if (preSizes.size() == 2) {
      // Full axis
      axisRefs.push_back(AxisRefAttr::get(ctx, axisName));
      continue;
    }
    llvm::sort(preSizes);
    preSizes.erase(llvm::unique(preSizes), preSizes.end());
    for (int64_t i = 0; i < preSizes.size() - 1; ++i) {
      int64_t preSize = preSizes[i];
      int64_t size = preSizes[i + 1] / preSize;
      axisRefs.push_back(AxisRefAttr::get(
          ctx, axisName, SubAxisInfoAttr::get(ctx, preSize, size)));
    }
  }

  return axisRefs;
}

DenseIntElementsAttr getReplicaGroups(AxisRefListAttr reductionAxesAttr,
                                      MeshAttr mesh, OpBuilder& rewriter) {
  SmallVector<AxisRefAttr> meshAxisRefs =
      getOrderedAxisRefs(reductionAxesAttr, mesh);

  ArrayRef<AxisRefAttr> reductionAxes = reductionAxesAttr.getValue();
  int64_t groupSize = 1;
  llvm::SmallDenseMap<AxisRefAttr, int64_t> axisRefToReductionIndex;
  axisRefToReductionIndex.reserve(reductionAxes.size());
  for (auto [index, axis] : llvm::enumerate(reductionAxes)) {
    groupSize *= axis.getSize(mesh);
    axisRefToReductionIndex[axis] = index;
  }
  int64_t totalSize = mesh.getTotalSize();
  int64_t numGroups = totalSize / groupSize;

  SmallVector<int64_t> transposePerm(meshAxisRefs.size());
  SmallVector<int64_t> reshapeDims;
  reshapeDims.reserve(meshAxisRefs.size());

  int64_t nonReductionIndex = 0;
  int64_t nonReductionCount = meshAxisRefs.size() - reductionAxes.size();
  for (auto [meshIndex, axis] : llvm::enumerate(meshAxisRefs)) {
    reshapeDims.push_back(axis.getSize(mesh));
    auto reductionIndexIt = axisRefToReductionIndex.find(axis);
    if (reductionIndexIt == axisRefToReductionIndex.end()) {
      // Axis is not a reduction axis.
      transposePerm[nonReductionIndex++] = meshIndex;
    } else {
      transposePerm[nonReductionCount + reductionIndexIt->second] = meshIndex;
    }
  }

  // TODO(b/410040098): output V2 if possible, and maybe canonicalize.
  NDArray<int64_t> array(reshapeDims);
  if (mesh.getDeviceIds().empty()) {
    array.fillIota(0);
  } else {
    array.setValues(mesh.getDeviceIds());
  }
  array.transpose(transposePerm);
  array.reshape({totalSize});
  auto replicaGroupsType = RankedTensorType::get({numGroups, groupSize},
                                                 rewriter.getIntegerType(64));
  return DenseIntElementsAttr::get(replicaGroupsType, llvm::to_vector(array));
}

StringAttr getOriginalFuncName(FuncOp funcOp) {
  if (auto originalFuncName =
          funcOp->getAttrOfType<StringAttr>(kOriginalFuncName);
      originalFuncName) {
    return originalFuncName;
  }
  return funcOp.getSymNameAttr();
}

StringAttr getOriginalFuncName(CallOp callOp, const SymbolTable& symbolTable) {
  FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
  return getOriginalFuncName(funcOp);
}

mlir::Attribute getMeshOrRef(
    int64_t numElements, const SymbolTable& symbolTable,
    std::function<TensorShardingAttr(int64_t)> getSharding) {
  for (int64_t i = 0; i < numElements; ++i) {
    if (TensorShardingAttr sdySharding = getSharding(i); sdySharding) {
      MeshAttr mesh = sdySharding.getMesh(symbolTable);
      SDY_CHECK(mesh) << "unknown mesh: "
                      << std::string_view(sdySharding.getMeshName());
      if (!mesh.isSingleDevice()) {
        return sdySharding.getMeshOrRef();
      }
    }
  }
  return nullptr;
}

bool isFullyReplicated(TensorShardingAttr sharding) {
  return !sharding || sharding.isFullyReplicated();
}

bool isFullyReplicatedWithoutUnreducedAxes(TensorShardingAttr sharding) {
  return !sharding ||
         (sharding.isFullyReplicated() && sharding.getUnreducedAxes().empty());
}

bool isSingleDeviceSharding(TensorShardingAttr sharding,
                            const SymbolTable& symbolTable) {
  if (!sharding) {
    return false;
  }
  MeshAttr mesh = sharding.getMesh(symbolTable);
  return mesh && mesh.isSingleDevice();
}

bool isSingleDeviceSharding(TensorShardingAttr sharding, Operation* op) {
  if (!sharding) {
    return false;
  }
  MeshAttr mesh = sharding.getMesh(op);
  return mesh && mesh.isSingleDevice();
}

int64_t getFuncResultTensorRank(FuncOp funcOp, int64_t resNum) {
  return getTensorRank(funcOp.getResultTypes()[resNum]);
}

TensorShardingPerValueAttr getFuncArgShardings(FuncOp funcOp,
                                               const SymbolTable& symbolTable) {
  Attribute meshOrRef =
      getMeshOrRef(funcOp.getNumArguments(), symbolTable, [&](int64_t i) {
        return funcOp.getArgAttrOfType<TensorShardingAttr>(i, kShardingAttr);
      });
  if (!meshOrRef) {
    return nullptr;
  }
  SmallVector<TensorShardingAttr> argShardings;
  argShardings.reserve(funcOp.getNumArguments());
  for (int64_t argNum = 0; argNum < funcOp.getNumArguments(); ++argNum) {
    TensorShardingAttr sdySharding =
        funcOp.getArgAttrOfType<TensorShardingAttr>(argNum, kShardingAttr);
    argShardings.push_back(sdySharding
                               ? sdySharding
                               : TensorShardingAttr::getFullyOpen(
                                     funcOp.getContext(),
                                     getTensorRank(funcOp.getArgument(argNum)),
                                     meshOrRef));
  }
  return TensorShardingPerValueAttr::get(funcOp.getContext(), argShardings);
}

TensorShardingPerValueAttr getFuncResultShardings(
    FuncOp funcOp, const SymbolTable& symbolTable) {
  Attribute meshOrRef =
      getMeshOrRef(funcOp.getNumResults(), symbolTable,
                   [&](int64_t i) { return getFuncResultSharding(funcOp, i); });
  if (!meshOrRef) {
    return nullptr;
  }
  SmallVector<TensorShardingAttr> resultShardings;
  resultShardings.reserve(funcOp.getNumResults());
  for (int64_t resultNum = 0; resultNum < funcOp.getNumResults(); ++resultNum) {
    TensorShardingAttr sdySharding = getFuncResultSharding(funcOp, resultNum);
    resultShardings.push_back(
        sdySharding
            ? sdySharding
            : TensorShardingAttr::getFullyOpen(
                  funcOp.getContext(),
                  getFuncResultTensorRank(funcOp, resultNum), meshOrRef));
  }
  return TensorShardingPerValueAttr::get(funcOp.getContext(), resultShardings);
}

bool walkCalls(ModuleOp moduleOp, ProcessCallOpFn processCallOp,
               bool preOrder) {
  CallGraph callGraph(moduleOp);
  llvm::ReversePostOrderTraversal<const CallGraph*> rpo(&callGraph);
  if (preOrder) {  // Iterate pre-order.
    for (CallGraphNode* node : rpo) {
      if (node->isExternal()) {
        continue;
      }
      mlir::Region* region = node->getCallableRegion();
      if (region
              ->walk<WalkOrder::PreOrder>(
                  [&](CallOp callOp) { return processCallOp(callOp); })
              .wasInterrupted()) {
        return false;
      }
    }
  } else {
    // Iterate post-order.
    for (CallGraphNode* node : llvm::reverse(rpo)) {
      if (node->isExternal()) {
        continue;
      }
      mlir::Region* region = node->getCallableRegion();
      if (region->walk([&](CallOp callOp) { return processCallOp(callOp); })
              .wasInterrupted()) {
        return false;
      }
    }
  }
  return true;
}

void iterateFuncs(ModuleOp moduleOp, ProcessFuncOpFn processFuncOp,
                  bool preOrder) {
  CallGraph callGraph(moduleOp);
  llvm::ReversePostOrderTraversal<const CallGraph*> rpo(&callGraph);
  if (preOrder) {
    for (CallGraphNode* node : rpo) {
      if (node->isExternal()) {
        continue;
      }
      mlir::Region* region = node->getCallableRegion();
      if (FuncOp funcOp = dyn_cast_or_null<FuncOp>(region->getParentOp())) {
        processFuncOp(funcOp);
      }
    }
  } else {
    for (CallGraphNode* node : llvm::reverse(rpo)) {
      if (node->isExternal()) {
        continue;
      }
      mlir::Region* region = node->getCallableRegion();
      if (FuncOp funcOp = dyn_cast_or_null<FuncOp>(region->getParentOp())) {
        processFuncOp(funcOp);
      }
    }
  }
}

bool isZerolessFloat(Type type) {
  if (!type) {
    return false;
  }
  auto floatType = dyn_cast<FloatType>(getElementTypeOrSelf(type));
  return floatType &&
         !llvm::APFloat::semanticsHasZero(floatType.getFloatSemantics());
}

bool isUnsignedFloat(Type type) {
  if (!type) {
    return false;
  }
  auto floatType = dyn_cast<FloatType>(getElementTypeOrSelf(type));
  return floatType &&
         !llvm::APFloat::semanticsHasSignedRepr(floatType.getFloatSemantics());
}

Operation* getCommonSupportedReductionOp(stablehlo::ScatterOp scatter) {
  Region& region = scatter.getUpdateComputation();
  if (region.empty()) {
    return nullptr;
  }

  Block& block = region.front();
  int64_t numInputs = scatter.getInputs().size();

  // A scatter with N inputs has 2*N block arguments in its scatter computation.
  if (block.getNumArguments() != 2 * numInputs) {
    return nullptr;
  }

  auto returnOp = dyn_cast<stablehlo::ReturnOp>(block.getTerminator());
  if (!returnOp || returnOp.getOperands().size() != numInputs) {
    return nullptr;
  }

  Operation* reductionOp = nullptr;
  for (auto [index, retValue] : llvm::enumerate(returnOp.getOperands())) {
    Operation* curOp = retValue.getDefiningOp();
    if (!curOp || curOp->getNumOperands() != 2) {
      return nullptr;
    }

    // Find known associative and commutative operations and allow logical
    // And/Or only for predicate type i1.
    auto tensorType = dyn_cast<RankedTensorType>(retValue.getType());
    if (!tensorType) {
      return nullptr;
    }
    Type elementType = tensorType.getElementType();
    bool isLogical = elementType.isInteger(1) &&
                     isa<stablehlo::AndOp, stablehlo::OrOp>(curOp);
    // Complex types have no total order for min/max reductions.
    bool isMinMax = isa<stablehlo::MaxOp, stablehlo::MinOp>(curOp) &&
                    !isa<ComplexType>(elementType);
    if (!isLogical && !isMinMax &&
        !isa<stablehlo::AddOp, stablehlo::MulOp>(curOp)) {
      return nullptr;
    }

    // Ensure all variadic updates use the same operation kind.
    if (!reductionOp) {
      reductionOp = curOp;
    } else if (reductionOp->getName() != curOp->getName()) {
      return nullptr;
    }

    // Verify that the operand is the expected block argument.
    auto isExpectedArg = [&](Value v, unsigned argIdx) {
      auto arg = dyn_cast<BlockArgument>(v);
      return arg && arg.getOwner() == &block && arg.getArgNumber() == argIdx;
    };

    Value lhs = curOp->getOperand(0);
    Value rhs = curOp->getOperand(1);

    // Binary ops can be commutative, so check both orders.
    bool valid =
        (isExpectedArg(lhs, index) && isExpectedArg(rhs, index + numInputs)) ||
        (isExpectedArg(lhs, index + numInputs) && isExpectedArg(rhs, index));
    if (!valid) {
      return nullptr;
    }
  }

  return reductionOp;
}

FuncOp cloneFuncRecursively(FuncOp funcOp, SymbolTable& symbolTable) {
  FuncOp clonedFuncOp = funcOp.clone();
  // TODO(enver): Have a MLIR native error handling, instead of SDY_CHECK.
  clonedFuncOp->setAttr(mlir::sdy::kOriginalFuncName,
                        getOriginalFuncName(funcOp));
  clonedFuncOp->walk([&](CallOp callOp) {
    FuncOp funcOp = getFuncOpOrDie(callOp.getCallee(), symbolTable);
    callOp.setCallee(
        symbolTable.insert(cloneFuncRecursively(funcOp, symbolTable)));
  });
  return clonedFuncOp;
}

FuncOp getFuncOpOrDie(StringRef funcSymName, const SymbolTable& symbolTable) {
  FuncOp funcOp = symbolTable.lookup<FuncOp>(funcSymName);
  SDY_CHECK(funcOp) << "Failed to lookup function: " << funcSymName.str();
  return funcOp;
}

TensorShardingPerValueAttr getFullyClosedLike(mlir::ValueRange values,
                                              Attribute meshOrRef) {
  SmallVector<TensorShardingAttr> resultShardings;
  resultShardings.reserve(values.size());
  for (mlir::Value value : values) {
    resultShardings.push_back(TensorShardingAttr::getFullyReplicated(
        meshOrRef.getContext(), mlir::sdy::getTensorRank(value), meshOrRef,
        /*isClosed=*/true));
  }
  return TensorShardingPerValueAttr::get(meshOrRef.getContext(),
                                         resultShardings);
}

TensorShardingPerValueAttr getFullyClosedLike(
    TensorShardingPerValueAttr shardings) {
  SmallVector<TensorShardingAttr> resultShardings;
  resultShardings.reserve(shardings.size());
  for (TensorShardingAttr sharding : shardings.getShardings()) {
    resultShardings.push_back(TensorShardingAttr::getFullyClosedLike(sharding));
  }
  return TensorShardingPerValueAttr::get(shardings.getContext(),
                                         resultShardings);
}

// Returns the main func. Dies if there is no main func.
FuncOp getMainFuncOrDie(ModuleOp moduleOp, const SymbolTable& symbolTable,
                        bool useSingleFunc) {
  if (useSingleFunc) {
    auto funcOps = moduleOp.getOps<FuncOp>();
    if (std::distance(funcOps.begin(), funcOps.end()) == 1) {
      return *funcOps.begin();
    }
  }
  return getFuncOpOrDie(kMainFuncName, symbolTable);
}

namespace {
void insertReshardsOnFuncResults(TensorShardingPerValueAttr funcResultShardings,
                                 CallOp callOp, IRRewriter& rewriter) {
  SmallVector<TensorShardingAttr> newCallResultShardings;
  newCallResultShardings.reserve(callOp.getNumResults());
  for (auto [funcResultSharding, result] : llvm::zip_equal(
           funcResultShardings.getShardings(), callOp.getResults())) {
    TensorShardingAttr callResultSharding = getSharding(result);
    ArrayRef<AxisRefAttr> funcResultAxes =
        funcResultSharding.getUnreducedAxes();
    ArrayRef<AxisRefAttr> callResultAxes =
        callResultSharding ? callResultSharding.getUnreducedAxes()
                           : ArrayRef<AxisRefAttr>{};
    if (funcResultAxes != callResultAxes) {
      newCallResultShardings.push_back(
          callResultSharding
              ? callResultSharding
              : TensorShardingAttr::getFullyClosedLike(funcResultSharding));
      continue;
    }
    if (!funcResultSharding.isEquivalent(callResultSharding)) {
      rewriter.setInsertionPointAfterValue(result);
      auto reshardOp = ReshardOp::create(
          rewriter, result.getLoc(), result,
          callResultSharding
              ? callResultSharding
              : TensorShardingAttr::getFullyClosedLike(funcResultSharding));
      rewriter.replaceAllUsesExcept(result, reshardOp, reshardOp);
    }
    newCallResultShardings.push_back(funcResultSharding);
  }
  setShardings(callOp, newCallResultShardings);
}
}  // namespace

void insertReshardsOnFuncResults(FuncOp funcOp, CallOp callOp,
                                 const SymbolTable& symbolTable,
                                 IRRewriter& rewriter) {
  TensorShardingPerValueAttr funcResultShardings =
      getFuncResultShardings(funcOp, symbolTable);
  if (!funcResultShardings) {
    TensorShardingPerValueAttr callResultShardings =
        getShardingPerValue(callOp);
    // Return without inserting reshards as neither func arguments have a
    // sharding with non-single-device mesh nor call has non-empty shardings.
    if (!callResultShardings) {
      return;
    }
    funcResultShardings = getFullyClosedLike(callResultShardings);
  }
  insertReshardsOnFuncResults(funcResultShardings, callOp, rewriter);
}

// Instead of modifying func argument attributes one by one, it first creates a
// dictionary vector, and modifies attributes on the dictionary vector, and
// batch-sets the argument attributes using `FuncOp`'s `setAllArgAttrs` api.
// Given N arguments, modifying all argument attributes one-by-one creates N^2
// pointers and potentially leads to a context bloat.
void modifyAllArgAttrs(FuncOp funcOp, ModifyArgResultAttrsFn modifyArgAttrs) {
  llvm::SmallVector<mlir::DictionaryAttr> funcArgAttrs;
  funcArgAttrs.reserve(funcOp.getNumArguments());
  bool anyChanged = false;
  for (int argNum = 0; argNum < funcOp.getNumArguments(); argNum++) {
    mlir::NamedAttrList attrs(funcOp.getArgAttrDict(argNum));
    anyChanged |= modifyArgAttrs(attrs, argNum);
    funcArgAttrs.push_back(attrs.getDictionary(funcOp.getContext()));
  }
  if (anyChanged) {
    funcOp.setAllArgAttrs(funcArgAttrs);
  }
}

// Instead of modifying func result attributes one by one, it first creates a
// dictionary vector, and modifies attributes on the dictionary vector, and
// batch-sets the result attributes using `FuncOp`'s `setAllResultAttrs` api.
// Given N results, modifying all result attributes one-by-one creates N^2
// pointers and potentially leads to a context bloat.
void modifyAllResultAttrs(FuncOp funcOp,
                          ModifyArgResultAttrsFn modifyResultAttrs) {
  llvm::SmallVector<mlir::DictionaryAttr> funcResultAttrs;
  funcResultAttrs.reserve(funcOp.getNumResults());
  bool anyChanged = false;
  for (int resNum = 0; resNum < funcOp.getNumResults(); resNum++) {
    mlir::NamedAttrList attrs(funcOp.getResultAttrDict(resNum));
    anyChanged |= modifyResultAttrs(attrs, resNum);
    funcResultAttrs.push_back(attrs.getDictionary(funcOp.getContext()));
  }
  if (anyChanged) {
    funcOp.setAllResultAttrs(funcResultAttrs);
  }
}

LogicalResult verifyUnreducedAxesTransition(
    Operation* op, ArrayRef<TensorShardingAttr> operandShardings,
    ArrayRef<TensorShardingAttr> resultShardings,
    std::optional<ReductionOp> expectedIntroducedRedOp,
    std::optional<ReductionOp> expectedRemovedRedOp) {
  bool canIntroduce = expectedIntroducedRedOp.has_value();
  bool canRemove = expectedRemovedRedOp.has_value();

  // Collect unreduced axes from all operand and result shardings.
  SmallVector<AxisRefAttr> flatOperandAxes;
  for (TensorShardingAttr sharding : operandShardings) {
    if (sharding) {
      llvm::append_range(flatOperandAxes, sharding.getUnreducedAxes());
    }
  }

  SmallVector<AxisRefAttr> flatResultAxes;
  for (TensorShardingAttr sharding : resultShardings) {
    if (sharding) {
      llvm::append_range(flatResultAxes, sharding.getUnreducedAxes());
    }
  }

  // Retrieve the MeshAttr since getAxisSetDiff requires it to inspect splits.
  // Skip verification if there is no mesh or if the mesh is not consistent.
  MeshAttr mesh;
  for (TensorShardingAttr sharding : operandShardings) {
    if (sharding) {
      MeshAttr curMesh = getMeshOrLookup(op, sharding.getMeshOrRef());
      if (curMesh) {
        if (!mesh) {
          mesh = curMesh;
        } else if (mesh != curMesh) {
          return success();
        }
      }
    }
  }
  for (TensorShardingAttr sharding : resultShardings) {
    if (sharding) {
      MeshAttr curMesh = getMeshOrLookup(op, sharding.getMeshOrRef());
      if (curMesh) {
        if (!mesh) {
          mesh = curMesh;
        } else if (mesh != curMesh) {
          return success();
        }
      }
    }
  }

  // Compute introduced and removed axes using getAxisSetDiff.
  SmallVector<AxisRefAttr> introducedAxes =
      getAxisSetDiff(flatResultAxes, flatOperandAxes, mesh);
  SmallVector<AxisRefAttr> removedAxes =
      getAxisSetDiff(flatOperandAxes, flatResultAxes, mesh);

  auto verifyRedOp = [&](ArrayRef<TensorShardingAttr> shardings,
                         ArrayRef<AxisRefAttr> diffAxes,
                         ReductionOp expectedRedOp, StringRef errorMsgPrefix,
                         StringRef errorMsgSuffix) -> LogicalResult {
    for (TensorShardingAttr sharding : shardings) {
      if (!sharding) {
        continue;
      }
      bool hasDiff =
          llvm::any_of(sharding.getUnreducedAxes(), [&](AxisRefAttr axis) {
            return llvm::any_of(diffAxes, [&](AxisRefAttr diffAxis) {
              return axis.overlaps(diffAxis);
            });
          });
      if (hasDiff) {
        ReductionOp redOp = sharding.getReductionOp();
        if (redOp != expectedRedOp) {
          return op->emitOpError(errorMsgPrefix)
                 << redOp << errorMsgSuffix << expectedRedOp << "'.";
        }
      }
    }
    return success();
  };

  // Verify introduced axes.
  if (!introducedAxes.empty()) {
    if (!canIntroduce) {
      return op->emitOpError("cannot add new unreduced axis '")
             << introducedAxes[0].getName() << "'.";
    }
    if (failed(verifyRedOp(resultShardings, introducedAxes,
                           *expectedIntroducedRedOp, "cannot introduce '",
                           "' unreduced axes. Expected '"))) {
      return failure();
    }
  }

  // Verify removed axes.
  if (!removedAxes.empty()) {
    if (!canRemove) {
      return op->emitOpError("dropped unreduced axis '")
             << removedAxes[0].getName()
             << "' without a blessed operation (e.g., sdy.reshard). "
                "This is an invalid transition from unreduced to reduced.";
    }
    if (failed(verifyRedOp(operandShardings, removedAxes, *expectedRemovedRedOp,
                           "cannot reduce '",
                           "' unreduced axes. Expected '"))) {
      return failure();
    }
  }

  // Verify kept axes ReductionOp preservation.
  for (TensorShardingAttr resultSharding : resultShardings) {
    if (!resultSharding) {
      continue;
    }
    ReductionOp resultRedOp = resultSharding.getReductionOp();
    for (AxisRefAttr resultAxis : resultSharding.getUnreducedAxes()) {
      for (TensorShardingAttr operandSharding : operandShardings) {
        if (!operandSharding) {
          continue;
        }
        ReductionOp operandRedOp = operandSharding.getReductionOp();
        for (AxisRefAttr operandAxis : operandSharding.getUnreducedAxes()) {
          if (operandAxis.overlaps(resultAxis)) {
            if (operandRedOp != resultRedOp) {
              return op->emitOpError(
                         "cannot change the reduction operator of kept "
                         "unreduced axes from ")
                     << operandRedOp << " to " << resultRedOp << ".";
            }
          }
        }
      }
    }
  }

  return success();
}

namespace {

struct AxisStrideInfo {
  AxisRefAttr axis;
  int64_t stride;
};

struct ExactGroupStrides {
  int64_t paddedVolume;
  SmallVector<AxisStrideInfo> axisStrides;
};

struct GroupAxisInfo {
  AxisRefAttr axis;
  int64_t localPrefixSize;
  // Remaining divisor of dimSize after strictly preceding major axes on the
  // same dimension, or 0 if dimSize is not divisible by those axes.
  int64_t remainingDimSize;
  bool isOversharded;
  bool isMerged = false;
};

// Computes the product of axis sizes in axes under mesh, returning std::nullopt
// if any axis size is non-positive or the product overflows int64_t.
std::optional<int64_t> getCheckedAxesSize(ArrayRef<AxisRefAttr> axes,
                                          MeshAttr mesh) {
  int64_t totalSize = 1;
  for (AxisRefAttr axis : axes) {
    int64_t axisSize = axis.getSize(mesh);
    if (axisSize <= 0 || llvm::MulOverflow(totalSize, axisSize, totalSize)) {
      return std::nullopt;
    }
  }
  return totalSize;
}

// Computes the group padded volume and group-local linear strides for exact
// (divisible) reshape equivalence over dimensions [startDim, lastDim), or
// returns std::nullopt if padding a non-leading dimension creates an interior
// padding hole or if padded sizes/strides overflow int64_t.
std::optional<ExactGroupStrides> getGroupExactAxisStrides(
    TensorShardingAttr sharding, RankedTensorType type, MeshAttr mesh,
    int64_t startDim, int64_t lastDim) {
  int64_t prefixPadded = 1;
  for (int64_t d = startDim; d < lastDim; ++d) {
    int64_t dimSize = type.getDimSize(d);
    std::optional<int64_t> shardedSize =
        getCheckedAxesSize(sharding.getDimShardings()[d].getAxes(), mesh);
    if (dimSize <= 0 || !shardedSize) {
      return std::nullopt;
    }
    int64_t tileSize = llvm::divideCeil(dimSize, *shardedSize);
    int64_t padded = 0;
    if (llvm::MulOverflow(tileSize, *shardedSize, padded)) {
      return std::nullopt;
    }
    // Any padding after an earlier dimension whose padded size exceeds 1
    // introduces interior padding holes within the flattened group.
    if (padded != dimSize && prefixPadded > 1) {
      return std::nullopt;
    }
    if (llvm::MulOverflow(prefixPadded, padded, prefixPadded)) {
      return std::nullopt;
    }
  }

  SmallVector<AxisStrideInfo> axisStrides;
  int64_t cumulativeDimSize = 1;
  for (int64_t i = lastDim - 1; i >= startDim; --i) {
    ArrayRef<AxisRefAttr> axes = sharding.getDimShardings()[i].getAxes();
    int64_t dimSize = type.getDimSize(i);
    std::optional<int64_t> totalAxesSize = getCheckedAxesSize(axes, mesh);
    if (dimSize <= 0 || !totalAxesSize) {
      return std::nullopt;
    }
    int64_t tileSize = llvm::divideCeil(dimSize, *totalAxesSize);
    int64_t padded = 0;
    int64_t currentAxisStride = 0;
    if (llvm::MulOverflow(tileSize, *totalAxesSize, padded) ||
        llvm::MulOverflow(cumulativeDimSize, tileSize, currentAxisStride)) {
      return std::nullopt;
    }
    for (int64_t j = static_cast<int64_t>(axes.size()) - 1; j >= 0; --j) {
      axisStrides.push_back({axes[j], currentAxisStride});
      if (j > 0 && llvm::MulOverflow(currentAxisStride, axes[j].getSize(mesh),
                                     currentAxisStride)) {
        return std::nullopt;
      }
    }
    if (llvm::MulOverflow(cumulativeDimSize, padded, cumulativeDimSize)) {
      return std::nullopt;
    }
  }
  llvm::stable_sort(axisStrides, [](const auto& a, const auto& b) {
    return a.stride < b.stride;
  });
  SmallVector<AxisStrideInfo> merged;
  for (const auto& entry : axisStrides) {
    if (!merged.empty()) {
      auto& back = merged.back();
      int64_t mergedStride = 0;
      if (entry.axis.canMerge(back.axis) &&
          !llvm::MulOverflow(back.stride, back.axis.getSize(mesh),
                             mergedStride) &&
          entry.stride == mergedStride) {
        back.axis = entry.axis.merge(back.axis, mesh);
        continue;
      }
    }
    merged.push_back(entry);
  }
  return ExactGroupStrides{prefixPadded, std::move(merged)};
}

// Returns whether a non-passthrough reshape group has identical exact
// group-local padded volume and linear axis strides without interior holes.
bool isExactGroupEquivalent(const ReshapeGroupInfo& group,
                            TensorShardingAttr s1, RankedTensorType rt1,
                            TensorShardingAttr s2, RankedTensorType rt2,
                            MeshAttr mesh) {
  std::optional<ExactGroupStrides> strides1 = getGroupExactAxisStrides(
      s1, rt1, mesh, group.inStartDim, group.inLastDim);
  std::optional<ExactGroupStrides> strides2 = getGroupExactAxisStrides(
      s2, rt2, mesh, group.outStartDim, group.outLastDim);
  if (!strides1 || !strides2 ||
      strides1->paddedVolume != strides2->paddedVolume ||
      strides1->axisStrides.size() != strides2->axisStrides.size()) {
    return false;
  }
  for (auto [a, b] :
       llvm::zip_equal(strides1->axisStrides, strides2->axisStrides)) {
    if (a.axis != b.axis || a.stride != b.stride) {
      return false;
    }
  }
  return true;
}

// Extracts minor-to-major axis alignment infos within a non-passthrough reshape
// group [startDim, lastDim) for allowNonDivisible=true, returning std::nullopt
// if any axis is preceded by axes that already exhaust its dimension size.
std::optional<SmallVector<GroupAxisInfo>> getGroupNonDivisibleAxes(
    TensorShardingAttr sharding, RankedTensorType type, MeshAttr mesh,
    int64_t startDim, int64_t lastDim) {
  SmallVector<int64_t> baseLocalPrefixes(lastDim - startDim, 1);
  for (int64_t d = startDim + 1; d < lastDim; ++d) {
    baseLocalPrefixes[d - startDim] =
        baseLocalPrefixes[d - 1 - startDim] * type.getDimSize(d - 1);
  }

  SmallVector<GroupAxisInfo> axisInfos;
  for (int64_t d = lastDim - 1; d >= startDim; --d) {
    ArrayRef<AxisRefAttr> axes = sharding.getDimShardings()[d].getAxes();
    if (axes.empty()) {
      continue;
    }
    int64_t dimSize = type.getDimSize(d);
    int64_t baseLocalPrefix = baseLocalPrefixes[d - startDim];
    std::optional<int64_t> checkedAxesSize = getCheckedAxesSize(axes, mesh);
    if (dimSize <= 0 || !checkedAxesSize) {
      return std::nullopt;
    }
    int64_t axesUpToJ = *checkedAxesSize;
    for (int64_t j = static_cast<int64_t>(axes.size()) - 1; j >= 0; --j) {
      int64_t axisSize = axes[j].getSize(mesh);
      int64_t strictlyPreceding = axesUpToJ / axisSize;
      // Exhausting dimSize strictly before an axis leaves non-zero coordinates
      // all padding (or shards a size-1 dim inside a non-passthrough group).
      if (strictlyPreceding >= dimSize) {
        return std::nullopt;
      }
      axisInfos.push_back(
          {axes[j], baseLocalPrefix * strictlyPreceding,
           dimSize % strictlyPreceding == 0 ? dimSize / strictlyPreceding : 0,
           axesUpToJ > dimSize});
      axesUpToJ = strictlyPreceding;
    }
  }

  SmallVector<GroupAxisInfo> merged;
  for (const GroupAxisInfo& entry : axisInfos) {
    if (!merged.empty()) {
      GroupAxisInfo& back = merged.back();
      // Block merges across an oversharded minor sub-axis (which leaves an
      // interior padding hole so explicit resharding trims to the divisible
      // sub-axis prefix rather than falling back to full replication) or
      // non-contiguous gaps between dimensions. Distinct multi-axis shardings
      // are not merged here and remain safe because resolve-permutation-factors
      // still validates HALO/replication fallback.
      int64_t expectedBackPrefix = 0;
      if (entry.axis.canMerge(back.axis) && !back.isOversharded &&
          entry.remainingDimSize == entry.axis.getSize(mesh) &&
          !llvm::MulOverflow(entry.localPrefixSize, entry.remainingDimSize,
                             expectedBackPrefix) &&
          back.localPrefixSize == expectedBackPrefix) {
        back.axis = entry.axis.merge(back.axis, mesh);
        back.localPrefixSize = entry.localPrefixSize;
        back.isMerged = true;
        continue;
      }
    }
    merged.push_back(entry);
  }
  return merged;
}

// Returns whether a passthrough reshape group has equivalent shardings.
// Requires exact per-dimension size and axis matches when group lengths match,
// or requires all size-1 dimensions to be unsharded and the single non-trivial
// dimension (if any) to have identical axes.
bool isPassthroughGroupEquivalent(const ReshapeGroupInfo& group,
                                  TensorShardingAttr s1, RankedTensorType rt1,
                                  TensorShardingAttr s2, RankedTensorType rt2) {
  int64_t inLen = group.inLastDim - group.inStartDim;
  int64_t outLen = group.outLastDim - group.outStartDim;
  if (inLen == outLen) {
    bool allMatch = true;
    for (int64_t k = 0; k < inLen; ++k) {
      int64_t inDim = group.inStartDim + k;
      int64_t outDim = group.outStartDim + k;
      if (rt1.getDimSize(inDim) != rt2.getDimSize(outDim) ||
          s1.getDimShardings()[inDim].getAxes() !=
              s2.getDimShardings()[outDim].getAxes()) {
        allMatch = false;
        break;
      }
    }
    if (allMatch) {
      return true;
    }
  }

  auto getSingleNontrivialAxes =
      [](int64_t startDim, int64_t lastDim, TensorShardingAttr sharding,
         RankedTensorType type) -> std::optional<ArrayRef<AxisRefAttr>> {
    ArrayRef<AxisRefAttr> nontrivialAxes;
    for (int64_t d = startDim; d < lastDim; ++d) {
      ArrayRef<AxisRefAttr> axes = sharding.getDimShardings()[d].getAxes();
      if (type.getDimSize(d) == 1) {
        if (!axes.empty()) {
          return std::nullopt;
        }
      } else {
        nontrivialAxes = axes;
      }
    }
    return nontrivialAxes;
  };
  std::optional<ArrayRef<AxisRefAttr>> inAxes =
      getSingleNontrivialAxes(group.inStartDim, group.inLastDim, s1, rt1);
  std::optional<ArrayRef<AxisRefAttr>> outAxes =
      getSingleNontrivialAxes(group.outStartDim, group.outLastDim, s2, rt2);
  return inAxes && outAxes && *inAxes == *outAxes;
}

}  // namespace

bool ReshapeGroupInfo::hasIndivisibility(ArrayRef<int64_t> paddedInputShape,
                                         ArrayRef<int64_t> paddedOutputShape,
                                         RankedTensorType inType,
                                         RankedTensorType outType) const {
  auto checkDims = [&](int64_t startDim, int64_t lastDim,
                       ArrayRef<int64_t> paddedShape, RankedTensorType type) {
    for (int64_t d = startDim; d < lastDim; ++d) {
      if (paddedShape[d] != type.getDimSize(d)) {
        return true;
      }
    }
    return false;
  };
  return checkDims(inStartDim, inLastDim, paddedInputShape, inType) ||
         checkDims(outStartDim, outLastDim, paddedOutputShape, outType);
}

bool ReshapeGroupInfo::hasIndivisibility(TensorShardingAttr inSharding,
                                         TensorShardingAttr outSharding,
                                         MeshAttr mesh, RankedTensorType inType,
                                         RankedTensorType outType) const {
  if (!mesh || mesh.isSingleDevice()) {
    return false;
  }
  auto checkDims = [&](int64_t startDim, int64_t lastDim,
                       TensorShardingAttr sharding, RankedTensorType type) {
    for (int64_t d = startDim; d < lastDim; ++d) {
      std::optional<int64_t> sc =
          getCheckedAxesSize(sharding.getDimShardings()[d].getAxes(), mesh);
      if (!sc) {
        return true;
      }
      if (*sc > 1 && type.getDimSize(d) % *sc != 0) {
        return true;
      }
    }
    return false;
  };
  return checkDims(inStartDim, inLastDim, inSharding, inType) ||
         checkDims(outStartDim, outLastDim, outSharding, outType);
}

SmallVector<AxisRefAttr> ReshapeGroupInfo::getAllAxisRefs(
    TensorShardingAttr inSharding, TensorShardingAttr outSharding) const {
  SmallVector<AxisRefAttr> axisRefs;
  for (int64_t d = inStartDim; d < inLastDim; ++d) {
    for (AxisRefAttr axis : inSharding.getDimShardings()[d].getAxes()) {
      axisRefs.push_back(axis);
    }
  }
  for (int64_t d = outStartDim; d < outLastDim; ++d) {
    for (AxisRefAttr axis : outSharding.getDimShardings()[d].getAxes()) {
      axisRefs.push_back(axis);
    }
  }
  return axisRefs;
}

int64_t ReshapeGroupInfo::getInVolume(ArrayRef<int64_t> shape) const {
  return std::accumulate(shape.begin() + inStartDim, shape.begin() + inLastDim,
                         1LL, std::multiplies<int64_t>());
}

int64_t ReshapeGroupInfo::getOutVolume(ArrayRef<int64_t> shape) const {
  return std::accumulate(shape.begin() + outStartDim,
                         shape.begin() + outLastDim, 1LL,
                         std::multiplies<int64_t>());
}

SmallVector<ReshapeGroupInfo> buildReshapeGroupInfos(RankedTensorType inType,
                                                     RankedTensorType outType) {
  SmallVector<ReshapeGroupInfo> groups;
  int64_t inRank = inType.getRank();
  int64_t outRank = outType.getRank();

  int64_t inDim = 0;
  int64_t outDim = 0;

  auto countNonOneDims = [](RankedTensorType type, int64_t start,
                            int64_t last) {
    int64_t count = 0;
    for (int64_t d = start; d < last; ++d) {
      if (type.getDimSize(d) != 1) {
        count++;
      }
    }
    return count;
  };

  if (!inType.hasStaticShape() || !outType.hasStaticShape() ||
      inType.getNumElements() != outType.getNumElements() ||
      inType.getNumElements() == 0) {
    ReshapeGroupInfo g;
    g.inStartDim = 0;
    g.inLastDim = inRank;
    g.outStartDim = 0;
    g.outLastDim = outRank;
    g.numInNontrivialDims = countNonOneDims(inType, 0, inRank);
    g.numOutNontrivialDims = countNonOneDims(outType, 0, outRank);
    return {g};
  }

  while (inDim < inRank || outDim < outRank) {
    int64_t inStart = inDim;
    int64_t outStart = outDim;

    int64_t inProd = inDim < inRank ? inType.getDimSize(inDim++) : 1;
    int64_t outProd = outDim < outRank ? outType.getDimSize(outDim++) : 1;

    while (inProd != outProd) {
      if (inProd < outProd) {
        SDY_CHECK(inDim < inRank);
        inProd *= inType.getDimSize(inDim++);
      } else {
        SDY_CHECK(outDim < outRank);
        outProd *= outType.getDimSize(outDim++);
      }
    }

    ReshapeGroupInfo g;
    g.inStartDim = inStart;
    g.inLastDim = inDim;
    g.outStartDim = outStart;
    g.outLastDim = outDim;
    g.numInNontrivialDims = countNonOneDims(inType, inStart, inDim);
    g.numOutNontrivialDims = countNonOneDims(outType, outStart, outDim);

    if (inDim - inStart > 1) {
      SDY_CHECK(inType.getDimSize(inDim - 1) != 1);
    }
    if (outDim - outStart > 1) {
      SDY_CHECK(outType.getDimSize(outDim - 1) != 1);
    }

    groups.push_back(g);
  }

  return groups;
}

bool isReshapeGroupEquivalent(const ReshapeGroupInfo& group,
                              TensorShardingAttr s1, RankedTensorType rt1,
                              TensorShardingAttr s2, RankedTensorType rt2,
                              MeshAttr mesh, bool allowNonDivisible) {
  if (!s1 || !s2 || !mesh || !rt1.hasStaticShape() || !rt2.hasStaticShape() ||
      rt1.getEncoding() || rt2.getEncoding() ||
      rt1.getNumElements() != rt2.getNumElements()) {
    return false;
  }
  if (mesh.isSingleDevice()) {
    return s1 == s2;
  }
  if (s1.getRank() != rt1.getRank() || s2.getRank() != rt2.getRank()) {
    return false;
  }
  if (rt1.getNumElements() == 0) {
    return (s1 == s2 && rt1 == rt2) ||
           (isFullyReplicated(s1) && isFullyReplicated(s2));
  }
  if (group.isPassthrough()) {
    return isPassthroughGroupEquivalent(group, s1, rt1, s2, rt2);
  }
  if (isExactGroupEquivalent(group, s1, rt1, s2, rt2, mesh)) {
    return true;
  }
  if (!allowNonDivisible) {
    return false;
  }

  std::optional<SmallVector<GroupAxisInfo>> axes1 = getGroupNonDivisibleAxes(
      s1, rt1, mesh, group.inStartDim, group.inLastDim);
  std::optional<SmallVector<GroupAxisInfo>> axes2 = getGroupNonDivisibleAxes(
      s2, rt2, mesh, group.outStartDim, group.outLastDim);
  if (!axes1 || !axes2 || axes1->size() != axes2->size()) {
    return false;
  }
  for (auto [a, b] : llvm::zip_equal(*axes1, *axes2)) {
    // Keep an oversharded full/unmerged axis distinct from merged sub-axes
    // so indivisible sub-axis splits trigger prefix resharding instead of
    // passing through as equivalent. Distinct multi-axis shardings do not
    // merge and are handled safely downstream by resolve-permutation-factors.
    bool overshardedVsMerged =
        (a.isOversharded && b.isMerged) || (b.isOversharded && a.isMerged);
    if (a.axis != b.axis || a.localPrefixSize != b.localPrefixSize ||
        overshardedVsMerged) {
      return false;
    }
  }
  return true;
}

bool isShardingEquivalentAcrossReshapes(TensorShardingAttr s1, Type t1,
                                        TensorShardingAttr s2, Type t2,
                                        Operation* op, bool allowNonDivisible) {
  if (s1 == s2 && t1 == t2) {
    return true;
  }
  if (!s1 || !s2 || s1.getMeshOrRef() != s2.getMeshOrRef()) {
    return false;
  }
  if (s1.getReplicatedAxes() != s2.getReplicatedAxes() ||
      s1.getUnreducedAxes() != s2.getUnreducedAxes() ||
      s1.getReductionOp() != s2.getReductionOp()) {
    return false;
  }

  auto rt1 = dyn_cast<RankedTensorType>(t1);
  auto rt2 = dyn_cast<RankedTensorType>(t2);
  if (!rt1 || !rt2) {
    return false;
  }

  // Skip optimization if there is an explicit layout in the tensors.
  // The group stride calculation below assumes a default row-major layout.
  if (rt1.getEncoding() || rt2.getEncoding()) {
    return false;
  }

  if (!rt1.hasStaticShape() || !rt2.hasStaticShape() ||
      rt1.getNumElements() != rt2.getNumElements()) {
    return false;
  }

  MeshAttr mesh = s1.getMesh(op);
  if (!mesh) {
    return false;
  }

  if (mesh.isSingleDevice()) {
    return s1 == s2;
  }

  if (s1.getRank() != rt1.getRank() || s2.getRank() != rt2.getRank()) {
    return false;
  }

  if (rt1.getNumElements() == 0) {
    return isFullyReplicated(s1) && isFullyReplicated(s2);
  }

  for (const ReshapeGroupInfo& group : buildReshapeGroupInfos(rt1, rt2)) {
    if (!isReshapeGroupEquivalent(group, s1, rt1, s2, rt2, mesh,
                                  allowNonDivisible)) {
      return false;
    }
  }
  return true;
}

}  // namespace sdy
}  // namespace mlir
