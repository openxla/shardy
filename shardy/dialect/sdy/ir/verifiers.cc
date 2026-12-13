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

#include "shardy/dialect/sdy/ir/verifiers.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"

namespace mlir {
namespace sdy {

namespace {

using func::FuncOp;
using ::llvm::SmallDenseMap;
using ::llvm::SmallDenseSet;

// Mapping between a manual axis to the ManualComputationOp whose body is manual
// on it.
using ManualAxisToOwner =
    SmallVector<std::pair<AxisRefAttr, ManualComputationOp>>;

using EmitErrorFn = std::function<InFlightDiagnostic(StringRef)>;

EmitErrorFn getEmitErrorFn(Operation* op) {
  return [op](StringRef msg) { return op->emitOpError(msg); };
}

EmitErrorFn getEmitValueInRangeErrorFn(EmitErrorFn emitError, int64_t numValues,
                                       int64_t index) {
  return [=](StringRef msg) {
    if (numValues == 1) {
      return emitError("- ") << msg;
    }
    return emitError("") << index << " - " << msg;
  };
}

// Looks up the `MeshAttr` that `sharding` is associated with, using the given
// `op`.
//
// As opposed to `sharding.getMesh(op)`, this function avoids creating or using
// a `SymbolTable`, which might cause a tsan race condition.
MeshAttr getMeshSafe(TensorShardingAttr sharding, Operation* op) {
  if (auto mesh = dyn_cast<MeshAttr>(sharding.getMeshOrRef())) {
    return mesh;
  }
  for (auto meshOp : op->getParentOfType<ModuleOp>().getOps<MeshOp>()) {
    if (meshOp.getName() == sharding.getMeshName()) {
      return meshOp.getMeshAttr();
    }
  }
  return nullptr;
}

// Verifies the following for `axisRefs`:
//
// - All axis names are present in `axisNameToSize`.
// - There are no duplicate axis-refs, or an axis-ref that is already present in
//   `seenAxisRefs`.
// - No two adjacent axis-refs are consecutive sub-axes of that same full axis,
//   i.e., they can be merged into one sub-axis or the full axis.
LogicalResult verifyAxisRefList(
    ArrayRef<AxisRefAttr> axisRefs,
    const SmallDenseMap<StringRef, int64_t>& axisNameToSize,
    SmallDenseSet<AxisRefAttr>& seenAxisRefs,
    SmallDenseMap<StringRef, SmallVector<AxisRefAttr>>& axisNameToSubAxes,
    EmitErrorFn emitError) {
  AxisRefAttr prevSubAxisRef;
  for (AxisRefAttr axisRef : axisRefs) {
    StringRef axisName = axisRef.getName();
    if (!axisNameToSize.contains(axisName)) {
      return emitError("unknown axis name: \"") << axisName << "\"";
    }
    if (!seenAxisRefs.insert(axisRef).second) {
      return emitError("duplicate axis ref: ") << axisRef.toString();
    }
    if (!axisRef.getSubAxisInfo()) {
      prevSubAxisRef = axisRef;
      continue;
    }

    axisNameToSubAxes[axisName].push_back(axisRef);
    // Note that we ignore invalid cases where two sub-axes overlap, since
    // it will be checked below.
    if (prevSubAxisRef && prevSubAxisRef.canMerge(axisRef)) {
      return emitError("two consecutive sub-axes can be merged: ")
             << prevSubAxisRef.toString() << ", " << axisRef.toString();
    }
    prevSubAxisRef = axisRef;
  }

  return success();
}

// Same as `verifyAxisRefList`, but also verifies that the axis-refs are sorted
// w.r.t. `mesh`.
LogicalResult verifySortedAxisRefList(
    ArrayRef<AxisRefAttr> axisRefs,
    const SmallDenseMap<StringRef, int64_t>& axisNameToSize,
    SmallDenseSet<AxisRefAttr>& seenAxisRefs,
    SmallDenseMap<StringRef, SmallVector<AxisRefAttr>>& axisNameToSubAxes,
    EmitErrorFn emitError, MeshAttr mesh, StringRef axisRefsName) {
  if (!llvm::is_sorted(axisRefs, AxisRefAttr::getMeshComparator(mesh))) {
    return emitError(axisRefsName) << " axes are not ordered w.r.t. mesh";
  }
  return verifyAxisRefList(axisRefs, axisNameToSize, seenAxisRefs,
                           axisNameToSubAxes, emitError);
}

// Verifies the following for each sub-axis in `subAxes`:
//
// - Its pre-size is at least 1.
// - Its size is greater than 1.
// - Its next pre-size must divide the size of the full axis, i.e., both its
//   pre-size and size divide the size of the full axis, and the sub-axis
//   doesn't go beyond the full axis.
// - The size of the sub-axis isn't equal to the size of the full axis, in which
//   case the full axis should be used instead.
// - It doesn't overlap with any other sub-axis or the full axis, if it's
//   present in `seenAxisRefs`.
//
// NOTE: this method assumes `subAxes` is sorted.
LogicalResult verifySubAxes(ArrayRef<AxisRefAttr> subAxes, StringRef axisName,
                            int64_t axisSize,
                            const SmallDenseSet<AxisRefAttr>& seenAxisRefs,
                            EmitErrorFn emitError) {
  if (!subAxes.empty() && seenAxisRefs.contains(AxisRefAttr::get(
                              subAxes.front().getContext(), axisName))) {
    return emitError("both sub-axis and full-axis are used for axis name: \"")
           << axisName << "\"";
  }

  AxisRefAttr prevSubAxis;
  for (AxisRefAttr subAxis : subAxes) {
    SubAxisInfoAttr subAxisInfo = subAxis.getSubAxisInfo();
    if (subAxisInfo.getPreSize() < 1) {
      return emitError("sub-axis pre-size must be at least 1: ")
             << subAxis.toString();
    }
    if (subAxisInfo.getSize() <= 1) {
      return emitError("sub-axis sizes must be greater than 1: ")
             << subAxis.toString();
    }
    if (axisSize % subAxisInfo.getNextPreSize() != 0) {
      return emitError("sub-axis next pre-size ")
             << subAxisInfo.getNextPreSize()
             << " doesn't divide the size of the full "
                "axis "
             << axisSize << ": " << subAxis.toString();
    }
    if (subAxisInfo.getSize() == axisSize) {
      return emitError("sub-axis size is equal to the full axis size: ")
             << subAxis.toString();
    }

    int64_t prevSubAxisNextPreSize =
        prevSubAxis ? prevSubAxis.getSubAxisInfo().getNextPreSize() : 1;

    if (prevSubAxisNextPreSize > subAxisInfo.getPreSize()) {
      return emitError("overlapping sub-axes: ")
             << prevSubAxis.toString() << ", " << subAxis.toString();
    }
    prevSubAxis = subAxis;
  }

  return success();
}

LogicalResult verifySubAxes(
    SmallDenseMap<StringRef, SmallVector<AxisRefAttr>>& axisNameToSubAxes,
    const SmallDenseMap<StringRef, int64_t>& axisNameToSize,
    const SmallDenseSet<AxisRefAttr>& seenAxisRefs, EmitErrorFn emitError) {
  for (auto& [axisName, subAxes] : axisNameToSubAxes) {
    int64_t axisSize = axisNameToSize.lookup(axisName);
    // We need to sort the sub-axes since this is assumed by `verifySubAxes`.
    llvm::sort(subAxes);
    if (failed(verifySubAxes(subAxes, axisName, axisSize, seenAxisRefs,
                             emitError))) {
      return failure();
    }
  }
  return success();
}

// ManualComputations op are allowed to be nested within each other. However,
// they cannot operate on overlapping manual axes. This function creates a
// mapping from a manual mesh axis to the corresponding ManualComputationOp that
// operates on it to help with verifying this is the case.
ManualAxisToOwner getParentManualComputationOps(Operation* op) {
  ManualAxisToOwner alreadyManualAxes;
  auto parent = op->getParentOfType<ManualComputationOp>();
  while (parent) {
    for (AxisRefAttr axis : parent.getManualAxes()) {
      alreadyManualAxes.emplace_back(axis, parent);
    }
    parent = parent->getParentOfType<ManualComputationOp>();
  }
  return alreadyManualAxes;
}

LogicalResult emitBoundAxisInManualComputationError(EmitErrorFn emitError,
                                                    AxisRefAttr boundAxis,
                                                    Location parentLoc) {
  return (emitError("operates on axis ")
          << boundAxis.toString()
          << " which is already bound by a parent sdy.manual_computation "
             "op")
             .attachNote(parentLoc)
         << "parent bounding this axis as manual";
}

// Verifies the following for `shardingAttr`:
//
// If `type` isn't a `ShapedType`, the sharding must have rank 0 and no
// replicated axes.
//
// - `mesh` is present (can only be missing if referenced by name).
// - The tensor should have a rank.
// - The number of dimension shardings is equal to the rank of the tensor.
// - Replicated axes are ordered w.r.t. `mesh` (see
//   AxisRefAttr::getMeshComparator).
// - Unreduced axes are ordered w.r.t. `mesh` (see
//   AxisRefAttr::getMeshComparator).
// - All dimension shardings, replicated axes, and unreduced axes are each a
//   valid axis-ref list (see `verifyAxisRefList`).
// - All sub-axes in `shardingAttr` (see `verifySubAxes`).
// - There are no duplicate axis-refs or sub-axes that overlap with one another
//   across all fields.
// - If `alreadyManualAxes` is not empty, then it verifies that when
//   shardingAttr is inside a ManualComputationOp (possibly
//   nested), then it only operates on axes not already marked as manual.
// - If a dimension sharding has a priority:
//     -- The priority is greater than or equal to 0.
//     -- The dimension has at least one axis if it is closed.
// - If `checkDivisibility` is true, verifies that each dimension size
//   is divisible by its sharded size.
LogicalResult verifyTensorShardingAttr(TensorShardingAttr shardingAttr,
                                       Type type, MeshAttr mesh,
                                       EmitErrorFn emitError,
                                       bool checkDivisibility,
                                       ManualAxisToOwner alreadyManualAxes) {
  if (!mesh) {
    // We can assume the sharding has a mesh symbol name.
    return emitError("unknown mesh: ") << shardingAttr.getMeshSymName();
  }
  if (mesh.isSingleDevice() || (!type && shardingAttr.isFullyReplicated())) {
    // A single-device sharding says that this op should be executed on a single
    // device. Skip checking against the type of the op. Just make sure there
    // are no dimension shardings and replicated axes.
    if (shardingAttr.getRank() != 0 ||
        !shardingAttr.getReplicatedAxes().empty() ||
        !shardingAttr.getUnreducedAxes().empty()) {
      return emitError(
          "a single-device sharding can only have a sharding with rank 0 and "
          "no replicated or unreduced axes.");
    }
    return success();
  }
  auto tensorType = dyn_cast<ShapedType>(type);
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    if (tupleType.size() != 1) {
      return emitError("ops can only have a sharding for a tuple of size 1: ")
             << tupleType;
    }
    tensorType = dyn_cast<ShapedType>(tupleType.getType(0));
  }
  if (!tensorType) {
    if (shardingAttr.getRank() != 0 ||
        !shardingAttr.getReplicatedAxes().empty() ||
        !shardingAttr.getUnreducedAxes().empty()) {
      return emitError(
                 "non-shaped tensors can only have a sharding with rank 0 ")
             << "and no replicated or unreduced axes. type: " << type
             << ", sharding: " << shardingAttr;
    }
    return success();
  }

  if (!tensorType.hasRank()) {
    return emitError("only ranked tensors can have a sharding. ")
           << "type: " << type;
  }

  int64_t rank = tensorType.getRank();
  if (shardingAttr.getRank() != rank) {
    return emitError("sharding doesn't match tensor rank: ")
           << shardingAttr.getRank() << " != " << rank;
  }

  SmallDenseMap<StringRef, int64_t> axisNameToSize = mesh.getAxisNameToSize();

  // Verify dimension shardings
  SmallDenseSet<AxisRefAttr> seenAxisRefs;
  SmallDenseMap<StringRef, SmallVector<AxisRefAttr>> axisNameToSubAxes;
  for (auto [dim, dimShardingAndSize] : llvm::enumerate(llvm::zip_equal(
           shardingAttr.getDimShardings(), tensorType.getShape()))) {
    auto [dimSharding, dimSize] = dimShardingAndSize;

    if (dimSharding.getPriority()) {
      if (dimSharding.getPriority().value() < 0) {
        return emitError("dim ") << dim << " has a negative priority";
      }
      if (dimSharding.getIsClosed() && dimSharding.emptyAxes()) {
        return emitError("dim ")
               << dim << " is empty and closed but has a priority";
      }
    }

    if (failed(verifyAxisRefList(dimSharding.getAxes(), axisNameToSize,
                                 seenAxisRefs, axisNameToSubAxes, emitError))) {
      return failure();
    }

    if (dimSize == ShapedType::kDynamic) {
      continue;
    }

    if (checkDivisibility) {
      int64_t shardedSize = dimSharding.getShardedSize(mesh);
      if (dimSize % shardedSize != 0) {
        return emitError("dim ")
               << dim << " with size " << dimSize
               << " is not divisible by its sharded size " << shardedSize;
      }
    }
  }

  // Verify replicated axes
  if (failed(verifySortedAxisRefList(
          shardingAttr.getReplicatedAxes(), axisNameToSize, seenAxisRefs,
          axisNameToSubAxes, emitError, mesh, "replicated"))) {
    return failure();
  }

  // Verify unreduced axes
  if (failed(verifySortedAxisRefList(
          shardingAttr.getUnreducedAxes(), axisNameToSize, seenAxisRefs,
          axisNameToSubAxes, emitError, mesh, "unreduced"))) {
    return failure();
  }

  // Verify all sub-axes are valid.
  if (failed(verifySubAxes(axisNameToSubAxes, axisNameToSize, seenAxisRefs,
                           emitError))) {
    return failure();
  }

  // Verify all sharding and replicated axes don't already exist as a manual
  // axis due to a parent ManualComputationOp.
  if (!alreadyManualAxes.empty()) {
    if (shardingAttr.anyOfAxisRef([&](AxisRefAttr axis) {
          for (const auto& [manualAxis, parent] : alreadyManualAxes) {
            if (axis.overlaps(manualAxis)) {
              return emitBoundAxisInManualComputationError(emitError, axis,
                                                           parent->getLoc())
                  .failed();
            }
          }
          return false;
        })) {
      return failure();
    }
  }

  return success();
}

// Same as the overload above, but gets `alreadyManualAxes` from the given `op`.
LogicalResult verifyTensorShardingAttr(TensorShardingAttr shardingAttr,
                                       Type type, Operation* op, MeshAttr mesh,
                                       EmitErrorFn emitError) {
  return verifyTensorShardingAttr(shardingAttr, type, mesh, emitError,
                                  /*checkDivisibility=*/false,
                                  getParentManualComputationOps(op));
}

// Same as the overload above, but looks up the mesh using the given `op`.
LogicalResult verifyTensorShardingAttr(TensorShardingAttr shardingAttr,
                                       Type type, Operation* op,
                                       EmitErrorFn emitError) {
  return verifyTensorShardingAttr(shardingAttr, type, op,
                                  getMeshSafe(shardingAttr, op), emitError);
}

// Same as the overload above, but looks up the mesh using the given
// `symbolTable`.
LogicalResult verifyTensorShardingAttr(TensorShardingAttr shardingAttr,
                                       Type type, Operation* op,
                                       const SymbolTable& symbolTable,
                                       EmitErrorFn emitError) {
  return verifyTensorShardingAttr(shardingAttr, type, op,
                                  shardingAttr.getMesh(symbolTable), emitError);
}

// Same as the overload above, but takes a `SymbolTableCollection` instead of a
// `SymbolTable`.
LogicalResult verifyTensorShardingAttr(
    TensorShardingAttr shardingAttr, Type type, Operation* op,
    SymbolTableCollection& symbolTableCollection, EmitErrorFn emitError) {
  return verifyTensorShardingAttr(
      shardingAttr, type, op,
      symbolTableCollection.getSymbolTable(op->getParentOfType<ModuleOp>()),
      emitError);
}

// Verifies the following for `shardingPerValueAttr`:
//
// - The number of tensor shardings is equal to the number of tensors (size of
//   `types`).
// - All shardings are valid (see `verifyTensorShardingAttr`).
// TODO(bartchr): relax this to allow different meshes when the op is a dataflow
// op
LogicalResult verifyTensorShardingPerValueAttr(
    TensorShardingPerValueAttr shardingPerValueAttr, TypeRange types,
    Operation* op, EmitErrorFn emitError,
    std::function<MeshAttr(TensorShardingAttr)> getMeshAttr) {
  ArrayRef<TensorShardingAttr> shardingsPerValue =
      shardingPerValueAttr.getShardings();
  if (types.empty() && shardingsPerValue.size() == 1) {
    TensorShardingAttr firstSharding = shardingsPerValue.front();
    MeshAttr mesh = getMeshAttr(firstSharding);
    if ((mesh && mesh.isSingleDevice()) || firstSharding.isFullyReplicated()) {
      return verifyTensorShardingAttr(
          firstSharding, Type(), op, mesh,
          getEmitValueInRangeErrorFn(emitError, types.size(), /*index=*/0));
    }
  }
  if (shardingsPerValue.size() != types.size()) {
    return emitError("shardings don't match number of values: ")
           << shardingsPerValue.size() << " shardings" << " vs " << types.size()
           << " values";
  }

  for (auto [index, entry] :
       llvm::enumerate(llvm::zip(shardingsPerValue, types))) {
    EmitErrorFn valueEmitError =
        getEmitValueInRangeErrorFn(emitError, types.size(), index);
    auto [shardingAttr, resultType] = entry;
    if (failed(verifyTensorShardingAttr(shardingAttr, resultType, op,
                                        getMeshAttr(shardingAttr),
                                        valueEmitError))) {
      return failure();
    }
  }

  return success();
}

// Same as overload above, but takes a `SymbolTable` to find meshes.
LogicalResult verifyTensorShardingPerValueAttr(
    TensorShardingPerValueAttr shardingPerValueAttr, TypeRange types,
    Operation* op, const SymbolTable& symbolTable, EmitErrorFn emitError) {
  return verifyTensorShardingPerValueAttr(
      shardingPerValueAttr, types, op, emitError,
      [&](TensorShardingAttr sharding) {
        return sharding.getMesh(symbolTable);
      });
}

// Same as overload above, but takes an `op` to find meshes.
LogicalResult verifyTensorShardingPerValueAttr(
    TensorShardingPerValueAttr shardingPerValueAttr, TypeRange types,
    Operation* op, EmitErrorFn emitError) {
  return verifyTensorShardingPerValueAttr(
      shardingPerValueAttr, types, op, emitError,
      [&](TensorShardingAttr sharding) { return getMeshSafe(sharding, op); });
}

// Verifies an attribute of either a function argument or result.
LogicalResult verifyFuncAttribute(FuncOp funcOp, NamedAttribute attr, Type type,
                                  int64_t index, StringRef valueKindStr) {
  EmitErrorFn emitError = [=](StringRef msg) {
    return funcOp->emitOpError(valueKindStr) << " " << index << " - " << msg;
  };
  if (attr.getName() == kShardingAttr) {
    auto sharding = dyn_cast<TensorShardingAttr>(attr.getValue());
    if (!sharding) {
      return emitError(
          "should have a sharding attribute of type TensorShardingAttr");
    }
    return verifyTensorShardingAttr(sharding, type, funcOp, emitError);
  }
  return success();
}

// Verifies the following for `mappings`:
//
// - Number of mappings and types match.
// - There is at least one mapping (can't have a rule for an op with no
//   operands/results).
// - Rank of each `TensorMappingAttr` matches the rank of the corresponding
//   tensor type.
// - No duplicate factor indices in each `TensorMappingAttr`.
// - Per `DimMappingAttr`:
//   * There is at least one factor index.
//   * Factor indices must be in range [0, `factorSizes.size()`).
//   * If there are multiple factors, none of them can have size 1.
LogicalResult verifyShardingRuleMapping(Operation* op, TypeRange types,
                                        ArrayRef<TensorMappingAttr> mappings,
                                        ArrayRef<int64_t> factorSizes,
                                        BitVector& seenFactorIndices,
                                        StringRef valueKindStr) {
  if (types.size() != mappings.size()) {
    return op->emitOpError("number of ")
           << valueKindStr << "s and mappings must match: " << types.size()
           << " != " << mappings.size();
  }

  if (mappings.empty()) {
    return op->emitOpError("number of ")
           << valueKindStr
           << "s mappings cannot be 0. Op sharding rules can only be defined "
              "on operations with at least one operand and result.";
  }
  for (auto [index, typeAndMapping] :
       llvm::enumerate(llvm::zip_equal(types, mappings))) {
    // `seenFactorIndices` helps makes sure we use all factors, while
    // `valueSeenFactorIndices` helps make sure that a specific operand/result
    // doesn't reuse the same factor.
    BitVector valueSeenFactorIndices(factorSizes.size());
    auto [type, mapping] = typeAndMapping;

    EmitErrorFn valueEmitError = getEmitValueInRangeErrorFn(
        [op, valueKindStr](StringRef msg) {
          return op->emitOpError(valueKindStr) << " " << msg;
        },
        types.size(), index);

    auto tensorType = dynCastStaticShapedType(type);
    if (!tensorType) {
      return valueEmitError(
                 "expected a ranked tensor with a static shape. type: ")
             << type;
    }

    if (mapping.getRank() != tensorType.getRank()) {
      return valueEmitError("mapping rank must match: ")
             << mapping.getRank() << " != " << tensorType.getRank();
    }
    for (auto [dimSize, dimMapping] :
         llvm::zip_equal(tensorType.getShape(), mapping.getDimMappings())) {
      ArrayRef<int64_t> factorIndices = dimMapping.getFactorIndices();

      if (factorIndices.empty()) {
        return valueEmitError("dim mapping must have at least one factor");
      }

      int64_t totalFactorSize = 1;
      for (int64_t factorIndex : factorIndices) {
        if (factorIndex < 0 || factorIndex >= factorSizes.size()) {
          return valueEmitError(
                     "expecting factor indices to be within "
                     "0<=...<num_factors; received: ")
                 << factorIndex << ", num_factors: " << factorSizes.size();
        }
        if (valueSeenFactorIndices.test(factorIndex)) {
          return valueEmitError(
              "cannot reuse factors for the same tensor value");
        }
        int64_t factorSize = factorSizes[factorIndex];
        if (factorSize == 1 && factorIndices.size() > 1) {
          return valueEmitError(
              "dim mapping can't have a factor of size 1 if there are "
              "multiple factors");
        }
        totalFactorSize *= factorSize;
        valueSeenFactorIndices.set(factorIndex);
        seenFactorIndices.set(factorIndex);
      }
    }
  }

  return success();
}

// Verifies the following for `indices`.
// 1. It is sorted.
// 2. Its elements are unique.
// 3. Its elements are in range [0, `numFactors`).
LogicalResult indicesSortedUniqueInBound(Operation* op, int64_t numFactors,
                                         ArrayRef<int64_t> indices) {
  if (indices.empty()) {
    return success();
  }

  if (!llvm::is_sorted(indices)) {
    return op->emitOpError("indices of special factors must be sorted");
  }
  if (std::adjacent_find(indices.begin(), indices.end()) != indices.end()) {
    return op->emitOpError("indices of special factors must be unique");
  }

  if (indices.front() < 0) {
    return op->emitOpError("index must be non-negative");
  }
  if (indices.back() >= numFactors) {
    return op->emitOpError("index must be less than ")
           << numFactors << ", got: " << indices.back();
  }

  return success();
}

// Verifies the following for an `OpShardingRuleAttr`:
//
// - All defined factor sizes are used by at least one operand/result mapping.
// - All operand/result mappings are valid (see `verifyShardingRuleMapping`).
LogicalResult verifyOpShardingRuleAttr(OpShardingRuleAttr shardingRule,
                                       Operation* op) {
  ArrayRef<int64_t> factorSizes = shardingRule.getFactorSizes();
  BitVector factorInOperands(shardingRule.getNumFactors());
  if (failed(verifyShardingRuleMapping(
          op, op->getOperandTypes(), shardingRule.getOperandMappings(),
          factorSizes, factorInOperands, "operand"))) {
    return failure();
  }
  BitVector factorInResults(shardingRule.getNumFactors());
  if (failed(verifyShardingRuleMapping(
          op, op->getResultTypes(), shardingRule.getResultMappings(),
          factorSizes, factorInResults, "result"))) {
    return failure();
  }

  BitVector factorInTensors = factorInOperands;
  factorInTensors |= factorInResults;
  if (!factorInTensors.all()) {
    int unsetIndex = factorInTensors.find_first_unset();
    return op->emitOpError("has factor ")
           << factorSymbolString(unsetIndex) << "=" << factorSizes[unsetIndex]
           << " that isn't used in operand and result mappings";
  }

  ArrayRef<int64_t> reductionFactors = shardingRule.getReductionFactors();
  ArrayRef<int64_t> needReplicationFactors =
      shardingRule.getNeedReplicationFactors();
  ArrayRef<int64_t> permutationFactors = shardingRule.getPermutationFactors();

  if (failed(indicesSortedUniqueInBound(op, shardingRule.getNumFactors(),
                                        reductionFactors))) {
    return failure();
  }
  if (failed(indicesSortedUniqueInBound(op, shardingRule.getNumFactors(),
                                        needReplicationFactors))) {
    return failure();
  }
  if (failed(indicesSortedUniqueInBound(op, shardingRule.getNumFactors(),
                                        permutationFactors))) {
    return failure();
  }

  SmallDenseSet<int64_t> specialFactors;
  specialFactors.insert(reductionFactors.begin(), reductionFactors.end());
  specialFactors.insert(needReplicationFactors.begin(),
                        needReplicationFactors.end());
  specialFactors.insert(permutationFactors.begin(), permutationFactors.end());
  if (specialFactors.size() != reductionFactors.size() +
                                   needReplicationFactors.size() +
                                   permutationFactors.size()) {
    return op->emitOpError(
        "a factor can only be in one of the reduction, need replication, or "
        "permutation factor sets");
  }

  if (failed(indicesSortedUniqueInBound(
          op, shardingRule.getNumFactors(),
          shardingRule.getBlockedPropagationFactors()))) {
    return failure();
  }

  // Reduction factors cannot be in results.
  for (int64_t reductionFactor : reductionFactors) {
    if (factorInResults.test(reductionFactor)) {
      return op->emitOpError("reduction factor cannot be in result mappings");
    }
  }

  return success();
}

}  // namespace

LogicalResult MeshAxisAttr::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError, StringRef name,
    int64_t size) {
  if (size <= 0) {
    return emitError() << "axis size must be at least 1, got: " << size;
  }
  return success();
}

LogicalResult MeshAttr::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError,
    ArrayRef<MeshAxisAttr> axes, ArrayRef<int64_t> deviceIds) {
  for (int64_t deviceId : deviceIds) {
    if (deviceId < 0) {
      return emitError() << "device id must be non-negative, got: " << deviceId;
    }
  }

  if (axes.empty()) {
    if (deviceIds.size() > 1) {
      return emitError()
             << "axes is empty and device_ids has more than one element";
    }
    // If `deviceIds.size()` is 0, this is an empty mesh.
    // If `deviceIds.size()` is 1, this is a single-device mesh.
    return success();
  }

  SmallDenseSet<StringRef> seenAxisNames;
  for (MeshAxisAttr axis : axes) {
    if (!seenAxisNames.insert(axis.getName()).second) {
      return emitError() << "duplicate axis name: \"" << axis.getName() << "\"";
    }
  }

  if (deviceIds.empty()) {
    // The default device ids are iota(product(axes)).
    return success();
  }

  // Verify that the product of axis sizes matches the number of explicit device
  // ids.
  int64_t totalDeviceIds = deviceIds.size();
  int64_t totalProductOfAxes = 1;
  for (MeshAxisAttr axis : axes) {
    if (llvm::MulOverflow(totalProductOfAxes, axis.getSize(),
                          totalProductOfAxes)) {
      return emitError() << "total product of axis sizes overflows int64_t "
                            "and cannot match total number of device ids: "
                         << totalDeviceIds;
    }
  }

  if (totalProductOfAxes != totalDeviceIds) {
    return emitError() << "total product of axis sizes must match total number "
                          "of device ids, got: "
                       << totalProductOfAxes << " != " << totalDeviceIds;
  }

  SmallVector<int64_t> sortedDeviceIds(deviceIds.begin(), deviceIds.end());
  llvm::sort(sortedDeviceIds);
  if (!llvm::equal(sortedDeviceIds, llvm::seq<int64_t>(0, totalDeviceIds))) {
    return emitError() << "sorted device ids must be iota(product(axes)), got: "
                       << sortedDeviceIds;
  }

  if (llvm::is_sorted(deviceIds)) {
    return emitError() << "if the ordered device ids are the same as "
                          "iota(product(axes)), no need to specify them for "
                          "simplicity";
  }

  return success();
}

LogicalResult MeshOp::verify() {
  if (!SymbolTable::lookupNearestSymbolFrom(*this, getSymNameAttr())) {
    return emitError() << "Mesh not in symbol table: @" << getSymName();
  }
  // No need to check for duplicate mesh names as this will be verified by the
  // symbol table.
  return success();
}

namespace {

template <typename OpTy>
LogicalResult verifyUnaryShardingOpSymbolUses(
    OpTy op, SymbolTableCollection& symbolTableCollection) {
  if (failed(verifyTensorShardingAttr(op.getSharding(), op.getType(), op,
                                      symbolTableCollection,
                                      getEmitErrorFn(op)))) {
    return failure();
  }
  TensorShardingAttr sourceSharding = mlir::sdy::getSharding(op.getOperand());
  if (!sourceSharding) {
    return success();
  }
  return verifyUnreducedAxesTransition(op, {sourceSharding}, {op.getSharding()},
                                       op.getSharding().getReductionOp(),
                                       sourceSharding.getReductionOp());
}

}  // namespace

LogicalResult ShardingConstraintOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  return verifyUnaryShardingOpSymbolUses(*this, symbolTableCollection);
}

LogicalResult ReshardOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  return verifyUnaryShardingOpSymbolUses(*this, symbolTableCollection);
}

LogicalResult FuncDataFlowEdgeOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  if (!getType().hasStaticShape()) {
    return emitOpError(
               "expected sdy.func_data_flow_edge to have a static-shaped "
               "result. ")
           << "type: " << getType();
  }
  Value operand = getOperand();
  if (!operand) {
    return emitOpError(
        "expected operand of sdy.func_data_flow_edge should be non-null.");
  }
  if (!operand.hasOneUse()) {
    return emitOpError(
        "expected operand of sdy.func_data_flow_edge to have a single user");
  }
  if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
    if (!isa<FuncOp>(blockArg.getOwner()->getParentOp())) {
      return emitOpError(
          "expected operand of sdy.func_data_flow_edge to be a block argument "
          "of a func op.");
    }
  } else {
    OpResult opResult = cast<OpResult>(operand);
    if (!isa_and_present<func::CallOp>(opResult.getDefiningOp())) {
      return emitOpError(
          "expected operand of sdy.func_data_flow_edge to be a result of call "
          "op.");
    }
  }
  return success();
}

LogicalResult DataFlowEdgeOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  if (!getType().hasStaticShape()) {
    return emitOpError(
               "expected sdy.data_flow_edge to have a static-shaped result. ")
           << "type: " << getType();
  }
  if (!getInput().hasOneUse()) {
    return emitOpError(
        "expected input of sdy.data_flow_edge to have a single user");
  }
  if (Operation* depOp = getInput().getDefiningOp();
      depOp && inDialect<SdyDialect>(depOp) &&
      !isa<ShardableDataFlowOpInterface>(depOp)) {
    return emitOpError(
               "expected input of sdy.data_flow_edge to not be defined by an "
               "SdyDialect op (other than an sdy.named_computation).")
               .attachNote(depOp->getLoc())
           << "sdy op defining the input of the sdy.data_flow_edge";
  }
  if (std::optional<TensorShardingAttr> sharding = getSharding();
      sharding && failed(verifyTensorShardingAttr(*sharding, getType(), *this,
                                                  symbolTableCollection,
                                                  getEmitErrorFn(*this)))) {
    return failure();
  }
  return success();
}

namespace {

// Returns the accumulated axes size of a tensor sharding with respect to manual
// axes.
// If an axis in dimShardingAxes belongs to manualAxes, it's an axis
// the user is doing a manual computation on, thus the ManualComputationOp's
// body will have tensors smaller wrt this manual axis.
int64_t accumulatedManualAxesSize(Operation* op,
                                  ArrayRef<AxisRefAttr> dimShardingAxes,
                                  ArrayRef<AxisRefAttr> manualAxes,
                                  MeshAttr mesh) {
  int64_t axesFactor = 1;
  for (AxisRefAttr axisRef : dimShardingAxes) {
    for (AxisRefAttr manualAxis : manualAxes) {
      if (std::optional<AxisRefAttr> overlap = axisRef.getOverlap(manualAxis)) {
        axesFactor *= overlap->getSize(mesh);
      }
    }
  }

  return axesFactor;
}

// Returns a pair of (manualAxis, freeAxis) if a manual axis comes after a free
// axis in `axes`, or `std::nullopt` if all manual axes come before free axes.
// Assumes all axes in `axes` and `manualAxes` have already been verified to
// coexist.
std::optional<std::pair<AxisRefAttr, AxisRefAttr>> findManualAxisAfterFreeAxis(
    ArrayRef<AxisRefAttr> axes, ArrayRef<AxisRefAttr> manualAxes,
    MeshAttr mesh) {
  std::optional<AxisRefAttr> lastFreeAxis;
  for (AxisRefAttr axisRef : axes) {
    AxisRefAttr curr = axisRef;
    while (curr) {
      AxisRefAttr earliestManualAxis;
      for (AxisRefAttr manualAxis : manualAxes) {
        if (manualAxis.overlaps(curr) &&
            (!earliestManualAxis || manualAxis < earliestManualAxis)) {
          earliestManualAxis = manualAxis;
        }
      }
      if (!earliestManualAxis) {
        lastFreeAxis = curr;
        break;
      }
      AxisRefAttr overlap = *curr.getOverlap(earliestManualAxis);
      if (lastFreeAxis) {
        return std::make_pair(overlap, *lastFreeAxis);
      }
      if (std::optional<AxisRefAttr> freePrefix =
              curr.getPrefixWithoutOverlap(earliestManualAxis)) {
        return std::make_pair(overlap, *freePrefix);
      }
      curr = curr.getSuffixWithoutOverlap(earliestManualAxis, mesh)
                 .value_or(nullptr);
    }
  }
  return std::nullopt;
}

// For each set of op values (operands/results) and corresponding sharding for
// each value, verifies:
// 1. The number of global and local tensor inputs/outputs of the op region
//    match.
// 2. All axes in the sharding can coexist with `manualAxes`.
// 3. The manual axes come before any free axes in each dim sharding.
// 4. The manual axes cannot introduce padding. The dimension size must be
//    divisible by the corresponding manual axes size.
// 5. The global shape and local shapes of the op regions arguments/results
//    match.
//
// Assumes `shardingPerValueAttr` and `manualAxes` have already been verified.
// `valueKindStr` is a string included in any verification error message
// specifying whether the values we are verifying are the operands or results.
// Pass in "operand" or "result".
template <typename GlobalRangeT, typename LocalRangeT>
LogicalResult verifyManualComputationValue(
    ManualComputationOp op, GlobalRangeT globalTypes, LocalRangeT localTypes,
    TensorShardingPerValueAttr shardingPerValueAttr,
    const SymbolTable& symbolTable, ArrayRef<AxisRefAttr> manualAxes,
    StringRef valueKindStr) {
  if (globalTypes.empty() && localTypes.empty() &&
      shardingPerValueAttr.getShardings().empty()) {
    // Nothing to verify since there are no values.
    return success();
  }

  // 1. Verify the number of global and local tensor inputs/outputs of the op
  //    region match.
  if (globalTypes.size() != localTypes.size()) {
    return op->emitOpError("number of op ")
           << valueKindStr << "s and region " << valueKindStr
           << "s must match. Op has " << globalTypes.size() << " op "
           << valueKindStr << "s and " << localTypes.size() << " region "
           << valueKindStr << "s";
  }

  for (auto [valueIndex, valueEntry] : llvm::enumerate(llvm::zip_equal(
           globalTypes, localTypes, shardingPerValueAttr.getShardings()))) {
    auto [globalType, localType, sharding] = valueEntry;
    MeshAttr mesh = sharding.getMesh(symbolTable);

    // 2. Verify all axes in the sharding can coexist with `manualAxes`.
    for (AxisRefAttr manualAxis : manualAxes) {
      AxisRefAttr nonCoexistingAxis;
      sharding.anyOfAxisRef([&](AxisRefAttr axisRef) {
        if (!axisRef.canCoexist(manualAxis)) {
          nonCoexistingAxis = axisRef;
          return true;
        }
        return false;
      });
      if (nonCoexistingAxis) {
        return op->emitOpError(valueKindStr)
               << " sharding at index " << valueIndex << " has axis "
               << nonCoexistingAxis.toString()
               << " that cannot coexist with manual axis "
               << manualAxis.toString();
      }
    }

    // 3. Verify the manual axes come before any free axes in each dim sharding.
    for (auto [dim, dimSharding] :
         llvm::enumerate(sharding.getDimShardings())) {
      ArrayRef<AxisRefAttr> axes = dimSharding.getAxes();
      if (std::optional<std::pair<AxisRefAttr, AxisRefAttr>> manualAndFreeAxes =
              findManualAxisAfterFreeAxis(axes, manualAxes, mesh)) {
        return op->emitOpError(valueKindStr)
               << " sharding at index " << valueIndex
               << " must have all manual axes come before free axes in its "
               << "dimension sharding at index " << dim << ". Saw manual axis "
               << manualAndFreeAxes->first.toString() << " after free axis "
               << manualAndFreeAxes->second.toString();
      }
    }

    SmallVector<int64_t> newDimSizes;
    auto globalShapedType = dyn_cast<ShapedType>(globalType);
    if (!globalShapedType) {
      // Skipping verification for non-shaped types, e.g., the token type.
      continue;
    }
    for (auto [dimensionSize, dimSharding] : llvm::zip_equal(
             globalShapedType.getShape(), sharding.getDimShardings())) {
      if (dimensionSize == ShapedType::kDynamic) {
        newDimSizes.push_back(ShapedType::kDynamic);
      } else {
        // 4. The manual axes cannot introduce padding. The dimension size must
        //    be divisible by the corresponding manual axes size.

        // Safe to call `getMesh` because the sharding was already verified.
        int64_t manualAxesSize = accumulatedManualAxesSize(
            op, dimSharding.getAxes(), manualAxes, mesh);
        if (dimensionSize % manualAxesSize != 0) {
          return op->emitOpError(valueKindStr)
                 << " dimension size " << dimensionSize
                 << " is not divisible by the manual axes size "
                 << manualAxesSize;
        }
        newDimSizes.push_back(dimensionSize / manualAxesSize);
      }
    }
    // 5. Verify the global shape and local shapes of the op regions
    //    arguments/results match.
    auto expectedLocalRankedType =
        RankedTensorType::get(newDimSizes, globalShapedType.getElementType());
    if (expectedLocalRankedType != localType) {
      return op->emitOpError(valueKindStr)
             << " shape, corresponding sharding, and region " << valueKindStr
             << " shape at index " << valueIndex
             << " must match. Expected local shape " << expectedLocalRankedType
             << ", actual local shape " << localType;
    }
  }

  return success();
}

}  // namespace

mlir::LogicalResult TensorShardingAttr::verifyForType(
    Type type, MeshAttr mesh,
    std::function<InFlightDiagnostic(StringRef)> emitError,
    bool checkDivisibility) {
  return verifyTensorShardingAttr(*this, type, mesh, emitError,
                                  checkDivisibility,
                                  /*alreadyManualAxes=*/ManualAxisToOwner());
}

LogicalResult ManualComputationOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  const SymbolTable& symbolTable = symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>());
  auto verifyShardingPerValue =
      [&](TypeRange globalTypes, TypeRange localTypes,
          TensorShardingPerValueAttr shardingPerValueAttr,
          StringRef valueKindStr) -> LogicalResult {
    if (globalTypes.empty() && localTypes.empty() &&
        shardingPerValueAttr.getShardings().empty()) {
      return success();
    }
    return verifyTensorShardingPerValueAttr(
        shardingPerValueAttr, globalTypes, *this, symbolTable,
        [this, valueKindStr](StringRef msg) {
          return emitOpError(valueKindStr) << " " << msg;
        });
  };
  if (failed(verifyShardingPerValue(
          getOperandTypes(), getBody().getArgumentTypes(), getInShardings(),
          "operand")) ||
      failed(verifyShardingPerValue(
          getResultTypes(), getBodyTerminatorOpOperandTypes(*this),
          getOutShardings(), "result"))) {
    return failure();
  }

  ArrayRef<AxisRefAttr> manualAxes = getManualAxes();
  if (!getInShardings().empty() || !getOutShardings().empty()) {
    MeshAttr mesh = getCommonMesh(getInShardings().getShardings(),
                                  getOutShardings().getShardings(),
                                  symbolTable);
    if (!mesh && !manualAxes.empty()) {
      return emitOpError(
          "all in and out shardings must be bound to the same mesh or an empty "
          "mesh.");
    }

    for (AxisRefAttr axis : manualAxes) {
      if (mesh && !mesh.hasAxis(axis.getName())) {
        return emitOpError("unknown manual axis: \"") << axis.getName() << "\"";
      }
    }

    if (mesh) {
      SmallDenseMap<StringRef, int64_t> axisNameToSize =
          mesh.getAxisNameToSize();
      SmallDenseSet<AxisRefAttr> seenAxisRefs;
      SmallDenseMap<StringRef, SmallVector<AxisRefAttr>> axisNameToSubAxes;
      EmitErrorFn emitError = getEmitErrorFn(*this);
      if (failed(verifyAxisRefList(manualAxes, axisNameToSize, seenAxisRefs,
                                   axisNameToSubAxes, emitError)) ||
          failed(verifySubAxes(axisNameToSubAxes, axisNameToSize, seenAxisRefs,
                               emitError))) {
        return failure();
      }
      for (const auto& [axisName, subAxes] : axisNameToSubAxes) {
        for (auto [prevSubAxis, subAxis] :
             llvm::zip(subAxes, ArrayRef<AxisRefAttr>(subAxes).drop_front())) {
          if (prevSubAxis.canMerge(subAxis)) {
            return emitError("two sub-axes in manual_axes can be merged: ")
                   << prevSubAxis.toString() << ", " << subAxis.toString();
          }
        }
      }
    }
  }

  if (failed(verifyManualComputationValue(
          *this, getOperandTypes(), getBody().getArgumentTypes(),
          getInShardings(), symbolTable, manualAxes, "operand")) ||
      failed(verifyManualComputationValue(
          *this, getResultTypes(), getBodyTerminatorOpOperandTypes(*this),
          getOutShardings(), symbolTable, manualAxes, "result"))) {
    return failure();
  }

  return success();
}

LogicalResult ManualComputationOp::verify() {
  ManualAxisToOwner alreadyManualAxes =
      getParentManualComputationOps(getOperation());
  for (AxisRefAttr axis : getManualAxes()) {
    for (const auto& [manualAxis, parent] : alreadyManualAxes) {
      if (axis.overlaps(manualAxis)) {
        return emitBoundAxisInManualComputationError(
            [this](StringRef msg) { return emitOpError(msg); }, axis,
            parent->getLoc());
      }
    }
  }

  if (mesh) {
    for (Operation& op : getBody().getOps()) {
      for (auto [idx, sharding] : llvm::enumerate(getShardings(&op))) {
        if (!sharding) {
          continue;
        }
        MeshAttr meshForOp = sharding.getMesh(&op);
        if (meshForOp.isMaximal()) {
          // We allow different meshes if the sharding is maximal, which is
          // usually for token types.
          continue;
        }
        if (meshForOp != mesh) {
          return emitOpError("all shardings must be bound to the same mesh. ")
                 << op.getName() << " is bound to mesh "
                 << sharding.getMesh(&op) << ", while the common mesh is "
                 << mesh;
        }
      }
    }
  }

  return success();
}

LogicalResult PropagationBarrierOp::verify() {
  if (getAllowedDirection() == PropagationDirection::BOTH) {
    return emitOpError(
        "cannot specify `BOTH` as the direction. Not blocking propagation "
        "direction makes the op redundant.");
  }
  return success();
}

namespace {

LogicalResult verifyEdgeValueRef(EdgeValueRefAttr edgeValueRef, Operation* op) {
  if (isa<DataFlowEdgeOp, FuncDataFlowEdgeOp>(op)) {
    return success();
  }

  if (edgeValueRef.getType() == EdgeNodeType::RESULT) {
    int64_t index = edgeValueRef.getIndex();
    if (index < 0 || index >= op->getNumResults()) {
      return op->emitOpError(
                 "expected a value ref to have a result index in range [0, ")
             << op->getNumResults() << "), got: " << index;
    }
  } else if (edgeValueRef.getType() == EdgeNodeType::OPERAND) {
    int64_t index = edgeValueRef.getIndex();
    if (index < 0 || index >= op->getNumOperands()) {
      return op->emitOpError(
                 "expected a value ref to have an operand index in range [0, ")
             << op->getNumOperands() << "), got: " << index;
    }
  }
  return success();
}

// Returns the Value (operand or result) on `op` referenced by `edgeValueRef`.
// Returns nullptr if the index is out of bounds.
Value getValueFromEdgeValueRef(EdgeValueRefAttr edgeValueRef, Operation* op) {
  if (edgeValueRef.getType() == EdgeNodeType::RESULT &&
      edgeValueRef.getIndex() < op->getNumResults()) {
    return op->getResult(edgeValueRef.getIndex());
  }
  if (edgeValueRef.getType() == EdgeNodeType::OPERAND) {
    // `DataFlowEdgeOp` has a single MLIR operand (the edge owner) and a single
    // result (which holds the sharding of all targets), while propagation
    // treats `dataFlowEdgeOp.getSources()` as its operands and its single
    // result as the result. Thus only `EdgeNodeType::OPERAND` needs to look up
    // `getSources()`.
    if (auto dataFlowEdgeOp = dyn_cast<DataFlowEdgeOp>(op)) {
      SmallVector<Value> sources = dataFlowEdgeOp.getSources();
      if (edgeValueRef.getIndex() < static_cast<int64_t>(sources.size())) {
        return sources[edgeValueRef.getIndex()];
      }
      return nullptr;
    }
    if (edgeValueRef.getIndex() < op->getNumOperands()) {
      return op->getOperand(edgeValueRef.getIndex());
    }
  }
  return nullptr;
}

void addNonEmptySharding(Value value,
                         SmallVector<TensorShardingAttr>& shardings) {
  if (!value) {
    return;
  }
  if (TensorShardingAttr sharding = getSharding(value)) {
    shardings.push_back(sharding);
  }
}

// Returns a list of all non-empty TensorShardingAttrs referenced by the
// source and target values for a `PropagationEdgesAttr` in the context of the
// given `op`.
SmallVector<TensorShardingAttr> getShardingsReferenceByPropagationEdge(
    PropagationEdgesAttr propagationEdges, Operation* op) {
  SmallVector<TensorShardingAttr> shardings;
  for (PropagationOneStepAttr propagationEdge : propagationEdges) {
    for (AxisToPropagationDetailsAttr axisEntry :
         propagationEdge.getAxisEntries()) {
      addNonEmptySharding(getValueFromEdgeValueRef(axisEntry.getSource(), op),
                          shardings);
      for (EdgeValueRefAttr target : axisEntry.getTargets()) {
        addNonEmptySharding(getValueFromEdgeValueRef(target, op), shardings);
      }
    }
  }
  return shardings;
}

LogicalResult verifyPropagationEdgesShardingAttr(
    PropagationEdgesAttr propagationEdges, Operation* op) {
  SmallVector<TensorShardingAttr> shardings =
      getShardingsReferenceByPropagationEdge(propagationEdges, op);

  if (shardings.empty()) {
    return op->emitOpError(
        "expected propagation edges attr to reference a sharding.");
  }

  MeshAttr mesh = getCommonMesh(shardings, op);
  if (!mesh) {
    return op->emitOpError(
        "expected a common mesh for propagation edges attr.");
  }

  for (PropagationOneStepAttr propagationEdge : propagationEdges) {
    for (AxisToPropagationDetailsAttr axisEntry :
         propagationEdge.getAxisEntries()) {
      if (!mesh.hasAxis(axisEntry.getAxisName().getName())) {
        return op->emitOpError("expected axis ref to be in one of the meshes");
      }

      EdgeValueRefAttr source = axisEntry.getSource();
      if (failed(verifyEdgeValueRef(source, op))) {
        return failure();
      }
      for (EdgeValueRefAttr target : axisEntry.getTargets()) {
        if (failed(verifyEdgeValueRef(target, op))) {
          return failure();
        }
      }
    }
  }
  return success();
}

}  // namespace

LogicalResult PropagationEdgesAttr::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError,
    ArrayRef<PropagationOneStepAttr> propagationEdges) {
  DenseSet<int64_t> seenStepIndices;
  for (PropagationOneStepAttr propagationEdge : propagationEdges) {
    int64_t stepIndex = propagationEdge.getStepIndex();
    if (stepIndex < 0) {
      return emitError() << "propagation edges have negative step index: "
                         << stepIndex;
    }
    if (seenStepIndices.contains(stepIndex)) {
      return emitError() << "propagation edges have duplicate step index: "
                         << stepIndex;
    }
    seenStepIndices.insert(stepIndex);

    for (AxisToPropagationDetailsAttr axisEntry :
         propagationEdge.getAxisEntries()) {
      EdgeValueRefAttr source = axisEntry.getSource();
      DenseSet<EdgeValueRefAttr> seenTargets;
      for (EdgeValueRefAttr target : axisEntry.getTargets()) {
        if (source == target) {
          return emitError() << "propagation edges have a source that is the "
                                "same as a target";
        }
        if (seenTargets.contains(target)) {
          return emitError()
                 << "propagation edges have duplicate targets for step index: "
                 << stepIndex
                 << " and axis: " << axisEntry.getAxisName().getName().str();
        }
        seenTargets.insert(target);
      }
    }
  }

  return success();
}

LogicalResult NamedComputationOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  if (getBody().getNumArguments() != getNumOperands()) {
    return emitError(
               "number of block arguments must match the number of operands: ")
           << getBody().getNumArguments() << " != " << getNumOperands();
  }

  for (auto [i, types] : llvm::enumerate(
           llvm::zip_equal(getBody().getArgumentTypes(), getOperandTypes()))) {
    auto [innerType, outerType] = types;
    if (innerType != outerType) {
      return emitError("expected the type of the ")
             << i
             << "'th block argument to match the type of the corresponding "
             << "operand: " << innerType << " vs " << outerType;
    }
  }

  // No need to check that result types match return value types, since this is
  // handled by NamedComputationOp::inferReturnTypes.

  std::optional<TensorShardingPerValueAttr> inShardings = getInShardings();
  std::optional<TensorShardingPerValueAttr> outShardings = getOutShardings();
  if (!(inShardings || outShardings)) {
    return success();
  }

  // TODO(pxy): remove this once the `ShardableDataFlowOpInterface` is verified.
  // Verify the in/out shardings.
  const SymbolTable& symbolTable = symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>());
  if (inShardings && failed(verifyTensorShardingPerValueAttr(
                         *inShardings, getOperandTypes(), *this, symbolTable,
                         [this](StringRef msg) {
                           return emitOpError("in_shardings ") << msg;
                         }))) {
    return failure();
  }
  if (outShardings && failed(verifyTensorShardingPerValueAttr(
                          *outShardings, getResultTypes(), *this, symbolTable,
                          [this](StringRef msg) {
                            return emitOpError("out_shardings ") << msg;
                          }))) {
    return failure();
  }

  return success();
}

namespace {

// Verifies:
// 1. All collective axes per dimension are valid (see `verifyAxisRefList`).
// 2. Applying `collectiveAxesPerDim` to the operand sharding (via
//    `getExpectedResultDimSharding`) gets the output sharding.
template <typename OpTy>
LogicalResult verifyCollectiveWithAxesPerDim(
    OpTy op, SymbolTableCollection& symbolTableCollection,
    ArrayRef<AxisRefListAttr> collectiveAxesPerDim,
    std::function<FailureOr<SmallVector<AxisRefAttr>>(
        DimensionShardingAttr operandDimSharding,
        ArrayRef<AxisRefAttr> dimCollectiveAxes, int64_t dim, MeshAttr mesh)>
        getExpectedResultDimSharding) {
  TensorShardingAttr resultSharding = op.getOutSharding();
  TensorShardingAttr operandSharding =
      getOrCreateSharding(op.getOperand(), resultSharding.getMeshOrRef());
  MeshAttr mesh = resultSharding.getMesh(symbolTableCollection.getSymbolTable(
      op->template getParentOfType<ModuleOp>()));

  // 1. Verify all collective axes.
  SmallDenseSet<AxisRefAttr> seenAxisRefs;
  SmallDenseMap<StringRef, SmallVector<AxisRefAttr>> axisNameToSubAxes;
  SmallDenseMap<StringRef, int64_t> axisNameToSize = mesh.getAxisNameToSize();
  EmitErrorFn emitError = getEmitErrorFn(op);
  for (AxisRefListAttr axisRefList : collectiveAxesPerDim) {
    if (failed(verifyAxisRefList(axisRefList.getValue(), axisNameToSize,
                                 seenAxisRefs, axisNameToSubAxes, emitError))) {
      return failure();
    }
  }
  if (failed(verifySubAxes(axisNameToSubAxes, axisNameToSize, seenAxisRefs,
                           emitError))) {
    return failure();
  }

  // 2. Verify that applying `collectiveAxesPerDim` to the operand gets
  // outSharding.
  // For example:
  // operand sharding: (a, b, c, d)
  // gathering axes: (c, d)
  // -> (a, b)

  ArrayRef<DimensionShardingAttr> resultDimShardings =
      resultSharding.getDimShardings();
  ArrayRef<DimensionShardingAttr> operandDimShardings =
      operandSharding.getDimShardings();
  // 2.1. Verify same rank of result sharding and the collective axes.
  if (resultDimShardings.size() != collectiveAxesPerDim.size()) {
    return op.emitOpError("result sharding has rank ")
           << resultDimShardings.size() << " but collective axes has rank "
           << collectiveAxesPerDim.size();
  }

  // 2.2. Verify that applying `collectiveAxesPerDim` to the operand gets
  // `resultDimShardings`.
  for (auto [dim, dimEntry] : llvm::enumerate(
           llvm::zip_equal(operandDimShardings, collectiveAxesPerDim))) {
    auto [operandDimSharding, dimCollectiveAxes] = dimEntry;
    // TODO(tomnatan): use AxisListRef by avoiding circular dep.
    auto expectedDimShardingOrFailure = getExpectedResultDimSharding(
        operandDimSharding, dimCollectiveAxes.getValue(), dim, mesh);
    if (failed(expectedDimShardingOrFailure)) {
      return failure();
    }
    ArrayRef<AxisRefAttr> expectedDimSharding =
        expectedDimShardingOrFailure.value();
    if (expectedDimSharding != resultDimShardings[dim].getAxes()) {
      return op.emitOpError("result sharding doesn't match expected sharding ")
             << strippedAttrsString(ArrayRef(expectedDimSharding),
                                    /*stripMnemonic=*/true)
             << " on dimension " << dim;
    }
  }

  return success();
}

// Removes `gatheringAxes` from the suffix of axes in `dimSharding` and returns
// the result, or emits an error if `gatheringAxes` are not a suffix.
FailureOr<SmallVector<AxisRefAttr>> gatherAxesAlongDim(
    DimensionShardingAttr dimSharding, ArrayRef<AxisRefAttr> gatheringAxes,
    int64_t dim, MeshAttr mesh, StringRef axisType, EmitErrorFn emitError) {
  SmallVector<AxisRefAttr> expectedDimSharding =
      llvm::to_vector(dimSharding.getAxes());
  for (auto gatheringAxis : llvm::reverse(gatheringAxes)) {
    if (expectedDimSharding.empty() ||
        !gatheringAxis.suffixOf(expectedDimSharding.back(), mesh)) {
      return emitError("can't apply ")
             << axisType << " axis " << gatheringAxis.toString()
             << " to operand sharding on dimension " << dim;
    }
    AxisRefAttr shardingAxis = expectedDimSharding.back();
    expectedDimSharding.pop_back();
    if (std::optional<AxisRefAttr> prefixAxis =
            shardingAxis.getPrefixWithoutOverlap(gatheringAxis)) {
      expectedDimSharding.push_back(*prefixAxis);
    }
  }
  return expectedDimSharding;
}

// Appends `slicingAxes` to the axes in `dimSharding` and returns the result.
SmallVector<AxisRefAttr> sliceAxesAlongDim(DimensionShardingAttr dimSharding,
                                           ArrayRef<AxisRefAttr> slicingAxes,
                                           MeshAttr mesh) {
  SmallVector<AxisRefAttr> expectedDimSharding =
      llvm::to_vector(dimSharding.getAxes());
  for (auto slicingAxis : slicingAxes) {
    addAxisOrMerge(expectedDimSharding, slicingAxis, mesh);
  }
  return expectedDimSharding;
}

}  // namespace

LogicalResult AllGatherOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  return verifyCollectiveWithAxesPerDim(
      *this, symbolTableCollection, getGatheringAxes(),
      [this](DimensionShardingAttr operandDimSharding,
             ArrayRef<AxisRefAttr> dimGatheringAxes, int64_t dim,
             MeshAttr mesh) -> FailureOr<SmallVector<AxisRefAttr>> {
        return gatherAxesAlongDim(operandDimSharding, dimGatheringAxes, dim,
                                  mesh, "gathering", getEmitErrorFn(*this));
      });
}

LogicalResult ShardedToUnreducedOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  TensorShardingAttr operandSharding = getSharding(getOperand());
  TensorShardingAttr outSharding = getOutSharding();
  if (!operandSharding.getUnreducedAxes().empty() &&
      operandSharding.getReductionOp() != outSharding.getReductionOp()) {
    return emitOpError("cannot change reduction_op of existing unreduced axes");
  }
  LogicalResult result = verifyCollectiveWithAxesPerDim(
      *this, symbolTableCollection, getAxes(),
      [this](DimensionShardingAttr operandDimSharding,
             ArrayRef<AxisRefAttr> dimGatheringAxes, int64_t dim,
             MeshAttr mesh) -> FailureOr<SmallVector<AxisRefAttr>> {
        return gatherAxesAlongDim(operandDimSharding, dimGatheringAxes, dim,
                                  mesh, "shard-to-unreduce",
                                  getEmitErrorFn(*this));
      });
  if (failed(result)) {
    return result;
  }

  // out_unreduced_axes should be in_unreduced_axes + sharded_to_unreduced_axes.
  SmallVector<AxisRefAttr> expectedUnreducedAxes(
      operandSharding.getUnreducedAxes().begin(),
      operandSharding.getUnreducedAxes().end());
  for (AxisRefListAttr shardedToUnreducedAxes : getAxes()) {
    expectedUnreducedAxes.append(shardedToUnreducedAxes.getValue().begin(),
                                 shardedToUnreducedAxes.getValue().end());
  }
  MeshAttr mesh = outSharding.getMesh(symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>()));
  sortAndMergeAxes(expectedUnreducedAxes, mesh);

  SmallVector<AxisRefAttr> outUnreducedAxes(
      outSharding.getUnreducedAxes().begin(),
      outSharding.getUnreducedAxes().end());

  if (expectedUnreducedAxes != outUnreducedAxes) {
    return emitOpError(
        "out_unreduced_axes should be in_unreduced_axes + "
        "sharded_to_unreduced_axes");
  }
  return success();
}

LogicalResult ReplicatedToUnreducedOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  TensorShardingAttr operandSharding = getSharding(getOperand());
  TensorShardingAttr resultSharding = getOutSharding();
  if (!operandSharding.getUnreducedAxes().empty() &&
      operandSharding.getReductionOp() != resultSharding.getReductionOp()) {
    return emitOpError("cannot change reduction_op of existing unreduced axes");
  }
  const SymbolTable& symbolTable = symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>());
  MeshAttr mesh = resultSharding.getMesh(symbolTable);

  if (operandSharding.getDimShardings() != resultSharding.getDimShardings()) {
    return emitOpError(
        "input and output must share the same dimension shardings");
  }

  // r2u is short for replicated-to-unreduced.
  ArrayRef<AxisRefAttr> r2uAxes = getAxes();
  if (r2uAxes.empty()) {
    return emitOpError("r2u axes must not be empty");
  }

  // Verify that `axes` are sorted and valid.
  SmallDenseSet<AxisRefAttr> seenAxisRefs;
  SmallDenseMap<StringRef, SmallVector<AxisRefAttr>> axisNameToSubAxes;
  SmallDenseMap<StringRef, int64_t> axisNameToSize = mesh.getAxisNameToSize();
  EmitErrorFn emitError = getEmitErrorFn(*this);
  if (failed(verifySortedAxisRefList(r2uAxes, axisNameToSize, seenAxisRefs,
                                     axisNameToSubAxes, emitError, mesh,
                                     "r2u")) ||
      failed(verifySubAxes(axisNameToSubAxes, axisNameToSize, seenAxisRefs,
                           emitError))) {
    return failure();
  }

  // Verify that `axes` are implicitly or explicitly replicated in the operand
  // sharding. Namely, `axes` must not overlap with any of the dimension
  // shardings or unreduced axes of the operand sharding.
  for (AxisRefAttr r2uAxis : r2uAxes) {
    auto overlapsWithr2uAxis = [&](AxisRefAttr axisRef) {
      return axisRef.overlaps(r2uAxis);
    };

    if (llvm::any_of(operandSharding.getDimShardings(),
                     [&](DimensionShardingAttr dimSharding) {
                       return llvm::any_of(dimSharding.getAxes(),
                                           overlapsWithr2uAxis);
                     })) {
      return emitOpError("r2u axis ")
             << r2uAxis.toString()
             << " overlaps with operand dimension sharding";
    }
    if (llvm::any_of(operandSharding.getUnreducedAxes(), overlapsWithr2uAxis)) {
      return emitOpError("r2u axis ")
             << r2uAxis.toString() << " overlaps with operand unreduced axes";
    }
  }

  SmallVector<AxisRefAttr> inUnreducedAxes(
      operandSharding.getUnreducedAxes().begin(),
      operandSharding.getUnreducedAxes().end());
  SmallVector<AxisRefAttr> outUnreducedAxes(
      resultSharding.getUnreducedAxes().begin(),
      resultSharding.getUnreducedAxes().end());
  SmallVector<AxisRefAttr> expectedOutUnreducedAxes =
      llvm::to_vector(inUnreducedAxes);
  expectedOutUnreducedAxes.append(r2uAxes.begin(), r2uAxes.end());
  sortAndMergeAxes(expectedOutUnreducedAxes, mesh);
  if (expectedOutUnreducedAxes != outUnreducedAxes) {
    return emitOpError(
        "out_unreduced_axes should be in_unreduced_axes + r2u_axes");
  }

  return success();
}

LogicalResult AllSliceOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  return verifyCollectiveWithAxesPerDim(
      *this, symbolTableCollection, getSlicingAxes(),
      [](DimensionShardingAttr operandDimSharding,
         ArrayRef<AxisRefAttr> dimSlicingAxes, int64_t dim,
         MeshAttr mesh) -> FailureOr<SmallVector<AxisRefAttr>> {
        return sliceAxesAlongDim(operandDimSharding, dimSlicingAxes, mesh);
      });
}

LogicalResult AllToAllOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  TensorShardingAttr operandSharding = getSharding(getOperand());
  TensorShardingAttr resultSharding = getOutSharding();
  MeshAttr mesh = resultSharding.getMesh(symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>()));

  ArrayRef<AllToAllParamAttr> params = getParams();
  // 1. Verify that the parameter list is not empty.
  if (params.empty()) {
    return emitOpError("parameter list is empty");
  }
  auto decomposeParam = [](AllToAllParamAttr param)
      -> std::tuple<ArrayRef<AxisRefAttr>, int64_t, int64_t> {
    return std::make_tuple(param.getAxes(), param.getSrcDim(),
                           param.getTgtDim());
  };

  int64_t rank = getTensorRank(getResult());
  BitVector seenDims(rank);
  int64_t prevSrcDim = -1;
  SmallDenseSet<AxisRefAttr> seenAxisRefs;
  SmallDenseMap<StringRef, SmallVector<AxisRefAttr>> axisNameToSubAxes;
  SmallDenseMap<StringRef, int64_t> axisNameToSize = mesh.getAxisNameToSize();
  ArrayRef<DimensionShardingAttr> resultDimShardings =
      resultSharding.getDimShardings();
  ArrayRef<DimensionShardingAttr> operandDimShardings =
      operandSharding.getDimShardings();
  for (AllToAllParamAttr param : params) {
    auto [axes, srcDim, tgtDim] = decomposeParam(param);
    // 2. Verify `axes` is a valid list of axes.
    if (failed(verifyAxisRefList(axes, axisNameToSize, seenAxisRefs,
                                 axisNameToSubAxes, getEmitErrorFn(*this)))) {
      return failure();
    }
    // 3. Verify `src_dim` and `tgt_dim`.
    auto verifyDim = [this, rank](int64_t dim,
                                  StringRef dimName) -> LogicalResult {
      if (dim < 0 || dim >= rank) {
        return emitOpError(dimName) << " dimension " << dim
                                    << " is out of range [0, " << rank << ")";
      }
      return success();
    };

    if (failed(verifyDim(srcDim, "source"))) {
      return failure();
    }
    if (failed(verifyDim(tgtDim, "target"))) {
      return failure();
    }
    // Verify that `src_dim` and `tgt_dim` are not overlapping.
    for (int64_t dim : {srcDim, tgtDim}) {
      if (seenDims.test(dim)) {
        return emitOpError(
                   "overlapping source/target dimensions in all-to-all "
                   "params: ")
               << dim;
      }
      seenDims.set(dim);
    }
    // Verify that `src_dim` is sorted in ascending order.
    if (prevSrcDim >= srcDim) {
      return emitOpError(
                 "source dimensions are not sorted in ascending order: ")
             << srcDim << " appears after " << prevSrcDim;
    }
    prevSrcDim = srcDim;
  }
  if (failed(verifySubAxes(axisNameToSubAxes, axisNameToSize, seenAxisRefs,
                           getEmitErrorFn(*this)))) {
    return failure();
  }
  // Move axes in another loop to avoid the overlapping dimensions error being
  // covered by the dim sharding verification.
  auto verifyDimSharding =
      [&](int64_t dim,
          ArrayRef<AxisRefAttr> expectedDimSharding) -> LogicalResult {
    if (expectedDimSharding != resultDimShardings[dim].getAxes()) {
      return emitOpError("result sharding doesn't match expected sharding ")
             << strippedAttrsString(ArrayRef(expectedDimSharding),
                                    /*stripMnemonic=*/true)
             << " on dimension " << dim;
    }
    return success();
  };
  for (AllToAllParamAttr param : params) {
    auto [axes, srcDim, tgtDim] = decomposeParam(param);
    // 4. Verify that moving `axes` from `src_dim` to `tgt_dim` in the
    // operand sharding gets `out_sharding`.
    auto expectedSrcDimShardingOrFailure =
        gatherAxesAlongDim(operandDimShardings[srcDim], axes, srcDim, mesh,
                           "all-to-all", getEmitErrorFn(*this));
    if (failed(expectedSrcDimShardingOrFailure)) {
      return failure();
    }
    if (failed(verifyDimSharding(srcDim,
                                 expectedSrcDimShardingOrFailure.value()))) {
      return failure();
    }
    if (failed(verifyDimSharding(
            tgtDim,
            sliceAxesAlongDim(operandDimShardings[tgtDim], axes, mesh)))) {
      return failure();
    }
  }
  // 5. Verify that non-src/tgt dims in the operand sharding stay the same in
  // `out_sharding`.
  for (auto [dim, dimShardings] : llvm::enumerate(
           llvm::zip_equal(operandDimShardings, resultDimShardings))) {
    auto [operandDimSharding, resultDimSharding] = dimShardings;
    if (!seenDims.test(dim) &&
        failed(verifyDimSharding(dim, operandDimSharding.getAxes()))) {
      return failure();
    }
  }
  return success();
}

LogicalResult CollectivePermuteOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  TensorShardingAttr operandSharding = getSharding(getOperand());
  TensorShardingAttr resultSharding = getOutSharding();
  const SymbolTable& symbolTable = symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>());
  MeshAttr mesh = resultSharding.getMesh(symbolTable);
  MeshAttr operandMesh = operandSharding.getMesh(symbolTable);
  if (mesh.getAxes() != operandMesh.getAxes()) {
    return emitOpError("result mesh has different axes than operand mesh")
               .attachNote(getTensor().getLoc())
           << "operand mesh: " << operandMesh;
  }
  if (operandSharding.getMeshOrRef() != resultSharding.getMeshOrRef() &&
      mesh.getDeviceIds() == operandMesh.getDeviceIds()) {
    return emitOpError(
               "result mesh name is different but same device ids as operand")
               .attachNote(getTensor().getLoc())
           << "operand mesh: " << operandMesh;
  }

  ArrayRef<DimensionShardingAttr> resultDimShardings =
      resultSharding.getDimShardings();
  ArrayRef<DimensionShardingAttr> operandDimShardings =
      operandSharding.getDimShardings();

  // For each dimension, verify that the sharded size of input and output
  // dimension shardings match.
  for (auto [dim, dimShardings] : llvm::enumerate(
           llvm::zip_equal(operandDimShardings, resultDimShardings))) {
    auto [inDimSharding, outDimSharding] = dimShardings;
    if (inDimSharding.getAxes() == outDimSharding.getAxes()) {
      continue;
    }
    int64_t inShardedSize = inDimSharding.getShardedSize(mesh);
    int64_t outShardedSize = outDimSharding.getShardedSize(mesh);
    if (inShardedSize != outShardedSize) {
      return emitOpError("sharded size of result doesn't match operand ")
             << "on dimension " << dim << ": " << outShardedSize
             << " != " << inShardedSize;
    }
  }

  return success();
}

LogicalResult AllReduceOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  TensorShardingAttr resultSharding = getOutSharding();
  TensorShardingAttr operandSharding =
      getOrCreateSharding(getOperand(), resultSharding.getMeshOrRef());
  MeshAttr mesh = resultSharding.getMesh(symbolTableCollection.getSymbolTable(
      getOperation()->getParentOfType<ModuleOp>()));
  // 1. Verify that the operand and result have equivalent shardings, ignoring
  // unreduced axes.
  if (!operandSharding.isEquivalent(resultSharding,
                                    /*ignoreUnreducedAxes=*/true)) {
    return emitOpError("operand and result shardings are not equivalent");
  }

  // 2. Verify all reduction axes are valid.
  SmallDenseSet<AxisRefAttr> seenAxisRefs;
  SmallDenseMap<StringRef, SmallVector<AxisRefAttr>> axisNameToSubAxes;
  ArrayRef<AxisRefAttr> reductionAxes = getReductionAxes();
  SmallDenseMap<StringRef, int64_t> axisNameToSize = mesh.getAxisNameToSize();
  EmitErrorFn emitError = getEmitErrorFn(*this);
  if (failed(verifySortedAxisRefList(reductionAxes, axisNameToSize,
                                     seenAxisRefs, axisNameToSubAxes, emitError,
                                     mesh, "reduction")) ||
      failed(verifySubAxes(axisNameToSubAxes, axisNameToSize, seenAxisRefs,
                           emitError))) {
    return failure();
  }

  for (AxisRefAttr reductionAxisRef : reductionAxes) {
    auto overlapsWithReductionAxis = [&](AxisRefAttr axisRef) {
      return axisRef.overlaps(reductionAxisRef);
    };

    // 3. Verify `reductionAxisRef` does not overlap with the operand dimension
    // sharding and replicated axes (it can overlap with unreduced axes).
    if (operandSharding.anyOfDimShardingOrReplicatedAxis(
            overlapsWithReductionAxis)) {
      return emitOpError("reduction axis ")
             << reductionAxisRef.toString()
             << " overlaps with operand dimension sharding or replicated axes";
    }

    // TODO(tomnatan): we should eventually require all reduction axes to be
    // unreduced in the operand sharding.

    // 4. Verify `reductionAxisRef` does not overlap with the result unreduced
    // axes.
    if (llvm::any_of(resultSharding.getUnreducedAxes(),
                     overlapsWithReductionAxis)) {
      return emitOpError("reduction axis ")
             << reductionAxisRef.toString()
             << " overlaps with result unreduced axes";
    }
  }

  if (failed(verifyUnreducedAxesTransition(*this, {operandSharding},
                                           {resultSharding}, std::nullopt,
                                           getReductionOp()))) {
    return failure();
  }

  return success();
}

LogicalResult ReduceScatterOp::verifySymbolUses(
    SymbolTableCollection& symbolTableCollection) {
  TensorShardingAttr resultSharding = getOutSharding();
  TensorShardingAttr operandSharding =
      getOrCreateSharding(getOperand(), resultSharding.getMeshOrRef());
  if (failed(verifyUnreducedAxesTransition(*this, {operandSharding},
                                           {resultSharding}, std::nullopt,
                                           getReductionOp()))) {
    return failure();
  }
  return verifyCollectiveWithAxesPerDim(
      *this, symbolTableCollection, getReduceScatterAxes(),
      [](DimensionShardingAttr operandDimSharding,
         ArrayRef<AxisRefAttr> dimSlicingAxes, int64_t dim,
         MeshAttr mesh) -> FailureOr<SmallVector<AxisRefAttr>> {
        return sliceAxesAlongDim(operandDimSharding, dimSlicingAxes, mesh);
      });
}

LogicalResult verifyCollectiveOp(Operation* rawOp) {
  auto collectiveOp = dyn_cast<CollectiveOpInterface>(rawOp);
  if (!collectiveOp) {
    return failure();
  }
  // 1. Verify operand has a sharding.
  TensorShardingAttr optionalOperandSharding =
      getSharding(collectiveOp.getTensor());
  if (!collectiveOp.allowMissingInputSharding() && !optionalOperandSharding) {
    return collectiveOp.emitOpError("collective on operand without sharding");
  }

  // 2. Verify result sharding is valid w.r.t the corresponding type.
  TensorShardingAttr resultSharding = collectiveOp.getOutSharding();
  MeshAttr resultMesh = getMeshSafe(resultSharding, collectiveOp);
  if (auto res = verifyTensorShardingAttr(
          resultSharding, collectiveOp.getType(), collectiveOp, resultMesh,
          getEmitErrorFn(collectiveOp));
      failed(res)) {
    return res;
  }

  // 3. Verify MeshAttr of result and operand is the same.
  if (!collectiveOp.allowDifferentMeshes()) {
    MeshAttr operandMesh =
        optionalOperandSharding
            ? getMeshSafe(optionalOperandSharding, collectiveOp)
            : nullptr;
    if (operandMesh && resultMesh != operandMesh) {
      return collectiveOp.emitOpError("result mesh does not match operand mesh")
                 .attachNote(collectiveOp.getTensor().getLoc())
             << "operand mesh: " << operandMesh;
    }
  }

  // 4. Verify same rank of the result sharding and operand sharding.
  if (optionalOperandSharding &&
      resultSharding.getRank() != optionalOperandSharding.getRank()) {
    return collectiveOp.emitOpError("result sharding has rank ")
           << resultSharding.getRank() << " but operand sharding has rank "
           << optionalOperandSharding.getRank();
  }
  return success();
}

LogicalResult SdyDialect::verifyRegionArgAttribute(Operation* op,
                                                   unsigned regionIndex,
                                                   unsigned argIndex,
                                                   NamedAttribute attr) {
  if (auto funcOp = dyn_cast<FuncOp>(op)) {
    return verifyFuncAttribute(
        funcOp, attr, funcOp.getArgumentTypes()[argIndex], argIndex, "arg");
  }
  return success();
}

LogicalResult SdyDialect::verifyRegionResultAttribute(Operation* op,
                                                      unsigned regionIndex,
                                                      unsigned resultIndex,
                                                      NamedAttribute attr) {
  if (auto funcOp = dyn_cast<FuncOp>(op)) {
    return verifyFuncAttribute(funcOp, attr,
                               funcOp.getResultTypes()[resultIndex],
                               resultIndex, "result");
  }
  return success();
}

LogicalResult SdyDialect::verifyOperationAttribute(Operation* op,
                                                   NamedAttribute attr) {
  if (attr.getName() == kShardingAttr) {
    auto shardingPerValue =
        dyn_cast<TensorShardingPerValueAttr>(attr.getValue());
    if (!shardingPerValue) {
      return op->emitOpError("should have a sharding attribute of type ")
             << "TensorShardingPerValueAttr";
    }

    return verifyTensorShardingPerValueAttr(
        shardingPerValue, op->getResultTypes(), op,
        [op](StringRef msg) { return op->emitOpError("result ") << msg; });
  }

  if (attr.getName() == kShardingRuleAttr) {
    auto shardingRule = dyn_cast<OpShardingRuleAttr>(attr.getValue());
    if (!shardingRule) {
      return op->emitOpError("should have a sharding rule attribute of type ")
             << "OpShardingRuleAttr for attr named '" << kShardingRuleAttr
             << "'";
    }
    return verifyOpShardingRuleAttr(shardingRule, op);
  }

  if (attr.getName() == kPropagationEdgesAttr) {
    auto edgeSharding = dyn_cast<PropagationEdgesAttr>(attr.getValue());
    if (!edgeSharding) {
      return op->emitOpError(
                 "should have a propagation edges attribute of type ")
             << "PropagationEdgesAttr for attr named '" << kPropagationEdgesAttr
             << "'";
    }
    return verifyPropagationEdgesShardingAttr(edgeSharding, op);
  }

  if (attr.getName() == kResultPropagationEdgesAttr ||
      attr.getName() == kBlockArgPropagationEdgesAttr) {
    auto edgeSharding = dyn_cast<ArrayAttr>(attr.getValue());
    if (!edgeSharding || !llvm::all_of(edgeSharding, [](Attribute edge) {
          return isa<PropagationEdgesAttr>(edge);
        })) {
      return op->emitOpError(
                 "should have a propagation edges attribute of type ")
             << "ArrayAttr<PropagationEdgesAttr> for attr named '"
             << kResultPropagationEdgesAttr << "' or '"
             << kBlockArgPropagationEdgesAttr << "'";
    }
  }

  return success();
}

}  // namespace sdy
}  // namespace mlir
