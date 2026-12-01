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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/common/util.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

namespace {

// Returns the constant integer value of `val` if it is defined by a splat
// integer constant op, saturating unsigned values above INT64_MAX to INT64_MAX.
// Only expects sdy::ConstantOp and stablehlo::ConstantOp.
std::optional<int64_t> getConstantInt(Value val) {
  ElementsAttr attr;
  if (auto sdyConst = val.getDefiningOp<ConstantOp>()) {
    attr = sdyConst.getValue();
  } else if (auto shloConst = val.getDefiningOp<stablehlo::ConstantOp>()) {
    // TODO(b/553579414): Remove stablehlo::ConstantOp check once constants are
    // consistently represented as sdy::ConstantOp.
    attr = shloConst.getValue();
  }
  if (!attr || !attr.isSplat() || !isa<IntegerType>(attr.getElementType())) {
    return std::nullopt;
  }
  APInt intVal = attr.getSplatValue<APInt>();
  if (attr.getElementType().isUnsignedInteger()) {
    return static_cast<int64_t>(
        intVal.getLimitedValue(std::numeric_limits<int64_t>::max()));
  }
  return intVal.getSExtValue();
}

// Returns a sorted vector containing all axes in `axesPerDim`.
SmallVector<AxisRefAttr> getOrderedAxes(ArrayRef<AxisList> axesPerDim) {
  SmallVector<AxisRefAttr> result;
  for (const AxisList& axes : axesPerDim) {
    result.append(axes.begin(), axes.end());
  }
  llvm::sort(result);
  return result;
}

// Returns the sharded size of dimension `dim` in `sharding`, or 1 if `sharding`
// is null.
int64_t getDimShardedSize(TensorShardingAttr sharding, int64_t dim,
                          MeshAttr mesh) {
  return sharding ? sharding.getDimSharding(dim).getShardedSize(mesh) : 1;
}

ArrayRef<AxisRefAttr> getDimAxes(TensorShardingAttr sharding, int64_t dim) {
  return sharding ? sharding.getDimSharding(dim).getAxes()
                  : ArrayRef<AxisRefAttr>();
}

int64_t getAttrOrDefault(std::optional<ArrayRef<int64_t>> attr, int64_t idx,
                         int64_t defaultVal = 1) {
  return (attr && !attr->empty()) ? (*attr)[idx] : defaultVal;
}

}  // namespace

void alignSubAxesByDecomposition(AxisList& axes,
                                 ArrayRef<AxisRefAttr> orderedOtherAxes,
                                 MeshAttr mesh) {
  auto axisIt = axes.begin();
  while (axisIt != axes.end()) {
    AxisRefAttr axis = *axisIt;
    auto* overlapIt = axis.getFirstOverlapping(orderedOtherAxes);
    // There are two paths to complete the while loop below:
    // 1. the while condition is not met from the start, in which case we need
    //    to advance `axisIt`.
    // 2. we enter the while until the condition isn't met, in which case we
    //    only need to advance `axisIt` if it points to a created suffix.
    bool axisAdvancedInWhile = false;
    while (overlapIt != orderedOtherAxes.end() && overlapIt->canCoexist(axis) &&
           !overlapIt->contains(axis) && overlapIt->overlaps(axis)) {
      axisIt = axes.erase(axisIt);
      if (OptionalAxisRef prefix = axis.getPrefixWithoutOverlap(*overlapIt)) {
        axes.insert(axisIt, *prefix);
      }
      axes.insert(axisIt, *axis.getOverlap(*overlapIt));
      if (OptionalAxisRef suffix =
              axis.getSuffixWithoutOverlap(*overlapIt, mesh)) {
        // If there is a suffix, that should be the next axis to process.
        axisIt = axes.insert(axisIt, *suffix);
        axis = *suffix;
        ++overlapIt;
        axisAdvancedInWhile = false;
      } else {
        // Otherwise, we're done with the current axis.
        axisAdvancedInWhile = true;
        break;
      }
    }
    if (!axisAdvancedInWhile) {
      ++axisIt;
    }
  }
}

void alignSubAxesByDecomposition(SmallVector<AxisList>& axesPerDim,
                                 ArrayRef<AxisRefAttr> orderedOtherAxes,
                                 MeshAttr mesh) {
  if (orderedOtherAxes.empty()) {
    return;
  }
  for (AxisList& axes : axesPerDim) {
    alignSubAxesByDecomposition(axes, orderedOtherAxes, mesh);
  }
}

void alignSubAxesByDecomposition(SmallVector<AxisList>& inAxesPerDim,
                                 SmallVector<AxisList>& outAxesPerDim,
                                 MeshAttr mesh) {
  SmallVector<AxisRefAttr> orderedInAxes = getOrderedAxes(inAxesPerDim);
  SmallVector<AxisRefAttr> orderedOutAxes = getOrderedAxes(outAxesPerDim);
  alignSubAxesByDecomposition(inAxesPerDim, orderedOutAxes, mesh);
  alignSubAxesByDecomposition(outAxesPerDim, orderedInAxes, mesh);
}
TensorShardingAttr updateSharding(TensorShardingAttr sharding,
                                  ArrayRef<AxisList> axesPerDim) {
  MLIRContext* context = sharding.getContext();
  SmallVector<DimensionShardingAttr> dimShardings;
  dimShardings.reserve(sharding.getRank());
  for (auto [dimSharding, axes] :
       llvm::zip(sharding.getDimShardings(), axesPerDim)) {
    dimShardings.push_back(DimensionShardingAttr::get(
        context, llvm::to_vector(axes), dimSharding.getIsClosed(),
        dimSharding.getPriority()));
  }
  return TensorShardingAttr::get(context, sharding.getMeshOrRef(), dimShardings,
                                 sharding.getReplicatedAxes(),
                                 sharding.getUnreducedAxes(),
                                 sharding.getReductionOp());
}

bool isCommunicationFreeSliceDim(int64_t dimIdx, stablehlo::SliceOp sliceOp,
                                 TensorShardingAttr sharding, MeshAttr mesh) {
  int64_t shardCount = getDimShardedSize(sharding, dimIdx, mesh);

  if (shardCount <= 1) {
    return true;
  }

  if (sliceOp.getStartIndices()[dimIdx] != 0 ||
      sliceOp.getStrides()[dimIdx] != 1) {
    return false;
  }

  ArrayRef<int64_t> inShape = getTensorShape(sliceOp.getOperand());
  ArrayRef<int64_t> outShape = getTensorShape(sliceOp.getResult());
  int64_t inDimSize = inShape[dimIdx];
  int64_t outDimSize = outShape[dimIdx];

  // Conservatively return false for dynamic shapes if sharded across devices.
  if (inDimSize == ShapedType::kDynamic || outDimSize == ShapedType::kDynamic) {
    return false;
  }

  // When outDimSize == 1, only shard 0 has non-padding output which is passed
  // through from its local input.
  return outDimSize == 1 || llvm::divideCeil(inDimSize, shardCount) ==
                                llvm::divideCeil(outDimSize, shardCount);
}

bool isCommunicationFreePadDim(int64_t dimIdx, stablehlo::PadOp padOp,
                               TensorShardingAttr sharding, MeshAttr mesh) {
  int64_t shardCount = getDimShardedSize(sharding, dimIdx, mesh);
  if (shardCount <= 1) {
    return true;
  }

  ArrayRef<int64_t> inShape = getTensorShape(padOp.getOperand());
  int64_t inDimSize = inShape[dimIdx];
  int64_t outDimSize = padOp.getType().getDimSize(dimIdx);
  if (inDimSize == ShapedType::kDynamic || outDimSize == ShapedType::kDynamic) {
    return false;
  }

  int64_t sIn = llvm::divideCeil(inDimSize, shardCount);
  int64_t sOut = llvm::divideCeil(outDimSize, shardCount);
  int64_t low = padOp.getEdgePaddingLow()[dimIdx];
  int64_t dilation = padOp.getInteriorPadding()[dimIdx] + 1;

  for (int64_t t = 0; t < shardCount; ++t) {
    auto [start, limit] =
        getUndilatedInputRange(t * sOut - low, sOut, dilation);
    int64_t validStart = std::max<int64_t>(0, start);
    int64_t validLimit = std::min<int64_t>(inDimSize - 1, limit);
    if (validStart <= validLimit) {
      if (validStart / sIn != t || validLimit / sIn != t) {
        return false;
      }
    }
  }
  return true;
}

bool isCommunicationFreeWindowDim(int64_t shardCount, int64_t inDimSize,
                                  int64_t outDimSize, int64_t windowDimSize,
                                  int64_t stride, int64_t winDilation,
                                  int64_t baseDilation, int64_t padLow) {
  if (shardCount <= 1) {
    return true;
  }
  if (ShapedType::isDynamic(inDimSize) || ShapedType::isDynamic(outDimSize) ||
      ShapedType::isDynamic(windowDimSize)) {
    return false;
  }
  int64_t sIn = llvm::divideCeil(inDimSize, shardCount);
  int64_t sOut = llvm::divideCeil(outDimSize, shardCount);
  if (sOut == 0 || inDimSize == 0 || windowDimSize <= 0) {
    return true;
  }
  int64_t dilatedWinSize = getDilatedDimSize(windowDimSize, winDilation - 1);
  for (int64_t t = 0; t < shardCount; ++t) {
    int64_t outStart = t * sOut;
    if (outStart >= outDimSize) {
      break;
    }
    int64_t outEnd = std::min(outDimSize, outStart + sOut) - 1;
    auto [start, limit] = getUndilatedInputRange(
        outStart * stride - padLow,
        (outEnd - outStart) * stride + dilatedWinSize, baseDilation);
    int64_t validStart = std::max<int64_t>(0, start);
    int64_t validLimit = std::min<int64_t>(inDimSize - 1, limit);
    if (validStart <= validLimit) {
      if (validStart / sIn != t || validLimit / sIn != t) {
        return false;
      }
    }
  }
  return true;
}

bool isCommunicationFreeReduceWindowDim(
    int64_t dimIdx, stablehlo::ReduceWindowOp rwOp,
    ArrayRef<TensorShardingAttr> inShardings,
    ArrayRef<TensorShardingAttr> outShardings, MeshAttr mesh) {
  int64_t numInputs = rwOp.getInputs().size();
  int64_t numResults = rwOp.getNumResults();
  if (numInputs == 0 || numResults == 0 ||
      static_cast<int64_t>(inShardings.size()) < numInputs ||
      static_cast<int64_t>(outShardings.size()) < numResults) {
    return false;
  }
  ArrayRef<AxisRefAttr> axes = getDimAxes(inShardings[0], dimIdx);
  for (int64_t k = 1; k < numInputs; ++k) {
    if (getDimAxes(inShardings[k], dimIdx) != axes) {
      return false;
    }
  }
  for (int64_t k = 0; k < numResults; ++k) {
    if (getDimAxes(outShardings[k], dimIdx) != axes) {
      return false;
    }
  }
  if (axes.empty()) {
    return true;
  }
  if (!mesh) {
    return false;
  }
  int64_t shardCount = getTotalAxesSize(axes, mesh);
  if (shardCount <= 1) {
    return true;
  }
  auto inType = dyn_cast<RankedTensorType>(rwOp.getInputs()[0].getType());
  auto outType = dyn_cast<RankedTensorType>(rwOp.getResult(0).getType());
  if (!inType || !outType) {
    return false;
  }
  return isCommunicationFreeWindowDim(
      shardCount, inType.getDimSize(dimIdx), outType.getDimSize(dimIdx),
      rwOp.getWindowDimensions()[dimIdx],
      getAttrOrDefault(rwOp.getWindowStrides(), dimIdx),
      getAttrOrDefault(rwOp.getWindowDilations(), dimIdx),
      getAttrOrDefault(rwOp.getBaseDilations(), dimIdx),
      getWindowPadding(rwOp.getPadding(), dimIdx).first);
}

bool isCommunicationFreeConvolutionSpatialDim(int64_t spatialIdx,
                                              stablehlo::ConvolutionOp convOp,
                                              TensorShardingAttr lhsSharding,
                                              TensorShardingAttr rhsSharding,
                                              TensorShardingAttr outSharding,
                                              MeshAttr mesh) {
  stablehlo::ConvDimensionNumbersAttr dimNums = convOp.getDimensionNumbers();
  int64_t lhsDim = dimNums.getInputSpatialDimensions()[spatialIdx];
  int64_t rhsDim = dimNums.getKernelSpatialDimensions()[spatialIdx];
  int64_t outDim = dimNums.getOutputSpatialDimensions()[spatialIdx];

  if (!getDimAxes(rhsSharding, rhsDim).empty()) {
    return false;
  }
  ArrayRef<AxisRefAttr> lhsAxes = getDimAxes(lhsSharding, lhsDim);
  if (lhsAxes != getDimAxes(outSharding, outDim)) {
    return false;
  }
  if (lhsAxes.empty()) {
    return true;
  }
  if (!mesh) {
    return false;
  }
  int64_t shardCount = getTotalAxesSize(lhsAxes, mesh);
  if (shardCount <= 1) {
    return true;
  }
  RankedTensorType lhsType = convOp.getLhs().getType();
  RankedTensorType rhsType = convOp.getRhs().getType();
  RankedTensorType outType = convOp.getType();
  return isCommunicationFreeWindowDim(
      shardCount, lhsType.getDimSize(lhsDim), outType.getDimSize(outDim),
      rhsType.getDimSize(rhsDim),
      getAttrOrDefault(convOp.getWindowStrides(), spatialIdx),
      getAttrOrDefault(convOp.getRhsDilation(), spatialIdx),
      getAttrOrDefault(convOp.getLhsDilation(), spatialIdx),
      getWindowPadding(convOp.getPadding(), spatialIdx).first);
}

bool isCommunicationFreeDynamicUpdateSliceDim(
    int64_t dimIdx, stablehlo::DynamicUpdateSliceOp dusOp,
    TensorShardingAttr operandSharding, MeshAttr mesh) {
  ArrayRef<int64_t> operandShape = getTensorShape(dusOp.getOperand());
  ArrayRef<int64_t> updateShape = getTensorShape(dusOp.getUpdate());
  int64_t operandDimSize = operandShape[dimIdx];
  int64_t updateDimSize = updateShape[dimIdx];
  if (ShapedType::isDynamic(operandDimSize) ||
      ShapedType::isDynamic(updateDimSize)) {
    return false;
  }

  int64_t shardCount = getDimShardedSize(operandSharding, dimIdx, mesh);
  // Return true if the dimension is unsharded, not sliced, or a single-element
  // slice.
  if (shardCount <= 1 || operandDimSize == updateDimSize ||
      updateDimSize == 1) {
    return true;
  }

  std::optional<int64_t> startIndex =
      getConstantInt(dusOp.getStartIndices()[dimIdx]);
  if (!startIndex) {
    return false;
  }

  // Clamp the start index to [0, operandDimSize - updateDimSize] and check if
  // the slice fits within a single shard.
  int64_t clampedStart = std::clamp(*startIndex, static_cast<int64_t>(0),
                                    operandDimSize - updateDimSize);
  int64_t shardSize = llvm::divideCeil(operandDimSize, shardCount);
  int64_t startShard = clampedStart / shardSize;
  int64_t endShard = (clampedStart + updateDimSize - 1) / shardSize;
  return startShard == endShard;
}

mlir::stablehlo::MeshAttr convertMeshAttr(MeshAttr sdyMesh) {
  SmallVector<mlir::stablehlo::MeshAxisAttr> shloAxes;
  for (MeshAxisAttr axisAttr : sdyMesh.getAxes()) {
    shloAxes.push_back(mlir::stablehlo::MeshAxisAttr::get(
        axisAttr.getContext(), axisAttr.getName(), axisAttr.getSize()));
  }
  DenseIntElementsAttr deviceIds;
  if (!sdyMesh.getDeviceIds().empty()) {
    auto type = RankedTensorType::get(
        {static_cast<int64_t>(sdyMesh.getDeviceIds().size())},
        Builder(sdyMesh.getContext()).getI64Type());
    deviceIds = DenseIntElementsAttr::get(type, sdyMesh.getDeviceIds());
  }
  return mlir::stablehlo::MeshAttr::get(sdyMesh.getContext(), shloAxes,
                                        deviceIds);
}

bool usePartitionId(int64_t replicaCount, int64_t partitionCount) {
  SDY_CHECK(replicaCount == 1 || partitionCount == 1)
      << "Shardy partitioner does not support "
         "replica_count > 1 && partition_count > 1 yet.";
  return replicaCount == 1;
}

Value getDeviceId(Location loc, int64_t replicaCount, int64_t partitionCount,
                  OpBuilder& rewriter) {
  if (usePartitionId(replicaCount, partitionCount)) {
    return stablehlo::PartitionIdOp::create(rewriter, loc);
  }
  return stablehlo::ReplicaIdOp::create(rewriter, loc);
}

stablehlo::ChannelHandleAttr getChannelHandle(MLIRContext* ctx,
                                              int64_t replicaCount,
                                              int64_t partitionCount,
                                              int64_t& nextChannelId) {
  if (usePartitionId(replicaCount, partitionCount)) {
    return stablehlo::ChannelHandleAttr::get(ctx, nextChannelId++,
                                             kCrossPartitionChannelHandleType);
  }
  return nullptr;
}

bool isAllDeviceMesh(MeshAttr mesh) {
  return mesh && !mesh.empty() && !mesh.isSingleDevice();
}

MeshOp getGlobalMeshOp(ModuleOp moduleOp) {
  for (MeshOp meshOp : moduleOp.getOps<MeshOp>()) {
    if (isAllDeviceMesh(meshOp.getMesh())) {
      return meshOp;
    }
  }
  return nullptr;
}

TensorShardingAttr getGlobalReplicatedSharding(int64_t rank,
                                               MeshOp globalMeshOp) {
  if (!globalMeshOp) {
    return TensorShardingAttr();
  }
  return TensorShardingAttr::getFullyReplicated(globalMeshOp.getContext(), rank,
                                                globalMeshOp.getName(),
                                                /*isClosed=*/true);
}

bool isReplicatedOnGlobalMesh(TensorShardingAttr sharding,
                              MeshOp globalMeshOp) {
  if (!sharding || !globalMeshOp ||
      !isFullyReplicatedWithoutUnreducedAxes(sharding)) {
    return false;
  }
  Attribute meshOrRef = sharding.getMeshOrRef();
  if (auto symRef = dyn_cast<FlatSymbolRefAttr>(meshOrRef)) {
    return symRef.getValue() == globalMeshOp.getName();
  }
  return meshOrRef == globalMeshOp.getMesh();
}

int64_t getShardIndex(int64_t deviceId, MeshAttr mesh,
                      ArrayRef<AxisRefAttr> axes) {
  int64_t logicalDeviceId = deviceId;
  ArrayRef<int64_t> deviceIds = mesh.getDeviceIds();
  if (!deviceIds.empty()) {
    const auto* it = llvm::find(deviceIds, deviceId);
    SDY_CHECK(it != deviceIds.end()) << "Device ID not found in mesh";
    logicalDeviceId = std::distance(deviceIds.begin(), it);
  } else {
    SDY_CHECK(deviceId >= 0 && deviceId < mesh.getTotalSize())
        << "Device ID out of range for mesh";
  }

  int64_t shardIndex = 0;
  for (AxisRefAttr axis : axes) {
    int64_t axisSize = axis.getSize(mesh);
    int64_t suffixSize = 1;
    bool foundAxis = false;
    for (MeshAxisAttr meshAxis : mesh.getAxes()) {
      if (foundAxis) {
        suffixSize *= meshAxis.getSize();
      }
      if (meshAxis.getName() == axis.getName()) {
        foundAxis = true;
      }
    }

    int64_t fullSize = mesh.getAxisSize(axis.getName());
    int64_t subAxisStride = fullSize / (axis.getSubAxisPreSize() * axisSize);
    int64_t axisCoord =
        (logicalDeviceId / (suffixSize * subAxisStride)) % axisSize;

    shardIndex = shardIndex * axisSize + axisCoord;
  }
  return shardIndex;
}

Type getDivisiblePaddedType(Type type, TensorShardingAttr sharding,
                            MeshAttr mesh,
                            const llvm::DenseSet<StringRef>* allowedAxes) {
  auto rankedType = dyn_cast<RankedTensorType>(type);
  if (!rankedType || !sharding || sharding.isFullyReplicated() || !mesh) {
    return type;
  }
  SmallVector<int64_t> newShape;
  bool changed = false;
  for (auto [dimSize, dimSharding] :
       llvm::zip_equal(rankedType.getShape(), sharding.getDimShardings())) {
    if (dimSize == ShapedType::kDynamic) {
      newShape.push_back(ShapedType::kDynamic);
      continue;
    }
    int64_t shardCount = 1;
    if (allowedAxes) {
      for (AxisRefAttr axisRef : dimSharding.getAxes()) {
        if (allowedAxes->contains(axisRef.getName())) {
          shardCount *= axisRef.getSize(mesh);
        }
      }
    } else {
      shardCount = dimSharding.getShardedSize(mesh);
    }
    int64_t paddedDim = llvm::alignTo(dimSize, shardCount);
    newShape.push_back(paddedDim);
    if (paddedDim != dimSize) {
      changed = true;
    }
  }
  if (!changed) {
    return type;
  }
  return RankedTensorType::get(newShape, rankedType.getElementType());
}

Type getDivisiblePaddedType(Type type, TensorShardingAttr sharding,
                            const SymbolTable& symbolTable,
                            const llvm::DenseSet<StringRef>* allowedAxes) {
  if (!sharding) {
    return type;
  }
  return getDivisiblePaddedType(type, sharding, sharding.getMesh(symbolTable),
                                allowedAxes);
}

RankedTensorType getDivisiblePaddedType(RankedTensorType globalType,
                                        TensorShardingAttr inSharding,
                                        TensorShardingAttr outSharding,
                                        MeshAttr mesh) {
  if (!mesh) {
    return globalType;
  }
  SDY_CHECK(!inSharding || inSharding.getRank() == globalType.getRank());
  SDY_CHECK(!outSharding || outSharding.getRank() == globalType.getRank());
  SmallVector<int64_t> paddedShape;
  paddedShape.reserve(globalType.getRank());
  for (int64_t dim = 0; dim < globalType.getRank(); ++dim) {
    int64_t dimSize = globalType.getDimSize(dim);
    if (ShapedType::isDynamic(dimSize)) {
      paddedShape.push_back(dimSize);
      continue;
    }
    int64_t inShardSize = getDimShardedSize(inSharding, dim, mesh);
    int64_t outShardSize = getDimShardedSize(outSharding, dim, mesh);
    int64_t divisor = std::lcm(inShardSize, outShardSize);
    paddedShape.push_back(llvm::alignTo(dimSize, divisor));
  }
  return RankedTensorType::get(paddedShape, globalType.getElementType());
}

mlir::stablehlo::AxisRefAttr convertAxisRefAttr(AxisRefAttr sdyAxisRef) {
  MLIRContext* ctx = sdyAxisRef.getContext();
  mlir::stablehlo::SubAxisInfoAttr subAxisInfo = nullptr;
  if (auto sdySubAxisInfo = sdyAxisRef.getSubAxisInfo()) {
    subAxisInfo = mlir::stablehlo::SubAxisInfoAttr::get(
        ctx, sdySubAxisInfo.getPreSize(), sdySubAxisInfo.getSize());
  }
  return mlir::stablehlo::AxisRefAttr::get(ctx, sdyAxisRef.getName(),
                                           subAxisInfo);
}

FlatSymbolRefAttr getOrCreateMeshSymbol(Location loc, ModuleOp module,
                                        Attribute meshOrRef,
                                        SymbolTable& symbolTable) {
  if (auto sym = dyn_cast_or_null<FlatSymbolRefAttr>(meshOrRef)) {
    return sym;
  }
  auto meshAttr = dyn_cast_or_null<MeshAttr>(meshOrRef);
  if (!meshAttr) {
    return nullptr;
  }
  if (!meshAttr.isSingleDevice()) {
    if (MeshOp globalMeshOp = getGlobalMeshOp(module)) {
      if (globalMeshOp.getMesh() == meshAttr) {
        return FlatSymbolRefAttr::get(module.getContext(),
                                      globalMeshOp.getSymName());
      }
    }
  }
  for (MeshOp meshOp : module.getOps<MeshOp>()) {
    if (meshOp.getMesh() == meshAttr) {
      return FlatSymbolRefAttr::get(module.getContext(), meshOp.getSymName());
    }
  }
  OpBuilder moduleBuilder(module.getBodyRegion());
  MeshOp newMeshOp = MeshOp::create(moduleBuilder, loc, "mesh", meshAttr);
  symbolTable.insert(newMeshOp, module.getBody()->begin());
  return FlatSymbolRefAttr::get(module.getContext(), newMeshOp.getSymName());
}

FlatSymbolRefAttr getOrCreateMeshSymbol(Operation* op, Attribute meshOrRef,
                                        SymbolTable& symbolTable) {
  ModuleOp module =
      isa<ModuleOp>(op) ? cast<ModuleOp>(op) : op->getParentOfType<ModuleOp>();
  return getOrCreateMeshSymbol(op->getLoc(), module, meshOrRef, symbolTable);
}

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
  auto checkDims = [&](int64_t startDim, int64_t lastDim,
                       TensorShardingAttr sharding, RankedTensorType type) {
    for (int64_t d = startDim; d < lastDim; ++d) {
      int64_t sc = sharding.getDimShardings()[d].getShardedSize(mesh);
      if (sc > 1 && type.getDimSize(d) % sc != 0) {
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

  while (inDim < inRank || outDim < outRank) {
    int64_t inStart = inDim;
    int64_t outStart = outDim;

    int64_t inProd = inDim < inRank ? inType.getDimSize(inDim++) : 1;
    int64_t outProd = outDim < outRank ? outType.getDimSize(outDim++) : 1;

    while (inProd != outProd && (inDim < inRank || outDim < outRank)) {
      if (inProd < outProd && inDim < inRank) {
        inProd *= inType.getDimSize(inDim++);
      } else if (outProd < inProd && outDim < outRank) {
        outProd *= outType.getDimSize(outDim++);
      } else {
        break;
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

bool isCommunicationFreeReshape(stablehlo::ReshapeOp reshapeOp,
                                TensorShardingAttr inSharding,
                                TensorShardingAttr outSharding, MeshAttr mesh,
                                RankedTensorType inputType,
                                RankedTensorType outputType,
                                ArrayRef<ReshapeGroupInfo> reshapeGroups) {
  if (isShardingEquivalentAcrossReshapes(inSharding, inputType, outSharding,
                                         outputType, reshapeOp,
                                         /*allowNonDivisible=*/false)) {
    return true;
  }

  if (!isShardingEquivalentAcrossReshapes(inSharding, inputType, outSharding,
                                          outputType, reshapeOp,
                                          /*allowNonDivisible=*/true)) {
    return false;
  }

  for (const ReshapeGroupInfo& g : reshapeGroups) {
    if (!g.isPassthrough()) {
      return false;
    }
  }

  return true;
}

bool isCommunicationFreeReshape(stablehlo::ReshapeOp reshapeOp,
                                TensorShardingAttr inSharding,
                                TensorShardingAttr outSharding, MeshAttr mesh,
                                RankedTensorType inputType,
                                RankedTensorType outputType) {
  SmallVector<ReshapeGroupInfo> groups =
      buildReshapeGroupInfos(inputType, outputType);
  return isCommunicationFreeReshape(reshapeOp, inSharding, outSharding, mesh,
                                    inputType, outputType, groups);
}

Value sliceHighSideToType(Location loc, Value operand, Type targetType,
                          TensorShardingAttr sharding, OpBuilder& builder) {
  Type currentType = operand.getType();
  if (currentType == targetType) {
    return operand;
  }
  auto rankedTargetType = cast<RankedTensorType>(targetType);
  int64_t rank = rankedTargetType.getRank();
  SmallVector<int64_t> sliceStarts(rank, 0);
  SmallVector<int64_t> sliceStrides(rank, 1);
  Value sliced = stablehlo::SliceOp::create(
      builder, loc, rankedTargetType, operand,
      builder.getDenseI64ArrayAttr(sliceStarts),
      builder.getDenseI64ArrayAttr(rankedTargetType.getShape()),
      builder.getDenseI64ArrayAttr(sliceStrides));
  if (sharding) {
    setSharding(sliced, sharding);
  }
  return sliced;
}

Attribute getZeroAttr(Type type, OpBuilder& builder) {
  if (Attribute attr = builder.getZeroAttr(type)) {
    return attr;
  }
  Type elemType = type;
  ShapedType shapedType = dyn_cast<ShapedType>(type);
  if (shapedType) {
    elemType = shapedType.getElementType();
  }
  if (auto complexType = dyn_cast<ComplexType>(elemType)) {
    Type complexElemType = complexType.getElementType();
    ShapedType zeroType =
        shapedType ? shapedType : RankedTensorType::get({}, type);
    if (auto floatType = dyn_cast<FloatType>(complexElemType)) {
      APFloat zero(floatType.getFloatSemantics());
      return DenseElementsAttr::get(zeroType,
                                    mlir::Complex<APFloat>(zero, zero));
    }
    if (auto intType = dyn_cast<IntegerType>(complexElemType)) {
      APInt zero(intType.getWidth(), 0, intType.isSigned());
      return DenseElementsAttr::get(zeroType, mlir::Complex<APInt>(zero, zero));
    }
  }
  return nullptr;
}

Value createZeroConstant(Location loc, Type type, OpBuilder& builder) {
  Attribute zeroAttr = getZeroAttr(type, builder);
  SDY_CHECK(zeroAttr) << "Failed to create zero attribute";
  return stablehlo::ConstantOp::create(builder, loc, zeroAttr);
}

Value createScalarIntConstant(Location loc, Type type, int64_t val,
                              OpBuilder& builder) {
  auto tensorType = dyn_cast<RankedTensorType>(type);
  if (!tensorType) {
    tensorType = RankedTensorType::get({}, type);
  }
  SDY_CHECK_EQ(tensorType.getRank(), 0);
  unsigned bitWidth = tensorType.getElementTypeBitWidth();
  bool isSigned = !tensorType.getElementType().isUnsignedInteger();
  SDY_CHECK(canRepresentInt(tensorType.getElementType(), val));
  return stablehlo::ConstantOp::create(
      builder, loc,
      DenseIntElementsAttr::get(tensorType, APInt(bitWidth, val, isSigned)));
}

DenseIntElementsAttr makeWindowPaddingAttr(OpBuilder& builder,
                                           ArrayRef<int64_t> padding) {
  SDY_CHECK_EQ(padding.size() % 2, 0);
  auto padType = RankedTensorType::get(
      {static_cast<int64_t>(padding.size() / 2), 2}, builder.getI64Type());
  return DenseIntElementsAttr::get(padType, padding);
}

DenseIntElementsAttr create1DOffsetsAttr(OpBuilder& builder,
                                         ArrayRef<int64_t> offsets,
                                         std::optional<bool> useI64) {
  bool shouldBeI64 = useI64.value_or(requires64BitOffset(offsets));
  Type elemTy = getIndexOrOffsetType(builder, shouldBeI64);
  auto tensorType =
      RankedTensorType::get({static_cast<int64_t>(offsets.size())}, elemTy);
  if (shouldBeI64) {
    return DenseIntElementsAttr::get(tensorType, offsets);
  }
  SmallVector<int32_t> i32Offsets = llvm::map_to_vector(offsets, [](int64_t o) {
    SDY_CHECK_GE(o, std::numeric_limits<int32_t>::min());
    SDY_CHECK_LE(o, std::numeric_limits<int32_t>::max());
    return static_cast<int32_t>(o);
  });
  return DenseIntElementsAttr::get(tensorType, i32Offsets);
}

Value create1DOffsetsConstant(Location loc, OpBuilder& builder,
                              ArrayRef<int64_t> offsets,
                              std::optional<bool> useI64) {
  DenseIntElementsAttr attr = create1DOffsetsAttr(builder, offsets, useI64);
  return stablehlo::ConstantOp::create(builder, loc, attr.getType(), attr);
}

Value padHighSideToType(Location loc, Value operand, Type targetType,
                        TensorShardingAttr sharding, OpBuilder& builder,
                        Value paddingValue, bool allowSlicePeephole) {
  Type currentType = operand.getType();
  if (currentType == targetType) {
    return operand;
  }
  if (allowSlicePeephole) {
    if (auto sliceOp = operand.getDefiningOp<stablehlo::SliceOp>()) {
      if (sliceOp.getOperand().getType() == targetType) {
        bool allZeros = llvm::all_of(sliceOp.getStartIndices(),
                                     [](int64_t idx) { return idx == 0; });
        bool allUnitStrides = llvm::all_of(
            sliceOp.getStrides(), [](int64_t stride) { return stride == 1; });
        if (allZeros && allUnitStrides) {
          return sliceOp.getOperand();
        }
      }
    }
  }
  auto currentRanked = cast<RankedTensorType>(currentType);
  auto targetRanked = cast<RankedTensorType>(targetType);
  SmallVector<int64_t> edgePaddingHigh(targetRanked.getRank(), 0);
  for (int d = 0; d < targetRanked.getRank(); ++d) {
    edgePaddingHigh[d] =
        targetRanked.getDimSize(d) - currentRanked.getDimSize(d);
  }
  Value padVal = paddingValue;
  if (!padVal) {
    auto zeroType = RankedTensorType::get({}, targetRanked.getElementType());
    padVal = createZeroConstant(loc, zeroType, builder);
  }
  Value padded = stablehlo::PadOp::create(
      builder, loc, targetRanked, operand, padVal,
      builder.getDenseI64ArrayAttr(
          SmallVector<int64_t>(targetRanked.getRank(), 0)),
      builder.getDenseI64ArrayAttr(edgePaddingHigh),
      builder.getDenseI64ArrayAttr(
          SmallVector<int64_t>(targetRanked.getRank(), 0)));
  if (sharding) {
    setSharding(padded, sharding);
  }
  return padded;
}

std::optional<ReductionOp> getReductionType(Region& region) {
  if (region.empty()) {
    return std::nullopt;
  }
  Block& body = region.front();
  auto returnOp = dyn_cast<stablehlo::ReturnOp>(body.getTerminator());
  size_t numResults = returnOp ? returnOp.getNumOperands() : 0;
  if (numResults == 0 || body.getNumArguments() != 2 * numResults) {
    return std::nullopt;
  }
  std::optional<ReductionOp> result;
  for (auto [index, operand] : llvm::enumerate(returnOp.getOperands())) {
    Operation* defOp = operand.getDefiningOp();
    if (!defOp) {
      return std::nullopt;
    }
    // Complex types have no total order for min/max reductions.
    bool isComplex = isa<ComplexType>(getElementTypeOrSelf(operand.getType()));
    std::optional<ReductionOp> curOpType;
    if (isa<stablehlo::AddOp>(defOp)) {
      curOpType = ReductionOp::SUM;
    } else if (isa<stablehlo::MaxOp>(defOp) && !isComplex) {
      curOpType = ReductionOp::MAX;
    } else if (isa<stablehlo::MinOp>(defOp) && !isComplex) {
      curOpType = ReductionOp::MIN;
    } else {
      return std::nullopt;
    }
    Value lhs = body.getArgument(index);
    Value rhs = body.getArgument(index + numResults);
    if ((defOp->getOperand(0) != lhs || defOp->getOperand(1) != rhs) &&
        (defOp->getOperand(0) != rhs || defOp->getOperand(1) != lhs)) {
      return std::nullopt;
    }
    if (!result) {
      result = curOpType;
    } else if (result != curOpType) {
      return std::nullopt;
    }
  }
  return result;
}

std::optional<ReductionOp> getReductionType(Operation* op) {
  if (auto reduceOp = dyn_cast<stablehlo::ReduceOp>(op)) {
    return getReductionType(reduceOp.getBody());
  }
  if (auto scatterOp = dyn_cast<stablehlo::ScatterOp>(op)) {
    return getReductionType(scatterOp.getUpdateComputation());
  }
  if (auto gatherOp = dyn_cast<stablehlo::GatherOp>(op)) {
    // Zeroless floats lack an additive zero; defer masking to
    // ConvertGlobalToLocal.
    auto fTy = dyn_cast<FloatType>(gatherOp.getType().getElementType());
    if (fTy && !APFloat::semanticsHasZero(fTy.getFloatSemantics())) {
      return std::nullopt;
    }
  }
  return ReductionOp::SUM;
}

namespace {

// Efficiently zero-pads a DenseElementsAttr of raw element type `ValueT` (e.g.
// APFloat, APInt, Complex<APFloat>, Complex<APInt>) without allocating MLIR
// Attribute objects for individual elements.
template <typename ValueT>
ElementsAttr padDenseElementsAttrImpl(DenseElementsAttr denseAttr,
                                      RankedTensorType origType,
                                      RankedTensorType paddedType, ValueT zero,
                                      ArrayRef<int64_t> origStrides,
                                      ArrayRef<int64_t> paddedStrides) {
  SmallVector<ValueT> paddedValues(paddedType.getNumElements(), zero);
  int64_t rank = origType.getRank();
  int64_t idx = 0;
  for (ValueT val : denseAttr.getValues<ValueT>()) {
    int64_t temp = idx++;
    int64_t paddedLinearIdx = 0;
    for (int64_t d = 0; d < rank; ++d) {
      int64_t coord = temp / origStrides[d];
      temp %= origStrides[d];
      paddedLinearIdx += coord * paddedStrides[d];
    }
    paddedValues[paddedLinearIdx] = val;
  }
  return DenseElementsAttr::get(paddedType, paddedValues);
}

}  // namespace

ElementsAttr padElementsAttr(ElementsAttr elementsAttr,
                             RankedTensorType origType,
                             RankedTensorType paddedType) {
  if (origType == paddedType) {
    return elementsAttr;
  }
  if (elementsAttr.isSplat()) {
    return SplatElementsAttr::get(paddedType,
                                  elementsAttr.getSplatValue<Attribute>());
  }
  auto denseAttr = dyn_cast<DenseElementsAttr>(elementsAttr);
  if (!denseAttr) {
    return elementsAttr;
  }

  OpBuilder builder(paddedType.getContext());
  auto zeroDenseAttr =
      dyn_cast_or_null<DenseElementsAttr>(getZeroAttr(paddedType, builder));
  SDY_CHECK(zeroDenseAttr) << "Failed to create zero attribute";

  int64_t rank = origType.getRank();
  ArrayRef<int64_t> origShape = origType.getShape();
  ArrayRef<int64_t> paddedShape = paddedType.getShape();

  SmallVector<int64_t> origStrides(rank, 1);
  SmallVector<int64_t> paddedStrides(rank, 1);
  for (int64_t i = rank - 2; i >= 0; --i) {
    origStrides[i] = origStrides[i + 1] * origShape[i + 1];
    paddedStrides[i] = paddedStrides[i + 1] * paddedShape[i + 1];
  }

  Type elemType = paddedType.getElementType();
  if (auto complexType = dyn_cast<ComplexType>(elemType)) {
    Type complexElemType = complexType.getElementType();
    if (isa<FloatType>(complexElemType)) {
      return padDenseElementsAttrImpl<mlir::Complex<APFloat>>(
          denseAttr, origType, paddedType,
          zeroDenseAttr.getSplatValue<mlir::Complex<APFloat>>(), origStrides,
          paddedStrides);
    }
    if (isa<IntegerType>(complexElemType)) {
      return padDenseElementsAttrImpl<mlir::Complex<APInt>>(
          denseAttr, origType, paddedType,
          zeroDenseAttr.getSplatValue<mlir::Complex<APInt>>(), origStrides,
          paddedStrides);
    }
    return elementsAttr;
  }

  if (isa<FloatType>(elemType)) {
    return padDenseElementsAttrImpl<APFloat>(
        denseAttr, origType, paddedType, zeroDenseAttr.getSplatValue<APFloat>(),
        origStrides, paddedStrides);
  }
  if (isa<IntegerType>(elemType)) {
    return padDenseElementsAttrImpl<APInt>(denseAttr, origType, paddedType,
                                           zeroDenseAttr.getSplatValue<APInt>(),
                                           origStrides, paddedStrides);
  }

  return elementsAttr;
}

Attribute getReductionIdentityAttr(Type elementType, ReductionOp reductionOp,
                                   OpBuilder& builder) {
  if (auto floatType = dyn_cast<FloatType>(elementType)) {
    const llvm::fltSemantics& sem = floatType.getFloatSemantics();
    if (reductionOp == ReductionOp::SUM) {
      return APFloat::semanticsHasZero(sem) ? builder.getZeroAttr(floatType)
                                            : Attribute();
    }
    bool isMax = reductionOp == ReductionOp::MAX;
    APFloat val = APFloat::getSmallest(sem, /*Negative=*/false);
    if (APFloat::semanticsHasInf(sem)) {
      val = APFloat::getInf(sem, /*Negative=*/isMax);
    } else if (!isMax || APFloat::semanticsHasSignedRepr(sem)) {
      val = APFloat::getLargest(sem, /*Negative=*/isMax);
    } else if (APFloat::semanticsHasZero(sem)) {
      val = APFloat::getZero(sem);
    }
    return builder.getFloatAttr(floatType, val);
  }
  if (auto intType = dyn_cast<IntegerType>(elementType)) {
    unsigned width = intType.getWidth();
    bool isUnsigned = intType.isUnsigned() || width == 1;
    switch (reductionOp) {
      case ReductionOp::SUM:
        return builder.getZeroAttr(intType);
      case ReductionOp::MIN:
        return builder.getIntegerAttr(
            intType, isUnsigned ? APInt::getMaxValue(width)
                                : APInt::getSignedMaxValue(width));
      case ReductionOp::MAX:
        return builder.getIntegerAttr(
            intType, isUnsigned ? APInt::getMinValue(width)
                                : APInt::getSignedMinValue(width));
    }
  }
  if (auto complexType = dyn_cast<ComplexType>(elementType)) {
    // Complex types only have an additive identity (0, 0).
    if (reductionOp != ReductionOp::SUM) {
      return Attribute();
    }
    Attribute zeroAttr = getReductionIdentityAttr(complexType.getElementType(),
                                                  ReductionOp::SUM, builder);
    return zeroAttr ? builder.getArrayAttr({zeroAttr, zeroAttr}) : Attribute();
  }
  SDY_CHECK(false) << "Unsupported element type for reduction identity";
}

bool shardyGeneratesDeviceCode(bool avoidExportForPartitioning,
                               bool enablePerInstructionPartitioning,
                               PartitionerStage partitionerStage) {
  return !avoidExportForPartitioning && !enablePerInstructionPartitioning &&
         partitionerStage == PartitionerStage::kConvertGlobalToLocal;
}

bool shardyGeneratesDeviceCode(const PropagationOptions& options) {
  return shardyGeneratesDeviceCode(options.avoidExportForPartitioning,
                                   options.enablePerInstructionPartitioning,
                                   options.partitionerStage);
}

}  // namespace sdy
}  // namespace mlir
