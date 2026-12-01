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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <utility>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"  // IWYU pragma: keep
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/util.h"
#include "shardy/dialect/sdy/transforms/export/explicit_reshards_util.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_projection.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_SHARDYRESOLVEPERMUTATIONFACTORSPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {

// -----------------------------------------------------------------------------
// Data structures.
// -----------------------------------------------------------------------------

using MeshCache = DenseMap<MeshAttr, MeshOp>;

// State maintained during resolving permutation factors.
struct ResolutionState {
  IRRewriter& rewriter;
  SymbolTable& symbolTable;
  MeshCache& meshCache;
  int64_t& nextChannelId;
  int64_t replicaCount = 1;
  int64_t partitionCount = 1;
  SmallVector<Operation*> opsToErase;
};

// Returns a channel handle with handle = nextChannelId++ and type = 1
// (CROSS_PARTITION) if usePartitionId is true. Otherwise returns nullptr (to
// perform cross-replica communication without channel handle).
stablehlo::ChannelHandleAttr getChannelHandle(ResolutionState& state) {
  return sdy::getChannelHandle(state.rewriter.getContext(), state.replicaCount,
                               state.partitionCount, state.nextChannelId);
}

// Describes the data exchange needed to perform explicit resharding for a
// single shard in a dimension.
struct ShardExchangeInfo {
  int64_t sourceId;     // Source shard index.
  int64_t localOffset;  // Local start index in that source shard.
};

// Dimension exchange info specific to a reshape operation.
struct ReshapeDimExchangeInfo {
  // Combined dimension sharding attribute of the target output dimensions
  // (groupOutDims) used to convert global partition IDs into local group
  // partition coordinates.
  DimensionShardingAttr targetDimSharding;

  // Returns the target dimension sharding attribute for partition coordinate
  // conversion.
  DimensionShardingAttr getTargetDimSharding() const {
    SDY_CHECK(targetDimSharding);
    return targetDimSharding;
  }
};

// Describes the data exchange needed to perform explicit resharding for a
// single dimension of a tensor operand with permutation factors.
struct DimExchangeInfo {
  // shardExchanges[i] contains the source shard index and local offset for the
  // i-th shard in the dimension.
  SmallVector<ShardExchangeInfo> shardExchanges;
  // Aligned logical output shard size for the dimension.
  int64_t sOut = 0;
  // The length of the local slice (input footprint) in the physical/un-dilated
  // input space needed by the device.
  int64_t sFootprint = 0;
  // Max left and right hops required for dimension exchange.
  int64_t leftHops = 0;
  int64_t rightHops = 0;
  // Indicates if the exchange for this dimension requires cross-device
  // communication.
  bool needsComm = false;
  // Indicates if the exchange for this dimension is supported by HALO exchange.
  // We cannot use HALO exchange if the number of gathered shards (leftHops +
  // rightHops + 1) is equal to or larger than the total shard count in the
  // dimension, AND we need more than 1 hop in at least one direction. A slice
  // dimension with singleSourceSlice set is exempt from this limit.
  bool canUseHalo = true;
  // Reshape-specific data, present if this exchange is for a reshape op.
  std::optional<ReshapeDimExchangeInfo> reshapeInfo;

  // Halo sizes for sliced halo communication.
  int64_t leftHaloSize = 0;
  int64_t rightHaloSize = 0;
  // Whether to use sliced halo exchange for this dimension.
  bool useSlicedHalo = false;
  // Set for a uniform communication-free slice dimension whose local input can
  // be statically sliced at [localStart : localStart + sFootprint].
  std::optional<int64_t> staticLocalSliceStart;
  // Set for a non-uniform communication-free slice dimension where every
  // active shard reads inside [0, sIn), so negative offsets on inactive
  // trailing shards can be clamped to 0 instead of padding the local buffer.
  bool localClampedSlice = false;
  // A stride-1 slice whose data all lives in one input shard.
  struct SingleSourceSlice {
    // Index of the input shard holding the data.
    int64_t sourceShard;
    // Start of the slice within that shard.
    int64_t localStart;
    // Number of elements sliced.
    int64_t size;
  };
  // Set for a slice dimension that is lowered by slicing on the source shard
  // and sending only the sliced pieces, instead of exchanging whole shards.
  std::optional<SingleSourceSlice> singleSourceSlice;

  // Returns the number of left/right elements contributed by neighboring shards
  // before any edge padding is applied.
  int64_t getLeftHaloOrHopsSize(int64_t sIn) const {
    return useSlicedHalo ? (leftHops > 0 ? leftHaloSize : 0) : leftHops * sIn;
  }
  int64_t getRightHaloOrHopsSize(int64_t sIn) const {
    return useSlicedHalo ? (rightHops > 0 ? rightHaloSize : 0)
                         : rightHops * sIn;
  }
  // Returns the base offset of the local shard within the concatenated halo
  // buffer given lowPad (in undilated elements before the first concat
  // segment).
  int64_t getBaseOffsetInConcat(int64_t lowPad, int64_t sIn) const {
    return lowPad + getLeftHaloOrHopsSize(sIn);
  }
};

// Describes the data exchange needed to perform explicit resharding for a
// tensor operand with permutation factors.
struct DataExchangeInfo {
  // The result shape after padding the input for sharding divisibility.
  SmallVector<int64_t> divisibleInputShape;
  // Contains the axes sharding all sharded dimensions (i.e. dim size > 1).
  llvm::SmallDenseSet<AxisRefAttr> manualAxes;
  // dimExchanges[i] contains the exchange info for the i-th sharded
  // dimension of the sharded tensor operand.
  SmallVector<DimExchangeInfo, 2> dimExchanges;

  // Returns true if any of the sharded dimensions require cross-device
  // communication.
  bool needsComm() const {
    return llvm::any_of(dimExchanges, [](const DimExchangeInfo& dimExchange) {
      return dimExchange.needsComm;
    });
  }
};

// Returns true if the data exchange can be resolved using HALO exchange.
bool canUseHalo(const DataExchangeInfo& info) {
  return llvm::all_of(info.dimExchanges,
                      [](const DimExchangeInfo& dimExchange) {
                        return dimExchange.canUseHalo;
                      });
}

// Sharded dimension exchange context.
struct ShardedDimContext {
  // Aligned logical input shard size for the dimension.
  int64_t sIn;
  // The number of devices used for sharding this dimension.
  int64_t shardCount;
};

// Values used to dynamic-slice the assembled HALO buffer.
struct HaloSliceOffset {
  // Dynamic slice start index along the exchanged dimension in the assembled
  // HALO buffer (dilated units for pad/slice, undilated units for window ops).
  Value offset;
  // A scalar constant 0 with the same element type as offset (i32 or i64),
  // used to initialize offsets of other dimensions in the dynamic slice array.
  Value zeroConst;
};

using PostProcessFn =
    std::function<Value(Value, Value, RankedTensorType, ResolutionState&)>;
using VariadicPostProcessFn = std::function<SmallVector<Value>(
    ValueRange, ValueRange, ArrayRef<RankedTensorType>, ResolutionState&)>;

// -----------------------------------------------------------------------------
// Coordinate math & index conversion helpers.
// -----------------------------------------------------------------------------

// Decomposes a linear logical index into mesh coordinates.
SmallVector<int64_t> getMeshCoordinates(int64_t index,
                                        ArrayRef<MeshAxisAttr> axes) {
  SmallVector<int64_t> coords(axes.size());
  for (int64_t j = static_cast<int64_t>(axes.size()) - 1; j >= 0; --j) {
    coords[j] = index % axes[j].getSize();
    index /= axes[j].getSize();
  }
  return coords;
}

// Recomposes a linear logical index from mesh coordinates.
int64_t getLinearIndexFromCoordinates(ArrayRef<int64_t> coords,
                                      ArrayRef<MeshAxisAttr> axes) {
  int64_t index = 0;
  int64_t multiplier = 1;
  for (int64_t j = static_cast<int64_t>(axes.size()) - 1; j >= 0; --j) {
    index += coords[j] * multiplier;
    multiplier *= axes[j].getSize();
  }
  return index;
}

// Decomposes `shardIndex` into a multi-dimensional coordinate in
// `groupOutDims`, then uses this coordinate and `groupOutStrides` to compute
// the linear start offset in unpadded output space.
int64_t getLinearDataStartOffsetForShardIdx(int64_t shardIndex,
                                            ArrayRef<int64_t> groupOutDims,
                                            ArrayRef<int64_t> groupOutStrides,
                                            TensorShardingAttr outSharding,
                                            RankedTensorType resultType,
                                            MeshAttr mesh) {
  int64_t linearStartOffset = 0;
  int64_t remainingShardIdx = shardIndex;
  for (int64_t idx = static_cast<int64_t>(groupOutDims.size()) - 1; idx >= 0;
       --idx) {
    int64_t outDim = groupOutDims[idx];
    int64_t numShardsPerDim =
        outSharding.getDimShardings()[outDim].getShardedSize(mesh);
    int64_t shardCoord = remainingShardIdx % numShardsPerDim;
    remainingShardIdx /= numShardsPerDim;

    int64_t shardTileSize =
        llvm::divideCeil(resultType.getDimSize(outDim), numShardsPerDim);
    int64_t dimStride = groupOutStrides[idx];
    linearStartOffset += shardCoord * shardTileSize * dimStride;
  }
  return linearStartOffset;
}

// Returns the index of the mesh axis with the given name.
int64_t getMeshAxisIndex(ArrayRef<MeshAxisAttr> axes, StringRef name) {
  for (auto [index, axis] : llvm::enumerate(axes)) {
    if (axis.getName() == name) {
      return static_cast<int64_t>(index);
    }
  }
  return -1;
}

Value createDeviceId(Location loc, ResolutionState& state) {
  return getDeviceId(loc, state.replicaCount, state.partitionCount,
                     state.rewriter);
}

// Returns the logical index of the shard that the given device (`deviceId`)
// resides in, along the given dimension sharding.
int64_t getShardIndex(int64_t deviceId, MeshAttr mesh,
                      DimensionShardingAttr dimSharding) {
  return getShardIndex(deviceId, mesh, dimSharding.getAxes());
}

// Projects the runtime globalPartitionId to a 0-based shard index for the
// provided targetDimSharding (which may include sub-axes or combined output
// dimensions in a reshape group).
//
// For meshes with explicit device_ids, precomputes a lookup table of shard
// indices at compile time and emits a stablehlo.dynamic_slice. For standard
// iota meshes, emits closed-form HLO arithmetic ops (div, rem, mul, add).
Value convertPartitionIdToIdInGroup(Location loc, Value globalPartitionId,
                                    MeshAttr mesh,
                                    DimensionShardingAttr targetDimSharding,
                                    IRRewriter& rewriter,
                                    Type targetElemTy = nullptr) {
  if (!targetElemTy) {
    targetElemTy = rewriter.getI32Type();
  }

  // If mesh has explicit non-iota device_ids mapping, use lookup table
  // constant.
  if (!mesh.getDeviceIds().empty()) {
    int64_t totalDevices = mesh.getTotalSize();
    SmallVector<int64_t> shardIndices = llvm::map_to_vector(
        llvm::seq<int64_t>(0, totalDevices), [&](int64_t devId) {
          return getShardIndex(devId, mesh, targetDimSharding);
        });
    Value shardIndicesConst = create1DOffsetsConstant(
        loc, rewriter, shardIndices, targetElemTy.isInteger(64));

    auto sliceOp = stablehlo::DynamicSliceOp::create(
        rewriter, loc, RankedTensorType::get({1}, targetElemTy),
        shardIndicesConst, globalPartitionId,
        rewriter.getDenseI64ArrayAttr({1}));

    return stablehlo::ReshapeOp::create(
        rewriter, loc, RankedTensorType::get({}, targetElemTy), sliceOp);
  }

  Type pidElemTy =
      cast<RankedTensorType>(globalPartitionId.getType()).getElementType();

  // Standard iota mesh: compute shard index via scalar HLO arithmetic ops.
  Value idInGroup = nullptr;
  ArrayRef<MeshAxisAttr> meshAxes = mesh.getAxes();
  int64_t totalMeshDevices = mesh.getTotalSize();

  for (AxisRefAttr axis : targetDimSharding.getAxes()) {
    int64_t axisSize = axis.getSize(mesh);
    int64_t suffixSize = 1;
    bool foundAxis = false;
    for (MeshAxisAttr meshAxis : meshAxes) {
      if (foundAxis) {
        suffixSize *= meshAxis.getSize();
      }
      if (meshAxis.getName() == axis.getName()) {
        foundAxis = true;
      }
    }

    int64_t fullSize = mesh.getAxisSize(axis.getName());
    int64_t subAxisStride = fullSize / (axis.getSubAxisPreSize() * axisSize);
    int64_t divisor = suffixSize * subAxisStride;

    // Compute div, rem, and multi-axis accumulation in the native element type
    // of globalPartitionId (for example, ui32) before converting to
    // targetElemTy, and skip rem when the axis spans the most significant
    // dimension of the mesh (axisSize * divisor == totalMeshDevices).
    Value coord = globalPartitionId;
    if (divisor > 1) {
      coord = stablehlo::DivOp::create(
          rewriter, loc, coord.getType(), coord,
          createScalarIntConstant(loc, pidElemTy, divisor, rewriter));
    }
    if (axisSize * divisor < totalMeshDevices) {
      coord = stablehlo::RemOp::create(
          rewriter, loc, coord.getType(), coord,
          createScalarIntConstant(loc, pidElemTy, axisSize, rewriter));
    }

    if (!idInGroup) {
      idInGroup = coord;
    } else {
      idInGroup = stablehlo::MulOp::create(
          rewriter, loc, idInGroup,
          createScalarIntConstant(loc, pidElemTy, axisSize, rewriter));
      idInGroup = stablehlo::AddOp::create(rewriter, loc, idInGroup, coord);
    }
  }

  if (!idInGroup) {
    idInGroup = createScalarIntConstant(loc, targetElemTy, 0, rewriter);
  } else if (pidElemTy != targetElemTy) {
    idInGroup = stablehlo::ConvertOp::create(
        rewriter, loc, RankedTensorType::get({}, targetElemTy), idInGroup);
  }

  return idInGroup;
}

// Returns true if offset calculation in computeHaloSliceOffset requires 64-bit
// arithmetic across [0, shardCount - 1].
bool haloSliceOffsetRequires64Bit(int64_t shardCount, int64_t diffSize,
                                  int64_t baseOffset, int64_t baseDilation,
                                  bool usesBaseDilationConstant) {
  int64_t endInPartition = (shardCount - 1) * diffSize;
  int64_t endOffset = endInPartition + baseOffset;
  return requires64BitOffset(
             {diffSize, baseOffset, endInPartition, endOffset}) ||
         (usesBaseDilationConstant && requires64BitOffset(baseDilation));
}

// Computes the dynamic slice start offset inside the assembled HALO buffer:
//
//   dilatedOffset = partitionId * diffSize + baseOffset
//   offset = max(dilatedOffset, 0)                 if !undilated
//   offset = max(dilatedOffset, 0) / baseDilation  if undilated
//
// When clampToZero is false, the runtime max with 0 is omitted. Therefore,
// clampToZero may be false only when dilatedOffset >= 0 for all shards in
// [0, shardCount - 1]. This function also requires shardCount >= 1,
// diffSize != 0, and baseDilation >= 1.
//
// When undilated is true, baseDilation > 1, and diffSize is divisible by
// baseDilation, the division is folded at compile time using:
//   max(partitionId * diffSize + baseOffset, 0) / baseDilation
//     == max(partitionId * (diffSize / baseDilation) +
//                floor(baseOffset / baseDilation),
//            0)
// avoiding a runtime stablehlo.divide.
//
// Derivation of dilatedOffset:
// 1. In a global coordinate system, the start index of the partition's
//    needed input segment is:
//      globalOffset = partitionId * sOut * stride - padLow
// 2. The partition's own local input starts at:
//      globalInputStart = partitionId * sInDilated
// 3. Inside the locally assembled HALO buffer, left neighbor segments,
//    low-padding, and any left-segment trimming shift the local input's start
//    position to localInputStart.
// 4. Applying shift = localInputStart - globalInputStart yields:
//      dilatedOffset = partitionId * (sOut * stride - sInDilated) + baseOffset
//                    = partitionId * diffSize + baseOffset
HaloSliceOffset computeHaloSliceOffset(Location loc, Value partitionId,
                                       int64_t shardCount, int64_t diffSize,
                                       int64_t baseOffset, int64_t baseDilation,
                                       bool undilated, bool clampToZero,
                                       ResolutionState& state) {
  SDY_CHECK_GE(shardCount, 1);
  SDY_CHECK_NE(diffSize, 0);
  SDY_CHECK_GE(baseDilation, 1);
  if (!clampToZero) {
    SDY_CHECK_GE(baseOffset, 0);
    SDY_CHECK_GE((shardCount - 1) * diffSize + baseOffset, 0);
  }

  IRRewriter& rewriter = state.rewriter;
  if (undilated && baseDilation > 1 && diffSize % baseDilation == 0) {
    diffSize /= baseDilation;
    baseOffset = llvm::divideFloorSigned(baseOffset, baseDilation);
    baseDilation = 1;
  }

  bool usesBaseDilationConstant = undilated && baseDilation > 1;
  bool useI64 = haloSliceOffsetRequires64Bit(
      shardCount, diffSize, baseOffset, baseDilation, usesBaseDilationConstant);
  Type offsetElemTy = getIndexOrOffsetType(rewriter, useI64);
  auto scalarOffsetType = RankedTensorType::get({}, offsetElemTy);

  if (partitionId.getType() != scalarOffsetType) {
    partitionId = stablehlo::ConvertOp::create(rewriter, loc, scalarOffsetType,
                                               partitionId);
  }
  Value diffSizeVal =
      createScalarIntConstant(loc, offsetElemTy, diffSize, rewriter);
  Value baseOffsetVal =
      createScalarIntConstant(loc, offsetElemTy, baseOffset, rewriter);
  Value offsetInPartition =
      stablehlo::MulOp::create(rewriter, loc, partitionId, diffSizeVal);
  Value offset =
      stablehlo::AddOp::create(rewriter, loc, offsetInPartition, baseOffsetVal);
  Value zeroConst = createZeroConstant(loc, scalarOffsetType, rewriter);
  // Only clamp offset to 0 when the minimum offset across all shards can be
  // negative.
  if (clampToZero) {
    offset = stablehlo::MaxOp::create(rewriter, loc, offset, zeroConst);
  }
  if (usesBaseDilationConstant) {
    Value baseDilationVal =
        createScalarIntConstant(loc, offsetElemTy, baseDilation, rewriter);
    offset = stablehlo::DivOp::create(rewriter, loc, offset.getType(), offset,
                                      baseDilationVal);
  }
  return {offset, zeroConst};
}

// -----------------------------------------------------------------------------
// Window and padding attribute helpers.
// -----------------------------------------------------------------------------

// Returns the value at 'dim' for an optional dimension attribute array,
// returning the specified default value if the attribute is absent. This
// routine is used to inspect attributes such as window_strides and
// window_dilations, where the absence of these attributes implies a default
// value of 1.
template <typename T>
int64_t getDimProperty(const std::optional<T>& propertyAttr, int64_t dim,
                       int64_t defaultValue = 1) {
  return propertyAttr ? (*propertyAttr)[dim] : defaultValue;
}

// Unpacks an optional property attribute array into a list of values for each
// dimension, defaulting to 'defaultValue' when the attribute is absent.
template <typename T>
SmallVector<int64_t> getDimProperties(const std::optional<T>& propertyAttr,
                                      int64_t rank, int64_t defaultValue = 1) {
  SmallVector<int64_t> properties;
  properties.reserve(rank);
  for (int64_t i = 0; i < rank; ++i) {
    properties.push_back(getDimProperty(propertyAttr, i, defaultValue));
  }
  return properties;
}

// Unpacks an optional property attribute array and maps it to spatial
// dimensions, defaulting to 'defaultValue' on other (non-spatial) dimensions.
template <typename T>
SmallVector<int64_t> getSpatialProperties(const std::optional<T>& propertyAttr,
                                          int64_t rank,
                                          ArrayRef<int64_t> spatialDimensions,
                                          int64_t defaultValue = 1) {
  SmallVector<int64_t> properties(rank, defaultValue);
  for (auto [i, dim] : llvm::enumerate(spatialDimensions)) {
    properties[dim] = getDimProperty(propertyAttr, i, defaultValue);
  }
  return properties;
}

// Returns the pad_low list for all dimensions of the sharded tensor.
SmallVector<int64_t> getPaddingLows(
    std::optional<DenseIntElementsAttr> paddingAttr, int64_t rank) {
  SmallVector<int64_t> padLows(rank, 0);
  for (int64_t dim = 0; dim < rank; ++dim) {
    padLows[dim] = getWindowPadding(paddingAttr, dim).first;
  }
  return padLows;
}

// Returns a [rank, 2] padding attribute that preserves padding on unsharded
// dimensions and sets padding to 0 on sharded dimensions.
DenseIntElementsAttr getReplicatedDimsPaddingAttr(
    std::optional<DenseIntElementsAttr> paddingAttr, int64_t rank,
    TensorShardingAttr sharding, MeshAttr mesh, OpBuilder& builder) {
  SmallVector<int64_t> localPadding(rank * 2, 0);
  if (paddingAttr.has_value() && *paddingAttr && !paddingAttr->empty()) {
    for (int64_t i = 0; i < rank; ++i) {
      if (sharding.getDimShardings()[i].getShardedSize(mesh) <= 1) {
        auto [padLow, padHigh] = getWindowPadding(paddingAttr, i);
        localPadding[2 * i] = padLow;
        localPadding[2 * i + 1] = padHigh;
      }
    }
  }
  auto padType = RankedTensorType::get({rank, 2}, builder.getI64Type());
  return DenseIntElementsAttr::get(padType, localPadding);
}
// -----------------------------------------------------------------------------
// Mesh & sharding configuration helpers.
// -----------------------------------------------------------------------------

// Returns a new MeshAttr where the ordering of devices along the specified
// 'axesToReverse' is reversed.
MeshAttr getMeshWithReversedAxes(MeshAttr mesh,
                                 ArrayRef<AxisRefAttr> axesToReverse) {
  int64_t totalSize = mesh.getTotalSize();
  SmallVector<int64_t> originalDeviceIds;
  if (mesh.getDeviceIds().empty()) {
    originalDeviceIds.reserve(totalSize);
    for (int64_t i = 0; i < totalSize; ++i) {
      originalDeviceIds.push_back(i);
    }
  } else {
    originalDeviceIds.assign(mesh.getDeviceIds().begin(),
                             mesh.getDeviceIds().end());
  }

  SmallVector<int64_t> newDeviceIds(totalSize);
  ArrayRef<MeshAxisAttr> meshAxes = mesh.getAxes();
  for (int64_t i = 0; i < totalSize; ++i) {
    SmallVector<int64_t> coords = getMeshCoordinates(i, meshAxes);
    SmallVector<int64_t> newCoords = coords;
    for (AxisRefAttr axisRef : axesToReverse) {
      int64_t meshIdx = getMeshAxisIndex(meshAxes, axisRef.getName());
      int64_t fullSize = meshAxes[meshIdx].getSize();
      int64_t subSize = axisRef.getSize(mesh);
      int64_t preSize = axisRef.getSubAxisPreSize();

      // Calculate the physical stride (distance between logical shards) for
      // this sub-axis.
      int64_t postSize = fullSize / (preSize * subSize);
      // Identify the relative coordinate of this device within the specific
      // sub-axis factor.
      int64_t subCoord = (coords[meshIdx] / postSize) % subSize;

      // Calculate the new coordinate by flipping the sub-axis component.
      int64_t newSubCoord = subSize - 1 - subCoord;
      // Update the new coordinate by adding the difference between the new
      // and old sub-axis coordinates, scaled by the stride.
      newCoords[meshIdx] += (newSubCoord - subCoord) * postSize;
    }

    newDeviceIds[i] =
        originalDeviceIds[getLinearIndexFromCoordinates(newCoords, meshAxes)];
  }
  return MeshAttr::get(mesh.getContext(), mesh.getAxes(), newDeviceIds);
}

MeshOp getOrCreateMesh(Location loc, ModuleOp module, MeshAttr meshAttr,
                       StringRef baseName, SymbolTable& symbolTable,
                       MeshCache& meshCache) {
  auto emplaceResult = meshCache.try_emplace(meshAttr, nullptr);
  if (emplaceResult.second) {
    OpBuilder moduleBuilder(module.getBodyRegion());
    MeshOp meshOp = MeshOp::create(moduleBuilder, loc, baseName, meshAttr);
    // Insert the op and rename if needed to avoid name collisions.
    symbolTable.insert(meshOp, module.getBody()->begin());
    emplaceResult.first->second = meshOp;
  }
  return emplaceResult.first->second;
}

// Returns a TensorShardingAttr where all specific axis references in
// axesToRemove are removed.
TensorShardingAttr removeAxisRefsFromSharding(
    TensorShardingAttr sharding, ArrayRef<AxisRefAttr> axesToRemove,
    MeshAttr mesh) {
  if (axesToRemove.empty()) {
    return sharding;
  }
  SmallVector<DimensionShardingAttr> newDimShardings(
      sharding.getDimShardings());
  for (DimensionShardingAttr& dimSharding : newDimShardings) {
    SmallVector<AxisRefAttr> newAxes =
        getAxisSetDiff(dimSharding.getAxes(), axesToRemove, mesh);
    std::optional<int64_t> priority =
        (dimSharding.getIsClosed() && newAxes.empty())
            ? std::nullopt
            : dimSharding.getPriority();
    dimSharding = DimensionShardingAttr::get(
        sharding.getContext(), newAxes, dimSharding.getIsClosed(), priority);
  }
  return TensorShardingAttr::get(sharding.getContext(), sharding.getMeshOrRef(),
                                 newDimShardings, sharding.getReplicatedAxes(),
                                 sharding.getUnreducedAxes(),
                                 sharding.getReductionOp());
}

// Returns a TensorShardingAttr where all axes overlapping `axes` are removed.
TensorShardingAttr removeAxesFromSharding(
    TensorShardingAttr sharding, const llvm::SmallDenseSet<AxisRefAttr>& axes,
    MeshAttr mesh) {
  SmallVector<AxisRefAttr> axesToRemove(axes.begin(), axes.end());
  return removeAxisRefsFromSharding(sharding, axesToRemove, mesh);
}

int64_t getManualShardCount(
    DimensionShardingAttr dimSharding, MeshAttr mesh,
    const llvm::SmallDenseSet<AxisRefAttr>& manualAxes) {
  int64_t count = 1;
  for (AxisRefAttr axis : dimSharding.getAxes()) {
    for (AxisRefAttr manualAxis : manualAxes) {
      if (std::optional<AxisRefAttr> overlap = axis.getOverlap(manualAxis)) {
        count *= overlap->getSize(mesh);
      }
    }
  }
  return count;
}

// Given the padded global dimension size and the manual computation axes,
// returns the local dimension size for the dimension inside manual computation.
int64_t getLocalDimSize(DimensionShardingAttr dimSharding, int64_t dimSize,
                        MeshAttr mesh,
                        const llvm::SmallDenseSet<AxisRefAttr>& manualAxes) {
  int64_t manualFactor = getManualShardCount(dimSharding, mesh, manualAxes);
  SDY_CHECK(dimSize % manualFactor == 0);
  return dimSize / manualFactor;
}

SmallVector<AxisRefAttr> getManualAxesAttrs(
    MeshAttr mesh, const llvm::SmallDenseSet<AxisRefAttr>& manualAxes) {
  SmallVector<AxisRefAttr> manualAxesAttrs(manualAxes.begin(),
                                           manualAxes.end());
  sortAndMergeAxes(manualAxesAttrs, mesh);
  return manualAxesAttrs;
}

SmallVector<AxisRefAttr> getManualAxesInDim(
    DimensionShardingAttr dimSharding, MeshAttr mesh,
    const llvm::SmallDenseSet<AxisRefAttr>& manualAxes) {
  SmallVector<AxisRefAttr> sortedManualAxes =
      getManualAxesAttrs(mesh, manualAxes);
  SmallVector<AxisRefAttr> manualAxesInDim;
  for (AxisRefAttr axisRef : dimSharding.getAxes()) {
    for (AxisRefAttr manualAxis : sortedManualAxes) {
      if (std::optional<AxisRefAttr> overlap = axisRef.getOverlap(manualAxis)) {
        manualAxesInDim.push_back(*overlap);
      }
    }
  }
  return manualAxesInDim;
}

// -----------------------------------------------------------------------------
// Pad and slice helpers for dimension alignment.
// -----------------------------------------------------------------------------

inline int64_t getPaddedDimSize(int64_t dimSize, int64_t shardCount) {
  return llvm::alignTo(dimSize, shardCount);
}

// Creates a zero scalar constant of element type `elemType`.
inline Value createZeroScalarConstant(Location loc, Type elemType,
                                      IRRewriter& rewriter) {
  return createZeroConstant(loc, RankedTensorType::get({}, elemType), rewriter);
}

// Pads the high side of `operand` with `paddingValue` (default zero if null)
// to match the target `paddedShape`. When used to align dimensions for the
// input sharding's own divisibility, the created pad op is a
// communication-free operation.
Value padHighSideToShape(Location loc, Value operand,
                         ArrayRef<int64_t> paddedShape,
                         TensorShardingAttr sharding, IRRewriter& rewriter,
                         Value paddingValue = nullptr) {
  auto type = cast<RankedTensorType>(operand.getType());
  if (paddedShape == type.getShape()) {
    return operand;
  }
  auto paddedType = RankedTensorType::get(paddedShape, type.getElementType());
  return padHighSideToType(loc, operand, paddedType, sharding, rewriter,
                           paddingValue);
}

// Slices val along dimension dim on [sliceStart, sliceLimit) with stride 1 and
// attaches sharding to the result. Returns val directly if skipFullDimSlice is
// true and the slice covers the full dimension.
Value sliceAlongDim(Location loc, Value val, int64_t dim, int64_t sliceStart,
                    int64_t sliceLimit, TensorShardingAttr sharding,
                    IRRewriter& rewriter, bool skipFullDimSlice = true) {
  auto valType = cast<RankedTensorType>(val.getType());
  if (skipFullDimSlice && sliceStart == 0 &&
      sliceLimit == valType.getDimSize(dim)) {
    return val;
  }
  int64_t rank = valType.getRank();
  SmallVector<int64_t> starts(rank, 0);
  SmallVector<int64_t> limits = llvm::to_vector(valType.getShape());
  SmallVector<int64_t> strides(rank, 1);
  starts[dim] = sliceStart;
  limits[dim] = sliceLimit;
  SmallVector<int64_t> slicedShape = llvm::to_vector(valType.getShape());
  slicedShape[dim] = sliceLimit - sliceStart;
  auto slicedType =
      RankedTensorType::get(slicedShape, valType.getElementType());
  auto sliceOp = stablehlo::SliceOp::create(
      rewriter, loc, slicedType, val, rewriter.getDenseI64ArrayAttr(starts),
      rewriter.getDenseI64ArrayAttr(limits),
      rewriter.getDenseI64ArrayAttr(strides));
  setSharding(sliceOp.getResult(), sharding);
  return sliceOp.getResult();
}

// -----------------------------------------------------------------------------
// Core HALO exchange helpers.
// -----------------------------------------------------------------------------

// For each logical device i in the 'manualMesh', computes the logical device
// j that should receive the shifted data of i if the dimension is
// partitioned by the manual axes in 'manualAxesInDim'. The number of devices
// to shift is given by 'shardOffset'. If cyclicParticipatingShards is set,
// shifts cyclically across the first cyclicParticipatingShards shards along
// manualAxesInDim. If sourceShard is set, only devices in that shard of the
// dimension send. Returns all the (i, j) pairs where i is the source device
// and j is the target device.
SmallVector<int64_t> getDataShiftSourceTargetPairs(
    MeshAttr manualMesh, ArrayRef<AxisRefAttr> manualAxesInDim,
    int64_t shardOffset,
    std::optional<int64_t> cyclicParticipatingShards = std::nullopt,
    std::optional<int64_t> sourceShard = std::nullopt) {
  ArrayRef<MeshAxisAttr> manualMeshAxes = manualMesh.getAxes();
  int64_t totalSize = manualMesh.getTotalSize();
  SmallVector<int64_t> pairs;

  struct AxisShiftInfo {
    int64_t meshIdx;
    int64_t subSize;
    int64_t postSize;
  };
  SmallVector<AxisShiftInfo> axisInfos;
  axisInfos.reserve(manualAxesInDim.size());
  int64_t totalShardsInDim = 1;
  for (AxisRefAttr axisRef : manualAxesInDim) {
    int64_t meshIdx = getMeshAxisIndex(manualMeshAxes, axisRef.getName());
    int64_t fullSize = manualMeshAxes[meshIdx].getSize();
    int64_t subSize = axisRef.getSize(manualMesh);
    int64_t preSize = axisRef.getSubAxisPreSize();
    int64_t postSize = fullSize / (preSize * subSize);
    axisInfos.push_back({meshIdx, subSize, postSize});
    totalShardsInDim *= subSize;
  }

  ArrayRef<int64_t> deviceIds = manualMesh.getDeviceIds();
  for (int64_t i = 0; i < totalSize; ++i) {
    SmallVector<int64_t> coords = getMeshCoordinates(i, manualMeshAxes);
    int64_t coordInDim = 0;
    for (const AxisShiftInfo& info : axisInfos) {
      int64_t subCoord = (coords[info.meshIdx] / info.postSize) % info.subSize;
      coordInDim = coordInDim * info.subSize + subCoord;
    }
    if (sourceShard && coordInDim != *sourceShard) {
      continue;
    }

    int64_t targetCoordInDim = coordInDim + shardOffset;
    if (cyclicParticipatingShards) {
      if (coordInDim >= *cyclicParticipatingShards) {
        continue;
      }
      targetCoordInDim =
          llvm::mod(targetCoordInDim, *cyclicParticipatingShards);
    } else if (targetCoordInDim < 0 || targetCoordInDim >= totalShardsInDim) {
      continue;
    }

    SmallVector<int64_t> nextCoords = coords;
    for (const AxisShiftInfo& info : llvm::reverse(axisInfos)) {
      int64_t subCoord = (coords[info.meshIdx] / info.postSize) % info.subSize;
      int64_t targetSubCoord = targetCoordInDim % info.subSize;
      targetCoordInDim /= info.subSize;
      nextCoords[info.meshIdx] += (targetSubCoord - subCoord) * info.postSize;
    }

    int64_t nextFlatIndex =
        getLinearIndexFromCoordinates(nextCoords, manualMeshAxes);
    int64_t src = deviceIds.empty() ? i : deviceIds[i];
    int64_t tgt = deviceIds.empty() ? nextFlatIndex : deviceIds[nextFlatIndex];
    pairs.push_back(src);
    pairs.push_back(tgt);
  }
  return pairs;
}

// Generates code to right shift elements logically in each local device across
// the partitioning space using HALO exchange and support multi-hop shifts.
Value rightShiftData(Location loc, Value input, int64_t dim, int64_t totalShift,
                     TensorShardingAttr sharding, MeshAttr mesh,
                     const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
                     ResolutionState& state) {
  auto inputType = cast<RankedTensorType>(input.getType());
  int64_t shardSize = inputType.getDimSize(dim);
  TensorShardingAttr localSharding =
      removeAxesFromSharding(sharding, manualAxes, mesh);

  // Parse manual axes for the sharded dimension.
  SmallVector<AxisRefAttr> manualAxesInDim =
      getManualAxesInDim(sharding.getDimShardings()[dim], mesh, manualAxes);

  int64_t hops = totalShift / shardSize;
  int64_t fraction = totalShift % shardSize;

  // Helper to slice [sliceStart, sliceLimit) along dim and collective-permute
  // the piece by deviceOffset devices. Avoids creating the slice when pairs
  // is empty (out-of-bounds shift filled with zeros).
  auto permutePiece = [&](int64_t sliceStart, int64_t sliceLimit,
                          int64_t deviceOffset) -> Value {
    if (deviceOffset == 0) {
      return sliceAlongDim(loc, input, dim, sliceStart, sliceLimit,
                           localSharding, state.rewriter);
    }
    SmallVector<int64_t> pairs =
        getDataShiftSourceTargetPairs(mesh, manualAxesInDim, deviceOffset);
    if (pairs.empty()) {
      SmallVector<int64_t> pieceShape = llvm::to_vector(inputType.getShape());
      pieceShape[dim] = sliceLimit - sliceStart;
      auto pieceType =
          RankedTensorType::get(pieceShape, inputType.getElementType());
      Value zeroConst = createZeroScalarConstant(
          loc, inputType.getElementType(), state.rewriter);
      auto bcast = stablehlo::BroadcastInDimOp::create(
          state.rewriter, loc, pieceType, zeroConst,
          state.rewriter.getDenseI64ArrayAttr({}));
      setSharding(bcast, localSharding);
      return bcast;
    }
    Value piece = sliceAlongDim(loc, input, dim, sliceStart, sliceLimit,
                                localSharding, state.rewriter);
    auto pairType =
        RankedTensorType::get({static_cast<int64_t>(pairs.size()) / 2, 2},
                              state.rewriter.getI64Type());
    auto channelAttr = getChannelHandle(state);
    auto permOp = stablehlo::CollectivePermuteOp::create(
        state.rewriter, loc, piece.getType(), piece,
        DenseIntElementsAttr::get(pairType, pairs), channelAttr);
    setSharding(permOp.getResult(), localSharding);
    return permOp.getResult();
  };

  if (fraction == 0) {
    return permutePiece(0, shardSize, hops);
  }

  int64_t headSliceSize = shardSize - fraction;

  // tail slices input[shardSize - fraction : shardSize] and permutes by
  // hops + 1.
  Value tail = permutePiece(headSliceSize, shardSize, hops + 1);

  // head slices input[0 : headSliceSize] and permutes by hops.
  Value head = permutePiece(0, headSliceSize, hops);

  // Concat tail followed by head
  Value concat = stablehlo::ConcatenateOp::create(state.rewriter, loc,
                                                  ValueRange{tail, head}, dim);
  setSharding(concat, localSharding);
  return concat;
}

// Generates the local device code wrapped inside a manual computation to
// implement HALO exchange for shifting data to the right. This effectively
// moves the padding in the operand of a reverse op from high edge to low edge.
Value haloRightShiftData(Location loc, Value input, TensorShardingAttr sharding,
                         MeshAttr mesh,
                         const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
                         ArrayRef<int64_t> dimsToShift,
                         ArrayRef<int64_t> shiftAmounts,
                         ResolutionState& state) {
  // Compute the local tensor shape for the operand inside manual computation.
  SmallVector<int64_t> localShape;
  localShape.reserve(sharding.getDimShardings().size());
  auto inputType = cast<RankedTensorType>(input.getType());
  for (auto [dim, dimSharding] : llvm::enumerate(sharding.getDimShardings())) {
    localShape.push_back(getLocalDimSize(dimSharding, inputType.getDimSize(dim),
                                         mesh, manualAxes));
  }

  // Get the manual axes for the manual computation.
  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, manualAxes);

  // Build the manual computation.
  auto manualComp =
      ManualComputationOp::create(state.rewriter, loc, input.getType(), input,
                                  {sharding}, {sharding}, manualAxesAttrs);

  Region& body = manualComp.getBody();
  body.emplaceBlock();
  Value shiftedLocal = body.addArgument(
      RankedTensorType::get(localShape, inputType.getElementType()), loc);

  OpBuilder::InsertionGuard guard(state.rewriter);
  state.rewriter.setInsertionPointToStart(&body.front());

  for (auto [k, dim] : llvm::enumerate(dimsToShift)) {
    shiftedLocal = rightShiftData(loc, shiftedLocal, dim, shiftAmounts[k],
                                  sharding, mesh, manualAxes, state);
  }

  ReturnOp::create(state.rewriter, loc, shiftedLocal);
  return manualComp.getResult(0);
}

// Returns true if the element type has a representable zero value. Zeroless
// float types such as f8E8M0FNU return false because Builder::getZeroAttr
// produces NaN rather than all-zero bits.
bool hasRepresentableZero(Type type) {
  Type elemType = type;
  if (auto shapedType = dyn_cast<ShapedType>(elemType)) {
    elemType = shapedType.getElementType();
  }
  if (auto complexType = dyn_cast<ComplexType>(elemType)) {
    elemType = complexType.getElementType();
  }
  if (auto floatType = dyn_cast<FloatType>(elemType)) {
    return APFloat::semanticsHasZero(floatType.getFloatSemantics());
  }
  return true;
}

// Returns true if val is statically known to be a bit-identical zero scalar
// (0 for integers/booleans, +0.0 for floats, (+0.0, +0.0) for complex),
// looking through sdy.manual_computation block arguments and sharding
// annotations.
bool isZeroPaddingValue(Value val, OpBuilder& builder) {
  while (val) {
    if (auto blockArg = dyn_cast<BlockArgument>(val)) {
      if (auto manualComp = dyn_cast<ManualComputationOp>(
              blockArg.getOwner()->getParentOp())) {
        val = manualComp.getOperand(blockArg.getArgNumber());
        continue;
      }
      return false;
    }
    if (auto reshardOp = val.getDefiningOp<ReshardOp>()) {
      val = reshardOp.getInput();
      continue;
    }
    if (auto constraintOp = val.getDefiningOp<ShardingConstraintOp>()) {
      val = constraintOp.getInput();
      continue;
    }
    break;
  }
  if (!val || !hasRepresentableZero(val.getType())) {
    return false;
  }
  ElementsAttr attr;
  if (auto sdyConst = val.getDefiningOp<ConstantOp>()) {
    attr = sdyConst.getValue();
  } else if (!matchPattern(val, m_Constant(&attr))) {
    return false;
  }
  if (!attr || !attr.isSplat() || attr.getType() != val.getType()) {
    return false;
  }
  Attribute zeroAttr = getZeroAttr(val.getType(), builder);
  return zeroAttr && attr == zeroAttr;
}

// Returns a zero tensor matching input's type if sourceTargetPairs is empty and
// the element type has a zero attribute (matching StableHLO collective_permute
// zero-fill semantics for non-target partitions), otherwise returns a
// collective_permute op with the given sourceTargetPairs.
Value mayCollectivePermute(Location loc, Value input,
                           ArrayRef<int64_t> sourceTargetPairs,
                           ResolutionState& state) {
  if (sourceTargetPairs.empty()) {
    auto inputType = cast<RankedTensorType>(input.getType());
    if (hasRepresentableZero(inputType)) {
      if (Attribute zeroAttr =
              getZeroAttr(RankedTensorType::get({}, inputType.getElementType()),
                          state.rewriter)) {
        Value zeroConst =
            stablehlo::ConstantOp::create(state.rewriter, loc, zeroAttr);
        return stablehlo::BroadcastInDimOp::create(
            state.rewriter, loc, inputType, zeroConst,
            state.rewriter.getDenseI64ArrayAttr({}));
      }
    }
  }

  auto pairType = RankedTensorType::get(
      {static_cast<int64_t>(sourceTargetPairs.size()) / 2, 2},
      state.rewriter.getI64Type());
  auto channelAttr = getChannelHandle(state);
  auto permOp = stablehlo::CollectivePermuteOp::create(
      state.rewriter, loc, input.getType(), input,
      DenseIntElementsAttr::get(pairType, sourceTargetPairs), channelAttr);
  return permOp.getResult();
}

// Masks out-of-bounds neighbor entries in the concatenated HALO buffer with
// paddingValue using a single post-concatenate select.
//
// localZeroOffset is the index in concat where element 0 of the local shard
// starts (negative if the leading edge of the local shard was trimmed).
// Element j of concat has global index id * sIn + j - localZeroOffset, so the
// valid range [0, shardCount * sIn) maps to:
//   [localZeroOffset - id * sIn, localZeroOffset + shardCount * sIn - id * sIn)
//
// Applying the mask after stablehlo.concatenate rather than per neighbor
// segment lets downstream compilers fuse the select directly into the
// concatenate fusion instead of materializing standalone per-segment select
// fusions.
Value maskHaloConcatBuffer(Location loc, Value concat, int64_t dim, int64_t sIn,
                           int64_t shardCount, int64_t localZeroOffset,
                           bool maskLeft, bool maskRight, Value paddingValue,
                           Value idInPartitionGroup,
                           TensorShardingAttr localSharding,
                           IRRewriter& rewriter) {
  SDY_CHECK(maskLeft || maskRight);
  auto concatType = cast<RankedTensorType>(concat.getType());
  int64_t concatDimSize = concatType.getShape()[dim];
  SDY_CHECK_GT(concatDimSize, 0);
  Type idElemTy =
      cast<RankedTensorType>(idInPartitionGroup.getType()).getElementType();

  // Compute scalar bounds in 64-bit arithmetic whenever intermediate terms can
  // overflow int32_t, then clamp those scalar bounds to [0, concatDimSize] so
  // the full-tensor iota and comparisons stay i32 whenever concatDimSize fits.
  int64_t globalDimSize = shardCount * sIn;
  int64_t maxIdMulSIn = (shardCount - 1) * sIn;
  int64_t leftBase = localZeroOffset;
  int64_t rightBase = 0;
  bool splitRightBound =
      maskRight && llvm::AddOverflow(localZeroOffset, globalDimSize, rightBase);
  bool maskUseI64 = requires64BitOffset(concatDimSize);
  bool boundUseI64 = maskUseI64 || splitRightBound ||
                     requires64BitOffset({shardCount, sIn, maxIdMulSIn});
  if (maskLeft) {
    SDY_CHECK_GT(leftBase, 0);
    boundUseI64 =
        boundUseI64 || requires64BitOffset({leftBase, leftBase - maxIdMulSIn});
  }
  if (maskRight && !splitRightBound) {
    boundUseI64 = boundUseI64 ||
                  requires64BitOffset({rightBase, rightBase - maxIdMulSIn});
  }

  Type boundElemTy = getIndexOrOffsetType(rewriter, boundUseI64);
  Type maskElemTy = getIndexOrOffsetType(rewriter, maskUseI64);
  auto boundScalarType = RankedTensorType::get({}, boundElemTy);
  auto maskScalarType = RankedTensorType::get({}, maskElemTy);

  Value id = idInPartitionGroup;
  if (idElemTy != boundElemTy) {
    id = stablehlo::ConvertOp::create(rewriter, loc, boundScalarType,
                                      idInPartitionGroup);
  }
  Value idMulSIn =
      sIn == 1 ? id
               : Value(stablehlo::MulOp::create(
                     rewriter, loc, id,
                     createScalarIntConstant(loc, boundElemTy, sIn, rewriter)));

  Value zeroClamp;
  Value limitClamp;
  auto clampBoundIfNarrowing = [&](Value bound) -> Value {
    if (boundElemTy != maskElemTy) {
      if (!zeroClamp) {
        zeroClamp = createScalarIntConstant(loc, boundElemTy, 0, rewriter);
        limitClamp =
            createScalarIntConstant(loc, boundElemTy, concatDimSize, rewriter);
      }
      bound = stablehlo::ClampOp::create(rewriter, loc, boundScalarType,
                                         zeroClamp, bound, limitClamp);
      bound =
          stablehlo::ConvertOp::create(rewriter, loc, maskScalarType, bound);
    }
    return bound;
  };
  auto computeMaskBound = [&](int64_t base) -> Value {
    Value bound = stablehlo::SubtractOp::create(
        rewriter, loc,
        createScalarIntConstant(loc, boundElemTy, base, rewriter), idMulSIn);
    return clampBoundIfNarrowing(bound);
  };

  Value validStart = maskLeft ? computeMaskBound(leftBase) : Value();
  Value validEnd;
  if (maskRight) {
    if (splitRightBound) {
      // localZeroOffset + globalDimSize overflows int64_t, so compute
      // min(globalDimSize - id * sIn, concatDimSize - localZeroOffset) +
      // localZeroOffset in 64-bit arithmetic without overflowing.
      SDY_CHECK_GT(localZeroOffset, 0);
      SDY_CHECK_LT(localZeroOffset, concatDimSize);
      Value rem = stablehlo::SubtractOp::create(
          rewriter, loc,
          createScalarIntConstant(loc, boundElemTy, globalDimSize, rewriter),
          idMulSIn);
      Value remLimit = createScalarIntConstant(
          loc, boundElemTy, concatDimSize - localZeroOffset, rewriter);
      Value clampedRem = stablehlo::MinOp::create(rewriter, loc, rem, remLimit);
      Value bound = stablehlo::AddOp::create(
          rewriter, loc, clampedRem,
          createScalarIntConstant(loc, boundElemTy, localZeroOffset, rewriter));
      validEnd = clampBoundIfNarrowing(bound);
    } else {
      validEnd = computeMaskBound(rightBase);
    }
  }

  bool setLocalSharding = !isFullyReplicated(localSharding);
  auto maybeSetSharding = [&](Value val) {
    if (setLocalSharding) {
      setSharding(val, localSharding);
    }
  };

  auto iotaType = RankedTensorType::get(concatType.getShape(), maskElemTy);
  Value iota = stablehlo::IotaOp::create(rewriter, loc, iotaType,
                                         rewriter.getI64IntegerAttr(dim));
  maybeSetSharding(iota);

  auto compareIota = [&](Value scalarBound,
                         stablehlo::ComparisonDirection dir) -> Value {
    Value bcastBound = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, iotaType, scalarBound,
        rewriter.getDenseI64ArrayAttr({}));
    maybeSetSharding(bcastBound);
    Value cmp =
        stablehlo::CompareOp::create(rewriter, loc, iota, bcastBound, dir);
    maybeSetSharding(cmp);
    return cmp;
  };

  Value validPred;
  if (validStart) {
    validPred = compareIota(validStart, stablehlo::ComparisonDirection::GE);
  }
  if (validEnd) {
    Value ltPred = compareIota(validEnd, stablehlo::ComparisonDirection::LT);
    if (validPred) {
      validPred = stablehlo::AndOp::create(rewriter, loc, validPred, ltPred);
      maybeSetSharding(validPred);
    } else {
      validPred = ltPred;
    }
  }

  Value broadcastPadding = stablehlo::BroadcastInDimOp::create(
      rewriter, loc, concatType, paddingValue,
      rewriter.getDenseI64ArrayAttr({}));
  maybeSetSharding(broadcastPadding);
  Value masked = stablehlo::SelectOp::create(
      rewriter, loc, concatType, validPred, concat, broadcastPadding);
  maybeSetSharding(masked);
  return masked;
}

// Gathers boundary data from left and right neighboring shards along a single
// sharded dimension, concatenates them with the local shard, masks
// out-of-bounds neighbor entries with paddingValue when needed, and pads the
// accumulated buffer with lowPad, highPad, and interiorPad to assemble
// the HALO exchanged buffer for the dimension.
//
// For an undilated HALO exchange buffer, interiorPad is 0. Otherwise,
// interiorPad is baseDilation - 1. Optional callback shouldMaskNonTarget allows
// skipping non-target masking for a given hop offset. Explicit leftTrim and
// rightTrim trim unused leading elements of segment 0 and trailing elements of
// the last segment prior to collective-permute.
Value assembleHaloExchangeBuffer(
    Location loc, Value input, int64_t dim, int64_t lowPad, int64_t highPad,
    Value paddingValue, int64_t leftHops, int64_t rightHops,
    TensorShardingAttr sharding, MeshAttr mesh,
    const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    TensorShardingAttr localSharding, int64_t interiorPad,
    const DimExchangeInfo& dimExchange,
    llvm::function_ref<Value()> getIdInPartitionGroup,
    llvm::function_ref<bool(int64_t)> shouldMaskNonTarget, int64_t leftTrim,
    int64_t rightTrim, ResolutionState& state) {
  DimensionShardingAttr activeDimSharded =
      dimExchange.reshapeInfo ? dimExchange.reshapeInfo->getTargetDimSharding()
                              : sharding.getDimShardings()[dim];
  SmallVector<AxisRefAttr> manualAxesInDim =
      getManualAxesInDim(activeDimSharded, mesh, manualAxes);

  auto inputType = cast<RankedTensorType>(input.getType());
  int64_t rank = inputType.getRank();
  int64_t sIn = inputType.getShape()[dim];
  int64_t shardCount = activeDimSharded.getShardedSize(mesh);
  int64_t totalSegments = leftHops + 1 + rightHops;
  SDY_CHECK_GE(leftTrim, 0);
  SDY_CHECK_GE(rightTrim, 0);
  SDY_CHECK(leftTrim == 0 || !dimExchange.useSlicedHalo || leftHops == 0);
  SDY_CHECK(rightTrim == 0 || !dimExchange.useSlicedHalo || rightHops == 0);

  auto getSegmentInput = [&](Value val, int64_t offset) -> Value {
    if (leftTrim == 0 && rightTrim == 0) {
      return val;
    }
    int64_t k = leftHops - offset;
    int64_t sliceStart = (k == 0) ? leftTrim : 0;
    int64_t sliceLimit = (k == totalSegments - 1) ? (sIn - rightTrim) : sIn;
    if (sliceStart == 0 && sliceLimit == sIn) {
      return val;
    }
    SDY_CHECK_LT(sliceStart, sliceLimit);
    return sliceAlongDim(loc, val, dim, sliceStart, sliceLimit, localSharding,
                         state.rewriter);
  };

  bool maskLeft = false;
  bool maskRight = false;
  int64_t leftHalo = 0;
  SmallVector<Value> concatSegments;
  if (dimExchange.useSlicedHalo) {
    int64_t hLeft = leftHops > 0 ? dimExchange.leftHaloSize : 0;
    int64_t hRight = rightHops > 0 ? dimExchange.rightHaloSize : 0;
    leftHalo = hLeft;

    auto fetchSlicedNeighbor = [&](int64_t sliceStart, int64_t sliceSize,
                                   int64_t shardOffset) {
      Value sliceToSend =
          sliceAlongDim(loc, input, dim, sliceStart, sliceStart + sliceSize,
                        localSharding, state.rewriter);

      SmallVector<int64_t> pairs =
          getDataShiftSourceTargetPairs(mesh, manualAxesInDim, shardOffset);
      Value neighborData = mayCollectivePermute(loc, sliceToSend, pairs, state);
      if (!isFullyReplicated(localSharding)) {
        setSharding(neighborData, localSharding);
      }
      return neighborData;
    };

    // 1. Fetch Left Neighbor (offset = 1):
    // Source t sends its rightmost hLeft elements to target t + 1.
    if (hLeft > 0) {
      concatSegments.push_back(fetchSlicedNeighbor(
          /*sliceStart=*/sIn - hLeft, /*sliceSize=*/hLeft, /*shardOffset=*/1));
      maskLeft = !shouldMaskNonTarget || shouldMaskNonTarget(1);
    }

    // 2. Local Shard
    concatSegments.push_back(getSegmentInput(input, /*offset=*/0));

    // 3. Fetch Right Neighbor (offset = -1):
    // Source t sends its leftmost hRight elements to target t - 1.
    if (hRight > 0) {
      concatSegments.push_back(fetchSlicedNeighbor(
          /*sliceStart=*/0, /*sliceSize=*/hRight, /*shardOffset=*/-1));
      maskRight = !shouldMaskNonTarget || shouldMaskNonTarget(-1);
    }
  } else {
    leftHalo = leftHops * sIn;
    concatSegments.reserve(leftHops + 1 + rightHops);

    auto fetchNeighbors = [&](int64_t start, int64_t end, bool& maskSide) {
      for (int64_t offset = start; offset >= end; --offset) {
        SmallVector<int64_t> pairs =
            getDataShiftSourceTargetPairs(mesh, manualAxesInDim, offset);
        Value segInput = getSegmentInput(input, offset);
        Value neighborData = mayCollectivePermute(loc, segInput, pairs, state);
        if (!isFullyReplicated(localSharding)) {
          setSharding(neighborData, localSharding);
        }
        if (!shouldMaskNonTarget || shouldMaskNonTarget(offset)) {
          maskSide = true;
        }
        concatSegments.push_back(neighborData);
      }
    };

    // Fetch Left Neighbors (hop count h = leftHops down to 1)
    fetchNeighbors(leftHops, 1, maskLeft);
    // Local Shard
    concatSegments.push_back(getSegmentInput(input, /*offset=*/0));
    // Fetch Right Neighbors (hop count h = 1 up to rightHops, offset maps to -1
    // down to -rightHops)
    fetchNeighbors(-1, -rightHops, maskRight);
  }

  Value concat;
  if (concatSegments.size() == 1) {
    concat = concatSegments[0];
  } else {
    concat = stablehlo::ConcatenateOp::create(state.rewriter, loc,
                                              concatSegments, dim);
    setSharding(concat, localSharding);
  }

  auto concatType = cast<RankedTensorType>(concat.getType());
  int64_t concatDimSize = concatType.getShape()[dim];
  // StableHLO collective_permute (and mayCollectivePermute on empty pairs)
  // zero-fills non-target partitions, so masking non-targets with a zero
  // padding value is a no-op.
  if ((maskLeft || maskRight) && paddingValue &&
      !isZeroPaddingValue(paddingValue, state.rewriter) &&
      !manualAxesInDim.empty() && concatDimSize > 0) {
    if (Value idInPartitionGroup =
            getIdInPartitionGroup ? getIdInPartitionGroup() : Value()) {
      int64_t localZeroOffset = leftHalo - leftTrim;
      concat = maskHaloConcatBuffer(loc, concat, dim, sIn, shardCount,
                                    localZeroOffset, maskLeft, maskRight,
                                    paddingValue, idInPartitionGroup,
                                    localSharding, state.rewriter);
    }
  }

  if (lowPad == 0 && highPad == 0 && interiorPad == 0) {
    return concat;
  }

  SmallVector<int64_t> concatLow(rank, 0), concatHigh(rank, 0),
      concatInterior(rank, 0);
  concatLow[dim] = lowPad;
  concatHigh[dim] = highPad;
  concatInterior[dim] = interiorPad;

  SmallVector<int64_t> paddedConcatShape =
      llvm::to_vector(concatType.getShape());
  int64_t dilatedSize = getDilatedDimSize(concatDimSize, interiorPad);
  paddedConcatShape[dim] = dilatedSize + lowPad + highPad;
  auto paddedConcatType =
      RankedTensorType::get(paddedConcatShape, concatType.getElementType());

  Value paddedConcat = stablehlo::PadOp::create(
      state.rewriter, loc, paddedConcatType, concat, paddingValue,
      state.rewriter.getDenseI64ArrayAttr(concatLow),
      state.rewriter.getDenseI64ArrayAttr(concatHigh),
      state.rewriter.getDenseI64ArrayAttr(concatInterior));
  setSharding(paddedConcat, localSharding);

  return paddedConcat;
}

// Returns a dynamic slice of the halo exchange buffer, or haloBuffer directly
// if its size along dim already equals sliceSize.
Value dynamicSliceHaloExchangeBuffer(Location loc, Value haloBuffer,
                                     Value offset, Value zeroConst, int64_t dim,
                                     int64_t sliceSize,
                                     TensorShardingAttr localSharding,
                                     ResolutionState& state) {
  auto inputType = cast<RankedTensorType>(haloBuffer.getType());
  if (inputType.getDimSize(dim) == sliceSize) {
    return haloBuffer;
  }
  SmallVector<int64_t> resultPieceShape = llvm::to_vector(inputType.getShape());
  resultPieceShape[dim] = sliceSize;
  auto resultPieceType =
      RankedTensorType::get(resultPieceShape, inputType.getElementType());

  SmallVector<Value> dynamicOffsets(inputType.getRank(), zeroConst);
  dynamicOffsets[dim] = offset;

  auto dynamicSliceOp = stablehlo::DynamicSliceOp::create(
      state.rewriter, loc, resultPieceType, haloBuffer, dynamicOffsets,
      state.rewriter.getDenseI64ArrayAttr(resultPieceShape));
  setSharding(dynamicSliceOp.getResult(), localSharding);
  return dynamicSliceOp.getResult();
}

// Returns true if any non-target shard for the given hop offset has a slice
// window [getSliceStart(t), getSliceStart(t) + sliceSize) overlapping that
// hop's segment in the assembled HALO buffer.
bool shouldMaskNonTargetHaloSegment(
    const DimExchangeInfo& dimExchange, int64_t shardCount, int64_t sIn,
    int64_t lowPad, int64_t interiorPad, int64_t sliceSize, int64_t offset,
    llvm::function_ref<int64_t(int64_t)> getSliceStart) {
  int64_t leftHalo = dimExchange.getLeftHaloOrHopsSize(sIn);
  int64_t concatSize = leftHalo + sIn + dimExchange.getRightHaloOrHopsSize(sIn);
  int64_t segStart;
  int64_t segEnd;
  if (dimExchange.useSlicedHalo) {
    segStart = lowPad + (offset > 0 ? 0 : (leftHalo + sIn)) * (interiorPad + 1);
    segEnd = lowPad + (offset > 0 ? leftHalo : concatSize) * (interiorPad + 1) -
             interiorPad;
  } else {
    segStart =
        lowPad + (dimExchange.leftHops - offset) * sIn * (interiorPad + 1);
    segEnd = lowPad +
             (dimExchange.leftHops - offset + 1) * sIn * (interiorPad + 1) -
             interiorPad;
  }
  int64_t nonTargetStart =
      offset > 0 ? 0 : std::max<int64_t>(0, shardCount + offset);
  int64_t nonTargetEnd = offset > 0 ? std::min(offset, shardCount) : shardCount;
  for (int64_t t = nonTargetStart; t < nonTargetEnd; ++t) {
    int64_t sliceStart = getSliceStart(t);
    if (sliceStart < segEnd && sliceStart + sliceSize > segStart) {
      return true;
    }
  }
  return false;
}

// Performs HALO data exchange for a single sharded dimension and slices the
// HALO exchange buffer to retrieve the needed local segment.
//
// For window ops, such as reduce_window and convolution, the HALO exchange
// buffer is not dilated, indicated by dilatedHaloBuffer=false. For pad and
// slice ops, the buffer is dilated by the base dilation of the dimension.
Value exchangeDimWithDynamicOffset(
    Location loc, Value operand, Value paddingValue, int64_t dim,
    const DimExchangeInfo& dimExchange, TensorShardingAttr sharding,
    MeshAttr mesh, const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    TensorShardingAttr localSharding, int64_t padLow, int64_t stride,
    int64_t sOut, int64_t baseDilation, bool dilatedHaloBuffer,
    ResolutionState& state) {
  DimensionShardingAttr activeDimShardedAttr =
      dimExchange.reshapeInfo ? dimExchange.reshapeInfo->getTargetDimSharding()
                              : sharding.getDimShardings()[dim];
  Value idInPartitionGroup;
  auto getIdInPartitionGroup = [&]() -> Value {
    if (!idInPartitionGroup) {
      Value partitionId = createDeviceId(loc, state);
      idInPartitionGroup = convertPartitionIdToIdInGroup(
          loc, partitionId, mesh, activeDimShardedAttr, state.rewriter);
    }
    return idInPartitionGroup;
  };

  auto inputType = cast<RankedTensorType>(operand.getType());
  int64_t sIn = inputType.getShape()[dim];
  int64_t sInDilated = sIn * baseDilation;
  int64_t activeSOut = sOut == 0 ? dimExchange.sFootprint : sOut;
  int64_t diffSize = activeSOut * stride - sInDilated;
  int64_t leftHaloOrHopsSize = dimExchange.getLeftHaloOrHopsSize(sIn);
  int64_t rightHaloOrHopsSize = dimExchange.getRightHaloOrHopsSize(sIn);
  int64_t unpaddedBaseOffset = -padLow + leftHaloOrHopsSize * baseDilation;
  int64_t interiorPad = dilatedHaloBuffer ? baseDilation - 1 : 0;

  int64_t shardCount = activeDimShardedAttr.getShardedSize(mesh);
  int64_t endOffset = (shardCount - 1) * diffSize + unpaddedBaseOffset;
  int64_t minUnpaddedOff = std::min(unpaddedBaseOffset, endOffset);
  int64_t maxUnpaddedOff = std::max(unpaddedBaseOffset, endOffset);
  int64_t minBufferOff =
      dilatedHaloBuffer ? minUnpaddedOff
                        : llvm::divideFloorSigned(minUnpaddedOff, baseDilation);
  int64_t maxBufferEnd =
      (dilatedHaloBuffer
           ? maxUnpaddedOff
           : llvm::divideFloorSigned(maxUnpaddedOff, baseDilation)) +
      dimExchange.sFootprint;
  int64_t concatDimSize = leftHaloOrHopsSize + sIn + rightHaloOrHopsSize;
  int64_t dilatedConcatSize = getDilatedDimSize(concatDimSize, interiorPad);

  // Compute exact tight asymmetric low/high edge padding so every shard's slice
  // window fits inside [0, bufferDimSize) without unnecessary padding.
  int64_t lowPad = 0;
  int64_t highPad = 0;
  SmallVector<int64_t> rawReshapeOffsets;
  if (dimExchange.reshapeInfo) {
    SDY_CHECK(dilatedHaloBuffer);
    SDY_CHECK_EQ(baseDilation, 1);
    SDY_CHECK(!dimExchange.shardExchanges.empty());
    rawReshapeOffsets.reserve(dimExchange.shardExchanges.size());
    int64_t minRawOff = std::numeric_limits<int64_t>::max();
    int64_t maxRawOff = std::numeric_limits<int64_t>::min();
    for (int64_t t = 0; t < dimExchange.shardExchanges.size(); ++t) {
      const auto& ex = dimExchange.shardExchanges[t];
      int64_t sourceId = ex.sourceId != -1 ? ex.sourceId : t;
      int64_t relativeHop = dimExchange.leftHops + sourceId - t;
      int64_t rawOff = -padLow + relativeHop * sIn + ex.localOffset;
      rawReshapeOffsets.push_back(rawOff);
      minRawOff = std::min(minRawOff, rawOff);
      maxRawOff = std::max(maxRawOff, rawOff);
    }
    lowPad = std::max<int64_t>(0, -minRawOff);
    highPad = std::max<int64_t>(
        0, maxRawOff + dimExchange.sFootprint - concatDimSize);
  } else if (dimExchange.localClampedSlice) {
    // Every active shard reads within [0, sIn), and negative offsets on
    // inactive trailing shards are clamped to 0 before sliceHighSideToType
    // trims those shards away.
    SDY_CHECK_EQ(dimExchange.leftHops, 0);
    SDY_CHECK_EQ(dimExchange.rightHops, 0);
    SDY_CHECK_EQ(baseDilation, 1);
    SDY_CHECK_LE(maxBufferEnd, dilatedConcatSize);
    lowPad = 0;
    highPad = 0;
  } else {
    lowPad = std::max<int64_t>(0, -minBufferOff);
    highPad = std::max<int64_t>(0, maxBufferEnd - dilatedConcatSize);
  }
  int64_t bufferDimSize = dilatedConcatSize + lowPad + highPad;
  // When there is no interior padding, independently trim any unused prefix of
  // the first segment (when lowPad == 0) and any unused suffix of the last
  // segment (when highPad == 0) before collective-permute and concatenation.
  int64_t totalSegments = dimExchange.leftHops + 1 + dimExchange.rightHops;
  int64_t lastSegStart = concatDimSize - sIn;
  bool canTrimAny =
      !dimExchange.reshapeInfo && interiorPad == 0 && totalSegments > 1;
  bool canTrimLeft =
      canTrimAny && (!dimExchange.useSlicedHalo || dimExchange.leftHops == 0) &&
      lowPad == 0 && minBufferOff > 0 && minBufferOff < sIn;
  bool canTrimRight =
      canTrimAny &&
      (!dimExchange.useSlicedHalo || dimExchange.rightHops == 0) &&
      highPad == 0 && maxBufferEnd > lastSegStart &&
      maxBufferEnd < concatDimSize;
  int64_t untrimmedOffsetInConcat =
      unpaddedBaseOffset + lowPad * (dilatedHaloBuffer ? 1 : baseDilation);
  // Returns true if any non-target shard for hop offset has a slice window
  // overlapping that hop's segment [segStart, segEnd) in the buffer.
  auto shouldMaskNonTarget = [&](int64_t offset) -> bool {
    if (dimExchange.reshapeInfo) {
      // Reshape HALO only reads real input elements and trims divisibility
      // padding afterward, so out-of-bounds neighbor entries never need
      // masking.
      return false;
    }
    return shouldMaskNonTargetHaloSegment(
        dimExchange, shardCount, sIn, lowPad, interiorPad,
        dimExchange.sFootprint, offset, [&](int64_t t) -> int64_t {
          int64_t rawDilatedOff =
              std::max<int64_t>(t * diffSize + untrimmedOffsetInConcat, 0);
          int64_t sliceStart =
              dilatedHaloBuffer ? rawDilatedOff : rawDilatedOff / baseDilation;
          return std::min(sliceStart, bufferDimSize - dimExchange.sFootprint);
        });
  };
  int64_t leftTrim = canTrimLeft ? minBufferOff : 0;
  int64_t rightTrim = canTrimRight ? (concatDimSize - maxBufferEnd) : 0;
  Value paddedConcat = assembleHaloExchangeBuffer(
      loc, operand, dim, lowPad, highPad, paddingValue, dimExchange.leftHops,
      dimExchange.rightHops, sharding, mesh, manualAxes, localSharding,
      interiorPad, dimExchange, getIdInPartitionGroup, shouldMaskNonTarget,
      leftTrim, rightTrim, state);

  auto paddedConcatType = cast<RankedTensorType>(paddedConcat.getType());
  int64_t paddedConcatDimSize = paddedConcatType.getDimSize(dim);
  if (paddedConcatDimSize == dimExchange.sFootprint) {
    return paddedConcat;
  }

  int64_t bufferBaseOffset = untrimmedOffsetInConcat - leftTrim * baseDilation;

  int64_t maxValidStart = paddedConcatDimSize - dimExchange.sFootprint;
  Value offset;
  Value zeroConst;
  if (dimExchange.reshapeInfo) {
    SDY_CHECK(dilatedHaloBuffer);
    SDY_CHECK_EQ(baseDilation, 1);
    int64_t n = rawReshapeOffsets.size();
    SmallVector<int64_t> offsets(n, 0);
    for (int64_t t = 0; t < n; ++t) {
      offsets[t] = rawReshapeOffsets[t] + lowPad;
    }
    int64_t firstClamped = std::clamp<int64_t>(offsets[0], 0, maxValidStart);
    if (llvm::all_of(offsets, [&](int64_t off) {
          return std::clamp<int64_t>(off, 0, maxValidStart) == firstClamped;
        })) {
      return sliceAlongDim(loc, paddedConcat, dim, firstClamped,
                           firstClamped + dimExchange.sFootprint, localSharding,
                           state.rewriter);
    }
    Value offsetsConst = create1DOffsetsConstant(loc, state.rewriter, offsets);
    Type offsetElemTy =
        cast<RankedTensorType>(offsetsConst.getType()).getElementType();
    auto sliceOp = stablehlo::DynamicSliceOp::create(
        state.rewriter, loc, RankedTensorType::get({1}, offsetElemTy),
        offsetsConst, getIdInPartitionGroup(),
        state.rewriter.getDenseI64ArrayAttr({1}));
    offset = stablehlo::ReshapeOp::create(
        state.rewriter, loc, RankedTensorType::get({}, offsetElemTy), sliceOp);
    zeroConst = createZeroConstant(loc, RankedTensorType::get({}, offsetElemTy),
                                   state.rewriter);
  } else {
    auto computeClampedSliceStart = [&](int64_t t) -> int64_t {
      int64_t rawDilatedOff =
          std::max<int64_t>(t * diffSize + bufferBaseOffset, 0);
      int64_t rawSliceStart =
          dilatedHaloBuffer ? rawDilatedOff : rawDilatedOff / baseDilation;
      return std::clamp<int64_t>(rawSliceStart, 0, maxValidStart);
    };
    int64_t start0 = computeClampedSliceStart(0);
    int64_t startLast = computeClampedSliceStart(shardCount - 1);
    if (start0 == startLast) {
      return sliceAlongDim(loc, paddedConcat, dim, start0,
                           start0 + dimExchange.sFootprint, localSharding,
                           state.rewriter);
    }
    // lowPad and trimStart guarantee that every shard's offset in the buffer is
    // non-negative, except for localClampedSlice where inactive trailing shards
    // may have negative offsets that must be clamped to zero.
    bool clampToZero = dimExchange.localClampedSlice && minBufferOff < 0;
    HaloSliceOffset sliceOffset = computeHaloSliceOffset(
        loc, getIdInPartitionGroup(), shardCount, diffSize, bufferBaseOffset,
        baseDilation, /*undilated=*/!dilatedHaloBuffer, clampToZero, state);
    offset = sliceOffset.offset;
    zeroConst = sliceOffset.zeroConst;
  }

  return dynamicSliceHaloExchangeBuffer(loc, paddedConcat, offset, zeroConst,
                                        dim, dimExchange.sFootprint,
                                        localSharding, state);
}

// Lowers a slice dimension whose data all lives in one input shard: slices on
// that shard, then sends each output shard only its own piece. Returns a value
// of size sOut along dim, like exchangeDimWithDynamicOffset.
Value exchangeSingleSourceSliceDim(
    Location loc, Value operand, Value paddingValue, int64_t dim,
    const DimExchangeInfo& dimExchange, TensorShardingAttr sharding,
    MeshAttr mesh, const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    TensorShardingAttr localSharding, ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  const DimExchangeInfo::SingleSourceSlice& singleSource =
      *dimExchange.singleSourceSlice;
  int64_t sourceShard = singleSource.sourceShard;
  int64_t localStart = singleSource.localStart;
  int64_t size = singleSource.size;
  int64_t sOut = dimExchange.sOut;
  // Number of output shards that hold data; the rest hold only padding.
  int64_t numTargets = llvm::divideCeil(size, sOut);
  DimensionShardingAttr dimSharding = sharding.getDimShardings()[dim];
  SmallVector<AxisRefAttr> manualAxesInDim =
      getManualAxesInDim(dimSharding, mesh, manualAxes);

  // The slice is only meaningful on the source shard.
  Value local = sliceAlongDim(loc, operand, dim, localStart, localStart + size,
                              localSharding, rewriter);
  auto localType = cast<RankedTensorType>(local.getType());
  int64_t rank = localType.getRank();
  bool setLocalSharding = !isFullyReplicated(localSharding);
  if (size != numTargets * sOut) {
    // Pad so that the slice splits into equal pieces of size sOut.
    SmallVector<int64_t> low(rank, 0), high(rank, 0), interior(rank, 0);
    high[dim] = numTargets * sOut - size;
    SmallVector<int64_t> paddedShape = llvm::to_vector(localType.getShape());
    paddedShape[dim] = numTargets * sOut;
    local = stablehlo::PadOp::create(
        rewriter, loc,
        RankedTensorType::get(paddedShape, localType.getElementType()), local,
        paddingValue, rewriter.getDenseI64ArrayAttr(low),
        rewriter.getDenseI64ArrayAttr(high),
        rewriter.getDenseI64ArrayAttr(interior));
    if (setLocalSharding) {
      setSharding(local, localSharding);
    }
  }

  auto getPieceForTarget = [&](int64_t target) {
    Value piece = sliceAlongDim(loc, local, dim, target * sOut,
                                (target + 1) * sOut, localSharding, rewriter);
    if (target != sourceShard) {
      SmallVector<int64_t> pairs = getDataShiftSourceTargetPairs(
          mesh, manualAxesInDim, target - sourceShard,
          /*cyclicParticipatingShards=*/std::nullopt, sourceShard);
      SDY_CHECK(!pairs.empty());
      piece = mayCollectivePermute(loc, piece, pairs, state);
      if (setLocalSharding) {
        setSharding(piece, localSharding);
      }
    }
    return piece;
  };

  // Target 0's piece is already zero on non-zero shards when sourceShard != 0
  // (via collective_permute) and overwritten on every non-zero shard when
  // numTargets == shardCount.
  bool skipTargetZeroMask =
      sourceShard != 0 || numTargets == dimSharding.getShardedSize(mesh);
  if (numTargets == 1 && skipTargetZeroMask) {
    return getPieceForTarget(0);
  }

  Value idInPartitionGroup = convertPartitionIdToIdInGroup(
      loc, createDeviceId(loc, state), mesh, dimSharding, rewriter);
  Value result;
  if (skipTargetZeroMask) {
    result = getPieceForTarget(0);
  } else {
    SmallVector<int64_t> pieceShape = llvm::to_vector(localType.getShape());
    pieceShape[dim] = sOut;
    result = stablehlo::BroadcastInDimOp::create(
        rewriter, loc,
        RankedTensorType::get(pieceShape, localType.getElementType()),
        paddingValue, rewriter.getDenseI64ArrayAttr({}));
    if (setLocalSharding) {
      setSharding(result, localSharding);
    }
  }
  auto pieceType = cast<RankedTensorType>(result.getType());
  auto predType = pieceType.clone(rewriter.getI1Type());
  for (int64_t target = skipTargetZeroMask ? 1 : 0; target < numTargets;
       ++target) {
    Value piece = getPieceForTarget(target);
    Value isTarget = stablehlo::CompareOp::create(
        rewriter, loc, idInPartitionGroup,
        createScalarIntConstant(loc, rewriter.getI32Type(), target, rewriter),
        stablehlo::ComparisonDirection::EQ);
    Value broadcastPred = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, predType, isTarget, rewriter.getDenseI64ArrayAttr({}));
    result = stablehlo::SelectOp::create(rewriter, loc, pieceType,
                                         broadcastPred, piece, result);
    if (setLocalSharding) {
      setSharding(broadcastPred, localSharding);
      setSharding(result, localSharding);
    }
  }
  return result;
}

// Performs HALO exchange for a sharded operand inside a manual computation
// block.
Value exchangeDataWithDynamicOffset(
    Location loc, Value operand, Value paddingValue,
    TensorShardingAttr sharding, MeshAttr mesh,
    const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    ArrayRef<DimExchangeInfo> dimExchanges, ArrayRef<int64_t> edgePaddingLow,
    ArrayRef<int64_t> windowStrides, ArrayRef<int64_t> baseDilations,
    bool dilatedHaloBuffer, ResolutionState& state) {
  TensorShardingAttr localSharding =
      removeAxesFromSharding(sharding, manualAxes, mesh);
  int64_t dimExchangeIdx = -1;
  for (int64_t dim = 0; dim < sharding.getDimShardings().size(); ++dim) {
    if (sharding.getDimShardings()[dim].getShardedSize(mesh) <= 1) {
      continue;
    }
    dimExchangeIdx++;
    if (!dimExchanges[dimExchangeIdx].needsComm) {
      continue;
    }
    if (dimExchanges[dimExchangeIdx].staticLocalSliceStart) {
      int64_t localStart = *dimExchanges[dimExchangeIdx].staticLocalSliceStart;
      operand =
          sliceAlongDim(loc, operand, dim, localStart,
                        localStart + dimExchanges[dimExchangeIdx].sFootprint,
                        localSharding, state.rewriter);
      continue;
    }
    if (dimExchanges[dimExchangeIdx].singleSourceSlice) {
      operand = exchangeSingleSourceSliceDim(
          loc, operand, paddingValue, dim, dimExchanges[dimExchangeIdx],
          sharding, mesh, manualAxes, localSharding, state);
      continue;
    }

    int64_t stride = windowStrides.empty() ? 1 : windowStrides[dim];
    int64_t sOut = dimExchanges[dimExchangeIdx].sOut;
    int64_t padLow = edgePaddingLow.empty() ? 0 : edgePaddingLow[dim];
    int64_t baseDilation = baseDilations.empty() ? 1 : baseDilations[dim];
    operand = exchangeDimWithDynamicOffset(
        loc, operand, paddingValue, dim, dimExchanges[dimExchangeIdx], sharding,
        mesh, manualAxes, localSharding, padLow, stride, sOut, baseDilation,
        dilatedHaloBuffer, state);
  }
  return operand;
}

// Performs HALO exchange over the sharded input inside a newly created
// sdy.manual_computation block.
//
// Inside the block, it shifts local shards along the sharded dimensions
// specified in dimExchanges to align boundary requirements. It then runs
// the user-provided postProcess callback to process the local result
// before returning the output of the manual computation.
SmallVector<Value> haloDataExchangeVariadic(
    Location loc, ValueRange divisibleInputs,
    ArrayRef<int64_t> divisibleInputShape,
    ArrayRef<RankedTensorType> origInputTypes,
    ArrayRef<RankedTensorType> origOutputTypes, TensorShardingAttr inSharding,
    TensorShardingAttr outSharding, MeshAttr mesh,
    const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    ValueRange paddingValues, ArrayRef<int64_t> edgePaddingLow,
    ArrayRef<DimExchangeInfo> dimExchanges, ArrayRef<int64_t> windowStrides,
    ArrayRef<int64_t> baseDilations, const VariadicPostProcessFn& postProcess,
    ResolutionState& state) {
  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, manualAxes);

  SmallVector<int64_t> localShape;
  for (auto [dim, dimSharding] :
       llvm::enumerate(inSharding.getDimShardings())) {
    localShape.push_back(getLocalDimSize(dimSharding, divisibleInputShape[dim],
                                         mesh, manualAxes));
  }

  SmallVector<Value> operands;
  operands.append(divisibleInputs.begin(), divisibleInputs.end());
  operands.append(paddingValues.begin(), paddingValues.end());

  SmallVector<TensorShardingAttr> inShardings;
  inShardings.reserve(operands.size());
  inShardings.append(divisibleInputs.size(), inSharding);
  inShardings.append(
      paddingValues.size(),
      TensorShardingAttr::getFullyReplicated(state.rewriter.getContext(), 0,
                                             inSharding.getMeshOrRef(),
                                             /*isClosed=*/false));

  SmallVector<TensorShardingAttr> outShardings(origOutputTypes.size(),
                                               outSharding);

  SmallVector<Type> resultTypes;
  SmallVector<RankedTensorType> paddedGlobalResultTypes;
  for (RankedTensorType origOutputType : origOutputTypes) {
    SmallVector<int64_t> paddedGlobalResultShape;
    paddedGlobalResultShape.reserve(origOutputType.getRank());
    for (auto [i, dimSize] : llvm::enumerate(origOutputType.getShape())) {
      paddedGlobalResultShape.push_back(getPaddedDimSize(
          dimSize, outSharding.getDimShardings()[i].getShardedSize(mesh)));
    }
    RankedTensorType paddedGlobalResultType = RankedTensorType::get(
        paddedGlobalResultShape, origOutputType.getElementType());
    paddedGlobalResultTypes.push_back(paddedGlobalResultType);
    resultTypes.push_back(paddedGlobalResultType);
  }

  auto manualComp = ManualComputationOp::create(
      state.rewriter, loc, resultTypes, operands,
      TensorShardingPerValueAttr::get(state.rewriter.getContext(), inShardings),
      TensorShardingPerValueAttr::get(state.rewriter.getContext(),
                                      outShardings),
      manualAxesAttrs);

  Region& body = manualComp.getBody();
  body.emplaceBlock();
  SmallVector<Value> localInputs;
  for (RankedTensorType inputType : origInputTypes) {
    localInputs.push_back(body.addArgument(
        RankedTensorType::get(localShape, inputType.getElementType()), loc));
  }
  SmallVector<Value> localPaddingValues;
  for (Value paddingValue : paddingValues) {
    localPaddingValues.push_back(body.addArgument(paddingValue.getType(), loc));
  }

  OpBuilder::InsertionGuard guard(state.rewriter);
  state.rewriter.setInsertionPointToStart(&body.front());

  SmallVector<Value> exchangedLocals;
  for (auto [localInput, localPadVal] :
       llvm::zip_equal(localInputs, localPaddingValues)) {
    Value exchangedLocal = exchangeDataWithDynamicOffset(
        loc, localInput, localPadVal, inSharding, mesh, manualAxes,
        dimExchanges, edgePaddingLow, windowStrides, baseDilations,
        /*dilatedHaloBuffer=*/windowStrides.empty(), state);
    exchangedLocals.push_back(exchangedLocal);
  }

  SmallVector<Value> localResults = postProcess(
      exchangedLocals, localPaddingValues, paddedGlobalResultTypes, state);

  ReturnOp::create(state.rewriter, loc, localResults);
  return SmallVector<Value>(manualComp.getResults().begin(),
                            manualComp.getResults().end());
}

Value haloDataExchange(
    Location loc, Value divisibleInput, ArrayRef<int64_t> divisibleInputShape,
    RankedTensorType origInputType, RankedTensorType origOutputType,
    TensorShardingAttr inSharding, TensorShardingAttr outSharding,
    MeshAttr mesh, const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    Value paddingValue, ArrayRef<int64_t> edgePaddingLow,
    ArrayRef<DimExchangeInfo> dimExchanges, ArrayRef<int64_t> windowStrides,
    ArrayRef<int64_t> baseDilations, const PostProcessFn& postProcess,
    ResolutionState& state) {
  auto variadicPostProcess = [&](ValueRange exchangedLocals,
                                 ValueRange localPaddingValues,
                                 ArrayRef<RankedTensorType> resultTypes,
                                 ResolutionState& state) -> SmallVector<Value> {
    return {postProcess(exchangedLocals[0], localPaddingValues[0],
                        resultTypes[0], state)};
  };
  SmallVector<Value> results = haloDataExchangeVariadic(
      loc, {divisibleInput}, divisibleInputShape, {origInputType},
      {origOutputType}, inSharding, outSharding, mesh, manualAxes,
      {paddingValue}, edgePaddingLow, dimExchanges, windowStrides,
      baseDilations, variadicPostProcess, state);
  return results[0];
}

struct WindowPostOpSliceTarget {
  int64_t outDim;
  DimensionShardingAttr dimSharding;
  int64_t sOut;
  int64_t stride;
  int64_t effectivePadLow;
  int64_t localPadLow;
  int64_t baseDilation;
};

// Computes the dynamic slice offsets along sharded windowed op output
// dimensions when baseDilation > 1 produces more local output elements than
// sOut:
//   offsetOut(t) = (((t * sOut * stride - effectivePadLow) mod baseDilation) -
//                   minRem) / stride
// where minRem = baseDilation - 1 - localPadLow and effectivePadLow is the
// shifted padLow = origPadLow - (baseDilation - 1).
// Callers guarantee that the numerator is evenly divisible by stride for all
// shards t in [0, shardCount).
SmallVector<Value> computeWindowPostOpSliceOffsets(
    Location loc, int64_t rank, ArrayRef<WindowPostOpSliceTarget> sliceDims,
    MeshAttr mesh, ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  bool useI64 = llvm::any_of(sliceDims, [&](const WindowPostOpSliceTarget& t) {
    int64_t shardCount = t.dimSharding.getShardedSize(mesh);
    return requires64BitOffset(t.baseDilation) ||
           requires64BitOffset(shardCount) ||
           t.baseDilation > std::numeric_limits<int32_t>::max() / shardCount;
  });
  Type offsetElemTy = getIndexOrOffsetType(rewriter, useI64);
  Value zeroConst = createScalarIntConstant(loc, offsetElemTy, 0, rewriter);
  SmallVector<Value> dynamicSliceOffsets(rank, zeroConst);
  Value scalarPartitionId = createDeviceId(loc, state);
  for (const WindowPostOpSliceTarget& target : sliceDims) {
    SDY_CHECK_GE(target.baseDilation, 2);
    SDY_CHECK_GE(target.stride, 1);
    int64_t shardCount = target.dimSharding.getShardedSize(mesh);
    SDY_CHECK_GE(shardCount, 2);
    int64_t step = (target.sOut * target.stride) % target.baseDilation;
    SDY_CHECK_GT(step, 0);
    int64_t base = llvm::mod(-target.effectivePadLow, target.baseDilation);
    int64_t minRem = target.baseDilation - 1 - target.localPadLow;
    SDY_CHECK(minRem >= 0 && minRem < target.baseDilation);
    SDY_CHECK_EQ((base - minRem) % target.stride, 0);

    Value idInPartitionGroup = convertPartitionIdToIdInGroup(
        loc, scalarPartitionId, mesh, target.dimSharding, rewriter,
        offsetElemTy);
    auto emitAffine = [&](int64_t coeff, int64_t offset) -> Value {
      Value term = idInPartitionGroup;
      if (coeff != 1) {
        Value coeffVal =
            createScalarIntConstant(loc, offsetElemTy, coeff, rewriter);
        term = stablehlo::MulOp::create(rewriter, loc, term, coeffVal);
      }
      if (offset == 0) {
        return term;
      }
      Value offsetVal =
          createScalarIntConstant(loc, offsetElemTy, offset, rewriter);
      return stablehlo::AddOp::create(rewriter, loc, term, offsetVal);
    };

    // When the modular progression does not wrap over [0, shardCount), emit
    // direct affine arithmetic without stablehlo.remainder or stablehlo.divide.
    if (shardCount - 1 <= (target.baseDilation - base - 1) / step) {
      SDY_CHECK_EQ(step % target.stride, 0);
      dynamicSliceOffsets[target.outDim] =
          emitAffine(step / target.stride, (base - minRem) / target.stride);
      continue;
    }
    int64_t negStep = target.baseDilation - step;
    if (shardCount - 1 <= base / negStep) {
      SDY_CHECK_EQ(negStep % target.stride, 0);
      int64_t scaledNegStep = negStep / target.stride;
      Value offsetVal = createScalarIntConstant(
          loc, offsetElemTy, (base - minRem) / target.stride, rewriter);
      Value term = idInPartitionGroup;
      if (scaledNegStep != 1) {
        Value stepVal =
            createScalarIntConstant(loc, offsetElemTy, scaledNegStep, rewriter);
        term = stablehlo::MulOp::create(rewriter, loc, term, stepVal);
      }
      dynamicSliceOffsets[target.outDim] =
          stablehlo::SubtractOp::create(rewriter, loc, offsetVal, term);
      continue;
    }

    // When the modular progression wraps, both non-wrapping steps (+step) and
    // wrapping steps (step - baseDilation) occur across [0, shardCount). Since
    // all consecutive differences are multiples of stride, stride divides both
    // step and baseDilation. In addition, base and minRem are non-negative and
    // share the same remainder r = base % stride = minRem % stride < stride, so
    // r cannot trigger an extra wrap and cancels on subtraction:
    //   (((base + t * step) mod baseDilation) - minRem) / stride
    //     == ((floor(base / stride) + t * (step / stride))
    //         mod (baseDilation / stride)) - floor(minRem / stride)
    SDY_CHECK_EQ(target.baseDilation % target.stride, 0);
    SDY_CHECK_EQ(step % target.stride, 0);
    int64_t scaledDilation = target.baseDilation / target.stride;
    int64_t scaledStep = step / target.stride;
    int64_t scaledBase = base / target.stride;
    int64_t scaledMinRem = minRem / target.stride;

    Value dilatedModArg = emitAffine(scaledStep, scaledBase);
    Value scaledDilationVal =
        createScalarIntConstant(loc, offsetElemTy, scaledDilation, rewriter);
    Value rem = stablehlo::RemOp::create(rewriter, loc, dilatedModArg,
                                         scaledDilationVal);
    if (scaledMinRem == 0) {
      dynamicSliceOffsets[target.outDim] = rem;
      continue;
    }
    Value minRemVal =
        createScalarIntConstant(loc, offsetElemTy, scaledMinRem, rewriter);
    dynamicSliceOffsets[target.outDim] =
        stablehlo::SubtractOp::create(rewriter, loc, rem, minRemVal);
  }
  return dynamicSliceOffsets;
}

// Computes left/right hops, exact halo boundary slice sizes, and communication
// requirements for a sharded dimension based on the per-shard coverage interval
// [getShardStart(t), getShardLimit(t)].
void computeDimHaloBoundaryInfo(
    int64_t shardCount, int64_t sIn, int64_t validTotalSize,
    llvm::function_ref<int64_t(int64_t)> getShardStart,
    llvm::function_ref<int64_t(int64_t)> getShardLimit,
    DimExchangeInfo& dimInfo) {
  int64_t maxLeftHalo = 0;
  int64_t maxRightHalo = 0;
  bool dimNeedsComm = false;

  for (int64_t t = 0; t < shardCount; ++t) {
    int64_t start = getShardStart(t);
    int64_t limit = getShardLimit(t);
    int64_t validStart = std::max<int64_t>(0, start);
    int64_t validLimit = std::min<int64_t>(validTotalSize - 1, limit);

    int64_t sourceId = -1;
    int64_t localOffset = 0;
    int64_t lastSourceId = -1;

    if (validStart <= validLimit) {
      sourceId = llvm::divideFloorSigned(validStart, sIn);
      lastSourceId = llvm::divideFloorSigned(validLimit, sIn);
      localOffset = start - sourceId * sIn;
      if (sourceId < t) {
        dimInfo.leftHops = std::max(dimInfo.leftHops, t - sourceId);
      }
      if (lastSourceId > t) {
        dimInfo.rightHops = std::max(dimInfo.rightHops, lastSourceId - t);
      }
    }
    dimInfo.shardExchanges.push_back({sourceId, localOffset});

    if ((sourceId != -1 && sourceId != t) ||
        (lastSourceId != -1 && lastSourceId != t) || sourceId == -1) {
      dimNeedsComm = true;
    }

    if (limit >= start && start < t * sIn && t > 0) {
      maxLeftHalo = std::max(maxLeftHalo, std::min(sIn, t * sIn - start));
    }
    if (limit >= start && limit >= (t + 1) * sIn && t < shardCount - 1) {
      maxRightHalo =
          std::max(maxRightHalo, std::min(sIn, limit - (t + 1) * sIn + 1));
    }
  }

  dimInfo.leftHaloSize = maxLeftHalo;
  dimInfo.rightHaloSize = maxRightHalo;
  dimInfo.needsComm = dimNeedsComm;

  if (dimInfo.leftHops <= 1 && dimInfo.rightHops <= 1) {
    dimInfo.useSlicedHalo = true;
  }
  if (dimInfo.leftHops + dimInfo.rightHops + 1 >= shardCount &&
      (dimInfo.leftHops > 1 || dimInfo.rightHops > 1)) {
    dimInfo.canUseHalo = false;
  }
}

// Returns the data exchange info for a single sharded dimension.
// sFootprint is the physical slice size read from the assembled HALO buffer
// (in dilated units for pad, undilated units for windowed ops), while
// sFootprintDilated is the receptive-field width in the dilated coordinate
// space (defaults to sFootprint).
DimExchangeInfo getDimExchangeInfo(
    int64_t shardCount, int64_t sIn, int64_t sOut, int64_t sFootprint,
    int64_t padLow, int64_t stride, int64_t baseDilation, int64_t inputDimSize,
    std::optional<int64_t> sFootprintDilated = std::nullopt) {
  DimExchangeInfo dimInfo;
  dimInfo.sFootprint = sFootprint;
  dimInfo.sOut = sOut;
  int64_t dilatedWidth = sFootprintDilated.value_or(sFootprint);

  auto getShardStart = [&](int64_t t) {
    return getUndilatedInputRange(t * sOut * stride - padLow, dilatedWidth,
                                  baseDilation)
        .first;
  };
  auto getShardLimit = [&](int64_t t) {
    return getUndilatedInputRange(t * sOut * stride - padLow, dilatedWidth,
                                  baseDilation)
        .second;
  };
  computeDimHaloBoundaryInfo(shardCount, sIn, inputDimSize, getShardStart,
                             getShardLimit, dimInfo);
  return dimInfo;
}

struct WindowDimExchangeInfo {
  DimExchangeInfo dimInfo;
  int64_t effectivePadLow = 0;
  int64_t localPadLow = 0;
  int64_t localPadHigh = 0;
  int64_t inferredOutDim = 0;
  bool needsExchangeInManual = false;
};

// Computes the per-dimension HALO exchange info, effective low padding, local
// residual padding, and inferred local output dimension for a sharded window
// dimension (used by reduce_window and convolution).
WindowDimExchangeInfo getWindowDimExchangeInfo(
    int64_t shardCount, int64_t sIn, int64_t inputDimSize,
    int64_t outputDimSize, int64_t windowDimSize, int64_t stride,
    int64_t winDilation, int64_t baseDilation, int64_t padLow) {
  bool isCommFree = isCommunicationFreeWindowDim(
      shardCount, inputDimSize, outputDimSize, windowDimSize, stride,
      winDilation, baseDilation, padLow);
  auto cannotUseHalo = [&]() {
    WindowDimExchangeInfo res;
    res.dimInfo.canUseHalo = false;
    res.dimInfo.needsComm = !isCommFree;
    res.needsExchangeInManual = true;
    return res;
  };

  if (outputDimSize <= 0 || inputDimSize < 0 || windowDimSize <= 0) {
    return cannotUseHalo();
  }
  int64_t sOut = llvm::divideCeil(outputDimSize, shardCount);
  int64_t dilatedSize = getDilatedDimSize(windowDimSize, winDilation - 1);
  int64_t sFootprintDilated = (sOut - 1) * stride + dilatedSize;

  int64_t localPadLow = 0;
  int64_t minDelta = 0;
  int64_t effectivePadLow = padLow;

  int64_t step = (sOut * stride) % baseDilation;
  if (step == 0) {
    localPadLow = llvm::mod(padLow, baseDilation);
    minDelta = localPadLow;
    effectivePadLow = padLow - localPadLow;
  } else {
    // Every shard uses localPadLow = maxDelta, so the first kept output of
    // shard t starts maxDelta - delta(t) dilated positions into the local
    // padded window. That lands on an integer output index iff stride divides
    // maxDelta - delta(t) (all delta(t) are congruent mod stride).
    int64_t delta = llvm::mod(padLow, baseDilation);
    int64_t maxDelta = delta;
    minDelta = delta;
    int64_t firstMod = delta % stride;
    int64_t numSteps = std::min(shardCount, baseDilation);
    for (int64_t t = 1; t < numSteps; ++t) {
      delta = delta >= step ? delta - step : delta + (baseDilation - step);
      if (stride > 1 && delta % stride != firstMod) {
        return cannotUseHalo();
      }
      maxDelta = std::max(maxDelta, delta);
      minDelta = std::min(minDelta, delta);
    }
    // Shift padLow by (baseDilation - 1) so
    // floor((t * sOut * stride - effectivePadLow) / baseDilation) equals
    // ceil((t * sOut * stride - padLow) / baseDilation).
    effectivePadLow = padLow - (baseDilation - 1);
    localPadLow = maxDelta;
  }

  int64_t remFootprintDilated = sFootprintDilated - minDelta;
  if (remFootprintDilated <= 0) {
    return cannotUseHalo();
  }
  int64_t sFootprint = (remFootprintDilated - 1) / baseDilation + 1;
  int64_t dilatedFootprint = getDilatedDimSize(sFootprint, baseDilation - 1);
  int64_t localPadHigh = remFootprintDilated - dilatedFootprint;
  int64_t dilatedInput = localPadLow + dilatedFootprint + localPadHigh;
  int64_t inferredOutDim = (dilatedInput - dilatedSize) / stride + 1;

  DimExchangeInfo dimInfo =
      getDimExchangeInfo(shardCount, sIn, sOut, sFootprint, padLow, stride,
                         baseDilation, inputDimSize, sFootprintDilated);
  bool needsExchangeInManual =
      dimInfo.needsComm || padLow != 0 || localPadHigh != 0 ||
      sFootprint != sIn || sOut * stride != sIn * baseDilation ||
      winDilation != 1 || baseDilation != 1 || inputDimSize % shardCount != 0 ||
      outputDimSize % shardCount != 0;
  dimInfo.needsComm = !isCommFree;
  return WindowDimExchangeInfo{std::move(dimInfo), effectivePadLow,
                               localPadLow,        localPadHigh,
                               inferredOutDim,     needsExchangeInManual};
}

// Common data exchange and window geometry representation for windowed
// operations (reduce_window and convolution).
struct WindowDataExchangeInfo {
  DataExchangeInfo info;
  SmallVector<int64_t> effectivePadLows;
  SmallVector<int64_t> localPadding;
  SmallVector<int64_t> inferredOutDims;
  bool needsSlice = false;
};

// Applies the computed WindowDimExchangeInfo for a sharded dimension to the
// window data exchange state, updating local padding, effective low padding,
// inferred output dimensions, and checking if post-op slicing is needed.
inline void applyWindowDimExchangeInfo(WindowDimExchangeInfo& winDimInfo,
                                       int64_t spatialIdx, int64_t inDim,
                                       int64_t outDim,
                                       WindowDataExchangeInfo& winInfo) {
  if (winInfo.localPadding[2 * spatialIdx + 1] != winDimInfo.localPadHigh) {
    winDimInfo.needsExchangeInManual = true;
  }
  winInfo.effectivePadLows[inDim] = winDimInfo.effectivePadLow;
  winInfo.localPadding[2 * spatialIdx] = winDimInfo.localPadLow;
  winInfo.localPadding[2 * spatialIdx + 1] = winDimInfo.localPadHigh;
  winInfo.inferredOutDims[outDim] = winDimInfo.inferredOutDim;
  if (winDimInfo.inferredOutDim > winDimInfo.dimInfo.sOut) {
    winInfo.needsSlice = true;
  }
}

// When another window dimension requires HALO exchange inside
// manual_computation, promotes non-trivial communication-free dimensions so
// their local operand slice matches sFootprint.
void promoteWindowDimsForManual(DataExchangeInfo& info,
                                ArrayRef<bool> needsExchangeInManual) {
  if (!info.needsComm()) {
    return;
  }
  for (auto [dimInfo, promote] :
       llvm::zip_equal(info.dimExchanges, needsExchangeInManual)) {
    if (promote) {
      SDY_CHECK(dimInfo.sFootprint > 0 || !dimInfo.canUseHalo);
      dimInfo.needsComm = true;
    }
  }
}

// Slices the results of a local windowed operation (convolution or
// reduce_window) along sharded dimensions when base dilation > 1 produces
// boundary elements beyond the target output slice shape.
inline SmallVector<Value> sliceDilatedWindowOutputs(
    Location loc, ValueRange results, ArrayRef<RankedTensorType> resultTypes,
    ArrayRef<Value> dynamicSliceOffsets, ArrayRef<int64_t> sliceSizes,
    TensorShardingAttr localSharding, IRRewriter& rewriter) {
  SmallVector<Value> slicedResults;
  slicedResults.reserve(results.size());
  for (auto [i, res] : llvm::enumerate(results)) {
    auto sliceOp = stablehlo::DynamicSliceOp::create(
        rewriter, loc, resultTypes[i].clone(sliceSizes), res,
        dynamicSliceOffsets, rewriter.getDenseI64ArrayAttr(sliceSizes));
    setSharding(sliceOp.getResult(), localSharding);
    slicedResults.push_back(sliceOp.getResult());
  }
  return slicedResults;
}

// Checks if a dimension is sharded, populates the manual axes, pads the logical
// shape in DataExchangeInfo, and returns the sharding context.
std::optional<ShardedDimContext> prepareShardedDimForExchange(
    int64_t dim, DimensionShardingAttr dimSharding, MeshAttr mesh,
    DataExchangeInfo& info) {
  int64_t shardCount = dimSharding.getShardedSize(mesh);
  if (shardCount <= 1) {
    return std::nullopt;
  }
  for (AxisRefAttr axis : dimSharding.getAxes()) {
    info.manualAxes.insert(axis);
  }
  info.divisibleInputShape[dim] =
      getPaddedDimSize(info.divisibleInputShape[dim], shardCount);
  int64_t sIn = info.divisibleInputShape[dim] / shardCount;
  return ShardedDimContext{sIn, shardCount};
}

// Master loop builder that walks through all sharded dimensions of an op and
// constructs the DataExchangeInfo.
//
// `processDim` is a callable with signature
//   DimExchangeInfo(int64_t dim, int64_t sIn, int64_t shardCount)
// and handles the explicit dimension exchange logic for each axis for a given
// op.
template <typename F>
DataExchangeInfo buildDataExchangeInfo(TensorShardingAttr sharding,
                                       MeshAttr mesh,
                                       RankedTensorType inputType,
                                       F&& processDim) {
  DataExchangeInfo info;
  info.divisibleInputShape = llvm::to_vector(inputType.getShape());

  for (auto [dim, dimSharding] : llvm::enumerate(sharding.getDimShardings())) {
    std::optional<ShardedDimContext> context =
        prepareShardedDimForExchange(dim, dimSharding, mesh, info);
    if (!context) {
      // Dimension is not sharded.
      continue;
    }
    DimExchangeInfo dimInfo =
        processDim(dim, context->sIn, context->shardCount);
    info.dimExchanges.push_back(dimInfo);
  }
  return info;
}

// =============================================================================
// Implementation of handleXYZOps routines in alphabetical order.
// =============================================================================

// -----------------------------------------------------------------------------
// stablehlo.concatenate
// -----------------------------------------------------------------------------

// Returns the right-rotation amount if concatOp matches the rotate-right
// pattern concatenate(slice(x, [k:N]), slice(x, [0:k])) along a sharded
// dimension where both slices have a single use and share the sharding of x
// and concatOp.
std::optional<int64_t> findRotateRightPattern(stablehlo::ConcatenateOp concatOp,
                                              const SymbolTable& symbolTable) {
  if (concatOp.getInputs().size() != 2) {
    return std::nullopt;
  }
  auto lhs = concatOp.getInputs()[0].getDefiningOp<stablehlo::SliceOp>();
  auto rhs = concatOp.getInputs()[1].getDefiningOp<stablehlo::SliceOp>();
  if (!lhs || !rhs || !lhs->hasOneUse() || !rhs->hasOneUse() ||
      lhs.getOperand() != rhs.getOperand()) {
    return std::nullopt;
  }
  Value toRotate = lhs.getOperand();
  auto origType = dyn_cast<RankedTensorType>(toRotate.getType());
  if (!origType || origType != concatOp.getType()) {
    return std::nullopt;
  }
  TensorShardingAttr sharding = getSharding(concatOp.getResult());
  if (isFullyReplicated(sharding) || !sharding.getUnreducedAxes().empty() ||
      getSharding(toRotate) != sharding ||
      getSharding(lhs.getResult()) != sharding ||
      getSharding(rhs.getResult()) != sharding) {
    return std::nullopt;
  }
  MeshAttr mesh = sharding.getMesh(symbolTable);
  int64_t dim = concatOp.getDimension();
  if (!mesh || mesh.isSingleDevice() ||
      sharding.getDimShardings()[dim].getShardedSize(mesh) <= 1) {
    return std::nullopt;
  }
  ArrayRef<int64_t> lhsStarts = lhs.getStartIndices();
  ArrayRef<int64_t> lhsLimits = lhs.getLimitIndices();
  ArrayRef<int64_t> lhsStrides = lhs.getStrides();
  ArrayRef<int64_t> rhsStarts = rhs.getStartIndices();
  ArrayRef<int64_t> rhsLimits = rhs.getLimitIndices();
  ArrayRef<int64_t> rhsStrides = rhs.getStrides();
  for (int64_t d = 0; d < origType.getRank(); ++d) {
    if (lhsStrides[d] != 1 || rhsStrides[d] != 1) {
      return std::nullopt;
    }
    int64_t dimSize = origType.getDimSize(d);
    if (d == dim) {
      if (rhsStarts[d] != 0 || rhsLimits[d] != lhsStarts[d] ||
          lhsLimits[d] != dimSize) {
        return std::nullopt;
      }
    } else if (lhsStarts[d] != 0 || lhsLimits[d] != dimSize ||
               rhsStarts[d] != 0 || rhsLimits[d] != dimSize) {
      return std::nullopt;
    }
  }
  int64_t amount = lhs.getType().getDimSize(dim);
  int64_t fullSize = origType.getDimSize(dim);
  if (amount <= 0 || amount >= fullSize) {
    return std::nullopt;
  }
  return amount;
}

// Rotates the first `participatingShards` shards of `localInput` right by
// `rotateAmount` elements along `dim` using cyclic collective-permutes.
Value rotatePaddedShardRight(Location loc, Value localInput, int64_t dim,
                             int64_t rotateAmount, int64_t participatingShards,
                             MeshAttr mesh,
                             ArrayRef<AxisRefAttr> manualAxesInDim,
                             TensorShardingAttr localSharding,
                             ResolutionState& state) {
  auto localType = cast<RankedTensorType>(localInput.getType());
  ArrayRef<int64_t> localShape = localType.getShape();
  int64_t shardSize = localShape[dim];
  rotateAmount %= (shardSize * participatingShards);
  SDY_CHECK_GT(rotateAmount, 0);

  IRRewriter& rewriter = state.rewriter;
  int64_t currentSize = 0;
  SmallVector<Value> concatPieces;
  while (currentSize < shardSize) {
    int64_t shardDistance =
        llvm::divideCeil(rotateAmount - currentSize, shardSize);
    int64_t offsetInShard =
        shardDistance * shardSize - rotateAmount + currentSize;
    int64_t haloSize =
        std::min(shardSize - offsetInShard, shardSize - currentSize);
    currentSize += haloSize;

    Value halo =
        sliceAlongDim(loc, localInput, dim, offsetInShard,
                      offsetInShard + haloSize, localSharding, rewriter);
    int64_t effectiveDistance = shardDistance % participatingShards;
    if (effectiveDistance != 0) {
      SmallVector<int64_t> pairs = getDataShiftSourceTargetPairs(
          mesh, manualAxesInDim, effectiveDistance, participatingShards);
      halo = mayCollectivePermute(loc, halo, pairs, state);
      setSharding(halo, localSharding);
    }
    concatPieces.push_back(halo);
  }
  if (concatPieces.size() == 1) {
    return concatPieces[0];
  }
  Value concat =
      stablehlo::ConcatenateOp::create(rewriter, loc, concatPieces, dim);
  setSharding(concat, localSharding);
  return concat;
}

// When `rightPadding > 0`, the `participatingShards` shards hold
// `participatingShards * shardSize = fullSize + rightPadding` elements, with
// `rightPadding` padding elements at the end of the last participating shard
// `[fullSize : fullSize + rightPadding)`. In this padded cyclic buffer:
// - The `[0:k]` suffix (`k = fullSize - amount`), which lands at global output
//   indices `[amount:fullSize)`, does not wrap around the end of the buffer and
//   therefore shifts right by `amount` (`rotated0`).
// - The `[k:fullSize]` prefix, which wraps around the end of the original
//   tensor to land at global output indices `[0:amount)`, must also jump over
//   the `rightPadding` trailing padding elements and therefore shifts right by
//   `amount + rightPadding` (`rotated1`).
// On each shard with global start offset `shardOffset = shardId * shardSize`,
// local index `i` corresponds to global output index `shardOffset + i`, so
// `iota < amount - shardOffset` selects `rotated1` for `[0:amount)` and
// `rotated0` for `[amount:fullSize)`.
Value selectRotatedWithRightPadding(Location loc, Value rotated0,
                                    Value rotated1, int64_t dim, int64_t amount,
                                    DimensionShardingAttr dimSharding,
                                    MeshAttr mesh,
                                    TensorShardingAttr localSharding,
                                    ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  auto localType = cast<RankedTensorType>(rotated0.getType());
  ArrayRef<int64_t> localShape = localType.getShape();
  int64_t shardSize = localShape[dim];
  int64_t shardCount = dimSharding.getShardedSize(mesh);
  int64_t maxShardOffset = (shardCount - 1) * shardSize;
  bool useI64 = requires64BitOffset(
      {shardSize, amount, maxShardOffset, amount - maxShardOffset});
  Type indexElemTy = getIndexOrOffsetType(rewriter, useI64);

  Value idInPartitionGroup = convertPartitionIdToIdInGroup(
      loc, createDeviceId(loc, state), mesh, dimSharding, rewriter,
      indexElemTy);
  Value shardSizeConst =
      createScalarIntConstant(loc, indexElemTy, shardSize, rewriter);
  Value shardOffset = stablehlo::MulOp::create(
      rewriter, loc, idInPartitionGroup, shardSizeConst);
  Value amountConst =
      createScalarIntConstant(loc, indexElemTy, amount, rewriter);
  Value boundary =
      stablehlo::SubtractOp::create(rewriter, loc, amountConst, shardOffset);
  auto localIndexType = RankedTensorType::get(localShape, indexElemTy);
  Value bcastBoundary = stablehlo::BroadcastInDimOp::create(
      rewriter, loc, localIndexType, boundary,
      rewriter.getDenseI64ArrayAttr({}));
  setSharding(bcastBoundary, localSharding);
  Value iota = stablehlo::IotaOp::create(rewriter, loc, localIndexType,
                                         rewriter.getI64IntegerAttr(dim));
  setSharding(iota, localSharding);
  Value pred = stablehlo::CompareOp::create(rewriter, loc, iota, bcastBoundary,
                                            stablehlo::ComparisonDirection::LT);
  setSharding(pred, localSharding);
  Value selected = stablehlo::SelectOp::create(rewriter, loc, localType, pred,
                                               rotated1, rotated0);
  setSharding(selected, localSharding);
  return selected;
}

// Forward declaration for constant-offset concatenate HALO lowering.
FailureOr<Value> resolvePadOp(stablehlo::PadOp padOp, ResolutionState& state);

// Returns true if every axis referenced by `sharding` can coexist with all
// `manualAxesAttrs` in an `sdy.manual_computation`.
bool canShardingCoexistWithManualAxes(TensorShardingAttr sharding,
                                      ArrayRef<AxisRefAttr> manualAxesAttrs) {
  if (!sharding) {
    return true;
  }
  for (AxisRefAttr manualAxis : manualAxesAttrs) {
    if (sharding.anyOfAxisRef([&](AxisRefAttr axisRef) {
          return !axisRef.canCoexist(manualAxis);
        })) {
      return false;
    }
  }
  return true;
}

// Lowers a sharded `stablehlo.concatenate` with constant operand offsets via
// per-operand HALO `stablehlo.pad` and elementwise `stablehlo.select` when the
// largest operand starts within the first output shard (`offset <= sOut`), all
// other non-empty operands have size `<= sOut`, and every operand requires at
// most 1 HALO neighbor hop along `dim` (with at most 4 total hops across all
// operands).
LogicalResult handleConcatenateWithConstantOffsets(
    stablehlo::ConcatenateOp concatOp, ResolutionState& state) {
  if (concatOp->getParentOfType<ManualComputationOp>()) {
    return failure();
  }
  ValueRange inputs = concatOp.getInputs();
  if (inputs.size() < 2) {
    return failure();
  }
  RankedTensorType outType = concatOp.getType();
  if (!outType.hasStaticShape()) {
    return failure();
  }
  int64_t dim = concatOp.getDimension();
  TensorShardingAttr concatSharding = getSharding(concatOp.getResult());
  if (concatSharding && !concatSharding.getUnreducedAxes().empty()) {
    return failure();
  }

  auto hasShardedConcatDim = [&](TensorShardingAttr s) {
    if (isFullyReplicated(s) || !s.getUnreducedAxes().empty()) {
      return false;
    }
    MeshAttr m = s.getMesh(state.symbolTable);
    return m && !m.isSingleDevice() &&
           s.getDimShardings()[dim].getShardedSize(m) > 1;
  };

  TensorShardingAttr sharding = concatSharding;
  ReshardOp outReshard = nullptr;
  if (!hasShardedConcatDim(sharding)) {
    // When `sdy-insert-explicit-reshards` runs before this pass, non-slice
    // concatenations have `kNeedReplication` on `dim`, so `dim` is unsharded
    // on `concatOp` and re-sharded by a single-use `sdy.reshard` user.
    if (!concatOp->hasOneUse()) {
      return failure();
    }
    outReshard = dyn_cast<ReshardOp>(*concatOp->user_begin());
    if (!outReshard || !hasShardedConcatDim(outReshard.getSharding())) {
      return failure();
    }
    sharding = outReshard.getSharding();
    // The reshard may only shard `dim`; every other dim must already match.
    if (concatSharding &&
        (concatSharding.getMeshOrRef() != sharding.getMeshOrRef() ||
         !concatSharding.getDimShardings()[dim].getAxes().empty())) {
      return failure();
    }
    for (int64_t d = 0; d < outType.getRank(); ++d) {
      ArrayRef<AxisRefAttr> concatAxes;
      if (concatSharding) {
        concatAxes = concatSharding.getDimShardings()[d].getAxes();
      }
      if (d != dim && concatAxes != sharding.getDimShardings()[d].getAxes()) {
        return failure();
      }
    }
  }

  MeshAttr mesh = sharding.getMesh(state.symbolTable);
  int64_t shardCount = sharding.getDimShardings()[dim].getShardedSize(mesh);

  IRRewriter& rewriter = state.rewriter;
  if (!getZeroAttr(RankedTensorType::get({}, outType.getElementType()),
                   rewriter)) {
    return failure();
  }

  struct PieceInfo {
    Value input;
    int64_t offset;
    int64_t dimSize;
  };
  SmallVector<PieceInfo> nonEmpty;
  SmallVector<Operation*> candidateInReshards;
  nonEmpty.reserve(inputs.size());
  int64_t runningOffset = 0;
  int64_t largestIdx = -1;
  int64_t largestSize = -1;
  for (Value input : inputs) {
    auto inType = dyn_cast<RankedTensorType>(input.getType());
    if (!inType || !inType.hasStaticShape()) {
      return failure();
    }
    int64_t dimSize = inType.getDimSize(dim);
    if (dimSize == 0) {
      TensorShardingAttr inSharding = getSharding(input);
      if (inSharding && !inSharding.getUnreducedAxes().empty()) {
        return failure();
      }
      if (auto inReshard = input.getDefiningOp<ReshardOp>()) {
        candidateInReshards.push_back(inReshard);
      }
      continue;
    }
    Value rawInput = input;
    if (!sharding.isEquivalent(getSharding(rawInput))) {
      auto inReshard = rawInput.getDefiningOp<ReshardOp>();
      if (!outReshard || !inReshard ||
          !sharding.isEquivalent(getSharding(inReshard.getInput()))) {
        return failure();
      }
      rawInput = inReshard.getInput();
      candidateInReshards.push_back(inReshard);
    }
    if (dimSize > largestSize) {
      largestSize = dimSize;
      largestIdx = static_cast<int64_t>(nonEmpty.size());
    }
    nonEmpty.push_back({rawInput, runningOffset, dimSize});
    runningOffset += dimSize;
  }

  auto replaceTargetWith = [&](Value replacement) {
    if (outReshard) {
      // Defer erasing `outReshard` (which follows `concatOp` in the block) so
      // the active `moduleOp.walk` iterator remains valid.
      outReshard.replaceAllUsesWith(replacement);
      state.opsToErase.push_back(outReshard);
      state.opsToErase.push_back(concatOp);
    } else {
      rewriter.replaceOp(concatOp, replacement);
    }
    llvm::append_range(state.opsToErase, candidateInReshards);
  };

  int64_t fullSize = outType.getDimSize(dim);
  if (fullSize <= 0 || nonEmpty.empty()) {
    return failure();
  }
  if (nonEmpty.size() == 1) {
    replaceTargetWith(nonEmpty[0].input);
    return success();
  }

  int64_t sOut = llvm::divideCeil(fullSize, shardCount);
  constexpr int64_t kMaxHaloOffset = std::numeric_limits<int32_t>::max();
  if (nonEmpty[largestIdx].offset > sOut || fullSize > kMaxHaloOffset ||
      sOut > kMaxHaloOffset / shardCount ||
      getPaddedDimSize(fullSize, shardCount) + 2 * sOut > kMaxHaloOffset) {
    return failure();
  }

  llvm::SmallDenseSet<AxisRefAttr> manualAxes;
  for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
    if (dimSharding.getShardedSize(mesh) > 1) {
      manualAxes.insert(dimSharding.getAxes().begin(),
                        dimSharding.getAxes().end());
    }
  }
  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, manualAxes);
  if (!canShardingCoexistWithManualAxes(sharding, manualAxesAttrs)) {
    return failure();
  }

  int64_t totalHops = 0;
  for (auto [idx, piece] : llvm::enumerate(nonEmpty)) {
    if ((static_cast<int64_t>(idx) != largestIdx && piece.dimSize > sOut) ||
        !canShardingCoexistWithManualAxes(getSharding(piece.input),
                                          manualAxesAttrs)) {
      return failure();
    }
    int64_t sIn = llvm::divideCeil(piece.dimSize, shardCount);
    DimExchangeInfo dimInfo =
        getDimExchangeInfo(shardCount, sIn, sOut, /*sFootprint=*/sOut,
                           /*padLow=*/piece.offset, /*stride=*/1,
                           /*baseDilation=*/1, piece.dimSize);
    if (!dimInfo.canUseHalo || dimInfo.leftHops > 1 || dimInfo.rightHops > 1) {
      return failure();
    }
    totalHops += dimInfo.leftHops + dimInfo.rightHops;
    if (totalHops > 4) {
      return failure();
    }
  }

  Location loc = concatOp.getLoc();
  rewriter.setInsertionPoint(concatOp);
  int64_t rank = outType.getRank();
  Value zero =
      createZeroScalarConstant(loc, outType.getElementType(), rewriter);

  auto padAndResolvePiece = [&](const PieceInfo& piece) -> Value {
    SmallVector<int64_t> low(rank, 0), high(rank, 0), interior(rank, 0);
    low[dim] = piece.offset;
    high[dim] = fullSize - piece.offset - piece.dimSize;
    rewriter.setInsertionPoint(concatOp);
    auto padOp = stablehlo::PadOp::create(
        rewriter, loc, outType, piece.input, zero,
        rewriter.getDenseI64ArrayAttr(low), rewriter.getDenseI64ArrayAttr(high),
        rewriter.getDenseI64ArrayAttr(interior));
    setSharding(padOp.getResult(), sharding);
    FailureOr<Value> resolved = resolvePadOp(padOp, state);
    SDY_CHECK(succeeded(resolved));
    return *resolved;
  };

  Value current = padAndResolvePiece(nonEmpty[largestIdx]);

  rewriter.setInsertionPoint(concatOp);
  bool useI64 = requires64BitIndex(outType);
  Type idxElemTy = getIndexOrOffsetType(rewriter, useI64);
  auto iotaType = RankedTensorType::get(outType.getShape(), idxElemTy);
  Value iota = stablehlo::IotaOp::create(rewriter, loc, iotaType,
                                         rewriter.getI64IntegerAttr(dim));
  setSharding(iota, sharding);

  auto createBroadcastBound = [&](int64_t bound) -> Value {
    Value scalar = createScalarIntConstant(loc, idxElemTy, bound, rewriter);
    Value bcast = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, iotaType, scalar, rewriter.getDenseI64ArrayAttr({}));
    setSharding(bcast, sharding);
    return bcast;
  };

  for (auto [idx, piece] : llvm::enumerate(nonEmpty)) {
    if (static_cast<int64_t>(idx) == largestIdx) {
      continue;
    }
    Value paddedPiece = padAndResolvePiece(piece);
    rewriter.setInsertionPoint(concatOp);
    // Select `paddedPiece` where `offset <= iota < offset + dimSize`, skipping
    // a bound that is trivially true at either end of `dim`.
    auto compareIota = [&](int64_t bound, stablehlo::ComparisonDirection dir) {
      Value cmp = stablehlo::CompareOp::create(
          rewriter, loc, iota, createBroadcastBound(bound), dir);
      setSharding(cmp, sharding);
      return cmp;
    };
    Value pred;
    if (piece.offset > 0) {
      pred = compareIota(piece.offset, stablehlo::ComparisonDirection::GE);
    }
    if (piece.offset + piece.dimSize < fullSize) {
      Value lt = compareIota(piece.offset + piece.dimSize,
                             stablehlo::ComparisonDirection::LT);
      if (pred) {
        pred = stablehlo::AndOp::create(rewriter, loc, pred, lt);
        setSharding(pred, sharding);
      } else {
        pred = lt;
      }
    }
    current = stablehlo::SelectOp::create(rewriter, loc, outType, pred,
                                          paddedPiece, current);
    setSharding(current, sharding);
  }

  replaceTargetWith(current);
  return success();
}

// Implements rotate-right concatenate(slice(x, [k:N]), slice(x, [0:k])) along a
// sharded dimension using cyclic collective-permutes, or falls back to
// constant-offset HALO padding when eligible:
//
// 1. Align logical input shard sizes via high-side padding.
// 2. Inside `sdy.manual_computation`, cyclically shift the
//    `participatingShards` shards right by `amount` (`rotated0`).
// 3. If `rightPadding > 0`, also cyclically shift right by
//    `amount + rightPadding` (`rotated1`) to skip the trailing padding gap for
//    wrapped-around elements, and select between `rotated1` and `rotated0` at
//    global boundary `amount`.
// 4. Trim high-side padding to match the original tensor shape.
LogicalResult handleConcatenateOp(stablehlo::ConcatenateOp concatOp,
                                  ResolutionState& state) {
  std::optional<int64_t> amountOpt =
      findRotateRightPattern(concatOp, state.symbolTable);
  if (!amountOpt) {
    return handleConcatenateWithConstantOffsets(concatOp, state);
  }
  int64_t amount = *amountOpt;
  int64_t dim = concatOp.getDimension();
  auto lhs = concatOp.getInputs()[0].getDefiningOp<stablehlo::SliceOp>();
  auto rhs = concatOp.getInputs()[1].getDefiningOp<stablehlo::SliceOp>();
  Value toRotate = lhs.getOperand();
  auto origType = cast<RankedTensorType>(toRotate.getType());
  TensorShardingAttr sharding = getSharding(concatOp.getResult());
  MeshAttr mesh = sharding.getMesh(state.symbolTable);
  int64_t rank = origType.getRank();
  int64_t fullSize = origType.getDimSize(dim);
  int64_t shardCount = sharding.getDimShardings()[dim].getShardedSize(mesh);
  int64_t shardSize = llvm::divideCeil(fullSize, shardCount);
  int64_t participatingShards = llvm::divideCeil(fullSize, shardSize);
  int64_t rightPadding = participatingShards * shardSize - fullSize;

  DataExchangeInfo exchangeInfo;
  exchangeInfo.divisibleInputShape = llvm::to_vector(origType.getShape());
  SmallVector<int64_t> localShape;
  localShape.reserve(rank);
  for (auto [d, dimSharding] : llvm::enumerate(sharding.getDimShardings())) {
    if (std::optional<ShardedDimContext> ctx =
            prepareShardedDimForExchange(d, dimSharding, mesh, exchangeInfo)) {
      localShape.push_back(ctx->sIn);
    } else {
      localShape.push_back(exchangeInfo.divisibleInputShape[d]);
    }
  }

  IRRewriter& rewriter = state.rewriter;
  Location loc = concatOp.getLoc();
  rewriter.setInsertionPoint(concatOp);
  Value divisibleInput = padHighSideToShape(
      loc, toRotate, exchangeInfo.divisibleInputShape, sharding, rewriter);
  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, exchangeInfo.manualAxes);
  TensorShardingAttr localSharding =
      removeAxesFromSharding(sharding, exchangeInfo.manualAxes, mesh);
  SmallVector<AxisRefAttr> manualAxesInDim = getManualAxesInDim(
      sharding.getDimShardings()[dim], mesh, exchangeInfo.manualAxes);

  auto manualComp = ManualComputationOp::create(
      rewriter, loc, divisibleInput.getType(), divisibleInput, {sharding},
      {sharding}, manualAxesAttrs);
  Region& body = manualComp.getBody();
  body.emplaceBlock();
  auto localType = RankedTensorType::get(localShape, origType.getElementType());
  Value localInput = body.addArgument(localType, loc);

  rewriter.setInsertionPointToStart(&body.front());
  Value localResult =
      rotatePaddedShardRight(loc, localInput, dim, amount, participatingShards,
                             mesh, manualAxesInDim, localSharding, state);
  if (rightPadding > 0) {
    Value rotatedWithPadding = rotatePaddedShardRight(
        loc, localInput, dim, amount + rightPadding, participatingShards, mesh,
        manualAxesInDim, localSharding, state);
    localResult = selectRotatedWithRightPadding(
        loc, localResult, rotatedWithPadding, dim, amount,
        sharding.getDimShardings()[dim], mesh, localSharding, state);
  }
  ReturnOp::create(rewriter, loc, localResult);

  rewriter.setInsertionPoint(concatOp);
  Value result = sliceHighSideToType(loc, manualComp.getResult(0), origType,
                                     sharding, rewriter);
  rewriter.replaceOp(concatOp, result);
  state.opsToErase.push_back(lhs.getOperation());
  state.opsToErase.push_back(rhs.getOperation());
  return success();
}

// -----------------------------------------------------------------------------
// stablehlo.convolution
// -----------------------------------------------------------------------------

struct ShardedConvSpatialDimInfo {
  int64_t spatialIdx;
  int64_t lhsDim;
  int64_t outDim;
  int64_t padLow;
  int64_t padHigh;
  int64_t stride;
  int64_t sOut;
  int64_t sFootprint;
};

// Lowers a spatially sharded `stablehlo.convolution` by all-gathering the
// sharded spatial dimensions of the LHS, then padding, dynamically slicing each
// device's `[id * sOut * stride : +W]` window footprint, and running a
// zero-padded local convolution inside an `sdy.manual_computation`, matching
// GSPMD's fallback in `PartitionConvolutionBaseCase`.
LogicalResult handleConvolutionOpViaAllGather(stablehlo::ConvolutionOp convOp,
                                              ResolutionState& state) {
  if (convOp.getBatchGroupCount() != 1 || convOp.getFeatureGroupCount() != 1 ||
      convOp->getParentOfType<ManualComputationOp>()) {
    return failure();
  }

  Value lhs = convOp.getLhs();
  Value rhs = convOp.getRhs();
  Value out = convOp.getResult();
  TensorShardingAttr lhsSharding = getSharding(lhs);
  TensorShardingAttr rhsSharding = getSharding(rhs);
  TensorShardingAttr outSharding = getSharding(out);
  if (!lhsSharding || !rhsSharding || !outSharding ||
      (isFullyReplicated(lhsSharding) && isFullyReplicated(outSharding))) {
    return failure();
  }
  if (!lhsSharding.getUnreducedAxes().empty() ||
      !rhsSharding.getUnreducedAxes().empty() ||
      !outSharding.getUnreducedAxes().empty()) {
    return failure();
  }

  MeshAttr mesh = lhsSharding.getMesh(state.symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return failure();
  }

  auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
  auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
  auto outType = dyn_cast<RankedTensorType>(out.getType());
  if (!lhsType || !rhsType || !outType || !lhsType.hasStaticShape() ||
      !rhsType.hasStaticShape() || !outType.hasStaticShape()) {
    return failure();
  }

  auto isEvenlyDivisible = [&](RankedTensorType type,
                               TensorShardingAttr sharding) {
    for (const auto& [dimSize, dimSharding] :
         llvm::zip_equal(type.getShape(), sharding.getDimShardings())) {
      int64_t shardCount = dimSharding.getShardedSize(mesh);
      if (dimSize <= 0 || dimSize % shardCount != 0) {
        return false;
      }
    }
    return true;
  };
  if (!isEvenlyDivisible(lhsType, lhsSharding) ||
      !isEvenlyDivisible(rhsType, rhsSharding) ||
      !isEvenlyDivisible(outType, outSharding)) {
    return failure();
  }

  stablehlo::ConvDimensionNumbersAttr dimNums = convOp.getDimensionNumbers();
  if (lhsSharding.getDimShardings()[dimNums.getInputBatchDimension()]
              .getAxes() !=
          outSharding.getDimShardings()[dimNums.getOutputBatchDimension()]
              .getAxes() ||
      lhsSharding.getDimShardings()[dimNums.getInputFeatureDimension()]
              .getAxes() !=
          rhsSharding
              .getDimShardings()[dimNums.getKernelInputFeatureDimension()]
              .getAxes() ||
      rhsSharding.getDimShardings()[dimNums.getKernelOutputFeatureDimension()]
              .getAxes() !=
          outSharding.getDimShardings()[dimNums.getOutputFeatureDimension()]
              .getAxes()) {
    return failure();
  }

  SmallVector<AxisRefAttr> rhsAxes;
  rhsSharding.forEachAxisRef(
      [&](AxisRefAttr axis) { rhsAxes.push_back(axis); });

  ArrayRef<int64_t> inputSpatialDims = dimNums.getInputSpatialDimensions();
  ArrayRef<int64_t> kernelSpatialDims = dimNums.getKernelSpatialDimensions();
  ArrayRef<int64_t> outputSpatialDims = dimNums.getOutputSpatialDimensions();
  std::optional<ArrayRef<bool>> windowReversal = convOp.getWindowReversal();
  int64_t numSpatialDims = inputSpatialDims.size();
  SmallVector<int64_t> paddingValues(2 * numSpatialDims, 0);
  if (auto paddingAttr = convOp.getPadding()) {
    llvm::copy(paddingAttr->getValues<int64_t>(), paddingValues.begin());
  }

  SmallVector<ShardedConvSpatialDimInfo> shardedSpatialDims;
  llvm::SmallDenseSet<AxisRefAttr> manualAxes;
  for (auto [i, dims] : llvm::enumerate(llvm::zip_equal(
           inputSpatialDims, kernelSpatialDims, outputSpatialDims))) {
    auto [lhsDim, rhsDim, outDim] = dims;
    DimensionShardingAttr lhsDimSharding =
        lhsSharding.getDimShardings()[lhsDim];
    DimensionShardingAttr rhsDimSharding =
        rhsSharding.getDimShardings()[rhsDim];
    DimensionShardingAttr outDimSharding =
        outSharding.getDimShardings()[outDim];
    int64_t lhsShardCount = lhsDimSharding.getShardedSize(mesh);
    int64_t rhsShardCount = rhsDimSharding.getShardedSize(mesh);
    int64_t outShardCount = outDimSharding.getShardedSize(mesh);
    if (lhsShardCount == 1 && rhsShardCount == 1 && outShardCount == 1) {
      continue;
    }
    if (rhsShardCount != 1 || lhsShardCount <= 1 ||
        lhsDimSharding.getAxes() != outDimSharding.getAxes()) {
      return failure();
    }
    for (AxisRefAttr axis : lhsDimSharding.getAxes()) {
      if (axis.getSubAxisInfo() ||
          llvm::any_of(rhsAxes, [&](AxisRefAttr rhsAxis) {
            return axis.overlaps(rhsAxis);
          })) {
        return failure();
      }
    }
    int64_t spatialIdx = static_cast<int64_t>(i);
    if ((windowReversal && (*windowReversal)[spatialIdx]) ||
        getDimProperty(convOp.getLhsDilation(), spatialIdx, 1) != 1) {
      return failure();
    }
    int64_t stride = getDimProperty(convOp.getWindowStrides(), spatialIdx, 1);
    int64_t rhsDilation =
        getDimProperty(convOp.getRhsDilation(), spatialIdx, 1);
    int64_t windowSize = rhsType.getDimSize(rhsDim);
    int64_t effectiveWindowSize =
        getDilatedDimSize(windowSize, rhsDilation - 1);
    int64_t padLow = paddingValues[2 * spatialIdx];
    int64_t padHigh = paddingValues[2 * spatialIdx + 1];
    if (padLow < 0 || padHigh < 0) {
      return failure();
    }
    int64_t sIn = lhsType.getDimSize(lhsDim) / lhsShardCount;
    int64_t sOut = outType.getDimSize(outDim) / outShardCount;
    int64_t sFootprint = (sOut - 1) * stride + effectiveWindowSize;
    bool needsComm =
        padLow > 0 || padHigh > 0 || sFootprint != sIn || stride != 1;
    // Only apply the optimization when all sharded spatial dims require
    // communication, assuming typical convolutions have spatial dims that are
    // either all communication-free or all require communication.
    if (!needsComm) {
      return failure();
    }
    for (AxisRefAttr axis : lhsDimSharding.getAxes()) {
      manualAxes.insert(axis);
    }
    shardedSpatialDims.push_back({spatialIdx, lhsDim, outDim, padLow, padHigh,
                                  stride, sOut, sFootprint});
  }

  if (shardedSpatialDims.empty()) {
    return failure();
  }

  TensorShardingAttr localLhsSharding =
      removeAxesFromSharding(lhsSharding, manualAxes, mesh);
  TensorShardingAttr localOutSharding =
      removeAxesFromSharding(outSharding, manualAxes, mesh);
  // If replicating the spatial dimensions matches both the input of a
  // single-use LHS reshard and a single-use result reshard, fall back to
  // replication so CanonicalizerPass(kReshardLabel) folds both reshards.
  auto lhsReshard = lhs.getDefiningOp<ReshardOp>();
  auto userReshard = convOp->hasOneUse()
                         ? dyn_cast<ReshardOp>(*convOp->user_begin())
                         : nullptr;
  if (lhsReshard && lhsReshard->hasOneUse() && userReshard &&
      getSharding(lhsReshard.getInput()) == localLhsSharding &&
      userReshard.getSharding() == localOutSharding) {
    return failure();
  }

  IRRewriter& rewriter = state.rewriter;
  Location loc = convOp.getLoc();
  rewriter.setInsertionPoint(convOp);
  SmallVector<AxisRefListAttr> gatheringAxesPerDim(
      lhsType.getRank(), AxisRefListAttr::get(rewriter.getContext(), {}));
  for (const ShardedConvSpatialDimInfo& d : shardedSpatialDims) {
    gatheringAxesPerDim[d.lhsDim] =
        AxisRefListAttr::get(rewriter.getContext(),
                             lhsSharding.getDimShardings()[d.lhsDim].getAxes());
  }
  Value gatheredLhs = sdy::AllGatherOp::create(
      rewriter, loc, lhs, gatheringAxesPerDim, localLhsSharding);

  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, manualAxes);
  auto manualComp = ManualComputationOp::create(
      rewriter, loc, TypeRange{outType}, ValueRange{gatheredLhs, rhs},
      TensorShardingPerValueAttr::get(rewriter.getContext(),
                                      {localLhsSharding, rhsSharding}),
      TensorShardingPerValueAttr::get(rewriter.getContext(), {outSharding}),
      manualAxesAttrs);

  Region& body = manualComp.getBody();
  body.emplaceBlock();
  Value blockLhs = body.addArgument(lhsType, loc);
  Value blockRhs = body.addArgument(rhsType, loc);

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&body.front());

  int64_t rank = lhsType.getRank();
  SmallVector<int64_t> edgePaddingLow(rank, 0);
  SmallVector<int64_t> edgePaddingHigh(rank, 0);
  SmallVector<int64_t> interiorPadding(rank, 0);
  SmallVector<int64_t> paddedLhsShape(lhsType.getShape());
  bool hasSpatialPadding = false;
  for (const ShardedConvSpatialDimInfo& d : shardedSpatialDims) {
    edgePaddingLow[d.lhsDim] = d.padLow;
    edgePaddingHigh[d.lhsDim] = d.padHigh;
    paddedLhsShape[d.lhsDim] += d.padLow + d.padHigh;
    if (d.padLow > 0 || d.padHigh > 0) {
      hasSpatialPadding = true;
    }
  }

  Value paddedLhs = blockLhs;
  if (hasSpatialPadding) {
    Value zeroPad =
        createZeroScalarConstant(loc, lhsType.getElementType(), rewriter);
    auto paddedLhsType =
        RankedTensorType::get(paddedLhsShape, lhsType.getElementType());
    paddedLhs = stablehlo::PadOp::create(
        rewriter, loc, paddedLhsType, blockLhs, zeroPad,
        rewriter.getDenseI64ArrayAttr(edgePaddingLow),
        rewriter.getDenseI64ArrayAttr(edgePaddingHigh),
        rewriter.getDenseI64ArrayAttr(interiorPadding));
    setSharding(paddedLhs, localLhsSharding);
  }

  Value partitionId = createDeviceId(loc, state);
  int64_t totalDevices = mesh.getTotalSize();
  bool useI64 = requires64BitIndex(paddedLhs.getType());
  Type indexElemTy = getIndexOrOffsetType(rewriter, useI64);
  Value zeroIdx =
      createZeroConstant(loc, RankedTensorType::get({}, indexElemTy), rewriter);
  SmallVector<Value> startIndices(rank, zeroIdx);
  SmallVector<int64_t> sliceSizes(paddedLhsShape);
  for (const ShardedConvSpatialDimInfo& d : shardedSpatialDims) {
    int64_t step = d.sOut * d.stride;
    SmallVector<int64_t> offsetsTable = llvm::map_to_vector(
        llvm::seq<int64_t>(0, totalDevices), [&](int64_t devId) {
          return getShardIndex(devId, mesh,
                               lhsSharding.getDimShardings()[d.lhsDim]) *
                 step;
        });
    Value offsetsConst =
        create1DOffsetsConstant(loc, rewriter, offsetsTable, useI64);
    auto sliceOp = stablehlo::DynamicSliceOp::create(
        rewriter, loc, RankedTensorType::get({1}, indexElemTy), offsetsConst,
        partitionId, rewriter.getDenseI64ArrayAttr({1}));
    startIndices[d.lhsDim] = stablehlo::ReshapeOp::create(
        rewriter, loc, RankedTensorType::get({}, indexElemTy), sliceOp);
    sliceSizes[d.lhsDim] = d.sFootprint;
  }

  auto slicedLhsType =
      RankedTensorType::get(sliceSizes, lhsType.getElementType());
  Value slicedLhs = stablehlo::DynamicSliceOp::create(
      rewriter, loc, slicedLhsType, paddedLhs, startIndices,
      rewriter.getDenseI64ArrayAttr(sliceSizes));
  setSharding(slicedLhs, localLhsSharding);

  for (const ShardedConvSpatialDimInfo& d : shardedSpatialDims) {
    paddingValues[2 * d.spatialIdx] = 0;
    paddingValues[2 * d.spatialIdx + 1] = 0;
  }
  auto newPaddingAttr = DenseIntElementsAttr::get(
      RankedTensorType::get({numSpatialDims, 2}, rewriter.getI64Type()),
      paddingValues);

  SmallVector<int64_t> localOutShape(outType.getShape());
  for (const ShardedConvSpatialDimInfo& d : shardedSpatialDims) {
    localOutShape[d.outDim] = d.sOut;
  }
  auto localOutType =
      RankedTensorType::get(localOutShape, outType.getElementType());

  auto localConv = stablehlo::ConvolutionOp::create(
      rewriter, loc, localOutType, slicedLhs, blockRhs,
      convOp.getWindowStridesAttr(), newPaddingAttr,
      convOp.getLhsDilationAttr(), convOp.getRhsDilationAttr(),
      convOp.getWindowReversalAttr(), dimNums, convOp.getFeatureGroupCount(),
      convOp.getBatchGroupCount(), convOp.getPrecisionConfigAttr());
  setSharding(localConv.getResult(), localOutSharding);

  ReturnOp::create(rewriter, loc, localConv.getResult());
  rewriter.replaceOp(convOp, manualComp.getResult(0));
  return success();
}

struct ConvolutionDataExchangeInfo : public WindowDataExchangeInfo {
  SmallVector<int64_t> paddedOutputShape;
};

// Computes the HALO data exchange info and local window parameters for a
// sharded stablehlo.convolution operation, or returns std::nullopt if the
// convolution cannot be lowered using spatial HALO exchange (or has no sharded
// spatial dimensions).
std::optional<ConvolutionDataExchangeInfo> getConvolutionDataExchangeInfo(
    stablehlo::ConvolutionOp convolutionOp, TensorShardingAttr sharding,
    TensorShardingAttr filterSharding, TensorShardingAttr outSharding,
    MeshAttr mesh, RankedTensorType inputType) {
  ConvolutionDataExchangeInfo convInfo;
  DataExchangeInfo& info = convInfo.info;
  info.divisibleInputShape = llvm::to_vector(inputType.getShape());

  RankedTensorType resultTy = convolutionOp.getType();
  convInfo.paddedOutputShape = llvm::to_vector(resultTy.getShape());
  convInfo.inferredOutDims = llvm::to_vector(resultTy.getShape());
  auto dimNums = convolutionOp.getDimensionNumbers();
  auto inputSpatialDims = dimNums.getInputSpatialDimensions();
  auto kernelSpatialDims = dimNums.getKernelSpatialDimensions();
  auto outputSpatialDims = dimNums.getOutputSpatialDimensions();

  convInfo.localPadding.assign(inputSpatialDims.size() * 2, 0);
  if (auto paddingAttr = convolutionOp.getPadding()) {
    llvm::copy(paddingAttr->getValues<int64_t>(),
               convInfo.localPadding.begin());
  }
  convInfo.effectivePadLows.assign(inputType.getRank(), 0);
  for (auto [i, dim] : llvm::enumerate(inputSpatialDims)) {
    convInfo.effectivePadLows[dim] = convInfo.localPadding[2 * i];
  }

  SDY_CHECK(outSharding);

  // Map each LHS spatial dimension to its spatial index, and verify that the
  // RHS kernel spatial dimension is unsharded and the LHS and output spatial
  // dimensions are sharded on the exact same axes.
  SmallVector<int64_t> lhsDimToSpatialIdx(inputType.getRank(), -1);
  for (auto [i, lhsDim] : llvm::enumerate(inputSpatialDims)) {
    int64_t outDim = outputSpatialDims[i];
    int64_t rhsDim = kernelSpatialDims[i];
    if ((filterSharding &&
         !filterSharding.getDimShardings()[rhsDim].emptyAxes()) ||
        sharding.getDimShardings()[lhsDim].getAxes() !=
            outSharding.getDimShardings()[outDim].getAxes()) {
      return std::nullopt;
    }
    lhsDimToSpatialIdx[lhsDim] = i;
  }

  // Process each sharded LHS dimension. Non-spatial sharded dimensions stay
  // outside manualAxes (handled by ConvertGlobalToLocalPass) and must be evenly
  // divisible by their shard count. Sharded spatial dimensions are added to
  // manualAxes and analyzed for window HALO exchange.
  SmallVector<bool> needsExchangeInManual;
  for (int64_t dim = 0; dim < inputType.getRank(); ++dim) {
    int64_t shardCount = sharding.getDimShardings()[dim].getShardedSize(mesh);
    if (shardCount <= 1) {
      continue;
    }
    int64_t i = lhsDimToSpatialIdx[dim];
    if (i == -1) {
      // Sharded non-spatial dimension: handled outside manual_computation.
      // Because sdy-pad-for-divisibility does not pad operations inside
      // sdy.manual_computation, any non-spatial sharded dimension must already
      // be evenly divisible by its shard count.
      if (inputType.getDimSize(dim) % shardCount != 0) {
        return std::nullopt;
      }
      info.dimExchanges.push_back(DimExchangeInfo{});
      needsExchangeInManual.push_back(false);
      continue;
    }

    auto context = prepareShardedDimForExchange(
        dim, sharding.getDimShardings()[dim], mesh, info);
    SDY_CHECK(context.has_value());

    int64_t outDim = outputSpatialDims[i];
    int64_t rhsDim = kernelSpatialDims[i];
    int64_t rwSize = resultTy.getDimSize(outDim);
    convInfo.paddedOutputShape[outDim] =
        getPaddedDimSize(rwSize, context->shardCount);
    WindowDimExchangeInfo winDimInfo = getWindowDimExchangeInfo(
        context->shardCount, context->sIn, inputType.getDimSize(dim), rwSize,
        convolutionOp.getRhs().getType().getDimSize(rhsDim),
        getDimProperty(convolutionOp.getWindowStrides(), i),
        getDimProperty(convolutionOp.getRhsDilation(), i),
        getDimProperty(convolutionOp.getLhsDilation(), i),
        convInfo.effectivePadLows[dim]);
    if (winDimInfo.dimInfo.sFootprint == 0 && winDimInfo.dimInfo.needsComm) {
      return std::nullopt;
    }
    applyWindowDimExchangeInfo(winDimInfo, i, dim, outDim, convInfo);
    // If LHS is produced by a single-use ReshardOp from a non-replicated
    // sharding that does not shard this spatial dimension on the same axes,
    // skip HALO exchange so CanonicalizeReshardPass can fold the ReshardOp
    // with the replication reshard rather than executing both an all-to-all
    // and HALO collective-permutes.
    if (winDimInfo.dimInfo.needsComm) {
      if (auto lhsReshard = convolutionOp.getLhs().getDefiningOp<ReshardOp>()) {
        TensorShardingAttr prevSharding = getSharding(lhsReshard.getInput());
        if (lhsReshard->hasOneUse() && !isFullyReplicated(prevSharding) &&
            prevSharding.getDimShardings()[dim].getAxes() !=
                sharding.getDimShardings()[dim].getAxes()) {
          return std::nullopt;
        }
      }
    }
    needsExchangeInManual.push_back(winDimInfo.needsExchangeInManual);
    info.dimExchanges.push_back(std::move(winDimInfo.dimInfo));
  }

  promoteWindowDimsForManual(info, needsExchangeInManual);

  // Require output non-spatial dimensions (batch and output feature) to be
  // evenly divisible by their shard counts, since sdy-pad-for-divisibility does
  // not pad operations inside sdy.manual_computation.
  for (int64_t outNonSpatialDim : {dimNums.getOutputBatchDimension(),
                                   dimNums.getOutputFeatureDimension()}) {
    int64_t shardCount =
        outSharding.getDimShardings()[outNonSpatialDim].getShardedSize(mesh);
    if (resultTy.getDimSize(outNonSpatialDim) % shardCount != 0) {
      return std::nullopt;
    }
  }

  // For grouped convolutions, verify that non-grouped reduction/batch
  // dimensions are unsharded, the LHS/RHS/output group dimensions are sharded
  // on the exact same axes, and groupCount is evenly divisible by the group
  // sharding size.
  int64_t groupCount = std::max(convolutionOp.getBatchGroupCount(),
                                convolutionOp.getFeatureGroupCount());
  if (groupCount > 1) {
    if ((convolutionOp.getFeatureGroupCount() > 1 && filterSharding &&
         filterSharding
                 .getDimShardings()[dimNums.getKernelInputFeatureDimension()]
                 .getShardedSize(mesh) > 1) ||
        (convolutionOp.getBatchGroupCount() > 1 &&
         outSharding.getDimShardings()[dimNums.getOutputBatchDimension()]
                 .getShardedSize(mesh) > 1)) {
      return std::nullopt;
    }
    int64_t lhsGroupDim = convolutionOp.getBatchGroupCount() > 1
                              ? dimNums.getInputBatchDimension()
                              : dimNums.getInputFeatureDimension();
    int64_t rhsGroupDim = dimNums.getKernelOutputFeatureDimension();
    int64_t outGroupDim = dimNums.getOutputFeatureDimension();
    ArrayRef<AxisRefAttr> lhsGroupAxes =
        sharding.getDimShardings()[lhsGroupDim].getAxes();
    ArrayRef<AxisRefAttr> rhsGroupAxes =
        filterSharding ? filterSharding.getDimShardings()[rhsGroupDim].getAxes()
                       : ArrayRef<AxisRefAttr>();
    ArrayRef<AxisRefAttr> outGroupAxes =
        outSharding.getDimShardings()[outGroupDim].getAxes();
    if (lhsGroupAxes != rhsGroupAxes || lhsGroupAxes != outGroupAxes ||
        groupCount % getTotalAxesSize(lhsGroupAxes, mesh) != 0) {
      return std::nullopt;
    }
  }

  // Verify that the RHS filter sharding does not overlap with any spatial
  // manualAxes and that every sharded filter dimension is evenly divisible by
  // its shard count.
  if (filterSharding) {
    auto overlapsManualAxes = [&](AxisRefAttr axis) {
      return llvm::any_of(info.manualAxes, [&](AxisRefAttr manualAxis) {
        return axis.overlaps(manualAxis);
      });
    };
    RankedTensorType filterType = convolutionOp.getRhs().getType();
    for (auto [dim, dimSharding] :
         llvm::enumerate(filterSharding.getDimShardings())) {
      if (llvm::any_of(dimSharding.getAxes(), overlapsManualAxes) ||
          filterType.getDimSize(dim) % dimSharding.getShardedSize(mesh) != 0) {
        return std::nullopt;
      }
    }
  }

  // Return std::nullopt if no spatial dimensions are sharded.
  if (info.manualAxes.empty()) {
    return std::nullopt;
  }
  return convInfo;
}

// Performs the local convolution operation on the exchanged local operand
// inside the manual computation block, slicing the output to localOutputShape
// when any sharded spatial dimension with lhsDilation > 1 produces more
// elements than sOut.
Value localConvolution(Location loc, stablehlo::ConvolutionOp convolutionOp,
                       Value shiftedOperand, Value localFilter,
                       ArrayRef<int64_t> localOutputShape,
                       ArrayRef<int64_t> baseDilations,
                       TensorShardingAttr inSharding,
                       TensorShardingAttr outSharding, MeshAttr mesh,
                       const ConvolutionDataExchangeInfo& convInfo,
                       ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  const DataExchangeInfo& info = convInfo.info;
  RankedTensorType resultTy = convolutionOp.getType();
  auto dimNums = convolutionOp.getDimensionNumbers();

  auto padType = RankedTensorType::get(
      {static_cast<int64_t>(dimNums.getInputSpatialDimensions().size()), 2},
      rewriter.getI64Type());
  auto localPaddingAttr =
      DenseIntElementsAttr::get(padType, convInfo.localPadding);

  TensorShardingAttr localOutSharding =
      removeAxesFromSharding(outSharding, info.manualAxes, mesh);

  auto localConv = stablehlo::ConvolutionOp::create(
      rewriter, loc, resultTy.clone(convInfo.inferredOutDims), shiftedOperand,
      localFilter, convolutionOp.getWindowStridesAttr(), localPaddingAttr,
      convolutionOp.getLhsDilationAttr(), convolutionOp.getRhsDilationAttr(),
      convolutionOp.getWindowReversalAttr(), dimNums,
      convolutionOp.getFeatureGroupCount(), convolutionOp.getBatchGroupCount(),
      convolutionOp.getPrecisionConfigAttr());
  setSharding(localConv.getResult(), localOutSharding);

  Value convResult = localConv.getResult();
  if (!convInfo.needsSlice) {
    return convResult;
  }

  SmallVector<WindowPostOpSliceTarget> sliceDims;
  for (auto [i, lhsDim] :
       llvm::enumerate(dimNums.getInputSpatialDimensions())) {
    int64_t outDim = dimNums.getOutputSpatialDimensions()[i];
    if (convInfo.inferredOutDims[outDim] <= localOutputShape[outDim]) {
      continue;
    }
    sliceDims.push_back({outDim, inSharding.getDimShardings()[lhsDim],
                         localOutputShape[outDim],
                         getDimProperty(convolutionOp.getWindowStrides(), i),
                         convInfo.effectivePadLows[lhsDim],
                         convInfo.localPadding[2 * i], baseDilations[lhsDim]});
  }

  SmallVector<Value> dynamicSliceOffsets = computeWindowPostOpSliceOffsets(
      loc, resultTy.getRank(), sliceDims, mesh, state);

  return sliceDilatedWindowOutputs(loc, {convResult}, {resultTy},
                                   dynamicSliceOffsets, localOutputShape,
                                   localOutSharding, rewriter)[0];
}

// Returns true if convOp has static shapes for its operands and result, and if
// getZeroAttr supports its LHS element type for padding.
bool hasSupportedConvolutionTypes(stablehlo::ConvolutionOp convOp,
                                  OpBuilder& builder) {
  RankedTensorType lhsType = convOp.getLhs().getType();
  if (!lhsType.hasStaticShape() ||
      !convOp.getRhs().getType().hasStaticShape() ||
      !convOp.getType().hasStaticShape()) {
    return false;
  }
  return getZeroAttr(RankedTensorType::get({}, lhsType.getElementType()),
                     builder) != nullptr;
}

// Implements a sharded convolution operation using HALO exchange for sharded
// spatial dimensions as follows:
//
// 1. Align logical input shard sizes on sharded spatial dimensions via
//    high-side padding.
// 2. Enter an sdy.manual_computation block over manualAxes (the axes sharding
//    the spatial dimensions) and use HALO exchange to assemble each shard's
//    required input spatial footprint of size sFootprint:
//    - Along each sharded spatial dimension, exchange neighbor data with
//      collective_permute and concatenate the left neighbor(s), self shard,
//      and right neighbor(s), sending only the required boundary halos
//      (leftHaloSize / rightHaloSize) for 1-hop exchanges, or neighbor shards
//      (trimmed when possible) for multi-hop exchanges.
//    - When edge padding is needed, pad the concatenated buffer tightly using
//      exact asymmetric low/high padding.
//    - Slice out a local segment of shape sFootprint using a dynamic offset
//      computed on-device via partitionId.
// 3. Execute the local stablehlo.convolution operation inside the manual
//    computation block (slicing the local output to localOutputShape when
//    lhsDilation > 1 produces extra elements). Non-spatial sharded dimensions
//    remain sharded in the local shardings and are partitioned later by
//    ConvertGlobalToLocalPass.
// 4. Trim the final tensor shape to match the expected output shape.
LogicalResult handleConvolutionOp(stablehlo::ConvolutionOp convolutionOp,
                                  ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  SymbolTable& symbolTable = state.symbolTable;

  Value operand = convolutionOp.getLhs();
  Value filter = convolutionOp.getRhs();

  TensorShardingAttr inSharding = getSharding(operand);
  TensorShardingAttr filterSharding = getSharding(filter);
  RankedTensorType origType = convolutionOp.getLhs().getType();
  RankedTensorType filterTy = convolutionOp.getRhs().getType();
  if (isFullyReplicated(inSharding) ||
      !hasSupportedConvolutionTypes(convolutionOp, rewriter)) {
    return failure();
  }

  MeshAttr mesh = inSharding.getMesh(symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return success();
  }

  TensorShardingAttr outSharding =
      getOrCreateSharding(convolutionOp.getResult(), inSharding.getMeshOrRef(),
                          /*closedIfMissing=*/false);

  std::optional<ConvolutionDataExchangeInfo> convInfo =
      getConvolutionDataExchangeInfo(convolutionOp, inSharding, filterSharding,
                                     outSharding, mesh, origType);
  if (!convInfo) {
    return failure();
  }
  const DataExchangeInfo& info = convInfo->info;
  if (!info.needsComm()) {
    return success();
  }
  if (!canUseHalo(info)) {
    return handleConvolutionOpViaAllGather(convolutionOp, state);
  }

  Location loc = convolutionOp.getLoc();
  rewriter.setInsertionPoint(convolutionOp);

  // Pad high-side.
  Type elementType = origType.getElementType();
  Value input = padHighSideToShape(loc, operand, info.divisibleInputShape,
                                   inSharding, rewriter);

  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, info.manualAxes);

  SmallVector<int64_t> localOperandShape;
  localOperandShape.reserve(origType.getRank());
  SmallVector<int64_t> localFilterShape;
  for (int64_t dim = 0; dim < origType.getRank(); ++dim) {
    localOperandShape.push_back(
        getLocalDimSize(inSharding.getDimShardings()[dim],
                        info.divisibleInputShape[dim], mesh, info.manualAxes));
  }
  TensorShardingAttr filterInSharding = filterSharding;
  if (!filterInSharding) {
    filterInSharding = TensorShardingAttr::getFullyReplicated(
        rewriter.getContext(), filterTy.getRank(), inSharding.getMeshOrRef(),
        /*isClosed=*/false);
  }

  localFilterShape.reserve(filterTy.getRank());
  for (int64_t dim = 0; dim < filterTy.getRank(); ++dim) {
    localFilterShape.push_back(
        getLocalDimSize(filterInSharding.getDimShardings()[dim],
                        filterTy.getDimSize(dim), mesh, info.manualAxes));
  }

  Value padConstant = createZeroScalarConstant(loc, elementType, rewriter);

  SmallVector<Value> operands = {input, filter, padConstant};
  SmallVector<TensorShardingAttr> inShardings = {
      inSharding, filterInSharding,
      TensorShardingAttr::getFullyReplicated(rewriter.getContext(), 0,
                                             inSharding.getMeshOrRef(),
                                             /*isClosed=*/false)};

  RankedTensorType resultTy = convolutionOp.getType();
  auto dimNums = convolutionOp.getDimensionNumbers();

  SmallVector<int64_t> windowStrides =
      getSpatialProperties(convolutionOp.getWindowStrides(), origType.getRank(),
                           dimNums.getInputSpatialDimensions());
  auto paddedOutputType = resultTy.clone(convInfo->paddedOutputShape);

  SmallVector<int64_t> localOutputShape;
  for (auto [dim, dimSharding] :
       llvm::enumerate(outSharding.getDimShardings())) {
    localOutputShape.push_back(getLocalDimSize(
        dimSharding, convInfo->paddedOutputShape[dim], mesh, info.manualAxes));
  }

  auto manualComp = ManualComputationOp::create(
      rewriter, loc, {paddedOutputType}, operands,
      TensorShardingPerValueAttr::get(rewriter.getContext(), inShardings),
      TensorShardingPerValueAttr::get(rewriter.getContext(), {outSharding}),
      manualAxesAttrs);

  Region& body = manualComp.getBody();
  body.emplaceBlock();
  Value localOperand = body.addArgument(
      RankedTensorType::get(localOperandShape, elementType), loc);
  Value localFilter = body.addArgument(
      RankedTensorType::get(localFilterShape, filterTy.getElementType()), loc);
  Value localOperandPadValue =
      body.addArgument(RankedTensorType::get({}, elementType), loc);

  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&body.front());

    SmallVector<int64_t> baseDilations =
        getSpatialProperties(convolutionOp.getLhsDilation(), origType.getRank(),
                             dimNums.getInputSpatialDimensions());

    Value shiftedOperand = exchangeDataWithDynamicOffset(
        loc, localOperand, localOperandPadValue, inSharding, mesh,
        info.manualAxes, info.dimExchanges, convInfo->effectivePadLows,
        windowStrides, baseDilations, /*dilatedHaloBuffer=*/false, state);

    Value convResult = localConvolution(
        loc, convolutionOp, shiftedOperand, localFilter, localOutputShape,
        baseDilations, inSharding, outSharding, mesh, *convInfo, state);

    ReturnOp::create(rewriter, loc, convResult);
  }

  Value result = sliceHighSideToType(loc, manualComp.getResult(0), resultTy,
                                     outSharding, rewriter);

  rewriter.replaceOp(convolutionOp, result);
  return success();
}

// -----------------------------------------------------------------------------
// stablehlo.pad
// -----------------------------------------------------------------------------

// Returns a DataExchangeInfo to represent the needed data exchange for the
// given pad op.
DataExchangeInfo getPadDataExchangeInfo(stablehlo::PadOp padOp,
                                        TensorShardingAttr sharding,
                                        MeshAttr mesh,
                                        RankedTensorType inputType) {
  DataExchangeInfo info = buildDataExchangeInfo(
      sharding, mesh, inputType,
      [&](int64_t dim, int64_t sIn, int64_t shardCount) {
        int64_t sOut =
            llvm::divideCeil(padOp.getType().getDimSize(dim), shardCount);
        int64_t pLow = padOp.getEdgePaddingLow()[dim];
        int64_t baseDilation = padOp.getInteriorPadding()[dim] + 1;
        DimExchangeInfo dimInfo = getDimExchangeInfo(
            shardCount, sIn, sOut, /*sFootprint=*/sOut, pLow,
            /*stride=*/1, baseDilation, inputType.getDimSize(dim));
        dimInfo.needsComm =
            !isCommunicationFreePadDim(dim, padOp, sharding, mesh);
        return dimInfo;
      });
  if (info.needsComm()) {
    int64_t dimExchangeIdx = 0;
    for (auto [dim, dimSharding] :
         llvm::enumerate(sharding.getDimShardings())) {
      int64_t shardCount = dimSharding.getShardedSize(mesh);
      if (shardCount <= 1) {
        continue;
      }
      DimExchangeInfo& dimInfo = info.dimExchanges[dimExchangeIdx++];
      int64_t sIn = info.divisibleInputShape[dim] / shardCount;
      int64_t pLow = padOp.getEdgePaddingLow()[dim];
      int64_t interior = padOp.getInteriorPadding()[dim];
      if (sIn != dimInfo.sOut || pLow != 0 || interior != 0) {
        dimInfo.needsComm = true;
      }
    }
  }
  return info;
}

// Implements the non-trivial padding operation on replicated dimensions.
Value handleReplicatedPadDims(
    Location loc, Value exchangedLocal, Value localPaddingValue,
    RankedTensorType paddedGlobalType, TensorShardingAttr sharding,
    MeshAttr mesh, const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
    ArrayRef<int64_t> edgePaddingLow, ArrayRef<int64_t> edgePaddingHigh,
    ArrayRef<int64_t> interiorPadding, ResolutionState& state) {
  auto exchangedLocalType = cast<RankedTensorType>(exchangedLocal.getType());
  int64_t rank = exchangedLocalType.getRank();
  TensorShardingAttr localSharding =
      removeAxesFromSharding(sharding, manualAxes, mesh);

  SmallVector<int64_t> localResultShape(rank, 0), localLow(rank, 0),
      localHigh(rank, 0), localInterior(rank, 0);
  bool needsLocalPad = false;
  for (int64_t i = 0; i < rank; ++i) {
    int64_t sOutLocal =
        getLocalDimSize(sharding.getDimShardings()[i],
                        paddedGlobalType.getDimSize(i), mesh, manualAxes);
    localResultShape[i] = sOutLocal;

    if (sharding.getDimShardings()[i].getShardedSize(mesh) > 1) {
      continue;
    }

    int64_t low = edgePaddingLow[i];
    int64_t interior = interiorPadding[i];
    int64_t high = edgePaddingHigh[i];
    localLow[i] = low;
    localInterior[i] = interior;
    localHigh[i] = high;
    int64_t sInLocal = exchangedLocalType.getShape()[i];
    int64_t expandedInputSize =
        getDilatedDimSize(sInLocal, interior) + low + high;
    SDY_CHECK(expandedInputSize == sOutLocal);
    if (low != 0 || high != 0 || interior != 0) {
      needsLocalPad = true;
    }
  }

  if (!needsLocalPad) {
    return exchangedLocal;
  }

  auto localResultType = RankedTensorType::get(
      localResultShape, paddedGlobalType.getElementType());
  exchangedLocal = stablehlo::PadOp::create(
      state.rewriter, loc, localResultType, exchangedLocal, localPaddingValue,
      state.rewriter.getDenseI64ArrayAttr(localLow),
      state.rewriter.getDenseI64ArrayAttr(localHigh),
      state.rewriter.getDenseI64ArrayAttr(localInterior));
  setSharding(exchangedLocal, localSharding);
  return exchangedLocal;
}

// Implements a sharded pad operation using HALO exchange for non-uniform
// dimensions as follows:
//
// 1. Align logical input shard sizes via high-side padding.
// 2. Use HALO exchange to implement sharded padding dimensions:
//    - Concatenate the left neighbor shard, self shard, and right neighbor
//      shard along the sharded dimension.
//    - Pad the concatenated buffer by sOut.
//    - Slice out a local segment of shape sOut using the dynamic offset:
//        offset = max(partitionId * diffSize + baseOffset, 0)
//        where diffSize = sOut - sIn,
//              baseOffset = -padLow + sIn + sOut.
// 3. Implement replicated padding dimensions.
// 4. Trim final tensor shape to match expected output shape.
FailureOr<Value> resolvePadOp(stablehlo::PadOp padOp, ResolutionState& state) {
  Value origInput = padOp.getOperand();
  TensorShardingAttr inSharding = getSharding(origInput);
  auto origInputType = mlir::dyn_cast<RankedTensorType>(origInput.getType());
  if (isFullyReplicated(inSharding) || !origInputType) {
    return padOp.getResult();
  }

  SymbolTable& symbolTable = state.symbolTable;
  MeshAttr mesh = inSharding.getMesh(symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return padOp.getResult();
  }

  DataExchangeInfo info =
      getPadDataExchangeInfo(padOp, inSharding, mesh, origInputType);
  if (info.manualAxes.empty() || !info.needsComm()) {
    return padOp.getResult();
  }
  if (!canUseHalo(info) ||
      !canShardingCoexistWithManualAxes(
          inSharding, getManualAxesAttrs(mesh, info.manualAxes))) {
    return failure();
  }

  Location loc = padOp.getLoc();
  IRRewriter& rewriter = state.rewriter;
  rewriter.setInsertionPoint(padOp);
  // Align logical shard sizes via high-side padding (Comm-free).
  Value divisibleInput =
      padHighSideToShape(loc, origInput, info.divisibleInputShape, inSharding,
                         rewriter, padOp.getPaddingValue());

  SmallVector<int64_t> baseDilations = llvm::map_to_vector(
      padOp.getInteriorPadding(), [](int64_t val) { return val + 1; });

  // Define step 3 as post processing inside haloDataExchange.
  auto postProcess = [&](Value exchangedLocal, Value localPaddingValue,
                         RankedTensorType paddedGlobalResultType,
                         ResolutionState& state) -> Value {
    return handleReplicatedPadDims(
        loc, exchangedLocal, localPaddingValue, paddedGlobalResultType,
        inSharding, mesh, info.manualAxes, padOp.getEdgePaddingLow(),
        padOp.getEdgePaddingHigh(), padOp.getInteriorPadding(), state);
  };

  Value result = haloDataExchange(
      loc, divisibleInput, info.divisibleInputShape, origInputType,
      padOp.getType(), inSharding, inSharding, mesh, info.manualAxes,
      padOp.getPaddingValue(), padOp.getEdgePaddingLow(), info.dimExchanges,
      /*windowStrides=*/{}, baseDilations, postProcess, state);

  // Trim final tensor shape to match expected output shape.
  result =
      sliceHighSideToType(loc, result, padOp.getType(), inSharding, rewriter);

  rewriter.replaceOp(padOp, result);
  return result;
}

LogicalResult handlePadOp(stablehlo::PadOp padOp, ResolutionState& state) {
  return success(succeeded(resolvePadOp(padOp, state)));
}

// -----------------------------------------------------------------------------
// stablehlo.reduce_window
// -----------------------------------------------------------------------------

using ReduceWindowDataExchangeInfo = WindowDataExchangeInfo;

ReduceWindowDataExchangeInfo getReduceWindowDataExchangeInfo(
    stablehlo::ReduceWindowOp rwOp, TensorShardingAttr sharding, MeshAttr mesh,
    RankedTensorType inputType) {
  ReduceWindowDataExchangeInfo rwInfo;
  RankedTensorType resultTy =
      cast<RankedTensorType>(rwOp.getResult(0).getType());
  int64_t rank = inputType.getRank();
  rwInfo.localPadding.assign(rank * 2, 0);
  if (auto paddingAttr = rwOp.getPadding()) {
    llvm::copy(paddingAttr->getValues<int64_t>(), rwInfo.localPadding.begin());
  }
  rwInfo.effectivePadLows.reserve(rank);
  for (int64_t dim = 0; dim < rank; ++dim) {
    rwInfo.effectivePadLows.push_back(rwInfo.localPadding[2 * dim]);
  }
  rwInfo.inferredOutDims = llvm::to_vector(resultTy.getShape());

  SmallVector<bool> needsExchangeInManual;
  rwInfo.info = buildDataExchangeInfo(
      sharding, mesh, inputType,
      [&](int64_t dim, int64_t sIn, int64_t shardCount) {
        WindowDimExchangeInfo winDimInfo = getWindowDimExchangeInfo(
            shardCount, sIn, inputType.getDimSize(dim),
            resultTy.getDimSize(dim), rwOp.getWindowDimensions()[dim],
            getDimProperty(rwOp.getWindowStrides(), dim),
            getDimProperty(rwOp.getWindowDilations(), dim),
            getDimProperty(rwOp.getBaseDilations(), dim),
            rwInfo.effectivePadLows[dim]);
        applyWindowDimExchangeInfo(winDimInfo, /*spatialIdx=*/dim,
                                   /*inDim=*/dim, /*outDim=*/dim, rwInfo);
        needsExchangeInManual.push_back(winDimInfo.needsExchangeInManual);
        return winDimInfo.dimInfo;
      });
  promoteWindowDimsForManual(rwInfo.info, needsExchangeInManual);
  return rwInfo;
}

// Performs local reduce_window operation on the exchanged local segment inside
// the manual computation block:
//
// 1. Create the local stablehlo.reduce_window operation with localPadding and
//    inferredOutDims, cloning the original reduction body.
// 2. If any sharded dimension with baseDilation > 1 has inferredOutDim > sOut
//    (rwInfo.needsSlice), dynamically compute the output slice offset via
//    computeWindowPostOpSliceOffsets from partitionId and dynamic-slice the
//    output of the local reduce_window operation to sOut.
SmallVector<Value> localReduceWindow(
    Location loc, stablehlo::ReduceWindowOp rwOp, ValueRange exchangedLocals,
    ValueRange localPaddingValues, ArrayRef<RankedTensorType> resultTypes,
    TensorShardingAttr inSharding, MeshAttr mesh,
    const ReduceWindowDataExchangeInfo& rwInfo, ResolutionState& state) {
  const DataExchangeInfo& info = rwInfo.info;
  RankedTensorType resultType = resultTypes[0];
  int64_t rank = resultType.getRank();

  SmallVector<Type> localResultTypes;
  localResultTypes.reserve(resultTypes.size());
  for (RankedTensorType resTy : resultTypes) {
    localResultTypes.push_back(resTy.clone(rwInfo.inferredOutDims));
  }

  IRRewriter& rewriter = state.rewriter;
  auto padType = RankedTensorType::get({rank, 2}, rewriter.getI64Type());
  auto localPaddingAttr =
      DenseIntElementsAttr::get(padType, rwInfo.localPadding);

  TensorShardingAttr localSharding =
      removeAxesFromSharding(inSharding, info.manualAxes, mesh);

  auto newRwOp = stablehlo::ReduceWindowOp::create(
      rewriter, loc, localResultTypes, exchangedLocals, localPaddingValues,
      rwOp.getWindowDimensionsAttr(), rwOp.getWindowStridesAttr(),
      rwOp.getBaseDilationsAttr(), rwOp.getWindowDilationsAttr(),
      localPaddingAttr);

  rewriter.cloneRegionBefore(rwOp.getBody(), newRwOp.getBody(),
                             newRwOp.getBody().end());
  for (Value res : newRwOp.getResults()) {
    setSharding(res, localSharding);
  }

  ValueRange sliceResults = newRwOp.getResults();
  if (!rwInfo.needsSlice) {
    return llvm::to_vector(sliceResults);
  }

  SmallVector<int64_t> sliceSizes(rank, 0);
  SmallVector<WindowPostOpSliceTarget> sliceDims;
  int64_t dimExchangeIdx = -1;
  for (int64_t i = 0; i < rank; ++i) {
    DimensionShardingAttr dimSharding = inSharding.getDimShardings()[i];
    int64_t shardCount = dimSharding.getShardedSize(mesh);
    if (shardCount <= 1) {
      sliceSizes[i] = resultType.getDimSize(i);
      continue;
    }
    dimExchangeIdx++;

    int64_t sOut = info.dimExchanges[dimExchangeIdx].sOut;
    sliceSizes[i] = sOut;
    if (rwInfo.inferredOutDims[i] <= sOut) {
      continue;
    }

    int64_t baseDilation = getDimProperty(rwOp.getBaseDilations(), i);
    sliceDims.push_back(
        {i, dimSharding, sOut, getDimProperty(rwOp.getWindowStrides(), i),
         rwInfo.effectivePadLows[i], rwInfo.localPadding[2 * i], baseDilation});
  }

  SmallVector<Value> dynamicSliceOffsets =
      computeWindowPostOpSliceOffsets(loc, rank, sliceDims, mesh, state);

  return sliceDilatedWindowOutputs(loc, sliceResults, resultTypes,
                                   dynamicSliceOffsets, sliceSizes,
                                   localSharding, rewriter);
}

// Returns true if rwOp has at least one input and result, all inputs and
// results have static ranked shapes, and each input has the same element type
// as its corresponding init value.
bool hasSupportedReduceWindowTypes(stablehlo::ReduceWindowOp rwOp) {
  if (rwOp.getInputs().empty() || rwOp.getResults().empty()) {
    return false;
  }
  auto hasStaticRankedShape = [](Value v) {
    auto type = dyn_cast<RankedTensorType>(v.getType());
    return type && type.hasStaticShape();
  };
  if (!llvm::all_of(rwOp.getInputs(), hasStaticRankedShape) ||
      !llvm::all_of(rwOp.getResults(), hasStaticRankedShape)) {
    return false;
  }
  return llvm::all_of(
      llvm::zip_equal(rwOp.getInputs(), rwOp.getInitValues()), [](auto pair) {
        auto [input, initValue] = pair;
        auto inType = cast<RankedTensorType>(input.getType());
        auto initType = dyn_cast<RankedTensorType>(initValue.getType());
        return initType && inType.getElementType() == initType.getElementType();
      });
}

// Implements a sharded reduce_window operation using HALO exchange for
// non-uniform dimensions as follows:
//
// 1. Align logical input shard sizes via high-side padding.
// 2. Use HALO exchange to implement sharded window dimensions:
//    - Concatenate the left neighbor shard, self shard, and right neighbor
//      shard along the sharded dimension.
//    - Pad the concatenated buffer by sFootprint.
//    - Slice out a local segment of shape sFootprint using a dynamic offset
//      computed on-device via partitionId.
// 3. Execute the local stablehlo.reduce_window operation inside the manual
//    computation block using the extracted local segment.
// 4. Trim final tensor shape to match expected output shape.
LogicalResult handleReduceWindowOp(stablehlo::ReduceWindowOp rwOp,
                                   ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  SymbolTable& symbolTable = state.symbolTable;

  if (!hasSupportedReduceWindowTypes(rwOp)) {
    return failure();
  }
  Value operand0 = rwOp.getInputs()[0];
  TensorShardingAttr inSharding = getSharding(operand0);
  if (isFullyReplicated(inSharding)) {
    return failure();
  }
  auto origType0 = cast<RankedTensorType>(operand0.getType());
  for (Value input : rwOp.getInputs().drop_front()) {
    if (!inSharding.isEquivalent(getSharding(input))) {
      return failure();
    }
  }
  for (Value result : rwOp.getResults()) {
    if (!inSharding.isEquivalent(getSharding(result))) {
      return failure();
    }
  }

  MeshAttr mesh = inSharding.getMesh(symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return success();
  }

  ReduceWindowDataExchangeInfo rwInfo =
      getReduceWindowDataExchangeInfo(rwOp, inSharding, mesh, origType0);
  const DataExchangeInfo& info = rwInfo.info;
  if (info.manualAxes.empty() || !info.needsComm()) {
    return success();
  }
  if (!canUseHalo(info)) {
    return failure();
  }

  Location loc = rwOp.getLoc();
  rewriter.setInsertionPoint(rwOp);

  SmallVector<Value> paddedInputs;
  paddedInputs.reserve(rwOp.getInputs().size());
  for (auto [operand, initVal] :
       llvm::zip_equal(rwOp.getInputs(), rwOp.getInitValues())) {
    paddedInputs.push_back(padHighSideToShape(
        loc, operand, info.divisibleInputShape, inSharding, rewriter, initVal));
  }

  auto toRankedType = [](Value v) {
    return cast<RankedTensorType>(v.getType());
  };
  SmallVector<RankedTensorType> origInputTypes =
      llvm::map_to_vector(rwOp.getInputs(), toRankedType);
  SmallVector<RankedTensorType> origOutputTypes =
      llvm::map_to_vector(rwOp.getResults(), toRankedType);

  SmallVector<int64_t> windowStrides =
      getDimProperties(rwOp.getWindowStrides(), origType0.getRank());
  auto postProcess = [&](ValueRange exchangedLocals,
                         ValueRange localPaddingValues,
                         ArrayRef<RankedTensorType> resultTypes,
                         ResolutionState& state) -> SmallVector<Value> {
    return localReduceWindow(loc, rwOp, exchangedLocals, localPaddingValues,
                             resultTypes, inSharding, mesh, rwInfo, state);
  };
  SmallVector<int64_t> baseDilations =
      getDimProperties(rwOp.getBaseDilations(), origType0.getRank());
  SmallVector<Value> results = haloDataExchangeVariadic(
      loc, paddedInputs, info.divisibleInputShape, origInputTypes,
      origOutputTypes, inSharding, inSharding, mesh, info.manualAxes,
      rwOp.getInitValues(), rwInfo.effectivePadLows, info.dimExchanges,
      windowStrides, baseDilations, postProcess, state);

  SmallVector<Value> trimmedResults;
  trimmedResults.reserve(results.size());
  for (auto [res, origOutputTy] : llvm::zip_equal(results, origOutputTypes)) {
    trimmedResults.push_back(
        sliceHighSideToType(loc, res, origOutputTy, inSharding, rewriter));
  }

  rewriter.replaceOp(rwOp, trimmedResults);
  return success();
}

// -----------------------------------------------------------------------------
// stablehlo.reshape
// -----------------------------------------------------------------------------

struct ReshapeHaloInfo {
  SmallVector<ReshapeGroupInfo> activeGroups;
};

struct ReshapeShardingAnalysis {
  bool isEquivalent = false;
  bool isCommunicationFree = false;
  llvm::SmallDenseSet<AxisRefAttr> nonDivisibleAxes;
  SmallVector<int64_t> paddedInputShape;
  SmallVector<int64_t> paddedOutputShape;
  SmallVector<ReshapeGroupInfo> reshapeGroups;
  std::optional<ReshapeHaloInfo> haloInfo;

  static ReshapeShardingAnalysis run(stablehlo::ReshapeOp reshapeOp,
                                     TensorShardingAttr inSharding,
                                     TensorShardingAttr outSharding,
                                     MeshAttr mesh,
                                     RankedTensorType origInputType,
                                     RankedTensorType resultType,
                                     bool enableHaloExchange);
};

// Returns ReshapeHaloInfo for the given reshape groups for HALO exchange or
// std::nullopt if HALO exchange cannot be performed.
std::optional<ReshapeHaloInfo> getReshapeHaloInfo(
    ArrayRef<ReshapeGroupInfo> reshapeGroups, RankedTensorType inputType,
    RankedTensorType resultType, ArrayRef<int64_t> paddedInputShape,
    ArrayRef<int64_t> paddedOutputShape) {
  if (reshapeGroups.empty()) {
    return std::nullopt;
  }

  ReshapeHaloInfo info;
  // Gather the ReshapeGroup for HALO exchange, may return early when there is
  // indivisible group that can't be handle by HALO exchange.
  for (const ReshapeGroupInfo& g : reshapeGroups) {
    if (g.isPassthrough()) {
      continue;
    }
    if (!g.hasIndivisibility(paddedInputShape, paddedOutputShape, inputType,
                             resultType)) {
      continue;
    }
    if (g.isNeither()) {
      return std::nullopt;
    }

    // Fall back to replication if an active group with indivisibility contains
    // size-1 dimensions. We can support these cases through removing dimensions
    // 1 from the reshape with indivisibility and then reshape to add them back.
    if (g.numInNontrivialDims != (g.inLastDim - g.inStartDim) ||
        g.numOutNontrivialDims != (g.outLastDim - g.outStartDim)) {
      return std::nullopt;
    }

    int64_t inSize = inputType.getDimSize(g.inStartDim);
    int64_t outSize = resultType.getDimSize(g.outStartDim);
    if (inSize % outSize != 0 && outSize % inSize != 0) {
      return std::nullopt;
    }

    if (g.getInVolume(paddedInputShape) != g.getOutVolume(paddedOutputShape)) {
      return std::nullopt;
    }

    if (!g.isSplit()) {
      return std::nullopt;
    }

    info.activeGroups.push_back(g);
  }

  if (info.activeGroups.empty()) {
    return std::nullopt;
  }

  return info;
}

// Returns a ReshapeShardingAnalysis for the given reshape operation.
//
// The analysis determines if the reshape operation can be handled by
// shardy's HALO exchange mechanism or if it must fall back to replication.
// It also computes the padded output and input shapes and the reshape groups
// for the given reshape operation.
ReshapeShardingAnalysis ReshapeShardingAnalysis::run(
    stablehlo::ReshapeOp reshapeOp, TensorShardingAttr inSharding,
    TensorShardingAttr outSharding, MeshAttr mesh,
    RankedTensorType origInputType, RankedTensorType resultType,
    bool enableHaloExchange) {
  ReshapeShardingAnalysis a;
  a.reshapeGroups = buildReshapeGroupInfos(origInputType, resultType);
  a.isEquivalent = isShardingEquivalentAcrossReshapes(
      inSharding, origInputType, outSharding, resultType, reshapeOp,
      /*allowNonDivisible=*/true);
  if (!a.isEquivalent) {
    return a;
  }

  a.isCommunicationFree =
      isCommunicationFreeReshape(reshapeOp, inSharding, outSharding, mesh,
                                 origInputType, resultType, a.reshapeGroups);
  if (a.isCommunicationFree) {
    return a;
  }

  a.paddedOutputShape = llvm::to_vector(resultType.getShape());
  a.paddedInputShape = llvm::to_vector(origInputType.getShape());

  // Inspect each ReshapeGroup to see HALO can handle it. If there is any group
  // that cannot be handled with HALO, we fall back to replication for the
  // entire reshape operation.
  for (ReshapeGroupInfo& g : a.reshapeGroups) {
    bool groupHasIndivisibility = false;

    auto processDims = [&](int64_t startDim, int64_t lastDim,
                           TensorShardingAttr sharding, RankedTensorType type,
                           SmallVectorImpl<int64_t>& paddedShape) {
      for (int64_t d = startDim; d < lastDim; ++d) {
        DimensionShardingAttr dimSharding = sharding.getDimShardings()[d];
        int64_t sc = dimSharding.getShardedSize(mesh);
        if (sc > 1 && type.getDimSize(d) % sc != 0) {
          groupHasIndivisibility = true;
          paddedShape[d] = getPaddedDimSize(type.getDimSize(d), sc);
        }
      }
    };

    processDims(g.inStartDim, g.inLastDim, inSharding, origInputType,
                a.paddedInputShape);
    processDims(g.outStartDim, g.outLastDim, outSharding, resultType,
                a.paddedOutputShape);

    if (groupHasIndivisibility) {
      for (int64_t d = g.inStartDim; d < g.inLastDim; ++d) {
        for (AxisRefAttr axis : inSharding.getDimShardings()[d].getAxes()) {
          a.nonDivisibleAxes.insert(axis);
        }
      }
    }
  }

  if (a.nonDivisibleAxes.empty() || !enableHaloExchange) {
    return a;
  }

  a.haloInfo = getReshapeHaloInfo(a.reshapeGroups, origInputType, resultType,
                                  a.paddedInputShape, a.paddedOutputShape);
  return a;
}

DimExchangeInfo getDimExchangeInfoForReshapeGroup(
    stablehlo::ReshapeOp reshapeOp, TensorShardingAttr inSharding,
    TensorShardingAttr outSharding, MeshAttr mesh,
    const ReshapeGroupInfo& groupInfo, int64_t activeDim, int64_t shardCount,
    ArrayRef<int64_t> divisibleInputShape) {
  auto origInputType = reshapeOp.getOperand().getType();
  auto resultType = reshapeOp.getResult().getType();

  int64_t sOut = divisibleInputShape[activeDim] / shardCount;
  ReshapeDimExchangeInfo reshapeInfo;
  SDY_CHECK_EQ(groupInfo.inLastDim - groupInfo.inStartDim, 1);
  auto groupOutDims = llvm::to_vector(
      llvm::seq<int64_t>(groupInfo.outStartDim, groupInfo.outLastDim));
  SmallVector<AxisRefAttr> combinedAxes;
  for (int64_t outDim : groupOutDims) {
    llvm::append_range(combinedAxes,
                       outSharding.getDimShardings()[outDim].getAxes());
  }
  reshapeInfo.targetDimSharding =
      DimensionShardingAttr::get(reshapeOp.getContext(), combinedAxes, {});

  // Pre-calculate row-major strides of the output dimensions in groupOutDims.
  SmallVector<int64_t> groupOutStrides(groupOutDims.size(), 1);
  int64_t stride = 1;
  for (int64_t idx = static_cast<int64_t>(groupOutDims.size()) - 1; idx >= 0;
       --idx) {
    groupOutStrides[idx] = stride;
    stride *= resultType.getDimSize(groupOutDims[idx]);
  }

  // The linear start offset for each source device.
  SmallVector<int64_t> deviceStart(shardCount, 0);
  // The valid elements count for each source device.
  SmallVector<int64_t> deviceCount(shardCount, 0);
  int64_t dimSize = origInputType.getDimSize(activeDim);
  int64_t tileSize = llvm::divideCeil(dimSize, shardCount);
  for (int64_t s = 0; s < shardCount; ++s) {
    deviceStart[s] = s * tileSize;
    deviceCount[s] =
        std::max<int64_t>(0, std::min(tileSize, dimSize - s * tileSize));
  }

  DimExchangeInfo dimInfo;
  dimInfo.sFootprint = sOut;
  dimInfo.sOut = sOut;
  bool dimNeedsComm = false;

  // For each target shard compute ShardExchangeInfo.
  for (int64_t t = 0; t < shardCount; ++t) {
    int64_t sourceId = -1;
    int64_t localOffset = 0;
    int64_t lastSourceId = -1;

    int64_t targetStart = getLinearDataStartOffsetForShardIdx(
        t, groupOutDims, groupOutStrides, outSharding, resultType, mesh);
    int64_t targetLimit = targetStart + sOut - 1;

    for (int64_t s = 0; s < shardCount; ++s) {
      if (deviceCount[s] > 0) {
        if (targetStart >= deviceStart[s] &&
            targetStart < deviceStart[s] + deviceCount[s]) {
          sourceId = s;
          localOffset = targetStart - deviceStart[s];
        }
        if (targetLimit >= deviceStart[s] &&
            targetLimit < deviceStart[s] + deviceCount[s]) {
          lastSourceId = s;
        }
      }
    }

    if ((sourceId != -1 && sourceId != t) ||
        (lastSourceId != -1 && lastSourceId != t)) {
      dimNeedsComm = true;
    }
    if (sourceId != -1 && sourceId < t) {
      dimInfo.leftHops = std::max(dimInfo.leftHops, t - sourceId);
    }
    if (lastSourceId != -1 && lastSourceId > t) {
      dimInfo.rightHops = std::max(dimInfo.rightHops, lastSourceId - t);
    }
    dimInfo.shardExchanges.push_back({sourceId, localOffset});
  }

  dimInfo.needsComm = dimNeedsComm;
  // Only support a hops for reshape.
  if (dimInfo.leftHops > 1 || dimInfo.rightHops > 1) {
    dimInfo.canUseHalo = false;
  }
  dimInfo.reshapeInfo = reshapeInfo;
  return dimInfo;
}

// Computes DataExchangeInfo for a reshape operation.
DataExchangeInfo getReshapeDataExchangeInfo(
    stablehlo::ReshapeOp reshapeOp, TensorShardingAttr inSharding,
    TensorShardingAttr outSharding, MeshAttr mesh,
    ArrayRef<int64_t> divisibleInputShape, const ReshapeHaloInfo& haloInfo,
    const llvm::SmallDenseSet<AxisRefAttr>& nonDivisibleAxes) {
  DataExchangeInfo info;
  info.manualAxes = nonDivisibleAxes;
  auto origInputType = reshapeOp.getOperand().getType();
  int64_t activeRank = origInputType.getRank();
  TensorShardingAttr activeSharding = inSharding;

  const auto* activeGroupIt = haloInfo.activeGroups.begin();
  for (int64_t i = 0; i < activeRank; ++i) {
    int64_t sc = activeSharding.getDimShardings()[i].getShardedSize(mesh);
    if (sc <= 1) {
      continue;
    }

    if (activeGroupIt != haloInfo.activeGroups.end() &&
        activeGroupIt->getInIndivisibleDim() == i) {
      const ReshapeGroupInfo& groupInfo = *activeGroupIt++;
      DimExchangeInfo dimInfo = getDimExchangeInfoForReshapeGroup(
          reshapeOp, inSharding, outSharding, mesh, groupInfo, i, sc,
          divisibleInputShape);
      info.dimExchanges.push_back(dimInfo);
    } else {
      int64_t sLocal = divisibleInputShape[i] / sc;
      DimExchangeInfo noCommInfo;
      noCommInfo.sOut = sLocal;
      noCommInfo.sFootprint = sLocal;
      info.dimExchanges.push_back(noCommInfo);
    }
  }
  info.divisibleInputShape = llvm::to_vector(divisibleInputShape);
  return info;
}

// Resolves non-divisible dimensions across a stablehlo.reshape by falling back
// to replication for non-passthrough dimensions.
LogicalResult handleReshapeOpReplicate(stablehlo::ReshapeOp reshapeOp,
                                       TensorShardingAttr inSharding,
                                       TensorShardingAttr outSharding,
                                       RankedTensorType resultType,
                                       ArrayRef<ReshapeGroupInfo> reshapeGroups,
                                       ResolutionState& state) {
  Value operand = reshapeOp.getOperand();
  IRRewriter& rewriter = state.rewriter;
  rewriter.setInsertionPoint(reshapeOp);

  auto origInputType = mlir::cast<RankedTensorType>(operand.getType());
  MeshAttr mesh = inSharding.getMesh(state.symbolTable);

  // Find the sharding axes to replicate: any group whose input/output
  // shardings are not communication-free (exact) across the reshape.
  SmallVector<AxisRefAttr> toRemoveAxisRefs;
  for (const ReshapeGroupInfo& g : reshapeGroups) {
    if (!isReshapeGroupEquivalent(g, inSharding, origInputType, outSharding,
                                  resultType, mesh,
                                  /*allowNonDivisible=*/false)) {
      SmallVector<AxisRefAttr> groupAxes =
          g.getAllAxisRefs(inSharding, outSharding);
      toRemoveAxisRefs.append(groupAxes.begin(), groupAxes.end());
    }
  }

  Location loc = reshapeOp.getLoc();
  TensorShardingAttr newInSharding =
      removeAxisRefsFromSharding(inSharding, toRemoveAxisRefs, mesh);
  Value reshardInput = ReshardOp::create(rewriter, loc, operand.getType(),
                                         operand, newInSharding);

  TensorShardingAttr newOutSharding =
      removeAxisRefsFromSharding(outSharding, toRemoveAxisRefs, mesh);

  rewriter.setInsertionPointAfter(reshapeOp);
  auto newReshapeOp =
      stablehlo::ReshapeOp::create(rewriter, loc, resultType, reshardInput);
  setSharding(newReshapeOp.getResult(), newOutSharding);

  Value restoredResult = ReshardOp::create(
      rewriter, loc, resultType, newReshapeOp.getResult(), outSharding);

  rewriter.replaceOp(reshapeOp, restoredResult);
  return success();
}

// Implements splitting reshape operation with indivisible sharding using HALO
// data exchange.
LogicalResult handleReshapeHaloExchange(
    stablehlo::ReshapeOp reshapeOp, TensorShardingAttr inSharding,
    TensorShardingAttr outSharding, MeshAttr mesh,
    ArrayRef<ReshapeGroupInfo> reshapeGroups,
    ArrayRef<int64_t> divisibleInputShape, ArrayRef<int64_t> paddedOutputShape,
    const ReshapeHaloInfo& haloInfo,
    const llvm::SmallDenseSet<AxisRefAttr>& nonDivisibleAxes,
    ResolutionState& state) {
  SDY_CHECK(!haloInfo.activeGroups.empty());

  DataExchangeInfo info = getReshapeDataExchangeInfo(
      reshapeOp, inSharding, outSharding, mesh, divisibleInputShape, haloInfo,
      nonDivisibleAxes);

  RankedTensorType resultType = reshapeOp.getResult().getType();
  if (!canUseHalo(info)) {
    return handleReshapeOpReplicate(reshapeOp, inSharding, outSharding,
                                    resultType, reshapeGroups, state);
  }

  Location loc = reshapeOp.getLoc();
  IRRewriter& rewriter = state.rewriter;
  rewriter.setInsertionPoint(reshapeOp);
  Value paddingValue =
      createZeroScalarConstant(loc, resultType.getElementType(), rewriter);
  Value operand = reshapeOp.getOperand();
  auto origInputType = cast<RankedTensorType>(operand.getType());
  SmallVector<int64_t> edgePaddingLow(origInputType.getRank(), 0);
  Value paddedInput = padHighSideToShape(loc, operand, divisibleInputShape,
                                         inSharding, rewriter);

  auto postProcess = [&](Value exchangedLocal, Value localPaddingValue,
                         RankedTensorType paddedGlobalResultType,
                         ResolutionState& state) -> Value {
    // Reshape the local value after data exchange to the output shape.
    SmallVector<int64_t> localOutputShape;
    for (auto [dim, dimSharding] :
         llvm::enumerate(outSharding.getDimShardings())) {
      localOutputShape.push_back(getLocalDimSize(
          dimSharding, paddedOutputShape[dim], mesh, info.manualAxes));
    }
    auto localOutputType =
        RankedTensorType::get(localOutputShape, resultType.getElementType());
    TensorShardingAttr localOutSharding =
        removeAxesFromSharding(outSharding, info.manualAxes, mesh);
    auto localReshape = stablehlo::ReshapeOp::create(
        state.rewriter, loc, localOutputType, exchangedLocal);
    setSharding(localReshape.getResult(), localOutSharding);
    return localReshape;
  };

  Value result = haloDataExchange(
      loc, paddedInput, divisibleInputShape, origInputType, resultType,
      inSharding, outSharding, mesh, info.manualAxes, paddingValue,
      edgePaddingLow, info.dimExchanges, /*windowStrides=*/{},
      /*baseDilations=*/{}, postProcess, state);
  result = sliceHighSideToType(loc, result, resultType, outSharding, rewriter);
  rewriter.replaceOp(reshapeOp, result);
  return success();
}

// Resolves stablehlo.reshape operations across sharded dimensions where the
// dimension size is not evenly divisible by the sharding axis size.
LogicalResult handleReshapeOp(stablehlo::ReshapeOp reshapeOp,
                              bool enableHaloExchange, ResolutionState& state) {
  Value operand = reshapeOp.getOperand();
  TensorShardingAttr inSharding = getSharding(operand);
  TensorShardingAttr outSharding = getSharding(reshapeOp.getResult());
  // Insert-explicit-reshard pass should have made sharding consistent.
  SDY_CHECK(isFullyReplicated(inSharding) == isFullyReplicated(outSharding));
  if (isFullyReplicated(inSharding)) {
    return success();
  }

  auto origInputType = mlir::dyn_cast<RankedTensorType>(operand.getType());
  RankedTensorType resultType = reshapeOp.getResult().getType();
  if (!origInputType || !resultType) {
    return success();
  }

  MeshAttr mesh = inSharding.getMesh(state.symbolTable);
  if (!mesh) {
    return success();
  }

  // Verify the assumption that the input and output shardings have the same
  // ordered normalized axes, guaranteed by the insert-explicit-reshard pass.
  auto getOrderedNormalizedAxes = [mesh](TensorShardingAttr sharding) {
    SmallVector<AxisRefAttr> axes;
    for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
      for (AxisRefAttr axis : dimSharding.getAxes()) {
        addAxisOrMerge(axes, axis, mesh);
      }
    }
    return axes;
  };
  SDY_CHECK(getOrderedNormalizedAxes(inSharding) ==
            getOrderedNormalizedAxes(outSharding));

  ReshapeShardingAnalysis analysis = ReshapeShardingAnalysis::run(
      reshapeOp, inSharding, outSharding, mesh, origInputType, resultType,
      enableHaloExchange);

  if (analysis.isCommunicationFree) {
    return success();
  }

  if (analysis.haloInfo.has_value()) {
    return handleReshapeHaloExchange(
        reshapeOp, inSharding, outSharding, mesh, analysis.reshapeGroups,
        analysis.paddedInputShape, analysis.paddedOutputShape,
        *analysis.haloInfo, analysis.nonDivisibleAxes, state);
  }

  return handleReshapeOpReplicate(reshapeOp, inSharding, outSharding,
                                  resultType, analysis.reshapeGroups, state);
}

// -----------------------------------------------------------------------------
// stablehlo.reverse
// -----------------------------------------------------------------------------

// Information for implementing a reverse operation.
struct ReverseOpInfo {
  // Axes used to shard dimensions being reversed, which are also the axes
  // whose device ordering needs to be reverses.
  llvm::SmallVector<AxisRefAttr> axesToReverse;
  // Axes used to shard dimensions being reversed and also involve in
  // indivisible dimensions.
  llvm::SmallDenseSet<AxisRefAttr> manualAxes;
  // The new shape of the input tensor after all indivisible dimensions are
  // padded.
  SmallVector<int64_t> paddedShape;
};

// Returns a ReverseOpInfo for the given reverse operation. Returns nullopt if
// there is no need to apply the sharded reverse operation.
std::optional<ReverseOpInfo> getReverseOpInfo(stablehlo::ReverseOp reverseOp,
                                              TensorShardingAttr sharding,
                                              MeshAttr mesh,
                                              RankedTensorType type) {
  ReverseOpInfo info;
  info.paddedShape = llvm::to_vector(type.getShape());

  for (auto [dim, dimSharding] : llvm::enumerate(sharding.getDimShardings())) {
    bool isReversedDim = llvm::is_contained(reverseOp.getDimensions(), dim);
    int64_t shardCount = dimSharding.getShardedSize(mesh);
    if (!isReversedDim || shardCount <= 1) {
      continue;
    }

    for (AxisRefAttr axisRef : dimSharding.getAxes()) {
      info.axesToReverse.push_back(axisRef);
    }

    if (type.getDimSize(dim) % shardCount != 0) {
      for (AxisRefAttr axis : dimSharding.getAxes()) {
        info.manualAxes.insert(axis);
      }
      info.paddedShape[dim] =
          getPaddedDimSize(type.getDimSize(dim), shardCount);
    }
  }

  if (info.axesToReverse.empty()) {
    return std::nullopt;
  }
  return info;
}

// Implements a sharded reverse operation using HALO exchange for indivisible
// dimensions as follows:
//
// 1. Pad indivisible dimensions at the high edge (communication-free).
// 2. Perform HALO exchange to shift data so the padding moves to the low side.
// 3. Perform the local reverse operation on the HALO exchanged result.
// 4. Reshard the reversed result back to the original mesh sharding.
// 5. Trim off the padding to produce the final result.
LogicalResult handleReverseOp(stablehlo::ReverseOp reverseOp,
                              ResolutionState& state) {
  Value operand = reverseOp.getOperand();
  TensorShardingAttr inSharding = getSharding(operand);
  TensorShardingAttr outSharding = getSharding(reverseOp.getResult());
  auto origType = mlir::dyn_cast<RankedTensorType>(operand.getType());
  if (isFullyReplicated(inSharding) || !origType) {
    return success();
  }

  MeshAttr mesh = inSharding.getMesh(state.symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return success();
  }

  std::optional<ReverseOpInfo> info =
      getReverseOpInfo(reverseOp, inSharding, mesh, origType);
  if (!info) {
    // No sharded dimensions to reverse.
    return success();
  }

  Location loc = reverseOp.getLoc();
  Value input = operand;

  // Pad indivisible dimensions on the high edge.
  if (!info->manualAxes.empty()) {
    state.rewriter.setInsertionPoint(reverseOp);
    input = padHighSideToShape(loc, operand, info->paddedShape, inSharding,
                               state.rewriter);

    SmallVector<int64_t> dimsToShift, shiftAmounts;
    int64_t rank = origType.getRank();
    for (int64_t i = 0; i < rank; ++i) {
      int64_t padding = info->paddedShape[i] - origType.getDimSize(i);
      if (llvm::is_contained(reverseOp.getDimensions(), i) && padding > 0) {
        dimsToShift.push_back(i);
        shiftAmounts.push_back(padding);
      }
    }

    // Apply HALO Exchange to shift the padding to the low edge.
    input = haloRightShiftData(loc, input, inSharding, mesh, info->manualAxes,
                               dimsToShift, shiftAmounts, state);
  }

  // Construct Reversed Mesh to represent the reverse op result sharding.
  MeshAttr newMeshAttr = getMeshWithReversedAxes(mesh, info->axesToReverse);
  MeshOp newMeshOp =
      getOrCreateMesh(loc, reverseOp->getParentOfType<ModuleOp>(), newMeshAttr,
                      inSharding.getMeshName().str() + "_reversed",
                      state.symbolTable, state.meshCache);
  TensorShardingAttr reversedSharding = TensorShardingAttr::get(
      reverseOp->getContext(),
      FlatSymbolRefAttr::get(reverseOp->getContext(), newMeshOp.getName()),
      inSharding.getDimShardings(), inSharding.getReplicatedAxes(),
      inSharding.getUnreducedAxes(), inSharding.getReductionOp());
  // Replace the reverse op input with the padded/shifted input and update the
  // result sharding to reversedSharding.
  state.rewriter.modifyOpInPlace(reverseOp, [&]() {
    reverseOp->setOperand(0, input);
    setSharding(reverseOp.getResult(), reversedSharding);
    if (!info->manualAxes.empty()) {
      reverseOp.getResult().setType(cast<RankedTensorType>(input.getType()));
    }
  });

  // Reshard the reversed result back to the original result sharding.
  state.rewriter.setInsertionPointAfter(reverseOp);
  Value reversedResult = ReshardOp::create(state.rewriter, loc,
                                           reverseOp.getResult(), outSharding);

  // Trim off the padding.
  if (!info->manualAxes.empty()) {
    Value slicedResult = sliceHighSideToType(loc, reversedResult, origType,
                                             inSharding, state.rewriter);
    state.rewriter.replaceAllUsesExcept(reverseOp.getResult(), slicedResult,
                                        reversedResult.getDefiningOp());
  } else {
    state.rewriter.replaceAllUsesExcept(reverseOp.getResult(), reversedResult,
                                        reversedResult.getDefiningOp());
  }

  return success();
}

// -----------------------------------------------------------------------------
// stablehlo.rng_bit_generator
// -----------------------------------------------------------------------------

void handleRngBitGeneratorOp(stablehlo::RngBitGeneratorOp rngOp,
                             bool rngBitGeneratorUnsafe,
                             ResolutionState& state) {
  Type stateElemTy = rngOp.getInitialState().getType().getElementType();
  if (rngBitGeneratorUnsafe &&
      (stateElemTy.isInteger(32) || stateElemTy.isInteger(64))) {
    // Support partitioned rng op output.
    return;
  }
  TensorShardingAttr outSharding = getSharding(rngOp.getOutput());
  if (!outSharding || isFullyReplicated(outSharding)) {
    return;
  }
  // Otherwise, replicate the rng op output.
  setSharding(rngOp.getOutput(), TensorShardingAttr::getFullyClosed(
                                     rngOp.getContext(), outSharding.getRank(),
                                     outSharding.getMeshOrRef()));
  state.rewriter.setInsertionPointAfter(rngOp);
  auto reshardOp = sdy::ReshardOp::create(state.rewriter, rngOp.getLoc(),
                                          rngOp.getOutput(), outSharding);
  state.rewriter.replaceAllUsesExcept(rngOp.getOutput(), reshardOp.getResult(),
                                      reshardOp);
}

// -----------------------------------------------------------------------------
// stablehlo.select_and_scatter
// -----------------------------------------------------------------------------

struct SelectComparisonInfo {
  bool negative = false;
  bool isUnsigned = false;
};

// Inspects the select region of a stablehlo.select_and_scatter operation to
// determine whether the operand padding value should be negative (-infinity /
// integer min) or positive (+infinity / integer max) and whether integer
// comparison is unsigned, so that padded border elements never win the
// selection comparison. Returns std::nullopt if the region is not a simple
// binary comparison between its two block arguments.
std::optional<SelectComparisonInfo> getSelectComparisonInfo(Region& select) {
  if (!llvm::hasSingleElement(select.getBlocks())) {
    return std::nullopt;
  }
  Block& selectBlock = select.front();
  auto returnOp = dyn_cast<stablehlo::ReturnOp>(selectBlock.getTerminator());
  if (!returnOp || returnOp.getNumOperands() != 1) {
    return std::nullopt;
  }
  auto compareOp = dyn_cast_or_null<stablehlo::CompareOp>(
      returnOp.getOperands()[0].getDefiningOp());
  if (!compareOp) {
    return std::nullopt;
  }

  auto lhsArg = mlir::dyn_cast<BlockArgument>(compareOp.getLhs());
  auto rhsArg = mlir::dyn_cast<BlockArgument>(compareOp.getRhs());
  if (!lhsArg || !rhsArg || lhsArg.getOwner() != &selectBlock ||
      rhsArg.getOwner() != &selectBlock) {
    return std::nullopt;
  }
  unsigned lhsArgNum = lhsArg.getArgNumber();
  unsigned rhsArgNum = rhsArg.getArgNumber();
  if (lhsArgNum + rhsArgNum != 1) {
    return std::nullopt;
  }

  bool isUnsigned =
      compareOp.getCompareType() == stablehlo::ComparisonType::UNSIGNED;
  stablehlo::ComparisonDirection direction = compareOp.getComparisonDirection();
  if (direction == stablehlo::ComparisonDirection::GE ||
      direction == stablehlo::ComparisonDirection::GT) {
    return SelectComparisonInfo{/*negative=*/lhsArgNum == 0, isUnsigned};
  }
  if (direction == stablehlo::ComparisonDirection::LE ||
      direction == stablehlo::ComparisonDirection::LT) {
    return SelectComparisonInfo{/*negative=*/lhsArgNum != 0, isUnsigned};
  }
  return std::nullopt;
}

// Creates a scalar constant with +/-infinity (for floats with infinity) or
// integer min/max (for integers) used to pad the select_and_scatter operand.
Value createSelectAndScatterOperandPadConstant(
    Location loc, Type elementType, SelectComparisonInfo comparisonInfo,
    IRRewriter& rewriter) {
  RankedTensorType scalarType = RankedTensorType::get({}, elementType);
  DenseElementsAttr padAttr;
  if (auto floatType = mlir::dyn_cast<mlir::FloatType>(elementType)) {
    const llvm::fltSemantics& sem = floatType.getFloatSemantics();
    SDY_CHECK(APFloat::semanticsHasInf(sem));
    APFloat apPad = APFloat::getInf(sem, /*Negative=*/comparisonInfo.negative);
    padAttr = DenseElementsAttr::get(scalarType, apPad);
  } else {
    auto intType = cast<mlir::IntegerType>(elementType);
    unsigned bitWidth = intType.getWidth();
    bool isUnsigned = intType.isUnsigned() || comparisonInfo.isUnsigned;
    APInt apVal;
    if (comparisonInfo.negative) {
      apVal = isUnsigned ? APInt::getMinValue(bitWidth)
                         : APInt::getSignedMinValue(bitWidth);
    } else {
      apVal = isUnsigned ? APInt::getMaxValue(bitWidth)
                         : APInt::getSignedMaxValue(bitWidth);
    }
    padAttr = DenseElementsAttr::get(scalarType, apVal);
  }
  return stablehlo::ConstantOp::create(rewriter, loc, padAttr);
}

// Returns the splat attribute if `val` is defined by a constant op
// (`sdy.constant` or `ConstantLike`).
DenseElementsAttr getSplatConstantAttr(Value val) {
  ElementsAttr attr;
  if (auto sdyConst = val.getDefiningOp<ConstantOp>()) {
    attr = sdyConst.getValue();
  } else {
    matchPattern(val, m_Constant(&attr));
  }
  auto denseAttr = mlir::dyn_cast_or_null<DenseElementsAttr>(attr);
  return (denseAttr && denseAttr.isSplat()) ? denseAttr : nullptr;
}

// Returns true if `initValue` is an algebraic identity for the binary
// `scatter` region (so extra scatters of `initValue` from synthetic padded
// source windows do not alter the accumulated result).
bool isInitValueIdentityOfScatter(Region& scatter, Value initValue) {
  if (!llvm::hasSingleElement(scatter.getBlocks())) {
    return false;
  }
  Block& block = scatter.front();
  if (block.getNumArguments() != 2 || block.getOperations().size() != 2) {
    return false;
  }
  auto returnOp = dyn_cast<stablehlo::ReturnOp>(block.getTerminator());
  if (!returnOp || returnOp.getNumOperands() != 1) {
    return false;
  }
  Operation* op = returnOp.getOperands()[0].getDefiningOp();
  if (!op || op != &block.front() || op->getNumOperands() != 2) {
    return false;
  }
  Value arg0 = block.getArgument(0);
  Value arg1 = block.getArgument(1);
  if (!((op->getOperand(0) == arg0 && op->getOperand(1) == arg1) ||
        (op->getOperand(0) == arg1 && op->getOperand(1) == arg0))) {
    return false;
  }

  DenseElementsAttr denseAttr = getSplatConstantAttr(initValue);
  if (!denseAttr) {
    return false;
  }
  Type elemType = denseAttr.getElementType();
  auto isZero = [&]() {
    if (mlir::isa<mlir::FloatType>(elemType)) {
      return denseAttr.getSplatValue<APFloat>().isZero();
    }
    if (mlir::isa<mlir::IntegerType>(elemType)) {
      return denseAttr.getSplatValue<APInt>().isZero();
    }
    return false;
  };

  if (isa<stablehlo::AddOp, stablehlo::OrOp, stablehlo::XorOp>(op)) {
    return isZero();
  }
  if (isa<stablehlo::MulOp>(op)) {
    if (mlir::isa<mlir::FloatType>(elemType)) {
      return denseAttr.getSplatValue<APFloat>().isExactlyValue(1.0);
    }
    if (mlir::isa<mlir::IntegerType>(elemType)) {
      return denseAttr.getSplatValue<APInt>().isOne();
    }
    return false;
  }
  if (isa<stablehlo::AndOp>(op)) {
    return mlir::isa<mlir::IntegerType>(elemType) &&
           denseAttr.getSplatValue<APInt>().isAllOnes();
  }
  return false;
}

struct SelectAndScatterDataExchangeInfo {
  DataExchangeInfo operandInfo;
  DataExchangeInfo sourceInfo;
  bool hasShardedPadding = false;
  bool hasSyntheticSourceWindows = false;
};

std::optional<SelectAndScatterDataExchangeInfo>
getSelectAndScatterDataExchangeInfo(
    stablehlo::SelectAndScatterOp selectAndScatterOp,
    TensorShardingAttr inSharding, MeshAttr mesh, RankedTensorType origType,
    RankedTensorType sourceTy) {
  SelectAndScatterDataExchangeInfo ssInfo;
  DataExchangeInfo& operandInfo = ssInfo.operandInfo;
  DataExchangeInfo& sourceInfo = ssInfo.sourceInfo;

  for (auto [dim, dimSharding] :
       llvm::enumerate(inSharding.getDimShardings())) {
    int64_t shardCount = dimSharding.getShardedSize(mesh);
    if (shardCount <= 1) {
      operandInfo.divisibleInputShape.push_back(origType.getDimSize(dim));
      sourceInfo.divisibleInputShape.push_back(sourceTy.getDimSize(dim));
      continue;
    }

    int64_t sIn = llvm::divideCeil(origType.getDimSize(dim), shardCount);
    operandInfo.divisibleInputShape.push_back(sIn * shardCount);
    int64_t rwSize = sourceTy.getDimSize(dim);
    int64_t sSource = llvm::divideCeil(rwSize, shardCount);
    sourceInfo.divisibleInputShape.push_back(sSource * shardCount);

    for (AxisRefAttr axisRef : dimSharding.getAxes()) {
      operandInfo.manualAxes.insert(axisRef);
      sourceInfo.manualAxes.insert(axisRef);
    }

    int64_t stride = getDimProperty(selectAndScatterOp.getWindowStrides(), dim);
    int64_t windowDimSize =
        getDimProperty(selectAndScatterOp.getWindowDimensions(), dim);
    int64_t wdSize = std::max(windowDimSize, stride);
    std::pair<int64_t, int64_t> padding =
        getWindowPadding(selectAndScatterOp.getPadding(), dim);
    int64_t padLow = padding.first;
    int64_t padHigh = padding.second;
    if (padLow < 0 || padHigh < 0) {
      return std::nullopt;
    }
    if (padLow != 0 || padHigh != 0) {
      ssInfo.hasShardedPadding = true;
    }

    // For shard t, its owned output elements are [t * sIn, (t + 1) * sIn).
    // A window w covers input range [w * stride - padLow, w * stride - padLow +
    // wdSize). It overlaps shard t's owned output range iff:
    //   w * stride - padLow + wdSize > t * sIn, and
    //   w * stride - padLow < (t + 1) * sIn.
    // Also, to ensure the local select_and_scatter output has at least
    // (t + 1) * sIn + padLow - firstWin * stride elements so we can slice sIn
    // elements starting at outputSliceOffset = max(0, t * sIn + padLow -
    // firstWin * stride), the last window must reach at least (t + 1) * sIn -
    // 1.
    int64_t maxWindows = 1;
    SmallVector<int64_t> firstWins(shardCount, 0);
    SmallVector<int64_t> limitWins(shardCount, 0);
    for (int64_t t = 0; t < shardCount; ++t) {
      int64_t firstWin =
          std::max<int64_t>(0, t * sIn + padLow - wdSize + stride) / stride;
      firstWins[t] = firstWin;
      int64_t overlapLimitWin = std::min<int64_t>(
          rwSize, ((t + 1) * sIn + padLow + stride - 1) / stride);
      int64_t coverLimitWin =
          llvm::divideFloorSigned((t + 1) * sIn + padLow - wdSize + stride - 1,
                                  stride) +
          1;
      int64_t limitWin = std::max(overlapLimitWin, coverLimitWin);
      limitWins[t] = limitWin;
      maxWindows = std::max(maxWindows, limitWin - firstWin);
    }

    int64_t sFootprint = (maxWindows - 1) * stride + wdSize;

    DimExchangeInfo operandDimInfo;
    operandDimInfo.sOut = maxWindows;
    operandDimInfo.sFootprint = sFootprint;

    DimExchangeInfo sourceDimInfo;
    sourceDimInfo.sOut = maxWindows;
    sourceDimInfo.sFootprint = maxWindows;

    computeDimHaloBoundaryInfo(
        shardCount, sIn, origType.getDimSize(dim),
        [&](int64_t t) { return firstWins[t] * stride - padLow; },
        [&](int64_t t) {
          return (limitWins[t] - 1) * stride - padLow + wdSize - 1;
        },
        operandDimInfo);
    if (sFootprint != sIn ||
        llvm::any_of(llvm::seq<int64_t>(0, shardCount), [&](int64_t t) {
          return firstWins[t] * stride - padLow != t * sIn;
        })) {
      operandDimInfo.needsComm = true;
    }

    computeDimHaloBoundaryInfo(
        shardCount, sSource, rwSize, [&](int64_t t) { return firstWins[t]; },
        [&](int64_t t) { return limitWins[t] - 1; }, sourceDimInfo);
    if (maxWindows != sSource ||
        llvm::any_of(llvm::seq<int64_t>(0, shardCount),
                     [&](int64_t t) { return firstWins[t] != t * sSource; })) {
      sourceDimInfo.needsComm = true;
    }

    int64_t origDim = origType.getDimSize(dim);
    for (int64_t t = 0; t < shardCount; ++t) {
      if (firstWins[t] + maxWindows <= rwSize) {
        continue;
      }
      int64_t ownedStart = t * sIn;
      int64_t ownedEnd = std::min(origDim, (t + 1) * sIn);
      if (ownedStart >= ownedEnd) {
        continue;
      }
      int64_t firstSynWin = std::max(rwSize, firstWins[t]);
      int64_t lastSynWin = firstWins[t] + maxWindows - 1;
      int64_t synMinStart = firstSynWin * stride - padLow;
      int64_t synMaxEnd = lastSynWin * stride - padLow + windowDimSize;
      if (synMinStart < ownedEnd && synMaxEnd > ownedStart) {
        ssInfo.hasSyntheticSourceWindows = true;
        break;
      }
    }

    operandInfo.dimExchanges.push_back(operandDimInfo);
    sourceInfo.dimExchanges.push_back(sourceDimInfo);
  }
  return ssInfo;
}

// Precomputed per-dimension bounds, padding, and base offsets for a sharded
// select_and_scatter communication dimension, shared between the 64-bit offset
// width analysis pass and IR emission.
struct SelectAndScatterCommDimInfo {
  int64_t dim = 0;
  int64_t dimExchangeIdx = 0;
  int64_t shardCount = 0;
  int64_t stride = 1;
  int64_t firstWinOffset = 0;
  int64_t padLow = 0;
  int64_t sIn = 0;
  int64_t sSource = 0;
  int64_t sFootprint = 0;
  int64_t maxWindows = 0;
  SmallVector<int64_t> opRawOffs;
  SmallVector<int64_t> srcRawOffs;
  int64_t minOutOff = 0;
  int64_t opMinRawOff = 0;
  int64_t opMaxRawOff = 0;
  int64_t srcMinRawOff = 0;
  int64_t srcMaxRawOff = 0;
  int64_t opLowPad = 0;
  int64_t opHighPad = 0;
  int64_t srcLowPad = 0;
  int64_t srcHighPad = 0;
  int64_t opBaseOffset = 0;
  int64_t srcBaseOffset = 0;
  bool needsDynamicOutOffset = false;
  bool needsI64 = false;
};

// Computes per-shard raw offsets, edge padding, base offsets, and whether
// 64-bit index arithmetic is required for a single sharded communication
// dimension of stablehlo.select_and_scatter.
SelectAndScatterCommDimInfo analyzeSelectAndScatterCommDim(
    int64_t dim, int64_t dimExchangeIdx, int64_t shardCount,
    const DimExchangeInfo& opDimInfo, const DimExchangeInfo& srcDimInfo,
    int64_t stride, int64_t windowDimSize, int64_t padLow, int64_t sIn,
    int64_t sSource) {
  SelectAndScatterCommDimInfo info;
  info.dim = dim;
  info.dimExchangeIdx = dimExchangeIdx;
  info.shardCount = shardCount;
  info.stride = stride;
  int64_t wdSize = std::max(windowDimSize, stride);
  info.firstWinOffset = padLow - wdSize + stride;
  info.padLow = padLow;
  info.sIn = sIn;
  info.sSource = sSource;
  info.sFootprint = opDimInfo.sFootprint;
  info.maxWindows = srcDimInfo.sFootprint;

  int64_t opLeftHalo = opDimInfo.getLeftHaloOrHopsSize(sIn);
  int64_t opConcatSize =
      opLeftHalo + sIn + opDimInfo.getRightHaloOrHopsSize(sIn);
  int64_t srcLeftHalo = srcDimInfo.getLeftHaloOrHopsSize(sSource);
  int64_t srcConcatSize =
      srcLeftHalo + sSource + srcDimInfo.getRightHaloOrHopsSize(sSource);

  info.opRawOffs.resize(shardCount);
  info.srcRawOffs.resize(shardCount);
  info.minOutOff = std::numeric_limits<int64_t>::max();
  int64_t maxOutOff = std::numeric_limits<int64_t>::min();
  info.opMinRawOff = std::numeric_limits<int64_t>::max();
  info.opMaxRawOff = std::numeric_limits<int64_t>::min();
  info.srcMinRawOff = std::numeric_limits<int64_t>::max();
  info.srcMaxRawOff = std::numeric_limits<int64_t>::min();
  bool firstWinNeedsI64 =
      requires64BitOffset({sIn, info.firstWinOffset, stride});
  bool outOffNeedsI64 = requires64BitOffset(padLow);
  bool srcOffNeedsI64 = requires64BitOffset(sSource);
  for (int64_t t = 0; t < shardCount; ++t) {
    int64_t idMulSIn = t * sIn;
    int64_t firstWinNumRaw = idMulSIn + info.firstWinOffset;
    int64_t firstWinNum = std::max<int64_t>(0, firstWinNumRaw);
    int64_t firstWin = firstWinNum / stride;
    int64_t firstWinMulStride = firstWin * stride;
    int64_t idMulSInPlusPadLow = idMulSIn + padLow;
    int64_t outOff = idMulSInPlusPadLow - firstWinMulStride;
    int64_t opRawOff = opLeftHalo - outOff;
    int64_t idMulSSource = t * sSource;
    int64_t relFirstWin = firstWin - idMulSSource;
    int64_t srcRawOff = srcLeftHalo + relFirstWin;
    info.opRawOffs[t] = opRawOff;
    info.srcRawOffs[t] = srcRawOff;
    info.minOutOff = std::min(info.minOutOff, outOff);
    maxOutOff = std::max(maxOutOff, outOff);
    info.opMinRawOff = std::min(info.opMinRawOff, opRawOff);
    info.opMaxRawOff = std::max(info.opMaxRawOff, opRawOff);
    info.srcMinRawOff = std::min(info.srcMinRawOff, srcRawOff);
    info.srcMaxRawOff = std::max(info.srcMaxRawOff, srcRawOff);
    firstWinNeedsI64 |=
        requires64BitOffset({idMulSIn, firstWinNumRaw, firstWinNum, firstWin});
    outOffNeedsI64 |=
        requires64BitOffset({firstWinMulStride, idMulSInPlusPadLow, outOff});
    srcOffNeedsI64 |= requires64BitOffset({idMulSSource, relFirstWin});
  }

  info.opLowPad = std::max<int64_t>(0, -info.opMinRawOff);
  info.opHighPad =
      std::max<int64_t>(0, info.opMaxRawOff + info.sFootprint - opConcatSize);
  info.srcLowPad = std::max<int64_t>(0, -info.srcMinRawOff);
  info.srcHighPad =
      std::max<int64_t>(0, info.srcMaxRawOff + info.maxWindows - srcConcatSize);

  int64_t opPaddedConcatSize = opConcatSize + info.opLowPad + info.opHighPad;
  int64_t srcPaddedConcatSize =
      srcConcatSize + info.srcLowPad + info.srcHighPad;
  info.opBaseOffset = opDimInfo.getBaseOffsetInConcat(info.opLowPad, sIn);
  info.srcBaseOffset =
      srcDimInfo.getBaseOffsetInConcat(info.srcLowPad, sSource);

  info.needsDynamicOutOffset = info.minOutOff != maxOutOff;
  bool needsDynamicOpOffset = opDimInfo.needsComm &&
                              opPaddedConcatSize != info.sFootprint &&
                              info.opMinRawOff != info.opMaxRawOff;
  bool needsDynamicSrcOffset = srcDimInfo.needsComm &&
                               srcPaddedConcatSize != info.maxWindows &&
                               info.srcMinRawOff != info.srcMaxRawOff;

  info.needsI64 = requires64BitOffset(shardCount - 1);
  if (info.needsDynamicOutOffset) {
    info.needsI64 |= firstWinNeedsI64 || outOffNeedsI64;
  }
  if (needsDynamicOpOffset) {
    info.needsI64 |= requires64BitOffset({info.opBaseOffset,
                                          info.opLowPad + info.opMinRawOff,
                                          info.opLowPad + info.opMaxRawOff});
  }
  if (needsDynamicSrcOffset) {
    info.needsI64 |= firstWinNeedsI64 || srcOffNeedsI64 ||
                     requires64BitOffset({info.srcBaseOffset,
                                          info.srcLowPad + info.srcMinRawOff,
                                          info.srcLowPad + info.srcMaxRawOff});
  }
  return info;
}

// Performs the HALO exchange and local stablehlo.select_and_scatter inside
// the manual computation block, followed by a dynamic slice to extract the
// shard's owned localOperandShape output segment.
Value localSelectAndScatter(
    Location loc, stablehlo::SelectAndScatterOp selectAndScatterOp,
    Value localOperand, Value localSource, Value localInitValue,
    Value localOperandPadValue, ArrayRef<int64_t> localOperandShape,
    ArrayRef<int64_t> localSourceShape, TensorShardingAttr inSharding,
    TensorShardingAttr sourceSharding, MeshAttr mesh,
    const SelectAndScatterDataExchangeInfo& ssInfo, ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  const DataExchangeInfo& operandInfo = ssInfo.operandInfo;
  const DataExchangeInfo& sourceInfo = ssInfo.sourceInfo;
  bool needsHaloComm = operandInfo.needsComm() || sourceInfo.needsComm();

  RankedTensorType origType = selectAndScatterOp.getType();
  int64_t rank = origType.getRank();
  Type elementType = origType.getElementType();

  Value shiftedOperand = localOperand;
  Value shiftedSource = localSource;

  TensorShardingAttr localInSharding =
      removeAxesFromSharding(inSharding, operandInfo.manualAxes, mesh);
  TensorShardingAttr localSrcSharding =
      removeAxesFromSharding(sourceSharding, operandInfo.manualAxes, mesh);

  SmallVector<Value> dynamicSliceOffsets;
  SmallVector<int64_t> staticOutputOffsets(rank, 0);
  bool allOutputOffsetsStatic = true;
  if (needsHaloComm) {
    SmallVector<int64_t> windowStrides =
        getDimProperties(selectAndScatterOp.getWindowStrides(), rank);
    SmallVector<int64_t> windowDimensions =
        getDimProperties(selectAndScatterOp.getWindowDimensions(), rank);
    SmallVector<int64_t> padLows =
        getPaddingLows(selectAndScatterOp.getPadding(), rank);

    SmallVector<SelectAndScatterCommDimInfo, 2> commDimInfos;
    bool useI64 = false;
    int64_t dimExchangeIdx = -1;
    for (int64_t dim = 0; dim < rank; ++dim) {
      int64_t shardCount =
          inSharding.getDimShardings()[dim].getShardedSize(mesh);
      if (shardCount <= 1) {
        continue;
      }
      dimExchangeIdx++;

      const DimExchangeInfo& opDimInfo =
          operandInfo.dimExchanges[dimExchangeIdx];
      const DimExchangeInfo& srcDimInfo =
          sourceInfo.dimExchanges[dimExchangeIdx];
      if (!opDimInfo.needsComm && !srcDimInfo.needsComm) {
        continue;
      }

      SelectAndScatterCommDimInfo info = analyzeSelectAndScatterCommDim(
          dim, dimExchangeIdx, shardCount, opDimInfo, srcDimInfo,
          windowStrides[dim], windowDimensions[dim], padLows[dim],
          localOperandShape[dim], localSourceShape[dim]);
      useI64 |= info.needsI64;
      if (info.needsDynamicOutOffset) {
        allOutputOffsetsStatic = false;
      } else {
        staticOutputOffsets[dim] = info.minOutOff;
      }
      commDimInfos.push_back(std::move(info));
    }

    if (!allOutputOffsetsStatic) {
      for (const SelectAndScatterCommDimInfo& info : commDimInfos) {
        if (!info.needsDynamicOutOffset) {
          useI64 |= requires64BitOffset(info.minOutOff);
        }
      }
    }

    Type offsetElemTy = getIndexOrOffsetType(rewriter, useI64);
    Value scalarPartitionId;
    auto getScalarPartitionId = [&]() -> Value {
      if (!scalarPartitionId) {
        scalarPartitionId = createDeviceId(loc, state);
      }
      return scalarPartitionId;
    };
    Value zeroConst;
    auto getZeroConst = [&]() -> Value {
      if (!zeroConst) {
        zeroConst = createScalarIntConstant(loc, offsetElemTy, 0, rewriter);
      }
      return zeroConst;
    };
    dynamicSliceOffsets.assign(rank, Value());

    for (const SelectAndScatterCommDimInfo& info : commDimInfos) {
      int64_t dim = info.dim;
      int64_t shardCount = info.shardCount;
      const DimExchangeInfo& opDimInfo =
          operandInfo.dimExchanges[info.dimExchangeIdx];
      const DimExchangeInfo& srcDimInfo =
          sourceInfo.dimExchanges[info.dimExchangeIdx];

      Value idInPartitionGroup;
      auto getIdInPartitionGroup = [&]() -> Value {
        if (!idInPartitionGroup) {
          idInPartitionGroup = convertPartitionIdToIdInGroup(
              loc, getScalarPartitionId(), mesh,
              inSharding.getDimShardings()[dim], rewriter, offsetElemTy);
        }
        return idInPartitionGroup;
      };
      Value idMulSIn;
      auto getIdMulSIn = [&]() -> Value {
        if (!idMulSIn) {
          idMulSIn = stablehlo::MulOp::create(
              rewriter, loc, getIdInPartitionGroup(),
              createScalarIntConstant(loc, offsetElemTy, info.sIn, rewriter));
        }
        return idMulSIn;
      };
      Value firstWin;
      auto getFirstWin = [&]() -> Value {
        if (!firstWin) {
          // Compute firstWin = max(0, id * sIn + padLow - wdSize + stride) /
          // stride.
          Value firstWinNum = stablehlo::AddOp::create(
              rewriter, loc, getIdMulSIn(),
              createScalarIntConstant(loc, offsetElemTy, info.firstWinOffset,
                                      rewriter));
          firstWinNum = stablehlo::MaxOp::create(rewriter, loc, firstWinNum,
                                                 getZeroConst());
          firstWin = stablehlo::DivOp::create(
              rewriter, loc, firstWinNum,
              createScalarIntConstant(loc, offsetElemTy, info.stride,
                                      rewriter));
        }
        return firstWin;
      };
      Value outputSliceOffset;
      auto getOutputSliceOffset = [&]() -> Value {
        if (!outputSliceOffset) {
          SDY_CHECK(info.needsDynamicOutOffset);
          // First window input start = firstWin * stride - padLow.
          // Output slice offset in localSelectAndScatter result =
          //   id * sIn - (firstWin * stride - padLow) =
          //   id * sIn + padLow - firstWin * stride (always >= 0).
          Value firstWinMulStride = stablehlo::MulOp::create(
              rewriter, loc, getFirstWin(),
              createScalarIntConstant(loc, offsetElemTy, info.stride,
                                      rewriter));
          Value idMulSInPlusPadLow = stablehlo::AddOp::create(
              rewriter, loc, getIdMulSIn(),
              createScalarIntConstant(loc, offsetElemTy, info.padLow,
                                      rewriter));
          outputSliceOffset = stablehlo::SubtractOp::create(
              rewriter, loc, idMulSInPlusPadLow, firstWinMulStride);
        }
        return outputSliceOffset;
      };

      if (info.needsDynamicOutOffset) {
        dynamicSliceOffsets[dim] = getOutputSliceOffset();
      }

      auto checkShouldMaskNonTarget =
          [shardCount](const DimExchangeInfo& dimInfo, int64_t sDim,
                       int64_t sliceSize, ArrayRef<int64_t> rawOffs,
                       int64_t offset) -> bool {
        // lowPad cancels out of both segment and slice-start comparisons.
        return shouldMaskNonTargetHaloSegment(
            dimInfo, shardCount, sDim, /*lowPad=*/0, /*interiorPad=*/0,
            sliceSize, offset, [&](int64_t t) { return rawOffs[t]; });
      };

      if (opDimInfo.needsComm) {
        auto opShouldMaskNonTarget = [&](int64_t offset) -> bool {
          return checkShouldMaskNonTarget(opDimInfo, info.sIn, info.sFootprint,
                                          info.opRawOffs, offset);
        };
        Value opPaddedConcat = assembleHaloExchangeBuffer(
            loc, shiftedOperand, dim, info.opLowPad, info.opHighPad,
            localOperandPadValue, opDimInfo.leftHops, opDimInfo.rightHops,
            inSharding, mesh, operandInfo.manualAxes, localInSharding,
            /*interiorPad=*/0, opDimInfo, getIdInPartitionGroup,
            opShouldMaskNonTarget, /*leftTrim=*/0, /*rightTrim=*/0, state);
        if (cast<RankedTensorType>(opPaddedConcat.getType()).getDimSize(dim) ==
            info.sFootprint) {
          shiftedOperand = opPaddedConcat;
        } else if (info.opMinRawOff == info.opMaxRawOff) {
          int64_t start = info.opLowPad + info.opMinRawOff;
          shiftedOperand =
              sliceAlongDim(loc, opPaddedConcat, dim, start,
                            start + info.sFootprint, localInSharding, rewriter);
        } else {
          // In opPaddedConcat, shard id's local operand starts at
          // opBaseOffset (global index id * sIn). We want global index
          // firstWin * stride - padLow, i.e., opBaseOffset - outputSliceOffset.
          Value opSliceOffset = stablehlo::SubtractOp::create(
              rewriter, loc,
              createScalarIntConstant(loc, offsetElemTy, info.opBaseOffset,
                                      rewriter),
              getOutputSliceOffset());
          shiftedOperand = dynamicSliceHaloExchangeBuffer(
              loc, opPaddedConcat, opSliceOffset, getZeroConst(), dim,
              info.sFootprint, localInSharding, state);
        }
      }

      if (srcDimInfo.needsComm) {
        auto srcShouldMaskNonTarget = [&](int64_t offset) -> bool {
          return checkShouldMaskNonTarget(srcDimInfo, info.sSource,
                                          info.maxWindows, info.srcRawOffs,
                                          offset);
        };
        Value srcPaddedConcat = assembleHaloExchangeBuffer(
            loc, shiftedSource, dim, info.srcLowPad, info.srcHighPad,
            localInitValue, srcDimInfo.leftHops, srcDimInfo.rightHops,
            sourceSharding, mesh, operandInfo.manualAxes, localSrcSharding,
            /*interiorPad=*/0, srcDimInfo, getIdInPartitionGroup,
            srcShouldMaskNonTarget, /*leftTrim=*/0, /*rightTrim=*/0, state);
        if (cast<RankedTensorType>(srcPaddedConcat.getType()).getDimSize(dim) ==
            info.maxWindows) {
          shiftedSource = srcPaddedConcat;
        } else if (info.srcMinRawOff == info.srcMaxRawOff) {
          int64_t start = info.srcLowPad + info.srcMinRawOff;
          shiftedSource = sliceAlongDim(loc, srcPaddedConcat, dim, start,
                                        start + info.maxWindows,
                                        localSrcSharding, rewriter);
        } else {
          // In srcPaddedConcat, shard id's local source starts at
          // srcBaseOffset (global window index id * sSource). We want global
          // window index firstWin.
          Value idMulSSource = stablehlo::MulOp::create(
              rewriter, loc, getIdInPartitionGroup(),
              createScalarIntConstant(loc, offsetElemTy, info.sSource,
                                      rewriter));
          Value relFirstWin = stablehlo::SubtractOp::create(
              rewriter, loc, getFirstWin(), idMulSSource);
          Value srcSliceOffset = stablehlo::AddOp::create(
              rewriter, loc,
              createScalarIntConstant(loc, offsetElemTy, info.srcBaseOffset,
                                      rewriter),
              relFirstWin);
          shiftedSource = dynamicSliceHaloExchangeBuffer(
              loc, srcPaddedConcat, srcSliceOffset, getZeroConst(), dim,
              info.maxWindows, localSrcSharding, state);
        }
      }
    }
    if (!allOutputOffsetsStatic) {
      for (int64_t dim = 0; dim < rank; ++dim) {
        if (!dynamicSliceOffsets[dim]) {
          dynamicSliceOffsets[dim] =
              staticOutputOffsets[dim] == 0
                  ? getZeroConst()
                  : createScalarIntConstant(loc, offsetElemTy,
                                            staticOutputOffsets[dim], rewriter);
        }
      }
    }
  }

  DenseIntElementsAttr paddingAttr = getReplicatedDimsPaddingAttr(
      selectAndScatterOp.getPadding(), rank, inSharding, mesh, rewriter);

  RankedTensorType localScatterResultType = RankedTensorType::get(
      cast<RankedTensorType>(shiftedOperand.getType()).getShape(), elementType);
  auto localSelectAndScatterOp = stablehlo::SelectAndScatterOp::create(
      rewriter, loc, localScatterResultType, shiftedOperand, shiftedSource,
      localInitValue, selectAndScatterOp.getWindowDimensionsAttr(),
      selectAndScatterOp.getWindowStridesAttr(), paddingAttr);
  setSharding(localSelectAndScatterOp.getResult(), localInSharding);
  rewriter.cloneRegionBefore(selectAndScatterOp.getSelect(),
                             localSelectAndScatterOp.getSelect(),
                             localSelectAndScatterOp.getSelect().end());
  rewriter.cloneRegionBefore(selectAndScatterOp.getScatter(),
                             localSelectAndScatterOp.getScatter(),
                             localSelectAndScatterOp.getScatter().end());

  Value localResult = localSelectAndScatterOp.getResult();
  auto localResultType = cast<RankedTensorType>(localResult.getType());
  if (needsHaloComm && localResultType.getShape() != localOperandShape) {
    if (allOutputOffsetsStatic) {
      SmallVector<int64_t> limits(rank);
      SmallVector<int64_t> strides(rank, 1);
      for (int64_t dim = 0; dim < rank; ++dim) {
        limits[dim] = staticOutputOffsets[dim] + localOperandShape[dim];
      }
      auto sliceOp = stablehlo::SliceOp::create(
          rewriter, loc, RankedTensorType::get(localOperandShape, elementType),
          localResult, rewriter.getDenseI64ArrayAttr(staticOutputOffsets),
          rewriter.getDenseI64ArrayAttr(limits),
          rewriter.getDenseI64ArrayAttr(strides));
      setSharding(sliceOp.getResult(), localInSharding);
      localResult = sliceOp.getResult();
    } else {
      auto dynamicSliceOp = stablehlo::DynamicSliceOp::create(
          rewriter, loc, RankedTensorType::get(localOperandShape, elementType),
          localResult, dynamicSliceOffsets,
          rewriter.getDenseI64ArrayAttr(localOperandShape));
      setSharding(dynamicSliceOp.getResult(), localInSharding);
      localResult = dynamicSliceOp.getResult();
    }
  }
  return localResult;
}

LogicalResult handleSelectAndScatterOp(
    stablehlo::SelectAndScatterOp selectAndScatterOp, ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  SymbolTable& symbolTable = state.symbolTable;

  Value operand = selectAndScatterOp.getOperand();
  Value source = selectAndScatterOp.getSource();
  Value initValue = selectAndScatterOp.getInitValue();

  TensorShardingAttr inSharding = getSharding(operand);
  TensorShardingAttr sourceSharding = getSharding(source);

  auto origType = mlir::dyn_cast<RankedTensorType>(operand.getType());
  auto sourceTy = mlir::dyn_cast<RankedTensorType>(source.getType());

  if (isFullyReplicated(inSharding) || !origType || !sourceTy ||
      !origType.hasStaticShape() || !sourceTy.hasStaticShape()) {
    return failure();
  }
  if (getSharding(selectAndScatterOp.getResult()) != inSharding) {
    return failure();
  }

  MeshAttr mesh = inSharding.getMesh(symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return success();
  }

  std::optional<SelectAndScatterDataExchangeInfo> ssInfo =
      getSelectAndScatterDataExchangeInfo(selectAndScatterOp, inSharding, mesh,
                                          origType, sourceTy);
  if (!ssInfo) {
    return failure();
  }
  const DataExchangeInfo& operandInfo = ssInfo->operandInfo;
  const DataExchangeInfo& sourceInfo = ssInfo->sourceInfo;

  bool needsHaloComm = operandInfo.needsComm() || sourceInfo.needsComm();
  bool needsOperandPad = operandInfo.needsComm() ||
                         operandInfo.divisibleInputShape != origType.getShape();
  bool needsSourcePad = sourceInfo.divisibleInputShape != sourceTy.getShape();

  if (operandInfo.manualAxes.empty()) {
    return success();
  }

  Location loc = selectAndScatterOp.getLoc();
  rewriter.setInsertionPoint(selectAndScatterOp);

  if (!needsHaloComm && !needsOperandPad && !needsSourcePad) {
    if (inSharding != sourceSharding) {
      source = ReshardOp::create(rewriter, loc, source.getType(), source,
                                 inSharding);
    }
    DenseIntElementsAttr paddingAttr = selectAndScatterOp.getPaddingAttr();
    if (ssInfo->hasShardedPadding) {
      paddingAttr = getReplicatedDimsPaddingAttr(
          selectAndScatterOp.getPadding(), origType.getRank(), inSharding, mesh,
          rewriter);
    }
    if (source != selectAndScatterOp.getSource() ||
        paddingAttr != selectAndScatterOp.getPaddingAttr()) {
      rewriter.modifyOpInPlace(selectAndScatterOp, [&]() {
        selectAndScatterOp.getSourceMutable().assign(source);
        selectAndScatterOp.setPaddingAttr(paddingAttr);
      });
    }
    return success();
  }

  if (!canUseHalo(operandInfo) || !canUseHalo(sourceInfo)) {
    return failure();
  }

  if (ssInfo->hasSyntheticSourceWindows &&
      !isInitValueIdentityOfScatter(selectAndScatterOp.getScatter(),
                                    initValue)) {
    return failure();
  }

  Type elementType = origType.getElementType();
  std::optional<SelectComparisonInfo> comparisonInfo;
  if (needsOperandPad) {
    // For floating point types with infinity and integer types, we use
    // +/-infinity or integer min/max padding to workaround the issue with
    // low/high padding, ensuring padded border elements never win the select
    // comparison. Finite-only float types (such as f8E4M3FN) fall back to
    // replication because they lack infinities and real elements can tie with
    // finite min/max borders.
    if (auto floatType = mlir::dyn_cast<mlir::FloatType>(elementType)) {
      if (!APFloat::semanticsHasInf(floatType.getFloatSemantics())) {
        return failure();
      }
    } else if (!mlir::isa<mlir::IntegerType>(elementType) ||
               elementType.isInteger(1)) {
      return failure();
    }
    comparisonInfo = getSelectComparisonInfo(selectAndScatterOp.getSelect());
    if (!comparisonInfo) {
      return failure();
    }
  }

  if (inSharding != sourceSharding) {
    source =
        ReshardOp::create(rewriter, loc, source.getType(), source, inSharding);
    sourceSharding = inSharding;
  }

  // Replicate the init value.
  TensorShardingAttr replicatedSharding =
      TensorShardingAttr::getFullyReplicated(selectAndScatterOp.getContext(), 0,
                                             inSharding.getMeshOrRef(),
                                             /*isClosed=*/false);
  Value repInitValue = ReshardOp::create(rewriter, loc, initValue.getType(),
                                         initValue, replicatedSharding);

  Value padConstant = nullptr;
  if (needsOperandPad) {
    padConstant = createSelectAndScatterOperandPadConstant(
        loc, elementType, *comparisonInfo, rewriter);
  }

  // Pad the operand and source (updates).
  Value padInput =
      padHighSideToShape(loc, operand, operandInfo.divisibleInputShape,
                         inSharding, rewriter, padConstant);
  Value padSource =
      padHighSideToShape(loc, source, sourceInfo.divisibleInputShape,
                         sourceSharding, rewriter, repInitValue);

  SmallVector<AxisRefAttr> manualAxesAttrs =
      getManualAxesAttrs(mesh, operandInfo.manualAxes);

  SmallVector<int64_t> localOperandShape;
  SmallVector<int64_t> localSourceShape;
  for (auto [dim, dimSharding] :
       llvm::enumerate(inSharding.getDimShardings())) {
    localOperandShape.push_back(
        getLocalDimSize(dimSharding, operandInfo.divisibleInputShape[dim], mesh,
                        operandInfo.manualAxes));
    localSourceShape.push_back(
        getLocalDimSize(dimSharding, sourceInfo.divisibleInputShape[dim], mesh,
                        operandInfo.manualAxes));
  }

  SmallVector<Value> operands = {padInput, padSource, repInitValue};
  SmallVector<TensorShardingAttr> inShardings = {inSharding, sourceSharding,
                                                 replicatedSharding};
  if (operandInfo.needsComm()) {
    operands.push_back(padConstant);
    inShardings.push_back(replicatedSharding);
  }

  auto manualResultType = RankedTensorType::get(
      cast<RankedTensorType>(padInput.getType()).getShape(),
      selectAndScatterOp.getType().getElementType());
  auto manualComp = ManualComputationOp::create(
      rewriter, loc, {manualResultType}, operands,
      TensorShardingPerValueAttr::get(rewriter.getContext(), inShardings),
      TensorShardingPerValueAttr::get(rewriter.getContext(), {inSharding}),
      manualAxesAttrs);

  Region& body = manualComp.getBody();
  body.emplaceBlock();
  Value localOperand = body.addArgument(
      RankedTensorType::get(localOperandShape, elementType), loc);
  Value localSource = body.addArgument(
      RankedTensorType::get(localSourceShape, sourceTy.getElementType()), loc);
  Value localInitValue = body.addArgument(initValue.getType(), loc);
  Value localOperandPadValue =
      operandInfo.needsComm()
          ? body.addArgument(RankedTensorType::get({}, elementType), loc)
          : nullptr;

  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&body.front());

    Value localResult = localSelectAndScatter(
        loc, selectAndScatterOp, localOperand, localSource, localInitValue,
        localOperandPadValue, localOperandShape, localSourceShape, inSharding,
        sourceSharding, mesh, *ssInfo, state);

    ReturnOp::create(rewriter, loc, localResult);
  }

  // Trim/Slice the output to the final resultType shape.
  Value result =
      sliceHighSideToType(loc, manualComp.getResult(0),
                          selectAndScatterOp.getType(), inSharding, rewriter);

  rewriter.replaceOp(selectAndScatterOp, result);
  return success();
}

// -----------------------------------------------------------------------------
// stablehlo.slice
// -----------------------------------------------------------------------------

// Folds a single-use stablehlo.pad followed by a step-1 stablehlo.slice into a
// single stablehlo.pad (possibly with negative edge padding), a no-op
// cancellation (the pad operand), or an all-padding broadcast_in_dim. Returns
// true if sliceOp (and padOp) was replaced and erased.
bool tryMergePadAndSlice(stablehlo::SliceOp sliceOp, IRRewriter& rewriter,
                         const SymbolTable& symbolTable) {
  auto padOp = sliceOp.getOperand().getDefiningOp<stablehlo::PadOp>();
  if (!padOp || !padOp->hasOneUse()) {
    return false;
  }
  TensorShardingAttr sharding = getSharding(sliceOp.getResult());
  if (isFullyReplicated(sharding) || !sharding.getUnreducedAxes().empty() ||
      getSharding(padOp.getOperand()) != sharding ||
      getSharding(padOp.getResult()) != sharding) {
    return false;
  }
  MeshAttr mesh = sharding.getMesh(symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return false;
  }
  RankedTensorType inType = padOp.getOperand().getType();
  RankedTensorType padType = padOp.getType();
  RankedTensorType sliceType = sliceOp.getType();
  if (!inType.hasStaticShape() || !padType.hasStaticShape() ||
      !sliceType.hasStaticShape()) {
    return false;
  }
  int64_t rank = sliceType.getRank();
  if (sharding.getDimShardings().size() != static_cast<size_t>(rank)) {
    return false;
  }

  ArrayRef<int64_t> edgeLow = padOp.getEdgePaddingLow();
  ArrayRef<int64_t> edgeHigh = padOp.getEdgePaddingHigh();
  ArrayRef<int64_t> interior = padOp.getInteriorPadding();
  ArrayRef<int64_t> sliceStarts = sliceOp.getStartIndices();
  ArrayRef<int64_t> sliceLimits = sliceOp.getLimitIndices();
  ArrayRef<int64_t> sliceStrides = sliceOp.getStrides();

  SmallVector<int64_t> newLow(rank);
  SmallVector<int64_t> newHigh(rank);
  bool isNoOp = true;
  bool isAllPadding = false;
  bool mayHaveMultiHaloExchanges = false;

  for (int64_t d = 0; d < rank; ++d) {
    if (sliceStrides[d] != 1) {
      return false;
    }
    int64_t inDim = inType.getDimSize(d);
    int64_t padDim = padType.getDimSize(d);
    int64_t outDim = sliceType.getDimSize(d);
    bool isUnsliced = (sliceStarts[d] == 0 && sliceLimits[d] == padDim);

    if (interior[d] != 0) {
      if (!isUnsliced) {
        return false;
      }
      newLow[d] = edgeLow[d];
      newHigh[d] = edgeHigh[d];
      if (inDim > 1 || newLow[d] != 0 || newHigh[d] != 0) {
        isNoOp = false;
      }
      if (outDim == 0 || inDim == 0) {
        isAllPadding = true;
      }
      continue;
    }

    if (outDim == 0 || inDim == 0 || sliceLimits[d] <= edgeLow[d] ||
        sliceStarts[d] >= inDim + edgeLow[d]) {
      isAllPadding = true;
    }
    if (sharding.getDimShardings()[d].getShardedSize(mesh) > 1 &&
        (edgeLow[d] != 0 || edgeHigh[d] != 0) && !isUnsliced) {
      mayHaveMultiHaloExchanges = true;
    }
    newLow[d] = edgeLow[d] - sliceStarts[d];
    newHigh[d] = sliceLimits[d] - (inDim + edgeLow[d]);
    if (newLow[d] != 0 || newHigh[d] != 0) {
      isNoOp = false;
    }
  }

  if (isNoOp) {
    rewriter.replaceOp(sliceOp, padOp.getOperand());
    rewriter.eraseOp(padOp);
    return true;
  }

  Location fusedLoc = rewriter.getFusedLoc({padOp.getLoc(), sliceOp.getLoc()});
  if (isAllPadding) {
    Value paddingValue = padOp.getPaddingValue();
    TensorShardingAttr padValSharding = getSharding(paddingValue);
    if (isFullyReplicatedWithoutUnreducedAxes(padValSharding) &&
        (!padValSharding ||
         padValSharding.getMeshOrRef() == sharding.getMeshOrRef())) {
      rewriter.setInsertionPoint(sliceOp);
      auto bcastOp = stablehlo::BroadcastInDimOp::create(
          rewriter, fusedLoc, sliceType, paddingValue,
          rewriter.getDenseI64ArrayAttr({}));
      setSharding(bcastOp.getResult(), sharding);
      rewriter.replaceOp(sliceOp, bcastOp.getResult());
      rewriter.eraseOp(padOp);
      return true;
    }
  }

  if (!mayHaveMultiHaloExchanges) {
    return false;
  }

  rewriter.setInsertionPoint(sliceOp);
  auto mergedPadOp = stablehlo::PadOp::create(
      rewriter, fusedLoc, sliceType, padOp.getOperand(),
      padOp.getPaddingValue(), rewriter.getDenseI64ArrayAttr(newLow),
      rewriter.getDenseI64ArrayAttr(newHigh), padOp.getInteriorPaddingAttr());
  setSharding(mergedPadOp.getResult(), sharding);
  rewriter.replaceOp(sliceOp, mergedPadOp.getResult());
  rewriter.eraseOp(padOp);
  return true;
}

// Pre-walk pass over moduleOp to fold sharded pad -> slice patterns before
// main permutation factor resolution.
void mergePadAndSliceOps(ModuleOp moduleOp, IRRewriter& rewriter,
                         const SymbolTable& symbolTable) {
  SmallVector<stablehlo::SliceOp> sliceOps;
  moduleOp.walk(
      [&](stablehlo::SliceOp sliceOp) { sliceOps.push_back(sliceOp); });
  for (stablehlo::SliceOp sliceOp : sliceOps) {
    tryMergePadAndSlice(sliceOp, rewriter, symbolTable);
  }
}

// For a slice contained in one input shard, avoid multi-hop exchanges. For
// one hop, slice on the source shard only if it sends fewer elements.
bool shouldSliceOnSourceShard(const DimExchangeInfo& dimInfo, int64_t sIn,
                              int64_t sourceShard, int64_t sliceSize) {
  int64_t maxHops = std::max(dimInfo.leftHops, dimInfo.rightHops);
  if (maxHops > 1) {
    return true;
  }
  if (maxHops == 0) {
    return false;
  }

  int64_t numTargets = llvm::divideCeil(sliceSize, dimInfo.sOut);
  bool sourceIsTarget = sourceShard < numTargets;
  int64_t remoteTargets = sourceIsTarget ? numTargets - 1 : numTargets;
  int64_t sliceElements = remoteTargets * dimInfo.sOut;
  int64_t haloElements =
      dimInfo.getLeftHaloOrHopsSize(sIn) + dimInfo.getRightHaloOrHopsSize(sIn);
  return sliceElements < haloElements;
}

DataExchangeInfo getSliceDataExchangeInfo(stablehlo::SliceOp sliceOp,
                                          TensorShardingAttr sharding,
                                          MeshAttr mesh,
                                          RankedTensorType inputType) {
  DataExchangeInfo info = buildDataExchangeInfo(
      sharding, mesh, inputType,
      [&](int64_t dim, int64_t sIn, int64_t shardCount) {
        int64_t sliceSize = sliceOp.getType().getDimSize(dim);
        int64_t sOut = llvm::divideCeil(sliceSize, shardCount);
        int64_t start = sliceOp.getStartIndices()[dim];
        int64_t stride = sliceOp.getStrides()[dim];
        int64_t sFootprint = sOut > 0 ? (sOut - 1) * stride + 1 : 0;
        if (isCommunicationFreeSliceDim(dim, sliceOp, sharding, mesh)) {
          DimExchangeInfo dimInfo;
          dimInfo.sOut = sOut;
          dimInfo.sFootprint = sFootprint;
          dimInfo.useSlicedHalo = true;
          if (sOut == 0) {
            dimInfo.staticLocalSliceStart = 0;
          } else if (sOut * stride == sIn || sliceSize == 1) {
            dimInfo.staticLocalSliceStart = start;
          } else {
            dimInfo.localClampedSlice = true;
          }
          return dimInfo;
        }
        DimExchangeInfo dimInfo = getDimExchangeInfo(
            shardCount, sIn, sOut, sFootprint, /*padLow=*/-start, stride,
            /*baseDilation=*/1, inputType.getDimSize(dim));
        // Even a zero-hop slice may still need a dynamic-slice.
        dimInfo.needsComm = true;

        // Keep replicating an operand that is itself a reshard: the
        // replication can fold with that reshard.
        bool keepReplication = !dimInfo.canUseHalo &&
                               sliceOp.getOperand().getDefiningOp<ReshardOp>();
        int64_t limit = sliceOp.getLimitIndices()[dim];
        if (keepReplication || stride != 1 || start >= limit) {
          return dimInfo;
        }

        int64_t sourceShard = start / sIn;
        bool readsSingleShard = sourceShard == (limit - 1) / sIn;
        if (readsSingleShard &&
            shouldSliceOnSourceShard(dimInfo, sIn, sourceShard, sliceSize)) {
          dimInfo.singleSourceSlice = DimExchangeInfo::SingleSourceSlice{
              sourceShard, start % sIn, limit - start};
          dimInfo.canUseHalo = true;
        }
        return dimInfo;
      });
  if (info.needsComm()) {
    int64_t dimExchangeIdx = 0;
    for (auto [dim, dimSharding] :
         llvm::enumerate(sharding.getDimShardings())) {
      int64_t shardCount = dimSharding.getShardedSize(mesh);
      if (shardCount <= 1) {
        continue;
      }
      DimExchangeInfo& dimInfo = info.dimExchanges[dimExchangeIdx++];
      int64_t sIn = info.divisibleInputShape[dim] / shardCount;
      if (sIn != dimInfo.sOut || sliceOp.getStartIndices()[dim] != 0 ||
          sliceOp.getStrides()[dim] != 1) {
        dimInfo.needsComm = true;
      }
    }
  }
  return info;
}

// Applies replicated-dimension slicing and sharded-dimension stride subsampling
// after HALO exchange extracts each sharded dimension's `[0 : sFootprint]`
// window.
Value handleLocalSliceDims(Location loc, Value exchangedLocal,
                           TensorShardingAttr sharding, MeshAttr mesh,
                           const llvm::SmallDenseSet<AxisRefAttr>& manualAxes,
                           ArrayRef<int64_t> startIndices,
                           ArrayRef<int64_t> limitIndices,
                           ArrayRef<int64_t> strides, ResolutionState& state) {
  auto exchangedLocalType = cast<RankedTensorType>(exchangedLocal.getType());
  int64_t rank = exchangedLocalType.getRank();
  TensorShardingAttr localSharding =
      removeAxesFromSharding(sharding, manualAxes, mesh);

  SmallVector<int64_t> localSliceStarts(rank, 0);
  SmallVector<int64_t> localSliceLimits =
      llvm::to_vector(exchangedLocalType.getShape());
  SmallVector<int64_t> localSliceStrides(rank, 1);
  bool needsLocalSlice = false;
  for (int64_t i = 0; i < rank; ++i) {
    int64_t stride = strides.empty() ? 1 : strides[i];
    if (sharding.getDimShardings()[i].getShardedSize(mesh) > 1) {
      if (stride != 1 && exchangedLocalType.getDimSize(i) > 1) {
        localSliceStrides[i] = stride;
        needsLocalSlice = true;
      }
      continue;
    }
    int64_t start = startIndices[i];
    int64_t limit = limitIndices[i];
    if (start != 0 || limit != exchangedLocalType.getDimSize(i) ||
        stride != 1) {
      localSliceStarts[i] = start;
      localSliceLimits[i] = limit;
      localSliceStrides[i] = stride;
      needsLocalSlice = true;
    }
  }

  if (!needsLocalSlice) {
    return exchangedLocal;
  }

  SmallVector<int64_t> localResultShape =
      llvm::to_vector(exchangedLocalType.getShape());
  for (int64_t i = 0; i < rank; ++i) {
    localResultShape[i] = llvm::divideCeil(
        localSliceLimits[i] - localSliceStarts[i], localSliceStrides[i]);
  }

  auto localResultType = RankedTensorType::get(
      localResultShape, exchangedLocalType.getElementType());
  exchangedLocal = stablehlo::SliceOp::create(
      state.rewriter, loc, localResultType, exchangedLocal,
      state.rewriter.getDenseI64ArrayAttr(localSliceStarts),
      state.rewriter.getDenseI64ArrayAttr(localSliceLimits),
      state.rewriter.getDenseI64ArrayAttr(localSliceStrides));
  setSharding(exchangedLocal, localSharding);
  return exchangedLocal;
}

// Lowers a slice whose only user is a ReshardOp replicating every sliced dim
// that needs communication, where each such dim reads a single input shard:
// slices locally, zeroes all other shards, and all-reduces. This sends only
// the sliced data and never all-gathers the operand. Returns false if `sliceOp`
// does not match.
bool trySliceSingleSourceViaAllReduce(stablehlo::SliceOp sliceOp,
                                      TensorShardingAttr inSharding,
                                      MeshAttr mesh,
                                      const DataExchangeInfo& info,
                                      ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  RankedTensorType resultType = sliceOp.getType();
  Type elemTy = resultType.getElementType();
  // Other shards contribute zeros to a SUM all-reduce, so the element type
  // needs an additive zero. i1 is left to HALO exchange.
  if (!isa<FloatType, IntegerType, ComplexType>(elemTy) ||
      elemTy.isInteger(1) ||
      !getReductionIdentityAttr(elemTy, ReductionOp::SUM, rewriter) ||
      !inSharding.getUnreducedAxes().empty() || !sliceOp->hasOneUse()) {
    return false;
  }
  auto reshardOp = dyn_cast<ReshardOp>(*sliceOp->user_begin());
  if (!reshardOp) {
    return false;
  }
  TensorShardingAttr reshardSharding = reshardOp.getSharding();
  if (!reshardSharding.getUnreducedAxes().empty() ||
      reshardSharding.getMeshOrRef() != inSharding.getMeshOrRef()) {
    return false;
  }

  ArrayRef<int64_t> starts = sliceOp.getStartIndices();
  ArrayRef<int64_t> limits = sliceOp.getLimitIndices();
  ArrayRef<int64_t> strides = sliceOp.getStrides();
  struct SourceDim {
    int64_t dim;
    int64_t sourceShard;
    int64_t localStart;
  };
  SmallVector<SourceDim> sourceDims;
  SmallVector<AxisRefAttr> reductionAxes;
  SmallVector<DimensionShardingAttr> outDimShardings =
      llvm::to_vector(inSharding.getDimShardings());
  int64_t dimExchangeIdx = 0;
  for (auto [dim, dimSharding] :
       llvm::enumerate(inSharding.getDimShardings())) {
    int64_t shardCount = dimSharding.getShardedSize(mesh);
    if (shardCount <= 1 || !info.dimExchanges[dimExchangeIdx++].needsComm) {
      continue;
    }
    int64_t sIn = info.divisibleInputShape[dim] / shardCount;
    DimensionShardingAttr reshardDimSharding =
        reshardSharding.getDimSharding(dim);
    if (strides[dim] != 1 || starts[dim] >= limits[dim] ||
        starts[dim] / sIn != (limits[dim] - 1) / sIn ||
        !reshardDimSharding.emptyAxes()) {
      return false;
    }
    sourceDims.push_back(
        {static_cast<int64_t>(dim), starts[dim] / sIn, starts[dim] % sIn});
    llvm::append_range(reductionAxes, dimSharding.getAxes());
    outDimShardings[dim] = DimensionShardingAttr::get(
        rewriter.getContext(), /*axes=*/{}, /*isClosed=*/true);
  }
  if (sourceDims.empty()) {
    return false;
  }
  sortAndMergeAxes(reductionAxes, mesh);
  TensorShardingAttr outSharding =
      inSharding.replaceDimShardings(outDimShardings);

  // If the operand is a reshard from a tensor already equivalent to
  // `outSharding` on the same mesh, slice that input directly with zero
  // communication.
  if (auto operandReshard = sliceOp.getOperand().getDefiningOp<ReshardOp>()) {
    TensorShardingAttr srcSharding = getSharding(operandReshard.getInput());
    if (srcSharding &&
        srcSharding.getMeshOrRef() == inSharding.getMeshOrRef() &&
        srcSharding.isEquivalent(outSharding)) {
      sliceOp.getOperandMutable().assign(operandReshard.getInput());
      setSharding(sliceOp, srcSharding);
      state.opsToErase.push_back(operandReshard);
      return true;
    }
  }

  // Mark all unbound mesh axes as manual so GSPMD also accepts the
  // `stablehlo.partition_id` mask when stopping before ConvertGlobalToLocal.
  SmallVector<AxisRefAttr> allMeshAxes;
  allMeshAxes.reserve(mesh.getAxes().size());
  for (MeshAxisAttr axis : mesh.getAxes()) {
    allMeshAxes.push_back(
        AxisRefAttr::get(rewriter.getContext(), axis.getName()));
  }
  SmallVector<AxisRefAttr> boundManualAxes;
  for (Operation* parentOp = sliceOp->getParentOp(); parentOp != nullptr;
       parentOp = parentOp->getParentOp()) {
    if (auto parentManual = dyn_cast<ManualComputationOp>(parentOp)) {
      llvm::append_range(boundManualAxes, parentManual.getManualAxes());
    }
  }
  SmallVector<AxisRefAttr> manualAxes =
      getAxisSetDiff(allMeshAxes, boundManualAxes, mesh);

  Location loc = sliceOp.getLoc();
  rewriter.setInsertionPoint(sliceOp);
  Value divisibleInput =
      padHighSideToShape(loc, sliceOp.getOperand(), info.divisibleInputShape,
                         inSharding, rewriter, /*paddingValue=*/nullptr);
  int64_t rank = resultType.getRank();
  SmallVector<int64_t> localInputShape;
  SmallVector<int64_t> paddedResultShape;
  localInputShape.reserve(rank);
  paddedResultShape.reserve(rank);
  for (auto [dim, dimSharding] :
       llvm::enumerate(inSharding.getDimShardings())) {
    localInputShape.push_back(getLocalDimSize(
        dimSharding, info.divisibleInputShape[dim], mesh, info.manualAxes));
    paddedResultShape.push_back(getPaddedDimSize(
        resultType.getDimSize(dim), outDimShardings[dim].getShardedSize(mesh)));
  }

  auto manualComp = ManualComputationOp::create(
      rewriter, loc, {resultType.clone(paddedResultShape)}, {divisibleInput},
      TensorShardingPerValueAttr::get(rewriter.getContext(), {inSharding}),
      TensorShardingPerValueAttr::get(
          rewriter.getContext(),
          {outSharding.replaceUnreducedAxes(reductionAxes, ReductionOp::SUM)}),
      manualAxes);
  Region& body = manualComp.getBody();
  body.emplaceBlock();
  Value local = body.addArgument(resultType.clone(localInputShape), loc);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&body.front());

    // Combine local slicing for source dims and unsharded dims into one slice.
    SmallVector<int64_t> localStarts(rank, 0);
    SmallVector<int64_t> localLimits = localInputShape;
    SmallVector<int64_t> localStrides(rank, 1);
    bool needsLocalSlice = false;
    for (const SourceDim& sourceDim : sourceDims) {
      int64_t dim = sourceDim.dim;
      int64_t localLimit = sourceDim.localStart + resultType.getDimSize(dim);
      if (sourceDim.localStart != 0 || localLimit != localInputShape[dim]) {
        localStarts[dim] = sourceDim.localStart;
        localLimits[dim] = localLimit;
        needsLocalSlice = true;
      }
    }
    for (int64_t dim = 0; dim < rank; ++dim) {
      if (inSharding.getDimSharding(dim).getShardedSize(mesh) > 1) {
        continue;
      }
      int64_t stride = strides[dim];
      if (starts[dim] != 0 || limits[dim] != localInputShape[dim] ||
          stride != 1) {
        localStarts[dim] = starts[dim];
        localLimits[dim] = limits[dim];
        localStrides[dim] = stride;
        needsLocalSlice = true;
      }
    }
    if (needsLocalSlice) {
      SmallVector<int64_t> localResultShape(rank);
      for (int64_t dim = 0; dim < rank; ++dim) {
        localResultShape[dim] = llvm::divideCeil(
            localLimits[dim] - localStarts[dim], localStrides[dim]);
      }
      local = stablehlo::SliceOp::create(
          rewriter, loc, resultType.clone(localResultShape), local,
          rewriter.getDenseI64ArrayAttr(localStarts),
          rewriter.getDenseI64ArrayAttr(localLimits),
          rewriter.getDenseI64ArrayAttr(localStrides));
    }

    Value deviceId = createDeviceId(loc, state);
    Value isSource;
    for (const SourceDim& sourceDim : sourceDims) {
      Value isSourceInDim = stablehlo::CompareOp::create(
          rewriter, loc,
          convertPartitionIdToIdInGroup(
              loc, deviceId, mesh, inSharding.getDimSharding(sourceDim.dim),
              rewriter),
          createScalarIntConstant(loc, rewriter.getI32Type(),
                                  sourceDim.sourceShard, rewriter),
          stablehlo::ComparisonDirection::EQ);
      isSource = isSource ? stablehlo::AndOp::create(rewriter, loc, isSource,
                                                     isSourceInDim)
                          : isSourceInDim;
    }
    Value masked = stablehlo::SelectOp::create(
        rewriter, loc, isSource, local,
        createZeroConstant(loc, local.getType(), rewriter));
    ReturnOp::create(rewriter, loc, masked);
  }

  Value result =
      AllReduceOp::create(rewriter, loc, manualComp.getResult(0), reductionAxes,
                          ReductionOp::SUM, outSharding);
  result = sliceHighSideToType(loc, result, resultType, outSharding, rewriter);
  rewriter.replaceOp(sliceOp, result);
  return true;
}

// Implements a sharded slice operation using HALO exchange for non-uniform
// dimensions as follows:
//
// 1. Align logical input shard sizes via high-side padding.
// 2. Use HALO exchange to implement sharded slice dimensions:
//    - Concatenate the left neighbor shard, self shard, and right neighbor
//      shard along the sharded dimension.
//    - Pad the concatenated buffer by sOut.
//    - Slice out a local segment of shape sOut using a dynamic offset computed
//      on-device via partitionId.
//    - A multi-hop dimension that reads a single input shard is instead sliced
//      on that shard, which sends each output shard its piece.
// 3. Implement replicated slice dimensions:
// 4. Trim final tensor shape to match expected output shape.
LogicalResult handleSliceOp(stablehlo::SliceOp sliceOp,
                            ResolutionState& state) {
  IRRewriter& rewriter = state.rewriter;
  SymbolTable& symbolTable = state.symbolTable;

  Value origInput = sliceOp.getOperand();
  TensorShardingAttr inSharding = getSharding(origInput);
  auto origInputType = mlir::dyn_cast<RankedTensorType>(origInput.getType());
  if (isFullyReplicated(inSharding) || !origInputType) {
    return success();
  }

  MeshAttr mesh = inSharding.getMesh(symbolTable);
  if (!mesh || mesh.isSingleDevice()) {
    return success();
  }

  DataExchangeInfo info =
      getSliceDataExchangeInfo(sliceOp, inSharding, mesh, origInputType);
  if (info.manualAxes.empty() || !info.needsComm()) {
    return success();
  }
  if (trySliceSingleSourceViaAllReduce(sliceOp, inSharding, mesh, info,
                                       state)) {
    return success();
  }
  if (!canUseHalo(info)) {
    return failure();
  }

  Location loc = sliceOp.getLoc();
  rewriter.setInsertionPoint(sliceOp);
  // Align logical shard sizes via high-side padding.
  Value divisibleInput =
      padHighSideToShape(loc, origInput, info.divisibleInputShape, inSharding,
                         rewriter, /*paddingValue=*/nullptr);

  Value paddingValue =
      createZeroScalarConstant(loc, origInputType.getElementType(), rewriter);

  int64_t rank = origInputType.getRank();
  SmallVector<int64_t> edgePaddingLow;
  edgePaddingLow.reserve(rank);
  for (int64_t dim = 0; dim < rank; ++dim) {
    // Unsharded dimensions are sliced in postProcess (handleLocalSliceDims)
    // and do not participate in HALO exchange padding.
    if (inSharding.getDimShardings()[dim].getShardedSize(mesh) <= 1) {
      edgePaddingLow.push_back(0);
      continue;
    }
    int64_t start = sliceOp.getStartIndices()[dim];
    edgePaddingLow.push_back(-start);
  }

  auto postProcess = [&](Value exchangedLocal, Value /*localPaddingValue*/,
                         RankedTensorType /*unused paddedGlobalResultType*/,
                         ResolutionState& state) -> Value {
    return handleLocalSliceDims(loc, exchangedLocal, inSharding, mesh,
                                info.manualAxes, sliceOp.getStartIndices(),
                                sliceOp.getLimitIndices(), sliceOp.getStrides(),
                                state);
  };

  Value result = haloDataExchange(
      loc, divisibleInput, info.divisibleInputShape, origInputType,
      sliceOp.getType(), inSharding, inSharding, mesh, info.manualAxes,
      paddingValue, edgePaddingLow, info.dimExchanges, sliceOp.getStrides(),
      /*baseDilations=*/{}, postProcess, state);

  // Trim final tensor shape to match expected output shape.
  result =
      sliceHighSideToType(loc, result, sliceOp.getType(), inSharding, rewriter);

  rewriter.replaceOp(sliceOp, result);
  return success();
}

// =============================================================================
// Replication fallback helpers.
// =============================================================================

// Returns true if the convolution spatial dimension spatialDimIdx is a pure
// reduction dimension without sliding-window shifts or window reversal (i.e.,
// output spatial size numWindows[spatialDimIdx] is 1, padding is 0, window
// stride is 1, lhs/rhs dilations are 1, and window reversal is false). When
// false, sharding this spatial reduction dimension cannot be done by a simple
// in-place local convolution followed by all-reduce.
bool isPureSpatialReductionDim(stablehlo::ConvolutionOp convOp,
                               int64_t spatialDimIdx,
                               ArrayRef<int64_t> numWindows) {
  ArrayRef<bool> windowReversal =
      convOp.getWindowReversal().value_or(ArrayRef<bool>());
  if (!windowReversal.empty() && windowReversal[spatialDimIdx]) {
    return false;
  }
  return isWindowPassthroughDim(
      convOp.getPadding(), /*windowDimensions=*/numWindows,
      convOp.getWindowStrides().value_or(ArrayRef<int64_t>()), spatialDimIdx,
      convOp.getLhsDilation().value_or(ArrayRef<int64_t>()),
      convOp.getRhsDilation().value_or(ArrayRef<int64_t>()));
}

// Returns true if factorIdx is a Reduction factor with dual kPermutation
// semantics.
bool isReductionFactorWithPermutationSemantics(stablehlo::ConvolutionOp convOp,
                                               OpShardingRuleAttr rule,
                                               int64_t factorIdx) {
  if (rule.getFactorType(factorIdx) != FactorType::kReduction) {
    return false;
  }
  stablehlo::ConvDimensionNumbersAttr dimNums = convOp.getDimensionNumbers();
  RankedTensorType outType = convOp.getType();
  SmallVector<int64_t> numWindows = llvm::map_to_vector(
      dimNums.getOutputSpatialDimensions(),
      [&](int64_t outDim) { return outType.getDimSize(outDim); });
  for (auto [i, dims] :
       llvm::enumerate(llvm::zip_equal(dimNums.getInputSpatialDimensions(),
                                       dimNums.getKernelSpatialDimensions(),
                                       dimNums.getOutputSpatialDimensions()))) {
    auto [lhsDim, rhsDim, outDim] = dims;
    auto lhsFactors =
        rule.getOperandMapping(0).getDimMappings()[lhsDim].getFactorIndices();
    auto rhsFactors =
        rule.getOperandMapping(1).getDimMappings()[rhsDim].getFactorIndices();
    if (llvm::is_contained(lhsFactors, factorIdx) &&
        llvm::is_contained(rhsFactors, factorIdx)) {
      // This is a spatial factor.
      if (!isPureSpatialReductionDim(convOp, i, numWindows)) {
        // If the spatial reduction dimension involves sliding windows, padding,
        // or dilation, it has dual kPermutation semantics.
        return true;
      }
    }
  }
  return false;
}

// Returns true if convOp is a grouped convolution whose grouped LHS or RHS
// dimension is composite (i.e. split into a major group factor and a minor
// per-group factor because the per-group size is greater than 1).
bool hasCompositeGroupedConvDims(stablehlo::ConvolutionOp convOp,
                                 OpShardingRuleAttr rule) {
  if (convOp.getBatchGroupCount() <= 1 && convOp.getFeatureGroupCount() <= 1) {
    return false;
  }
  stablehlo::ConvDimensionNumbersAttr dimNums = convOp.getDimensionNumbers();
  int64_t lhsGroupDim = convOp.getBatchGroupCount() > 1
                            ? dimNums.getInputBatchDimension()
                            : dimNums.getInputFeatureDimension();
  int64_t rhsGroupDim = dimNums.getKernelOutputFeatureDimension();
  ArrayRef<int64_t> lhsFactors = rule.getOperandMapping(0)
                                     .getDimMappings()[lhsGroupDim]
                                     .getFactorIndices();
  ArrayRef<int64_t> rhsFactors = rule.getOperandMapping(1)
                                     .getDimMappings()[rhsGroupDim]
                                     .getFactorIndices();
  return lhsFactors.size() > 1 || rhsFactors.size() > 1;
}

// Returns true if factorIdx belongs to a composite grouped convolution
// dimension and cannot be partitioned in-place:
// - Minor (within-group) factors cannot be partitioned in-place because the
//   major group factor precedes them in the single tensor dimension.
// - The major (group) factor can be partitioned in-place iff all operands and
//   results shard it compatibly without overflow axes and the sharded size
//   evenly divides the group count.
bool isUnsupportedGroupedConvFactor(stablehlo::ConvolutionOp convOp,
                                    OpShardingRuleAttr rule, int64_t factorIdx,
                                    const ShardingProjection& projection,
                                    MeshAttr mesh) {
  if (!hasCompositeGroupedConvDims(convOp, rule)) {
    return false;
  }
  stablehlo::ConvDimensionNumbersAttr dimNums = convOp.getDimensionNumbers();
  int64_t lhsGroupDim = convOp.getBatchGroupCount() > 1
                            ? dimNums.getInputBatchDimension()
                            : dimNums.getInputFeatureDimension();
  int64_t rhsGroupDim = dimNums.getKernelOutputFeatureDimension();
  ArrayRef<int64_t> lhsFactors = rule.getOperandMapping(0)
                                     .getDimMappings()[lhsGroupDim]
                                     .getFactorIndices();
  ArrayRef<int64_t> rhsFactors = rule.getOperandMapping(1)
                                     .getDimMappings()[rhsGroupDim]
                                     .getFactorIndices();
  if (!llvm::is_contained(lhsFactors, factorIdx) &&
      !llvm::is_contained(rhsFactors, factorIdx)) {
    return false;
  }

  // In a grouped convolution, the major factor on both lhsGroupDim and
  // rhsGroupDim is the group count factor; any other factor on those dimensions
  // is a minor (within-group) factor.
  int64_t groupFactorIdx = lhsFactors.front();
  SDY_CHECK_EQ(groupFactorIdx, rhsFactors.front());
  if (factorIdx != groupFactorIdx) {
    // Minor (within-group) factor: cannot be partitioned in-place.
    return true;
  }

  // Major (group) factor: check that it has no overflow axes, is sharded
  // compatibly across operands/results, and evenly divides groupCount.
  for (const TensorFactorShardings& tensorFactorSharding :
       llvm::concat<const TensorFactorShardings>(projection.getOperands(),
                                                 projection.getResults())) {
    auto it = tensorFactorSharding.factorIndexToSharding.find(groupFactorIdx);
    if (it != tensorFactorSharding.factorIndexToSharding.end() &&
        !it->second.overflowAxes.empty()) {
      return true;
    }
  }
  std::optional<ArrayRef<AxisRefAttr>> compatibleAxes =
      getCompatibleFactorSharding(projection, groupFactorIdx);
  if (!compatibleAxes) {
    return true;
  }
  int64_t groupCount =
      std::max(convOp.getBatchGroupCount(), convOp.getFeatureGroupCount());
  return groupCount % getTotalAxesSize(*compatibleAxes, mesh) != 0;
}

// Returns the dimension of operand 0 mapped to factorIndex, or std::nullopt if
// factorIndex does not appear in operand 0's dimension mappings.
std::optional<int64_t> getOperand0DimForFactor(OpShardingRuleAttr rule,
                                               int64_t factorIndex) {
  if (rule.getNumOperands() == 0) {
    return std::nullopt;
  }
  for (auto [dimIdx, dimMapping] :
       llvm::enumerate(rule.getOperandMapping(0).getDimMappings())) {
    if (llvm::is_contained(dimMapping.getFactorIndices(), factorIndex)) {
      return dimIdx;
    }
  }
  return std::nullopt;
}

// Returns true if factorIdx belongs to a communication-free spatial dimension
// of convOp (whether mapped to LHS, output, or both, including composite
// window-size/num-windows factors). Callers must check
// hasSupportedConvolutionTypes first.
bool isCommFreeConvolutionSpatialFactor(
    stablehlo::ConvolutionOp convOp, OpShardingRuleAttr rule, int64_t factorIdx,
    ArrayRef<TensorShardingAttr> inShardings,
    ArrayRef<TensorShardingAttr> outShardings, MeshAttr mesh) {
  SDY_CHECK_EQ(inShardings.size(), 2);
  SDY_CHECK_EQ(outShardings.size(), 1);
  stablehlo::ConvDimensionNumbersAttr dimNums = convOp.getDimensionNumbers();
  ArrayRef<int64_t> inSpatialDims = dimNums.getInputSpatialDimensions();
  ArrayRef<int64_t> outSpatialDims = dimNums.getOutputSpatialDimensions();
  for (auto [spatialIdx, dims] :
       llvm::enumerate(llvm::zip_equal(inSpatialDims, outSpatialDims))) {
    auto [lhsDim, outDim] = dims;
    bool inLhs = llvm::is_contained(
        rule.getOperandMapping(0).getDimMappings()[lhsDim].getFactorIndices(),
        factorIdx);
    bool inOut = llvm::is_contained(
        rule.getResultMapping(0).getDimMappings()[outDim].getFactorIndices(),
        factorIdx);
    if (inLhs || inOut) {
      return isCommunicationFreeConvolutionSpatialDim(
          spatialIdx, convOp, inShardings[0], inShardings[1], outShardings[0],
          mesh);
    }
  }
  return false;
}

// Returns true if factorIdx maps to a communication-free dimension of rwOp.
// Callers must check hasSupportedReduceWindowTypes first.
bool isCommFreeReduceWindowFactor(stablehlo::ReduceWindowOp rwOp,
                                  OpShardingRuleAttr rule, int64_t factorIdx,
                                  ArrayRef<TensorShardingAttr> inShardings,
                                  ArrayRef<TensorShardingAttr> outShardings,
                                  MeshAttr mesh) {
  std::optional<int64_t> dimIdx = getOperand0DimForFactor(rule, factorIdx);
  return dimIdx && isCommunicationFreeReduceWindowDim(
                       *dimIdx, rwOp, inShardings, outShardings, mesh);
}

void resolvePermutationFactorsViaReplication(Operation* op,
                                             OpShardingRuleAttr rule,
                                             ResolutionState& state) {
  SmallVector<TensorShardingAttr> inShardings = getShardings(op->getOperands());
  SmallVector<TensorShardingAttr> outShardings = getShardings(op->getResults());
  std::optional<StringRef> meshName =
      getCommonMeshName(inShardings, outShardings, state.symbolTable, true);
  if (!meshName) {
    return;
  }
  MeshOp meshOp = getMeshOp(state.symbolTable, *meshName);
  if (!meshOp) {
    return;
  }
  MeshAttr mesh = meshOp.getMesh();
  if (mesh.isSingleDevice()) {
    return;
  }

  ShardingProjection projection = ShardingProjection::build(
      inShardings, outShardings, rule, mesh, /*closedIfMissing=*/true);
  UpdateTensorShardings update(op->getNumOperands(), op->getNumResults());

  auto convOp = dyn_cast<stablehlo::ConvolutionOp>(op);
  bool hasSupportedConvTypes =
      convOp && hasSupportedConvolutionTypes(convOp, state.rewriter);
  auto rwOp = dyn_cast<stablehlo::ReduceWindowOp>(op);
  bool hasSupportedRwTypes = rwOp && hasSupportedReduceWindowTypes(rwOp);
  SmallVector<AxisRefAttr> removedReductionAxes;
  for (int64_t i = 0; i < rule.getNumFactors(); ++i) {
    // Keep communication-free convolution spatial factors (including composite
    // kReduction/kPermutation factors when numWindows < windowSize) sharded
    // without touching removedReductionAxes.
    if (hasSupportedConvTypes &&
        isCommFreeConvolutionSpatialFactor(convOp, rule, i, inShardings,
                                           outShardings, mesh)) {
      continue;
    }
    // Replicate permutation factors when halo exchange is disabled, unless the
    // slice, pad, reduce_window, convolution, or dynamic-update-slice dimension
    // is communication-free. For concatenate and select_and_scatter, also
    // replicate their need-replication factors when halo exchange is disabled
    // (or falls back).
    //
    // For convolution, we also replicate unsupported parallel
    // group-conv-factors.
    bool isReplicatedFactor =
        rule.getFactorType(i) == FactorType::kPermutation ||
        (isa<stablehlo::ConcatenateOp, stablehlo::SelectAndScatterOp>(op) &&
         rule.getFactorType(i) == FactorType::kNeedReplication);
    if (convOp &&
        (isReductionFactorWithPermutationSemantics(convOp, rule, i) ||
         isUnsupportedGroupedConvFactor(convOp, rule, i, projection, mesh))) {
      isReplicatedFactor = true;
      if (rule.getFactorType(i) == FactorType::kReduction) {
        for (const TensorFactorShardings& operandSharding :
             projection.getOperands()) {
          auto it = operandSharding.factorIndexToSharding.find(i);
          if (it != operandSharding.factorIndexToSharding.end()) {
            llvm::append_range(removedReductionAxes, it->second.axisRefs);
            llvm::append_range(removedReductionAxes, it->second.overflowAxes);
          }
        }
      }
    }
    if (!isReplicatedFactor) {
      continue;
    }
    if (auto sliceOp = dyn_cast<stablehlo::SliceOp>(op)) {
      SDY_CHECK(inShardings[0] == outShardings[0]);
      if (isCommunicationFreeSliceDim(i, sliceOp, inShardings[0], mesh)) {
        continue;
      }
    }
    if (auto padOp = dyn_cast<stablehlo::PadOp>(op)) {
      if (isCommunicationFreePadDim(i, padOp, inShardings[0], mesh)) {
        continue;
      }
    }
    if (hasSupportedRwTypes &&
        isCommFreeReduceWindowFactor(rwOp, rule, i, inShardings, outShardings,
                                     mesh)) {
      continue;
    }
    if (auto dusOp = dyn_cast<stablehlo::DynamicUpdateSliceOp>(op)) {
      std::optional<int64_t> dimIdx = getOperand0DimForFactor(rule, i);
      // DynamicUpdateSliceOp must have a single use so the intermediate reshard
      // inserted during permutation factor resolution has a single use, which
      // is required for ReshardOfReshardPattern to fold it with the user
      // reshard.
      bool singleUserReplicatesDim = false;
      if (dimIdx && dusOp->hasOneUse()) {
        auto reshardOp = dyn_cast<ReshardOp>(*dusOp->user_begin());
        singleUserReplicatesDim =
            reshardOp &&
            reshardOp.getSharding().getDimSharding(*dimIdx).emptyAxes();
      }
      if (dimIdx && !singleUserReplicatesDim &&
          isCommunicationFreeDynamicUpdateSliceDim(*dimIdx, dusOp,
                                                   inShardings[0], mesh)) {
        continue;
      }
    }

    update |= projection.updateSharding(i, /*axes=*/{}, /*overflowAxes=*/{});
  }

  SmallVector<AllReduceOp> survivingAllReduces;
  if (!removedReductionAxes.empty() && !outShardings.empty() &&
      outShardings[0]) {
    TensorShardingAttr oldOutSharding = outShardings[0];
    ArrayRef<AxisRefAttr> oldUnreduced = oldOutSharding.getUnreducedAxes();
    if (!oldUnreduced.empty()) {
      SmallVector<AxisRefAttr> newUnreduced;
      for (AxisRefAttr axis : oldUnreduced) {
        SmallVector<AxisRefAttr> curAxes = {axis};
        for (AxisRefAttr removed : removedReductionAxes) {
          SmallVector<AxisRefAttr> nextAxes;
          for (AxisRefAttr cur : curAxes) {
            if (!cur.overlaps(removed)) {
              nextAxes.push_back(cur);
              continue;
            }
            if (auto prefix = cur.getPrefixWithoutOverlap(removed)) {
              nextAxes.push_back(*prefix);
            }
            if (auto suffix = cur.getSuffixWithoutOverlap(removed, mesh)) {
              nextAxes.push_back(*suffix);
            }
          }
          curAxes = std::move(nextAxes);
        }
        llvm::append_range(newUnreduced, curAxes);
      }
      if (newUnreduced != oldUnreduced) {
        // Remove the replicated reduction axes from the op's result unreduced
        // sharding annotation and update/remove reachable downstream
        // sdy.all_reduce users before inserting explicit reshards.
        SDY_CHECK(oldOutSharding.getReductionOp() == ReductionOp::SUM);
        outShardings[0] = oldOutSharding.replaceUnreducedAxes(newUnreduced);
        sdy::setShardings(op, outShardings[0]);
        projection.getMutableResult(0).unreducedAxes = newUnreduced;
        for (SmallVector<Operation*> worklist(op->getResult(0).getUsers());
             !worklist.empty();) {
          if (auto allReduceOp = dyn_cast<AllReduceOp>(worklist.pop_back_val());
              allReduceOp &&
              getAxisSetDiff(allReduceOp.getReductionAxes(), oldUnreduced, mesh)
                  .empty()) {
            llvm::append_range(worklist, allReduceOp->getUsers());
            SmallVector<AxisRefAttr> stepAxes = getAxisSetDiff(
                allReduceOp.getReductionAxes(), removedReductionAxes, mesh);
            if (stepAxes.empty()) {
              allReduceOp.replaceAllUsesWith(allReduceOp.getTensor());
              allReduceOp->dropAllReferences();
              state.opsToErase.push_back(allReduceOp);
            } else {
              allReduceOp.setReductionAxesAttr(
                  AxisRefListAttr::get(op->getContext(), stepAxes));
              allReduceOp.setOutShardingAttr(
                  allReduceOp.getOutSharding().replaceUnreducedAxes(
                      getAxisSetDiff(getUnreducedAxes(allReduceOp),
                                     removedReductionAxes, mesh)));
              survivingAllReduces.push_back(allReduceOp);
            }
          }
        }
      }
    }
  }

  if (update.updateOperands.any() || update.updateResults.any()) {
    insertExplicitReshards(op, inShardings, outShardings, projection, update,
                           state.rewriter, rule, state.symbolTable, meshOp);
    if (ReshardOp reshardOp =
            !survivingAllReduces.empty() && update.updateResults.test(0)
                ? survivingAllReduces[0].getTensor().getDefiningOp<ReshardOp>()
                : nullptr) {
      // Move or clone the result reshard after surviving sdy.all_reduce ops so
      // that sdy.reshard operates on reduced tensors where possible.
      TensorShardingAttr preReshardSharding = getSharding(op->getResult(0));
      for (AllReduceOp remainingAllReduceOp : survivingAllReduces) {
        if (remainingAllReduceOp.getTensor() == reshardOp.getResult()) {
          remainingAllReduceOp.getTensorMutable().assign(reshardOp.getInput());
        }
        ArrayRef<AxisRefAttr> unreducedAxes =
            getUnreducedAxes(remainingAllReduceOp);
        remainingAllReduceOp.setOutShardingAttr(
            preReshardSharding.replaceUnreducedAxes(unreducedAxes));
        SmallVector<OpOperand*> externalUses;
        for (OpOperand& use : remainingAllReduceOp->getUses()) {
          if (!llvm::is_contained(survivingAllReduces, use.getOwner())) {
            externalUses.push_back(&use);
          }
        }
        if (externalUses.empty()) {
          continue;
        }
        state.rewriter.setInsertionPointAfter(remainingAllReduceOp);
        auto newReshardOp = sdy::ReshardOp::create(
            state.rewriter, reshardOp.getLoc(),
            remainingAllReduceOp.getResult(),
            reshardOp.getSharding().replaceUnreducedAxes(unreducedAxes));
        for (OpOperand* use : externalUses) {
          use->set(newReshardOp);
        }
      }
      if (reshardOp.use_empty()) {
        state.opsToErase.push_back(reshardOp);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// The module pass.
// -----------------------------------------------------------------------------

// Returns the maximum channel ID in moduleOp plus one.
int64_t getNextChannelId(ModuleOp moduleOp) {
  int64_t maxChannelId = 0;
  moduleOp->walk([&](Operation* op) {
    if (auto channelHandle =
            op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle")) {
      maxChannelId = std::max(maxChannelId, channelHandle.getHandle());
    }
  });
  return maxChannelId + 1;
}

struct ShardyResolvePermutationFactorsPass
    : public impl::ShardyResolvePermutationFactorsPassBase<
          ShardyResolvePermutationFactorsPass> {
  using ShardyResolvePermutationFactorsPassBase::
      ShardyResolvePermutationFactorsPassBase;

 protected:
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    IRRewriter rewriter(moduleOp);
    SymbolTable symbolTable(moduleOp);
    MeshCache meshCache;

    // Populate the cache with existing meshes in the module.
    for (auto meshOp : moduleOp.getOps<MeshOp>()) {
      meshCache[meshOp.getMesh()] = meshOp;
    }

    int64_t nextChannelId = getNextChannelId(moduleOp);
    ResolutionState state{rewriter,      symbolTable,  meshCache,
                          nextChannelId, replicaCount, partitionCount};

    if (enableHaloExchange) {
      mergePadAndSliceOps(moduleOp, rewriter, symbolTable);
    }

    // Walk the module to resolve permutation factors for each op.
    moduleOp.walk([&](Operation* op) {
      // Skip terminators and any operations not in the StableHLO dialect
      // unless they implement PartitioningOpInterface. This prevents "unknown
      // op" warnings for Shardy collectives or return ops.
      auto externalOp = dyn_cast<PartitioningOpInterface>(op);
      if (op->hasTrait<OpTrait::IsTerminator>() ||
          (!inDialect<stablehlo::StablehloDialect>(op) && !externalOp)) {
        return;
      }

      // Ops with special handlers.
      if (auto reshapeOp = dyn_cast<stablehlo::ReshapeOp>(op)) {
        SDY_CHECK(
            succeeded(handleReshapeOp(reshapeOp, enableHaloExchange, state)));
        return;
      }
      if (auto rngOp = dyn_cast<stablehlo::RngBitGeneratorOp>(op)) {
        handleRngBitGeneratorOp(rngOp, rngBitGeneratorUnsafe, state);
        return;
      }

      OpShardingRuleAttr rule = getOrCreateShardingRule(
          op, /*conservativePropagation=*/false,
          /*setShardingRuleOnOp=*/false, shardyGeneratesDeviceCode);
      if (externalOp) {
        rewriter.setInsertionPoint(op);
        if (std::optional<LogicalResult> res =
                externalOp.resolvePermutationFactors(
                    rule, rewriter, state.symbolTable, state.nextChannelId)) {
          if (failed(*res)) {
            signalPassFailure();
          }
          return;
        }
      }
      if (!rule || rule.isCustom()) {
        return;
      }

      // Identify if the op defines any factor that needs resolution:
      // permutation factors, dual-semantics convolution factors, composite
      // grouped convolution dimensions, or concatenating factors.
      auto convOp = dyn_cast<stablehlo::ConvolutionOp>(op);
      auto shouldResolveFactor = [&](int64_t i) {
        if (rule.getFactorType(i) == FactorType::kPermutation) {
          return true;
        }
        if (isa<stablehlo::ConcatenateOp>(op)) {
          // We don't check whether the concatenate operands are slices, because
          // if they aren't the factor is true kNeedReplication and is already
          // replicated.
          return rule.getFactorType(i) == FactorType::kNeedReplication;
        }
        return convOp &&
               isReductionFactorWithPermutationSemantics(convOp, rule, i);
      };
      if (!(convOp && hasCompositeGroupedConvDims(convOp, rule)) &&
          llvm::none_of(llvm::seq<int64_t>(0, rule.getNumFactors()),
                        shouldResolveFactor)) {
        return;
      }

      // Dispatch to HALO exchange if enabled and implemented for the op.
      if (enableHaloExchange) {
        if (auto sliceOp = dyn_cast<stablehlo::SliceOp>(op);
            sliceOp && sliceOp->hasOneUse()) {
          if (auto userConcat =
                  dyn_cast<stablehlo::ConcatenateOp>(*sliceOp->user_begin());
              userConcat &&
              findRotateRightPattern(userConcat, state.symbolTable)) {
            return;
          }
        }
        bool resolved =
            llvm::TypeSwitch<Operation*, bool>(op)
                .Case([&](stablehlo::ConcatenateOp concatOp) {
                  return succeeded(handleConcatenateOp(concatOp, state));
                })
                .Case([&](stablehlo::ConvolutionOp convolutionOp) {
                  return succeeded(handleConvolutionOp(convolutionOp, state));
                })
                .Case([&](stablehlo::PadOp padOp) {
                  return succeeded(handlePadOp(padOp, state));
                })
                .Case([&](stablehlo::ReduceWindowOp rwOp) {
                  return succeeded(handleReduceWindowOp(rwOp, state));
                })
                .Case([&](stablehlo::ReverseOp reverseOp) {
                  return succeeded(handleReverseOp(reverseOp, state));
                })
                .Case([&](stablehlo::SelectAndScatterOp selectAndScatterOp) {
                  return succeeded(
                      handleSelectAndScatterOp(selectAndScatterOp, state));
                })
                .Case([&](stablehlo::SliceOp sliceOp) {
                  return succeeded(handleSliceOp(sliceOp, state));
                })
                .Default(false);
        if (resolved) {
          return;
        }
      }

      // Otherwise, use a generic resolution based on explicit reshards.
      resolvePermutationFactorsViaReplication(op, rule, state);
    });
    llvm::SmallPtrSet<Operation*, 16> erased;
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation* opToErase : state.opsToErase) {
        if (!erased.contains(opToErase) && opToErase->use_empty()) {
          rewriter.eraseOp(opToErase);
          erased.insert(opToErase);
          changed = true;
        }
      }
    }
  }
};

}  // namespace
}  // namespace sdy
}  // namespace mlir
