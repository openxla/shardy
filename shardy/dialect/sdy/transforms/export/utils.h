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

#ifndef SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_UTILS_H_
#define SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_UTILS_H_

#include <cstdint>
#include <limits>
#include <list>
#include <optional>
#include <utility>

#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

constexpr int64_t kCrossPartitionChannelHandleType = 1;

using OptionalAxisRef = std::optional<AxisRefAttr>;

// We use an std::list so we can pop from the front, back, and with a specific
// iterator at constant time.
using AxisList = std::list<AxisRefAttr>;

// Returns a vector of `InnerAxisList` per dimension from the given `sharding`.
template <class InnerAxisList>
SmallVector<InnerAxisList> getAxesPerDim(TensorShardingAttr sharding) {
  SmallVector<InnerAxisList> axesPerDim;
  axesPerDim.reserve(sharding.getRank());
  for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
    axesPerDim.emplace_back(dimSharding.axis_begin(), dimSharding.axis_end());
  }
  return axesPerDim;
}

// In case an axis A in `axes` overlaps but isn't equal to an axis B in
// `orderedOtherAxes`, decomposes A into 1-3 sub-axes (overlap and
// non-overlapping prefix and suffix), and replaces A with the decomposed
// sub-axes that form it.
void alignSubAxesByDecomposition(AxisList& axes,
                                 ArrayRef<AxisRefAttr> orderedOtherAxes,
                                 MeshAttr mesh);

// For every dimension d, calls
// `alignSubAxesByDecomposition(axesPerDim[d], orderedOtherAxes, mesh)`.
void alignSubAxesByDecomposition(SmallVector<AxisList>& axesPerDim,
                                 ArrayRef<AxisRefAttr> orderedOtherAxes,
                                 MeshAttr mesh);

// In case two `AxisRefAttr` in `inAxesPerDim` and `outAxesPerDim` respectively
// overlap but aren't equal, decomposes them into up to three sub-axes (overlap
// and non-overlapping prefix and suffix), and replaces each original axis with
// the decomposed sub-axes that form it.
void alignSubAxesByDecomposition(SmallVector<AxisList>& inAxesPerDim,
                                 SmallVector<AxisList>& outAxesPerDim,
                                 MeshAttr mesh);

// Returns a copy of `sharding` with its dimension axes updated to `axesPerDim`.
// Preserves all other properties of the sharding (replicated axes, unreduced
// axes, reduction op, and per-dimension priorities/closedness).
TensorShardingAttr updateSharding(TensorShardingAttr sharding,
                                  ArrayRef<AxisList> axesPerDim);

// Returns true if the slice operation on the given dimension is
// "communication-free". A slice is communication-free if it is not sharded, or
// if it is sharded but the slice starts at index 0, has a stride of 1, and
// either the result dimension size is 1 or the reduction in size does not cross
// any sharding boundaries.
//
// This routine assumes both the operand and result have the same sharding. In
// such cases, even if the shard is not divisible, we can simply pad the operand
// then perform a slice op on each device.
bool isCommunicationFreeSliceDim(int64_t dimIdx, stablehlo::SliceOp sliceOp,
                                 TensorShardingAttr sharding, MeshAttr mesh);

// Returns true if the pad operation on the given dimension is
// "communication-free". A pad is communication-free if it is not sharded, or if
// every shard's output slice only reads input elements already local to that
// shard.
bool isCommunicationFreePadDim(int64_t dimIdx, stablehlo::PadOp padOp,
                               TensorShardingAttr sharding, MeshAttr mesh);

// Returns true if a sharded window dimension is communication-free, meaning
// every shard's real output elements in [0, outDimSize) only read real input
// elements in [0, inDimSize) already local to that shard.
//
// This contract is evaluated on the pre-padding op and is not invariant across
// sdy-pad-for-divisibility, which may normalize stride to 1 when origOut == 1
// or pad origIn < paddedIn and origOut < paddedOut.
bool isCommunicationFreeWindowDim(int64_t shardCount, int64_t inDimSize,
                                  int64_t outDimSize, int64_t windowDimSize,
                                  int64_t stride, int64_t winDilation,
                                  int64_t baseDilation, int64_t padLow);

// Returns true if dimension dimIdx of rwOp is communication-free under
// inShardings and outShardings (requiring all inputs and results to share the
// same axes along dimIdx). inShardings may optionally include trailing
// init-value shardings matching rwOp.getOperands(). Follows the pre-padding
// contract of isCommunicationFreeWindowDim.
bool isCommunicationFreeReduceWindowDim(
    int64_t dimIdx, stablehlo::ReduceWindowOp rwOp,
    ArrayRef<TensorShardingAttr> inShardings,
    ArrayRef<TensorShardingAttr> outShardings, MeshAttr mesh);

// Returns true if spatial dimension spatialIdx of convOp is communication-free
// under lhsSharding, rhsSharding, and outSharding (with the kernel spatial
// dimension unsharded and LHS/output spatial axes matching). Follows the
// pre-padding contract of isCommunicationFreeWindowDim.
bool isCommunicationFreeConvolutionSpatialDim(int64_t spatialIdx,
                                              stablehlo::ConvolutionOp convOp,
                                              TensorShardingAttr lhsSharding,
                                              TensorShardingAttr rhsSharding,
                                              TensorShardingAttr outSharding,
                                              MeshAttr mesh);

// Returns the dilated dimension size after inserting interior padding elements
// between each pair of adjacent elements, handling size <= 1 safely.
inline int64_t getDilatedDimSize(int64_t size, int64_t interior) {
  return size <= 1 ? size : size + (size - 1) * interior;
}

// Returns the inclusive undilated input index range [start, limit] covering
// the dilated interval [dilatedStart, dilatedStart + dilatedWidth - 1] under
// baseDilation (>= 1). Returns an empty range (start > limit) when
// dilatedWidth <= 0 or no undilated element falls inside the interval.
inline std::pair<int64_t, int64_t> getUndilatedInputRange(
    int64_t dilatedStart, int64_t dilatedWidth, int64_t baseDilation) {
  int64_t start = llvm::divideCeilSigned(dilatedStart, baseDilation);
  if (dilatedWidth <= 0) {
    return {start, start - 1};
  }
  int64_t limit =
      llvm::divideFloorSigned(dilatedStart + dilatedWidth - 1, baseDilation);
  return {start, limit};
}

// Returns true if `dusOp` can be executed on `dimIdx` without cross-shard
// communication (i.e. the update slice fits within a single shard).
bool isCommunicationFreeDynamicUpdateSliceDim(
    int64_t dimIdx, stablehlo::DynamicUpdateSliceOp dusOp,
    TensorShardingAttr operandSharding, MeshAttr mesh);

// Converts an SDY MeshAttr to a StableHLO MeshAttr.
mlir::stablehlo::MeshAttr convertMeshAttr(MeshAttr sdyMesh);

// Returns true if the device ID should be derived from partition ID (i.e.,
// partitionCount > 1 or replicaCount == 1).
//
// TODO(b/545097355): support replica_count > 1 && partition_count > 1.
bool usePartitionId(int64_t replicaCount, int64_t partitionCount);

// Returns a scalar ui32 tensor containing the device ID. Currently, the device
// ID is either replica ID or partition ID, depending on the replica count and
// partition count.
//
// TODO(b/545097355): support replica_count > 1 && partition_count > 1.
Value getDeviceId(Location loc, int64_t replicaCount, int64_t partitionCount,
                  OpBuilder& rewriter);

// Returns a channel handle with handle = nextChannelId++ and type = 1
// (CROSS_PARTITION) if usePartitionId is true. Otherwise returns nullptr (to
// perform cross-replica communication without channel handle).
mlir::stablehlo::ChannelHandleAttr getChannelHandle(MLIRContext* ctx,
                                                    int64_t replicaCount,
                                                    int64_t partitionCount,
                                                    int64_t& nextChannelId);

// Returns true if mesh is non-null, non-empty, and not single-device. In
// SPMD, we assume there are only two kinds of non-empty mesh: single-device
// meshes (isSingleDevice()) and all-device meshes covering all SPMD devices.
bool isAllDeviceMesh(MeshAttr mesh);

// Returns the first all-device MeshOp found in moduleOp, or nullptr if none
// exists.
MeshOp getGlobalMeshOp(ModuleOp moduleOp);

// Returns a closed fully-replicated sharding of rank on globalMeshOp, or null
// if globalMeshOp is null.
TensorShardingAttr getGlobalReplicatedSharding(int64_t rank,
                                               MeshOp globalMeshOp);

// Returns true if sharding is non-null, fully replicated without unreduced
// axes, and references or matches globalMeshOp.
bool isReplicatedOnGlobalMesh(TensorShardingAttr sharding, MeshOp globalMeshOp);

// Returns the logical index of the shard that the given device (`deviceId`)
// resides in, along a dimension sharded by the provided `axes`.
// This "shard index" ranges is [0, (TotalShardCount - 1)] and identifies
// the device's position in the logical grid formed by the sharding axes.
int64_t getShardIndex(int64_t deviceId, MeshAttr mesh,
                      ArrayRef<AxisRefAttr> axes);

// Returns the padded RankedTensorType where each sharded dimension of `type`
// is padded to be divisible by its shard count along the specified axes (or all
// axes in `sharding` if `allowedAxes` is null). If the type is already
// divisible, not a RankedTensorType, or un-sharded, returns `type`.
Type getDivisiblePaddedType(
    Type type, TensorShardingAttr sharding, MeshAttr mesh,
    const llvm::DenseSet<StringRef>* allowedAxes = nullptr);
// Same as above, but takes a SymbolTable to retrieve the MeshAttr from.
Type getDivisiblePaddedType(
    Type type, TensorShardingAttr sharding, const SymbolTable& symbolTable,
    const llvm::DenseSet<StringRef>* allowedAxes = nullptr);

// Returns the padded RankedTensorType where each dimension `d` of `globalType`
// is padded to be divisible by the least common multiple (LCM) of its shard
// counts in `inSharding` and `outSharding` along dimension `d`.
// If `globalType` is already divisible or neither sharding shards dimension
// `d`, the dimension size is unchanged.
RankedTensorType getDivisiblePaddedType(RankedTensorType globalType,
                                        TensorShardingAttr inSharding,
                                        TensorShardingAttr outSharding,
                                        MeshAttr mesh);

// Returns the FlatSymbolRefAttr for meshOrRef if it is already a symbol
// reference, finds a matching existing MeshOp for an inlined MeshAttr, or
// creates a new MeshOp in the module.
FlatSymbolRefAttr getOrCreateMeshSymbol(Location loc, ModuleOp module,
                                        Attribute meshOrRef,
                                        SymbolTable& symbolTable);

// Same as above, retrieving location and parent ModuleOp from `op`.
FlatSymbolRefAttr getOrCreateMeshSymbol(Operation* op, Attribute meshOrRef,
                                        SymbolTable& symbolTable);

// Converts an SDY AxisRefAttr to a StableHLO AxisRefAttr.
mlir::stablehlo::AxisRefAttr convertAxisRefAttr(AxisRefAttr sdyAxisRef);
// Information about an independent contiguous group of dimensions in a reshape
// whose input and output volumes match. Classifies the sub-transform as
// pass-through, split, or combine to determine communication and padding needs.
struct ReshapeGroupInfo {
  int64_t inStartDim = 0;
  int64_t inLastDim = 0;
  int64_t outStartDim = 0;
  int64_t outLastDim = 0;
  int64_t numInNontrivialDims = 0;
  int64_t numOutNontrivialDims = 0;

  int64_t getInIndivisibleDim() const { return inLastDim - 1; }
  int64_t getOutIndivisibleDim() const { return outLastDim - 1; }

  bool isSplit() const {
    return numInNontrivialDims <= 1 && numOutNontrivialDims > 1;
  }
  bool isCombine() const {
    return numInNontrivialDims > 1 && numOutNontrivialDims <= 1;
  }
  bool isPassthrough() const {
    return numInNontrivialDims <= 1 && numOutNontrivialDims <= 1;
  }
  bool isNeither() const {
    return numInNontrivialDims > 1 && numOutNontrivialDims > 1;
  }

  // Returns whether any dimension in this group is indivisible based on padded
  // shapes.
  bool hasIndivisibility(ArrayRef<int64_t> paddedInputShape,
                         ArrayRef<int64_t> paddedOutputShape,
                         RankedTensorType inType,
                         RankedTensorType outType) const;

  // Returns whether any dimension in this group is indivisible based on
  // sharding.
  bool hasIndivisibility(TensorShardingAttr inSharding,
                         TensorShardingAttr outSharding, MeshAttr mesh,
                         RankedTensorType inType,
                         RankedTensorType outType) const;

  // Returns all axis references across input and output dimensions in this
  // group.
  SmallVector<AxisRefAttr> getAllAxisRefs(TensorShardingAttr inSharding,
                                          TensorShardingAttr outSharding) const;

  // Returns the volume (product of dimension sizes) for input dimensions in
  // this group.
  int64_t getInVolume(ArrayRef<int64_t> shape) const;

  // Returns the volume (product of dimension sizes) for output dimensions in
  // this group.
  int64_t getOutVolume(ArrayRef<int64_t> shape) const;
};

// Builds ReshapeGroupInfo instances based on cumulative shape prefix products.
SmallVector<ReshapeGroupInfo> buildReshapeGroupInfos(RankedTensorType inType,
                                                     RankedTensorType outType);

// Checks whether a reshape operation is communication-free, meaning we can
// just apply high pad to the input and the output is correctly padded without
// any halo exchange or data redistribution.
bool isCommunicationFreeReshape(stablehlo::ReshapeOp reshapeOp,
                                TensorShardingAttr inSharding,
                                TensorShardingAttr outSharding, MeshAttr mesh,
                                RankedTensorType inputType,
                                RankedTensorType outputType,
                                ArrayRef<ReshapeGroupInfo> reshapeGroups);

bool isCommunicationFreeReshape(stablehlo::ReshapeOp reshapeOp,
                                TensorShardingAttr inSharding,
                                TensorShardingAttr outSharding, MeshAttr mesh,
                                RankedTensorType inputType,
                                RankedTensorType outputType);

// Slices the high side of `operand` starting at zero with unit strides to match
// `targetType`. If `operand` already matches `targetType`, returns `operand`.
// Attaches `sharding` to the created slice op if non-null.
Value sliceHighSideToType(Location loc, Value operand, Type targetType,
                          TensorShardingAttr sharding, OpBuilder& builder);

// Returns a zero attribute for any ShapedType or scalar Type, including real
// integer, real float, and all ComplexType elements (complex<f32>,
// complex<bf16>, etc.).
Attribute getZeroAttr(Type type, OpBuilder& builder);

// Creates a stablehlo.constant zero matching `type` (scalar or tensor, real or
// complex).
Value createZeroConstant(Location loc, Type type, OpBuilder& builder);

// Creates a 0-rank integer constant of the given integer element type or 0-rank
// tensor type.
Value createScalarIntConstant(Location loc, Type type, int64_t val,
                              OpBuilder& builder);

// Returns true if val cannot fit in a 32-bit signed integer.
inline bool requires64BitOffset(int64_t val) {
  return val > std::numeric_limits<int32_t>::max() ||
         val < std::numeric_limits<int32_t>::min();
}

// Returns true if any value in values cannot fit in a 32-bit signed integer.
inline bool requires64BitOffset(ArrayRef<int64_t> values) {
  return llvm::any_of(values, [](int64_t v) { return requires64BitOffset(v); });
}

// Returns true if type has any dimension that exceeds a 32-bit signed integer.
inline bool requires64BitIndex(Type type) {
  if (auto rankedType = dyn_cast_or_null<RankedTensorType>(type)) {
    return llvm::any_of(rankedType.getShape(), [](int64_t dim) {
      return !ShapedType::isDynamic(dim) &&
             dim > std::numeric_limits<int32_t>::max();
    });
  }
  return false;
}

// Returns i64Type if useI64 is true, else i32Type.
inline Type getIndexOrOffsetType(OpBuilder& builder, bool useI64) {
  return useI64 ? builder.getI64Type() : builder.getI32Type();
}

// Returns true if val can be represented in the integer type elemType.
inline bool canRepresentInt(Type elemType, int64_t val) {
  auto intType = dyn_cast<IntegerType>(elemType);
  if (!intType) {
    return false;
  }
  unsigned bitWidth = intType.getWidth();
  return intType.isUnsigned()
             ? (val >= 0 && llvm::isUIntN(bitWidth, static_cast<uint64_t>(val)))
             : llvm::isIntN(bitWidth, val);
}

// Creates a 2D [numWindowDims, 2] i64 padding attribute from flattened
// [low0, high0, low1, high1, ...] values.
DenseIntElementsAttr makeWindowPaddingAttr(OpBuilder& builder,
                                           ArrayRef<int64_t> padding);

// Returns a 1D DenseIntElementsAttr of the given offsets.
// If useI64 is true (or if omitted and any offset cannot fit in a 32-bit signed
// integer), the attribute has i64 element type, otherwise i32 element type.
DenseIntElementsAttr create1DOffsetsAttr(
    OpBuilder& builder, ArrayRef<int64_t> offsets,
    std::optional<bool> useI64 = std::nullopt);

// Creates a 1D stablehlo.constant tensor of the given offsets.
// If useI64 is true (or if omitted and any offset cannot fit in a 32-bit signed
// integer), the constant has i64 element type, otherwise i32 element type.
Value create1DOffsetsConstant(Location loc, OpBuilder& builder,
                              ArrayRef<int64_t> offsets,
                              std::optional<bool> useI64 = std::nullopt);

// Zero-pads the high side of `operand` to match `targetType`. If `operand`
// already matches `targetType`, returns `operand`. Attaches `sharding` to the
// created pad op if non-null.
Value padHighSideToType(Location loc, Value operand, Type targetType,
                        TensorShardingAttr sharding, OpBuilder& builder,
                        Value paddingValue = nullptr,
                        bool allowSlicePeephole = false);

// Returns the reduction type for a region (e.g., reduce body or scatter update
// computation), or std::nullopt if the region cannot be matched to a supported
// reduction type (SUM, MAX, MIN).
std::optional<ReductionOp> getReductionType(Region& region);

// Returns the reduction type for an operation, or std::nullopt if not
// supported. Defaults to SUM for ops without a region (e.g., Dot, Convolution,
// Gather).
std::optional<ReductionOp> getReductionType(Operation* op);

// Returns the identity attribute for the given element type and reduction op
// (e.g., 0 for SUM, +inf / max_int for MIN, -inf / min_int for MAX), or a null
// Attribute if no identity exists (such as SUM on zeroless f8E8M0FNU or
// MIN/MAX on complex types).
//
// Requires `elementType` to be a float, integer, or complex type.
Attribute getReductionIdentityAttr(Type elementType, ReductionOp reductionOp,
                                   OpBuilder& builder);

// Zero-pads an ElementsAttr from `origType` to `paddedType`. Handles splat
// attributes, dense attributes, and all element types (float, int, complex).
ElementsAttr padElementsAttr(ElementsAttr elementsAttr,
                             RankedTensorType origType,
                             RankedTensorType paddedType);

// Returns true if Shardy's propagation/export pipeline converts the module from
// global to local shapes, meaning the downstream GSPMD partitioner should be
// skipped.
bool shardyGeneratesDeviceCode(bool avoidExportForPartitioning,
                               bool enablePerInstructionPartitioning,
                               PartitionerStage partitionerStage);
bool shardyGeneratesDeviceCode(const PropagationOptions& options);

}  // namespace sdy
}  // namespace mlir

#endif  // SHARDY_DIALECT_SDY_TRANSFORMS_EXPORT_UTILS_H_
