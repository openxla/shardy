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
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/TypeInference.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_PADFORDIVISIBILITYPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {
// Known padding value kinds for generated padding values.
enum class PaddingValueKind { kZero, kOne };

constexpr PaddingValueKind kDefaultPaddingValueKind = PaddingValueKind::kZero;

// Returns a constant for the given PaddingValueKind.
Value createConstant(Location loc, Type elementType, PaddingValueKind kind,
                     OpBuilder& b) {
  auto type = RankedTensorType::get({}, elementType);
  switch (kind) {
    case PaddingValueKind::kZero:
      return createZeroConstant(loc, type, b);
    case PaddingValueKind::kOne:
      if (auto floatType = dyn_cast<FloatType>(elementType)) {
        return stablehlo::ConstantOp::create(
            b, loc,
            DenseElementsAttr::get(type, b.getFloatAttr(elementType, 1.0)));
      }
      return stablehlo::ConstantOp::create(
          b, loc,
          DenseElementsAttr::get(type, b.getIntegerAttr(elementType, 1)));
  }
  llvm_unreachable("invalid PaddingValueKind");
}

// Returns the PaddingValueKind of the given scalar constant, or std::nullopt if
// not a recognized padding value (e.g. 0 or 1).
std::optional<PaddingValueKind> getPaddingValueKind(Value paddingValue) {
  if (matchPattern(paddingValue, m_Zero()) ||
      matchPattern(paddingValue, m_AnyZeroFloat())) {
    return PaddingValueKind::kZero;
  }
  if (matchPattern(paddingValue, m_One()) ||
      matchPattern(paddingValue, m_OneFloat())) {
    return PaddingValueKind::kOne;
  }
  return std::nullopt;
}

class PaddedTypeConverter : public TypeConverter {
 public:
  explicit PaddedTypeConverter(const SymbolTable& symbolTable)
      : symbolTable(symbolTable) {
    addConversion([](Type type) { return type; });

    // Maps a ranked tensor value to its divisible padded type based on its
    // sharding.
    addConversion([&](Value value) -> std::optional<Type> {
      if (auto type = dyn_cast<RankedTensorType>(value.getType())) {
        return getDivisiblePaddedType(type, this->getSharding(value),
                                      symbolTable);
      }
      return std::nullopt;
    });

    auto materialize = [](OpBuilder& b, Type t, ValueRange inputs,
                          Location loc) -> Value {
      return UnrealizedConversionCastOp::create(b, loc, t, inputs).getResult(0);
    };
    addSourceMaterialization(materialize);
    addTargetMaterialization(materialize);
  }

  void populateArgShardings(func::FuncOp funcOp) {
    for (BlockArgument arg : funcOp.getArguments()) {
      if (auto sharding = funcOp.getArgAttrOfType<TensorShardingAttr>(
              arg.getArgNumber(), "sdy.sharding")) {
        argShardings[arg] = sharding;
      }
    }
  }

  void populateArgShardings(ShardableDataFlowOpInterface op) {
    for (auto [arg, sharding] :
         llvm::zip(op.getBlockArgumentEdgeOwners(),
                   op.getBlockArgumentEdgeOwnerShardings())) {
      argShardings[arg] = sharding;
    }
  }

  void populateArgShardings(stablehlo::WhileOp whileOp) {
    for (Region* region : whileOp.getRegions()) {
      SDY_CHECK(!region->empty());
      for (auto [idx, arg] : llvm::enumerate(region->front().getArguments())) {
        TensorShardingAttr sharding =
            this->getSharding(whileOp.getOperands()[idx]);
        if (!sharding) {
          sharding = this->getSharding(whileOp.getResults()[idx]);
        }
        if (sharding) {
          argShardings[arg] = sharding;
        }
      }
    }
  }

  // Returns the sharding for `value`.
  TensorShardingAttr getSharding(Value value) const {
    if (!value) {
      return nullptr;
    }
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      auto it = argShardings.find(blockArg);
      if (it != argShardings.end()) {
        return it->second;
      }
      if (!blockArg.getOwner() || !blockArg.getOwner()->getParentOp()) {
        return nullptr;
      }
      Operation* parentOp = blockArg.getOwner()->getParentOp();
      if (auto funcOp = dyn_cast<func::FuncOp>(parentOp)) {
        if (auto sharding = funcOp.getArgAttrOfType<TensorShardingAttr>(
                blockArg.getArgNumber(), "sdy.sharding")) {
          return sharding;
        }
      }
      if (auto shardableRegionOp =
              dyn_cast<ShardableDataFlowOpInterface>(parentOp)) {
        return shardableRegionOp.getEdgeOwnerSharding(
            shardableRegionOp.getEdgeOwnerFromTarget(blockArg));
      }
      return nullptr;
    }
    if (TensorShardingAttr sharding = mlir::sdy::getSharding(value)) {
      return sharding;
    }
    for (OpOperand& use : value.getUses()) {
      if (isa<ReturnOp>(use.getOwner())) {
        if (auto dataFlowOp =
                use.getOwner()
                    ->getParentOfType<ShardableDataFlowOpInterface>()) {
          Value result = dataFlowOp->getResult(use.getOperandNumber());
          if (TensorShardingAttr sharding =
                  dataFlowOp.getEdgeOwnerSharding(result)) {
            return dataFlowOp.transformTargetSharding(
                result, sharding,
                DataFlowShardingTransformType::kBeforeEdgePropagation);
          }
        }
      }
    }
    return nullptr;
  }

  Type convertArgType(BlockArgument arg) const {
    if (auto type = dyn_cast<RankedTensorType>(arg.getType())) {
      return getDivisiblePaddedType(type, getSharding(arg), symbolTable);
    }
    return arg.getType();
  }

  Type convertResultType(func::FuncOp funcOp, int resIdx) const {
    Type resType = funcOp.getResultTypes()[resIdx];
    if (auto type = dyn_cast<RankedTensorType>(resType)) {
      return getDivisiblePaddedType(type, getFuncResultSharding(funcOp, resIdx),
                                    symbolTable);
    }
    return resType;
  }

  const SymbolTable& getSymbolTable() const { return symbolTable; }

 private:
  const SymbolTable& symbolTable;
  llvm::DenseMap<Value, TensorShardingAttr> argShardings;
};

// Returns true if the operation has custom padding handling implemented in
// this file and should be excluded from GenericOpPattern.
bool hasCustomPadHandling(Operation* op) {
  return isa<sdy::ConstantOp, stablehlo::ConstantOp, stablehlo::SliceOp,
             stablehlo::DynamicSliceOp, stablehlo::DynamicUpdateSliceOp,
             stablehlo::DotOp, stablehlo::DotGeneralOp, stablehlo::PadOp,
             stablehlo::ScatterOp, stablehlo::ConvolutionOp,
             stablehlo::ReduceWindowOp, stablehlo::ReshapeOp,
             stablehlo::GatherOp, stablehlo::ReduceOp, PartitioningOpInterface>(
      op);
}

class PaddingCache {
 public:
  // Registers the padding kind for a value. The conversion pattern
  // rewriter processes operations in topological order, so each value should
  // only be registered once.
  void setPadding(Value value, PaddingValueKind kind) {
    if (!cache.insert({value, kind}).second) {
      SDY_CHECK(false) << "Padding value already set for "
                       << valueToString(value);
    }
  }

  std::optional<PaddingValueKind> getPadding(Value value) const {
    auto it = cache.find(value);
    if (it != cache.end()) {
      return it->second;
    }
    return std::nullopt;
  }

 private:
  DenseMap<Value, PaddingValueKind> cache;
};

// Creates a padded value for 'value' with 'paddedType' and 'paddingKind',
// and adds the padded value to the PaddingCache if registeredKind is present.
Value createPaddedValue(Value value, RankedTensorType paddedType,
                        PaddingValueKind paddingKind,
                        std::optional<PaddingValueKind> registeredKind,
                        PaddingCache& cache, OpBuilder& rewriter) {
  Value padding = createConstant(value.getLoc(), paddedType.getElementType(),
                                 paddingKind, rewriter);
  Value padOp = padHighSideToType(value.getLoc(), value, paddedType,
                                  getSharding(value), rewriter, padding);
  if (registeredKind) {
    cache.setPadding(padOp, *registeredKind);
  }
  return padOp;
}

// Computes result types for `op` by taking the element-wise maximum between
// mathematically inferred shapes and divisible padded shapes.
SmallVector<Type> computeReconciledResultTypes(Operation* op,
                                               ArrayRef<Type> inferredTypes,
                                               const SymbolTable& symbolTable) {
  SmallVector<Type> newResultTypes;
  newResultTypes.reserve(op->getNumResults());
  for (auto [i, result] : llvm::enumerate(op->getResults())) {
    Type paddedType = getDivisiblePaddedType(result.getType(),
                                             getSharding(result), symbolTable);
    if (!inferredTypes.empty() && i < inferredTypes.size()) {
      if (auto inferredShaped = dyn_cast<RankedTensorType>(inferredTypes[i])) {
        auto paddedShaped = cast<RankedTensorType>(paddedType);
        SmallVector<int64_t> reconciledShape;
        reconciledShape.reserve(inferredShaped.getRank());
        for (int d = 0; d < inferredShaped.getRank(); ++d) {
          reconciledShape.push_back(std::max(inferredShaped.getDimSize(d),
                                             paddedShaped.getDimSize(d)));
        }
        newResultTypes.push_back(RankedTensorType::get(
            reconciledShape, inferredShaped.getElementType()));
        continue;
      }
    }
    newResultTypes.push_back(paddedType);
  }
  return newResultTypes;
}

// Returns 'inputVal' if the value is not padded or the value already has
// 'padVal'. Otherwise, uses compare-and-select to produce a new padded
// value from inputVal with 'padVal' and returns the new value.
// This ensures elements in 'inputVal' at indices >= 'origType' dimensions
// are masked with 'padVal'.
//
// We ensure all dimensions that require padding are padded with 'padVal'
// unless dimsToEnforce is provided, in which case only the specified
// dimensions are padded.
Value ensurePaddingWithValue(
    Location loc, Value inputVal, RankedTensorType origType, Value padVal,
    OpBuilder& b,
    std::optional<ArrayRef<int64_t>> dimsToEnforce = std::nullopt) {
  auto paddedType = cast<RankedTensorType>(inputVal.getType());
  if (origType == paddedType) {
    return inputVal;
  }
  TensorShardingAttr sharding = getSharding(inputVal);

  // Build a mask that is `true` for the original (unpadded) data region.
  // An element is in the original region if its index along each padded
  // dimension is less than the original unpadded size (index < original_size).
  Value validDataMask;
  for (auto [dim, origSize] : llvm::enumerate(origType.getShape())) {
    int64_t paddedSize = paddedType.getDimSize(dim);
    if (origSize == paddedSize ||
        (dimsToEnforce && !llvm::is_contained(*dimsToEnforce, dim))) {
      continue;
    }
    Type indexElemType =
        getIndexOrOffsetType(b, requires64BitOffset(paddedSize));
    auto iotaType = RankedTensorType::get(paddedType.getShape(), indexElemType);
    Value iota = stablehlo::IotaOp::create(b, loc, iotaType, dim);
    if (sharding) {
      setSharding(iota, sharding);
    }
    Value limit = createScalarIntConstant(loc, indexElemType, origSize, b);
    Value broadcastLimit = stablehlo::BroadcastInDimOp::create(
        b, loc, iotaType, limit, b.getDenseI64ArrayAttr({}));
    if (sharding) {
      setSharding(broadcastLimit, sharding);
    }
    Value mask = stablehlo::CompareOp::create(
        b, loc, iota, broadcastLimit, stablehlo::ComparisonDirection::LT);
    if (sharding) {
      setSharding(mask, sharding);
    }
    if (validDataMask) {
      validDataMask = stablehlo::AndOp::create(b, loc, validDataMask, mask);
      if (sharding) {
        setSharding(validDataMask, sharding);
      }
    } else {
      validDataMask = mask;
    }
  }

  if (!validDataMask) {
    return inputVal;
  }
  Value bcastPadVal = stablehlo::BroadcastInDimOp::create(
      b, loc, paddedType, padVal, b.getDenseI64ArrayAttr({}));
  if (sharding) {
    setSharding(bcastPadVal, sharding);
  }

  Value select =
      stablehlo::SelectOp::create(b, loc, validDataMask, inputVal, bcastPadVal);
  if (sharding) {
    setSharding(select, sharding);
  }
  return select;
}

// This routine is similar to ensurePaddingWithValue, but it uses a
// PaddingValueKind to determine the padding value instead of a user-provided
// value and may put the result into the PaddingCache.
Value ensurePaddingWithKind(
    Location loc, Value inputVal, RankedTensorType origType,
    PaddingValueKind requiredKind, PaddingCache& cache, OpBuilder& b,
    std::optional<ArrayRef<int64_t>> dimsToEnforce = std::nullopt) {
  // Return early if no padding is applied or the cached padding already
  // matches.
  auto paddedType = cast<RankedTensorType>(inputVal.getType());
  if (origType == paddedType) {
    return inputVal;
  }
  std::optional<PaddingValueKind> currentKind = cache.getPadding(inputVal);
  if (currentKind && *currentKind == requiredKind) {
    return inputVal;
  }
  // No need to ensure requiredKind if none of the enforced dimensions
  // are padded.
  if (dimsToEnforce && !llvm::any_of(*dimsToEnforce, [&](int64_t dim) {
        return origType.getDimSize(dim) != paddedType.getDimSize(dim);
      })) {
    return inputVal;
  }
  Value newPaddingScalar =
      createConstant(loc, paddedType.getElementType(), requiredKind, b);
  Value select = ensurePaddingWithValue(loc, inputVal, origType,
                                        newPaddingScalar, b, dimsToEnforce);
  if (select != inputVal && !dimsToEnforce) {
    cache.setPadding(select, requiredKind);
  }
  if (select == inputVal) {
    // Erase the unused constant value.
    newPaddingScalar.getDefiningOp()->erase();
  }

  return select;
}

// Converts op to its local version by replacing its operands with the already
// converted operands, and returns the newly created operation.
FailureOr<Operation*> padGenericOp(Operation* op, ValueRange operands,
                                   const PaddedTypeConverter* typeConverter,
                                   ConversionPatternRewriter& rewriter) {
  // Compute padded shapes for results.
  SmallVector<Type> inferredTypes;
  if (auto inferTypeOp = dyn_cast<InferTypeOpInterface>(op)) {
    if (failed(inferTypeOp.inferReturnTypes(
            op->getContext(), op->getLoc(), operands, op->getAttrDictionary(),
            op->getPropertiesStorage(), op->getRegions(), inferredTypes))) {
      inferredTypes.clear();
    }
  }

  SmallVector<Type> newResultTypes = computeReconciledResultTypes(
      op, inferredTypes, typeConverter->getSymbolTable());
  SDY_CHECK(newResultTypes.size() == op->getNumResults());
  OperationState state(op->getLoc(), op->getName());
  state.addOperands(operands);
  state.addTypes(newResultTypes);
  state.addAttributes(op->getAttrs());
  state.addSuccessors(op->getSuccessors());
  for (int i = 0; i < op->getNumRegions(); ++i) {
    state.addRegion();
  }

  Operation* newOp = rewriter.create(state);

  for (auto [oldRegion, newRegion] :
       llvm::zip(op->getRegions(), newOp->getRegions())) {
    std::optional<TypeConverter::SignatureConversion> signature;
    if (!oldRegion.empty()) {
      signature.emplace(oldRegion.front().getNumArguments());
      for (auto [index, arg] :
           llvm::enumerate(oldRegion.front().getArguments())) {
        signature->addInputs(index, typeConverter->convertArgType(arg));
      }
    }
    rewriter.inlineRegionBefore(oldRegion, newRegion, newRegion.end());
    if (signature) {
      if (failed(rewriter.convertRegionTypes(&newRegion, *typeConverter,
                                             &*signature))) {
        return failure();
      }
    }
  }

  // For now, generic ops do not propagate padding kinds, so they remain
  // unregistered in the cache.

  rewriter.replaceOp(op, newOp->getResults());
  return newOp;
}

// Slices/trims `res` back to its original sizes on `trimDims`.
Value trimOutputForDims(Value res, Type origType, ArrayRef<int64_t> trimDims,
                        TensorShardingAttr outSharding,
                        std::optional<PaddingValueKind> paddingKind,
                        PaddingCache& cache,
                        ConversionPatternRewriter& rewriter) {
  auto origRanked = dyn_cast<RankedTensorType>(origType);
  auto newRanked = dyn_cast<RankedTensorType>(res.getType());
  if (!origRanked || !newRanked) {
    return res;
  }

  SmallVector<int64_t> limitIndices;
  limitIndices.reserve(origRanked.getRank());
  bool needsSlice = false;
  for (int d = 0; d < origRanked.getRank(); ++d) {
    int64_t origSize = origRanked.getDimSize(d);
    int64_t newSize = newRanked.getDimSize(d);
    if (llvm::is_contained(trimDims, d) && newSize > origSize) {
      limitIndices.push_back(origSize);
      needsSlice = true;
    } else {
      limitIndices.push_back(newSize);
    }
  }

  if (!needsSlice) {
    return res;
  }

  auto targetType =
      RankedTensorType::get(limitIndices, origRanked.getElementType());
  Value sliceRes =
      sliceHighSideToType(res.getLoc(), res, targetType, outSharding, rewriter);
  if (paddingKind) {
    cache.setPadding(sliceRes, *paddingKind);
  }
  return sliceRes;
}

// Pads `input` to `paddedInputType` if shapes differ, creates a new collective
// operation with the padded shape, and registers its result padding in the
// cache.
Operation* padCollectiveOp(Operation* op, Value input, Value inputOrig,
                           RankedTensorType paddedInputType,
                           PaddingCache& cache,
                           ConversionPatternRewriter& rewriter) {
  auto rankedInput = cast<RankedTensorType>(input.getType());
  Value padOp = input;
  std::optional<PaddingValueKind> paddingKind = cache.getPadding(input);
  if (isa<sdy::ReduceScatterOp>(op) && paddingKind != PaddingValueKind::kZero) {
    paddingKind = std::nullopt;
  }
  bool isPaddedBefore = input.getType() != inputOrig.getType();

  if (paddedInputType != rankedInput) {
    PaddingValueKind constantKind = (isPaddedBefore && paddingKind)
                                        ? *paddingKind
                                        : kDefaultPaddingValueKind;
    std::optional<PaddingValueKind> registeredKind = std::nullopt;
    if (!isPaddedBefore) {
      registeredKind = kDefaultPaddingValueKind;
    } else if (paddingKind) {
      registeredKind = paddingKind;
    }
    padOp = createPaddedValue(input, paddedInputType, constantKind,
                              registeredKind, cache, rewriter);
    paddingKind = registeredKind;
  }

  OperationState state(op->getLoc(), op->getName());
  state.addOperands({padOp});
  state.addTypes({paddedInputType});
  state.addAttributes(op->getAttrs());
  Operation* newOp = rewriter.create(state);
  if (paddingKind) {
    cache.setPadding(newOp->getResult(0), *paddingKind);
  }
  return newOp;
}

// Pattern for ops that just need operands updates and result type updates to
// match padded shape.
class GenericOpPattern : public ConversionPattern {
 public:
  GenericOpPattern(TypeConverter& converter, MLIRContext* ctx)
      : ConversionPattern(converter, MatchAnyOpTypeTag(), 1, ctx) {}

  LogicalResult matchAndRewrite(
      Operation* op, ArrayRef<Value> operands,
      ConversionPatternRewriter& rewriter) const override {
    Dialect* dialect = op->getDialect();
    if ((dialect && dialect->getNamespace() != "stablehlo" &&
         !isa<func::CallOp, func::ReturnOp, ShardableDataFlowOpInterface,
              sdy::ReturnOp, sdy::AllReduceOp, sdy::CollectivePermuteOp>(op)) ||
        hasCustomPadHandling(op)) {
      return failure();
    }
    return padGenericOp(op, operands,
                        static_cast<const PaddedTypeConverter*>(typeConverter),
                        rewriter);
  }
};

class PartitioningOpInterfacePattern
    : public OpInterfaceConversionPattern<PartitioningOpInterface> {
 public:
  using OpInterfaceConversionPattern::OpInterfaceConversionPattern;

  LogicalResult matchAndRewrite(
      PartitioningOpInterface op, ArrayRef<Value> operands,
      ConversionPatternRewriter& rewriter) const override {
    const auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    SDY_CHECK(converter);
    if (std::optional<LogicalResult> res = op.padForDivisibility(
            operands, rewriter, *converter, converter->getSymbolTable())) {
      return *res;
    }
    return padGenericOp(op, operands, converter, rewriter);
  }
};

class FuncOpSignaturePattern : public OpConversionPattern<func::FuncOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      func::FuncOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    if (op.isPublic()) {
      for (auto [index, arg] : llvm::enumerate(op.getArguments())) {
        if (getDivisiblePaddedType(arg.getType(), getSharding(arg),
                                   symbolTable) != arg.getType()) {
          op.emitOpError() << "argument #" << index
                           << " has a non-divisible sharding. "
                           << "Shardy expects function IO to be divisible.";
          return failure();
        }
      }
      for (int i = 0; i < op.getNumResults(); ++i) {
        Type resultType = op.getResultTypes()[i];
        if (getDivisiblePaddedType(resultType, getFuncResultSharding(op, i),
                                   symbolTable) != resultType) {
          op.emitOpError() << "result #" << i
                           << " has a non-divisible sharding. "
                           << "Shardy expects function IO to be divisible.";
          return failure();
        }
      }
      return failure();
    }

    TypeConverter::SignatureConversion signature(op.getNumArguments());
    for (auto [index, arg] : llvm::enumerate(op.getArguments())) {
      signature.addInputs(index, converter->convertArgType(arg));
    }
    SmallVector<Type> newResultTypes;
    for (int i = 0; i < op.getNumResults(); ++i) {
      newResultTypes.push_back(converter->convertResultType(op, i));
    }

    auto newFuncType =
        rewriter.getFunctionType(signature.getConvertedTypes(), newResultTypes);
    rewriter.modifyOpInPlace(op, [&] { op.setType(newFuncType); });

    if (failed(rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter(),
                                           &signature))) {
      return failure();
    }

    // Leave private args out of `PaddingCache`: callers do not enforce
    // zero-padding before `func.call`, so callees mask padded lanes lazily.
    // TODO(b/479832972): Revisit call-site enforcement if redundant callee
    // masking shows up in practice.
    return success();
  }
};

// Returns the dimension indices of `op` that are gathered across devices and
// need to be trimmed (sliced back to their original size) after the op.
SmallVector<int64_t> getTrimDims(sdy::AllGatherOp op) {
  SmallVector<int64_t> trimDims;
  for (auto [d, axes] : llvm::enumerate(op.getGatheringAxes())) {
    if (!axes.empty()) {
      trimDims.push_back(d);
    }
  }
  return trimDims;
}

class AllGatherOpPattern : public OpConversionPattern<sdy::AllGatherOp> {
 public:
  AllGatherOpPattern(TypeConverter& converter, MLIRContext* ctx,
                     PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      sdy::AllGatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    SmallVector<Type> inferredTypes;
    if (failed(op.inferReturnTypes(
            op.getContext(), op.getLoc(), adaptor.getOperands(),
            op->getAttrDictionary(), op->getPropertiesStorage(),
            op->getRegions(), inferredTypes))) {
      return failure();
    }

    SmallVector<Type> newResultTypes =
        computeReconciledResultTypes(op, inferredTypes, symbolTable);

    OperationState state(op->getLoc(), op->getName());
    state.addOperands(adaptor.getOperands());
    state.addTypes(newResultTypes);
    state.addAttributes(op->getAttrs());
    Operation* newOp = rewriter.create(state);

    Value input = adaptor.getOperands()[0];
    std::optional<PaddingValueKind> paddingKind = cache.getPadding(input);
    if (paddingKind) {
      for (Value res : newOp->getResults()) {
        cache.setPadding(res, *paddingKind);
      }
    }

    SmallVector<Value> replacements;
    replacements.reserve(op->getNumResults());
    SmallVector<int64_t> trimDims = getTrimDims(op);

    for (int i = 0; i < op->getNumResults(); ++i) {
      Value res = newOp->getResult(i);
      Value trimmed =
          trimOutputForDims(res, op->getResult(i).getType(), trimDims,
                            getSharding(res), paddingKind, cache, rewriter);
      replacements.push_back(trimmed);
    }

    rewriter.replaceOp(op, replacements);
    return success();
  }

 private:
  PaddingCache& cache;
};

template <typename OpTy>
class ConstantOpPattern : public OpConversionPattern<OpTy> {
 public:
  ConstantOpPattern(TypeConverter& converter, MLIRContext* ctx,
                    PaddingCache& cache)
      : OpConversionPattern<OpTy>(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      OpTy op, typename OpTy::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(this->getTypeConverter());
    Value result = op.getResult();
    auto origRanked = cast<RankedTensorType>(result.getType());
    TensorShardingAttr outSharding = converter->getSharding(result);
    auto paddedRanked = cast<RankedTensorType>(getDivisiblePaddedType(
        origRanked, outSharding, converter->getSymbolTable()));
    SDY_CHECK(origRanked != paddedRanked);
    ElementsAttr valueAttr = op.getValue();
    ElementsAttr paddedAttr =
        padElementsAttr(valueAttr, origRanked, paddedRanked);
    SDY_CHECK(paddedAttr && paddedAttr.getType() == paddedRanked);
    auto newOp = OpTy::create(rewriter, op.getLoc(), paddedRanked, paddedAttr);
    newOp->setAttrs(op->getAttrs());
    newOp.setValueAttr(paddedAttr);
    if (!valueAttr.isSplat()) {
      cache.setPadding(newOp.getResult(), PaddingValueKind::kZero);
    }
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }

 private:
  PaddingCache& cache;
};

// Pattern for sdy.all_slice. Slices the input along sharded dimensions. If a
// sharded dimension is not divisible by its shard count, the input is padded.
// The padding kind (e.g. kZero) is propagated to the output and registered in
// the PaddingCache, allowing downstream operations to reuse the padding.
class AllSliceOpPattern : public OpConversionPattern<sdy::AllSliceOp> {
 public:
  AllSliceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                    PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      sdy::AllSliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    Value input = adaptor.getOperands()[0];
    Value inputOrig = op->getOperand(0);
    auto rankedInputType = dyn_cast<RankedTensorType>(input.getType());
    if (!rankedInputType) {
      return failure();
    }

    TensorShardingAttr outSharding = op.getOutSharding();
    RankedTensorType paddedInputType = cast<RankedTensorType>(
        getDivisiblePaddedType(rankedInputType, outSharding, symbolTable));

    Operation* newOp =
        padCollectiveOp(op, input, inputOrig, paddedInputType, cache, rewriter);

    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }

 private:
  PaddingCache& cache;
};

class ReduceScatterOpPattern
    : public OpConversionPattern<sdy::ReduceScatterOp> {
 public:
  ReduceScatterOpPattern(TypeConverter& converter, MLIRContext* ctx,
                         PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      sdy::ReduceScatterOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    Value input = adaptor.getOperands()[0];
    Value inputOrig = op->getOperand(0);
    auto rankedInputType = dyn_cast<RankedTensorType>(input.getType());
    if (!rankedInputType) {
      return failure();
    }

    TensorShardingAttr outSharding = op.getOutSharding();
    RankedTensorType paddedInputType = cast<RankedTensorType>(
        getDivisiblePaddedType(rankedInputType, outSharding, symbolTable));

    Operation* newOp =
        padCollectiveOp(op, input, inputOrig, paddedInputType, cache, rewriter);

    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }

 private:
  PaddingCache& cache;
};

// Returns the source dimensions (dims where input is gathered/combined).
SmallVector<int64_t> getTrimDims(sdy::AllToAllOp op) {
  SmallVector<int64_t> trimDims;
  trimDims.reserve(op.getParams().size());
  for (AllToAllParamAttr param : op.getParams()) {
    trimDims.push_back(param.getSrcDim());
  }
  return trimDims;
}

class AllToAllOpPattern : public OpConversionPattern<sdy::AllToAllOp> {
 public:
  AllToAllOpPattern(TypeConverter& converter, MLIRContext* ctx,
                    PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      sdy::AllToAllOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    Value input = adaptor.getOperands()[0];
    Value inputOrig = op->getOperand(0);
    auto rankedInputType = dyn_cast<RankedTensorType>(input.getType());
    if (!rankedInputType) {
      return failure();
    }

    TensorShardingAttr outSharding = op.getOutSharding();
    RankedTensorType paddedInputType = cast<RankedTensorType>(
        getDivisiblePaddedType(rankedInputType, outSharding, symbolTable));

    std::optional<PaddingValueKind> paddingKind = cache.getPadding(input);
    Operation* newOp =
        padCollectiveOp(op, input, inputOrig, paddedInputType, cache, rewriter);

    Value res = newOp->getResult(0);

    SmallVector<int64_t> trimDims = getTrimDims(op);
    res = trimOutputForDims(res, inputOrig.getType(), trimDims, outSharding,
                            paddingKind, cache, rewriter);

    rewriter.replaceOp(op, {res});
    return success();
  }

 private:
  PaddingCache& cache;
};

class StablehloReshapeOpPattern
    : public OpConversionPattern<stablehlo::ReshapeOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      stablehlo::ReshapeOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    TensorShardingAttr inSharding = converter->getSharding(op.getOperand());
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    MeshAttr mesh =
        inSharding ? inSharding.getMesh(converter->getSymbolTable()) : nullptr;

    if (!isCommunicationFreeReshape(op, inSharding, outSharding, mesh,
                                    op.getOperand().getType(), op.getType())) {
      return op.emitOpError(
          "participating reshape dimensions are not divisible. Reshape "
          "sharding "
          "should have been resolved by resolve-permutation-factors.");
    }

    return padGenericOp(op, adaptor.getOperands(), converter, rewriter);
  }
};

// Copies discardable attributes outside the `sdy.` dialect onto a padded op,
// stripping shape coupled bounds from `mhlo.frontend_attributes`.
void copyPaddedOpAttrs(Operation* op, Operation* newOp) {
  static constexpr std::array<StringRef, 4> kShapeCoupledFrontendAttrs = {
      "input_window_bounds",
      "kernel_window_bounds",
      "output_window_bounds",
      "iteration_bounds",
  };
  for (NamedAttribute a : op->getDiscardableAttrs()) {
    StringAttr name = a.getName();
    if (name.strref().starts_with("sdy.")) continue;
    Attribute v = a.getValue();
    if (name == "mhlo.frontend_attributes") {
      if (auto dict = dyn_cast<DictionaryAttr>(v)) {
        auto kvs = llvm::filter_to_vector(dict, [](NamedAttribute e) {
          return !llvm::is_contained(kShapeCoupledFrontendAttrs,
                                     e.getName().strref());
        });
        if (kvs.size() != dict.size()) {
          v = kvs.empty() ? Attribute()
                          : DictionaryAttr::get(v.getContext(), kvs);
        }
      }
    }
    if (v) newOp->setDiscardableAttr(name, v);
  }
}

class StablehloSliceOpPattern : public OpConversionPattern<stablehlo::SliceOp> {
 public:
  StablehloSliceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                          PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      stablehlo::SliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    TensorShardingAttr sharding = converter->getSharding(op.getResult());
    RankedTensorType resultType = op.getResult().getType();
    RankedTensorType paddedType = cast<RankedTensorType>(getDivisiblePaddedType(
        resultType, sharding, converter->getSymbolTable()));

    if (paddedType == resultType) {
      return padGenericOp(op, adaptor.getOperands(), converter, rewriter);
    }

    ArrayRef<int64_t> paddedShape = paddedType.getShape();

    // Update limit_indices (and stride for single-element slices if needed) to
    // expand the slice to match padded shape.
    ArrayRef<int64_t> limitIndices = op.getLimitIndices();
    SmallVector<int64_t> newLimits = llvm::to_vector(limitIndices);
    SmallVector<int64_t> newStrides = llvm::to_vector(op.getStrides());
    ArrayRef<int64_t> paddedOperandShape =
        cast<RankedTensorType>(adaptor.getOperand().getType()).getShape();

    TensorShardingAttr operandSharding =
        converter->getSharding(op.getOperand());
    MeshAttr mesh = sharding.getMesh(converter->getSymbolTable());

    bool preservesOperandPadding = true;
    for (int i = 0; i < paddedShape.size(); ++i) {
      if (paddedShape[i] == resultType.getDimSize(i)) {
        continue;
      }
      SDY_CHECK(isCommunicationFreeSliceDim(i, op, operandSharding, mesh));
      int64_t start = op.getStartIndices()[i];
      int64_t origOut = resultType.getDimSize(i);
      int64_t stride = newStrides[i];
      int64_t neededLimit;
      if (origOut == 1) {
        // For a single-element slice, stride does not affect the selected
        // element; normalize to 1 before computing neededLimit to avoid
        // overflow and keep the expanded limit in bounds.
        newStrides[i] = 1;
        neededLimit = start + paddedShape[i];
      } else {
        neededLimit = start + (paddedShape[i] - 1) * stride + 1;
      }
      newLimits[i] = neededLimit;
      SDY_CHECK_LE(newLimits[i], paddedOperandShape[i]);
      if (start != 0 || stride != 1 ||
          limitIndices[i] != op.getOperand().getType().getDimSize(i)) {
        preservesOperandPadding = false;
      }
    }

    auto newOp = stablehlo::SliceOp::create(
        rewriter, op.getLoc(), paddedType, adaptor.getOperand(),
        rewriter.getDenseI64ArrayAttr(op.getStartIndices()),
        rewriter.getDenseI64ArrayAttr(newLimits),
        rewriter.getDenseI64ArrayAttr(newStrides));

    // Copy sharding attribute to the new result.
    copyPaddedOpAttrs(op, newOp);
    setSharding(newOp.getResult(), sharding);

    if (preservesOperandPadding) {
      if (std::optional<PaddingValueKind> paddingKind =
              cache.getPadding(adaptor.getOperand())) {
        cache.setPadding(newOp.getResult(), *paddingKind);
      }
    }

    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }

 private:
  PaddingCache& cache;
};

class StablehloPadOpPattern : public OpConversionPattern<stablehlo::PadOp> {
 public:
  StablehloPadOpPattern(TypeConverter& converter, MLIRContext* ctx,
                        PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      stablehlo::PadOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    Value input = adaptor.getOperands()[0];
    auto rankedInputType = dyn_cast<RankedTensorType>(input.getType());
    if (!rankedInputType) {
      return failure();
    }

    Value result = op.getResult();
    TensorShardingAttr outSharding = converter->getSharding(result);
    RankedTensorType paddedType = cast<RankedTensorType>(
        getDivisiblePaddedType(result.getType(), outSharding, symbolTable));

    ArrayRef<int64_t> low = op.getEdgePaddingLow();
    ArrayRef<int64_t> high = op.getEdgePaddingHigh();
    ArrayRef<int64_t> interior = op.getInteriorPadding();

    // We adjust edge-padding-high to ensure that the new pad op has the
    // expected result type. We may increase this trailing padding region
    // if the original result size is not divisible. We may also decrease
    // this trailing padding region, if there is non-trivial interior
    // padding and the original input is not divisible. This is because
    // padding the input for divisibility can increases the size of the new
    // pad op to beyond the original padded result size.
    //
    // We use this formula to calculate high as the new edge-padding-high for
    // the pad op:
    // paddedResultSize =
    //   low + high + getDilatedDimSize(paddedInputSize, interior)
    SmallVector<int64_t> newHigh;
    newHigh.reserve(rankedInputType.getRank());
    bool needsInputMasking = false;
    bool hasNegativeHighOnPaddedDim = false;
    ArrayRef<int64_t> origInputShape = op.getOperand().getType().getShape();
    for (int d = 0; d < rankedInputType.getRank(); ++d) {
      int64_t paddedInputSize = rankedInputType.getDimSize(d);
      int64_t paddedResultSize = paddedType.getDimSize(d);
      int64_t dLow = low[d];
      int64_t dInterior = interior[d];
      int64_t dHigh = paddedResultSize - dLow -
                      getDilatedDimSize(paddedInputSize, dInterior);
      newHigh.push_back(dHigh);
      if (dHigh < high[d] ||
          (paddedInputSize > origInputShape[d] && high[d] > 0)) {
        needsInputMasking = true;
      }
      if (paddedResultSize > op.getResult().getType().getDimSize(d) &&
          high[d] < 0) {
        hasNegativeHighOnPaddedDim = true;
      }
    }

    std::optional<PaddingValueKind> paddingKind =
        getPaddingValueKind(adaptor.getOperands()[1]);
    if (needsInputMasking &&
        (!paddingKind || cache.getPadding(input) != paddingKind)) {
      // When high padding is reduced or the padded input overlaps a positive
      // trailing high padding region, the input's padding region takes the
      // place of the trailing padding value for the pad op. As such, we need
      // to ensure the input is padded with the correct value.
      input =
          ensurePaddingWithValue(op.getLoc(), input, op.getOperand().getType(),
                                 adaptor.getOperands()[1], rewriter);
    }

    auto newHighAttr = rewriter.getDenseI64ArrayAttr(newHigh);

    // Create the new pad operation.
    auto newPadOp = stablehlo::PadOp::create(
        rewriter, op.getLoc(), paddedType, input, adaptor.getOperands()[1],
        op.getEdgePaddingLowAttr(), newHighAttr, op.getInteriorPaddingAttr());

    // Copy sharding attribute to the new result.
    copyPaddedOpAttrs(op, newPadOp);
    setSharding(newPadOp.getResult(), outSharding);

    if (paddingKind && !hasNegativeHighOnPaddedDim) {
      if (input.getType() == op.getOperand().getType() || needsInputMasking ||
          cache.getPadding(input) == paddingKind) {
        cache.setPadding(newPadOp.getResult(), *paddingKind);
      }
    }

    rewriter.replaceOp(op, newPadOp.getResult());
    return success();
  }

 private:
  PaddingCache& cache;
};

template <typename OpTy>
class StablehloDotOpPattern : public OpConversionPattern<OpTy> {
 public:
  StablehloDotOpPattern(TypeConverter& converter, MLIRContext* ctx,
                        PaddingCache& cache)
      : OpConversionPattern<OpTy>(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      OpTy op, typename OpTy::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    static_assert(std::is_same_v<OpTy, stablehlo::DotOp> ||
                  std::is_same_v<OpTy, stablehlo::DotGeneralOp>);
    auto* converter =
        static_cast<const PaddedTypeConverter*>(this->getTypeConverter());

    RankedTensorType lhsOrigType = op.getLhs().getType();
    RankedTensorType rhsOrigType = op.getRhs().getType();
    ArrayRef<int64_t> lhsContractingDims;
    ArrayRef<int64_t> rhsContractingDims;
    int64_t lhsLastDim = lhsOrigType.getRank() - 1;
    int64_t rhsFirstDim = 0;
    if constexpr (std::is_same_v<OpTy, stablehlo::DotGeneralOp>) {
      stablehlo::DotDimensionNumbersAttr dimNums = op.getDotDimensionNumbers();
      lhsContractingDims = dimNums.getLhsContractingDimensions();
      rhsContractingDims = dimNums.getRhsContractingDimensions();
    } else {
      lhsContractingDims = lhsLastDim;
      rhsContractingDims = rhsFirstDim;
    }

    Location loc = op.getLoc();
    Value paddedLhs = ensurePaddingWithKind(loc, adaptor.getLhs(), lhsOrigType,
                                            PaddingValueKind::kZero, cache,
                                            rewriter, lhsContractingDims);
    Value paddedRhs = ensurePaddingWithKind(loc, adaptor.getRhs(), rhsOrigType,
                                            PaddingValueKind::kZero, cache,
                                            rewriter, rhsContractingDims);

    return padGenericOp(op, {paddedLhs, paddedRhs}, converter, rewriter);
  }

 private:
  PaddingCache& cache;
};

// Computes the adjusted high-side window padding needed so a windowed op with
// input size paddedIn produces output size paddedOut, preserving origPadHigh
// (or preferring 0 over negative padding) whenever it already yields paddedOut.
int64_t computePaddedWindowHighPad(int64_t origIn, int64_t paddedIn,
                                   int64_t paddedOut, int64_t windowSize,
                                   int64_t stride, int64_t baseDil,
                                   int64_t winDil, int64_t padLow,
                                   int64_t origPadHigh) {
  SDY_CHECK(
      !ShapedType::isDynamic(origIn) && !ShapedType::isDynamic(paddedIn) &&
      !ShapedType::isDynamic(paddedOut) && !ShapedType::isDynamic(windowSize));
  int64_t dilatedPaddedIn = getDilatedDimSize(paddedIn, baseDil - 1);
  if (paddedOut <= 0) {
    return origPadHigh -
           (dilatedPaddedIn - getDilatedDimSize(origIn, baseDil - 1));
  }
  int64_t dilatedWin = getDilatedDimSize(windowSize, winDil - 1);
  int64_t dilatedWithOrig = padLow + dilatedPaddedIn + origPadHigh;
  if (dilatedWithOrig >= dilatedWin &&
      (dilatedWithOrig - dilatedWin) / stride + 1 == paddedOut) {
    return origPadHigh;
  }
  int64_t requiredDilated = (paddedOut - 1) * stride + dilatedWin;
  int64_t minPadHigh = requiredDilated - padLow - dilatedPaddedIn;
  if (minPadHigh < 0 && padLow + dilatedPaddedIn >= dilatedWin &&
      (padLow + dilatedPaddedIn - dilatedWin) / stride + 1 == paddedOut) {
    return 0;
  }
  return minPadHigh;
}

// Adjusts window stride and high-side padding for a single window dimension so
// paddedIn produces paddedOut. When a 1-element output is padded, normalizes
// stride to (paddedIn / paddedOut) * baseDil when paddedIn is a positive
// multiple of paddedOut, or to 1 otherwise. Returns failure if a changed
// dimension is dynamic; otherwise returns true if the dimension's high-side
// padding changed.
FailureOr<bool> adjustPaddedWindowDim(
    int64_t wIdx, int64_t origIn, int64_t paddedIn, int64_t origOut,
    int64_t paddedOut, int64_t windowSize, ArrayRef<int64_t> strides,
    ArrayRef<int64_t> baseDilations, ArrayRef<int64_t> winDilations,
    SmallVector<int64_t>& newWindowStrides, SmallVector<int64_t>& newPadding,
    bool& updatedWindowStrides, bool& updatedPadding) {
  if (paddedIn == origIn && paddedOut == origOut) {
    return false;
  }
  if (ShapedType::isDynamic(origIn) || ShapedType::isDynamic(paddedIn) ||
      ShapedType::isDynamic(origOut) || ShapedType::isDynamic(paddedOut) ||
      ShapedType::isDynamic(windowSize)) {
    return failure();
  }
  int64_t stride = strides.empty() ? 1 : strides[wIdx];
  int64_t baseDil = baseDilations.empty() ? 1 : baseDilations[wIdx];
  int64_t winDil = winDilations.empty() ? 1 : winDilations[wIdx];
  int64_t padLow = newPadding[2 * wIdx];
  int64_t origPadHigh = newPadding[2 * wIdx + 1];
  if (origOut == 1 && paddedOut > 1) {
    // A 1-element output only evaluates at window index 0. Because origOut == 1
    // implies paddedOut == shardCount, paddedIn / paddedOut equals the
    // per-shard input size (sIn), so normalizing stride to sIn * baseDil avoids
    // unbounded high padding and keeps the offset shift zero during local
    // lowering.
    int64_t targetStride = (paddedIn > 0 && paddedIn % paddedOut == 0)
                               ? (paddedIn / paddedOut) * baseDil
                               : 1;
    if (stride != targetStride) {
      if (newWindowStrides.empty()) {
        newWindowStrides.assign(newPadding.size() / 2, 1);
      }
      SDY_CHECK_EQ(newWindowStrides.size(), newPadding.size() / 2);
      newWindowStrides[wIdx] = targetStride;
      stride = targetStride;
      updatedWindowStrides = true;
    }
  }
  int64_t newPadHigh =
      computePaddedWindowHighPad(origIn, paddedIn, paddedOut, windowSize,
                                 stride, baseDil, winDil, padLow, origPadHigh);
  if (newPadHigh == origPadHigh) {
    return false;
  }
  newPadding[2 * wIdx + 1] = newPadHigh;
  updatedPadding = true;
  return true;
}

class StablehloConvolutionOpPattern
    : public OpConversionPattern<stablehlo::ConvolutionOp> {
 public:
  StablehloConvolutionOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      stablehlo::ConvolutionOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());

    Location loc = op.getLoc();
    stablehlo::ConvDimensionNumbersAttr dimNums = op.getDimensionNumbers();

    Value lhs = adaptor.getOperands()[0];
    Value rhs = adaptor.getOperands()[1];
    Value lhsOrig = op->getOperand(0);
    Value rhsOrig = op->getOperand(1);
    auto lhsOrigType = dyn_cast<RankedTensorType>(lhsOrig.getType());
    auto rhsOrigType = dyn_cast<RankedTensorType>(rhsOrig.getType());
    if (!lhsOrigType || !rhsOrigType) {
      return failure();
    }

    auto paddedLhsType = cast<RankedTensorType>(lhs.getType());
    auto paddedRhsType = cast<RankedTensorType>(rhs.getType());
    Value result = op.getResult();
    TensorShardingAttr lhsSharding = converter->getSharding(lhsOrig);
    TensorShardingAttr rhsSharding = converter->getSharding(rhsOrig);
    TensorShardingAttr outSharding = converter->getSharding(result);
    MeshAttr mesh = lhsSharding
                        ? lhsSharding.getMesh(converter->getSymbolTable())
                        : nullptr;
    auto paddedResultShaped = cast<RankedTensorType>(getDivisiblePaddedType(
        result.getType(), outSharding, converter->getSymbolTable()));

    SmallVector<int64_t> kernelSpatialDims = llvm::map_to_vector(
        dimNums.getKernelSpatialDimensions(),
        [&](int64_t rhsDim) { return rhsOrigType.getDimSize(rhsDim); });
    ArrayRef<int64_t> windowStrides =
        op.getWindowStrides().value_or(ArrayRef<int64_t>());
    ArrayRef<int64_t> lhsDilation =
        op.getLhsDilation().value_or(ArrayRef<int64_t>());
    ArrayRef<int64_t> rhsDilation =
        op.getRhsDilation().value_or(ArrayRef<int64_t>());
    SmallVector<int64_t> newWindowStrides(windowStrides);
    SmallVector<int64_t> newLhsDilation(lhsDilation);
    SmallVector<int64_t> newPadding(
        dimNums.getInputSpatialDimensions().size() * 2, 0);
    if (std::optional<DenseIntElementsAttr> padding = op.getPadding()) {
      llvm::copy(padding->getValues<int64_t>(), newPadding.begin());
    }
    bool updatedWindowStrides = false;
    bool updatedLhsDilation = false;
    bool updatedPadding = false;
    SmallVector<int64_t> lhsEnforceDims;
    lhsEnforceDims.push_back(dimNums.getInputFeatureDimension());
    SmallVector<int64_t> rhsEnforceDims;
    rhsEnforceDims.push_back(dimNums.getKernelInputFeatureDimension());
    for (auto [i, dims] : llvm::enumerate(
             llvm::zip_equal(dimNums.getInputSpatialDimensions(),
                             dimNums.getKernelSpatialDimensions(),
                             dimNums.getOutputSpatialDimensions()))) {
      auto [lhsDim, rhsDim, outDim] = dims;
      if (isBatchAsSpatialDim(op, i)) {
        int64_t paddedLhsB = paddedLhsType.getDimSize(lhsDim);
        int64_t paddedRhsB = paddedRhsType.getDimSize(rhsDim);
        if (paddedLhsB == paddedRhsB) {
          if (paddedLhsB != lhsOrigType.getDimSize(lhsDim)) {
            if (newWindowStrides.empty()) {
              newWindowStrides.assign(
                  dimNums.getInputSpatialDimensions().size(), 1);
            }
            if (newLhsDilation.empty()) {
              newLhsDilation.assign(dimNums.getInputSpatialDimensions().size(),
                                    1);
            }
            newWindowStrides[i] = std::max<int64_t>(1, paddedLhsB - 1);
            newLhsDilation[i] = paddedLhsB;
            updatedWindowStrides = true;
            updatedLhsDilation = true;
            // Every output window multiplies all paddedRhsB kernel lanes
            // (by zero for k != b), so padded rhs lanes must be zeroed to
            // prevent 0.0 * NaN / 0.0 * inf poisoning.
            rhsEnforceDims.push_back(rhsDim);
          }
          continue;
        }
      }
      bool isPassthrough =
          isWindowPassthroughDim(op.getPadding(), kernelSpatialDims,
                                 windowStrides, i, lhsDilation, rhsDilation);
      if (mesh && lhsSharding && outSharding &&
          !lhsSharding.getDimSharding(lhsDim).emptyAxes() &&
          isCommunicationFreeConvolutionSpatialDim(
              i, op, lhsSharding, rhsSharding, outSharding, mesh)) {
        FailureOr<bool> padHighChanged = adjustPaddedWindowDim(
            i, lhsOrigType.getDimSize(lhsDim), paddedLhsType.getDimSize(lhsDim),
            op.getType().getDimSize(outDim),
            paddedResultShaped.getDimSize(outDim),
            rhsOrigType.getDimSize(rhsDim), windowStrides, lhsDilation,
            rhsDilation, newWindowStrides, newPadding, updatedWindowStrides,
            updatedPadding);
        if (failed(padHighChanged)) {
          return rewriter.notifyMatchFailure(
              op,
              "cannot adjust convolution window padding on dynamic dimension");
        }
        if (!isPassthrough || *padHighChanged) {
          lhsEnforceDims.push_back(lhsDim);
        }
        continue;
      }
      if (isPassthrough) {
        continue;
      }
      lhsEnforceDims.push_back(lhsDim);
      rhsEnforceDims.push_back(rhsDim);
    }

    // Enforce zero-padding on dimensions that need to be padded, except for
    // pass-through dimensions (like batch or kernel output feature) which are
    // left out of lhsEnforceDims and rhsEnforceDims.
    Value paddedLhs =
        ensurePaddingWithKind(loc, lhs, lhsOrigType, PaddingValueKind::kZero,
                              cache, rewriter, lhsEnforceDims);
    Value paddedRhs =
        ensurePaddingWithKind(loc, rhs, rhsOrigType, PaddingValueKind::kZero,
                              cache, rewriter, rhsEnforceDims);

    int64_t newFeatureGroupCount = op.getFeatureGroupCount();
    int64_t origInputFeatureSize =
        lhsOrigType.getDimSize(dimNums.getInputFeatureDimension());
    int64_t paddedInputFeatureSize =
        paddedLhsType.getDimSize(dimNums.getInputFeatureDimension());
    int64_t origKernelOutputFeatureSize =
        rhsOrigType.getDimSize(dimNums.getKernelOutputFeatureDimension());
    int64_t paddedKernelOutputFeatureSize =
        paddedRhsType.getDimSize(dimNums.getKernelOutputFeatureDimension());
    bool isFeatureGroupPadded =
        paddedInputFeatureSize > origInputFeatureSize ||
        paddedKernelOutputFeatureSize > origKernelOutputFeatureSize;
    if (newFeatureGroupCount > 1 && isFeatureGroupPadded) {
      if (origInputFeatureSize != newFeatureGroupCount ||
          origKernelOutputFeatureSize != newFeatureGroupCount ||
          paddedInputFeatureSize != paddedKernelOutputFeatureSize) {
        return op.emitOpError(
            "grouped convolution with per-group size > 1 is not supported "
            "when padded. Sharding should have been resolved by "
            "resolve-permutation-factors.");
      }
      newFeatureGroupCount = paddedInputFeatureSize;
    }

    int64_t newBatchGroupCount = op.getBatchGroupCount();
    int64_t origInputBatchSize =
        lhsOrigType.getDimSize(dimNums.getInputBatchDimension());
    int64_t paddedInputBatchSize =
        paddedLhsType.getDimSize(dimNums.getInputBatchDimension());
    bool isBatchGroupPadded =
        paddedInputBatchSize > origInputBatchSize ||
        paddedKernelOutputFeatureSize > origKernelOutputFeatureSize;
    if (newBatchGroupCount > 1 && isBatchGroupPadded) {
      if (origInputBatchSize != newBatchGroupCount ||
          origKernelOutputFeatureSize != newBatchGroupCount ||
          paddedInputBatchSize != paddedKernelOutputFeatureSize) {
        return op.emitOpError(
            "grouped convolution with per-group size > 1 is not supported "
            "when padded. Sharding should have been resolved by "
            "resolve-permutation-factors.");
      }
      newBatchGroupCount = paddedInputBatchSize;
    }

    DenseIntElementsAttr newPaddingAttr =
        updatedPadding ? makeWindowPaddingAttr(rewriter, newPadding)
                       : DenseIntElementsAttr();

    SmallVector<ShapedTypeComponents> inferredReturnShapes;
    if (failed(mlir::hlo::inferConvolutionOp(
            op->getLoc(), paddedLhs.getType(), paddedRhs.getType(),
            updatedWindowStrides
                ? std::optional<ArrayRef<int64_t>>(newWindowStrides)
                : op.getWindowStrides(),
            updatedPadding ? std::optional<DenseIntElementsAttr>(newPaddingAttr)
                           : op.getPadding(),
            updatedLhsDilation
                ? std::optional<ArrayRef<int64_t>>(newLhsDilation)
                : op.getLhsDilation(),
            op.getRhsDilation(), op.getWindowReversal(),
            dimNums.getInputBatchDimension(),
            dimNums.getInputFeatureDimension(),
            dimNums.getInputSpatialDimensions(),
            dimNums.getKernelInputFeatureDimension(),
            dimNums.getKernelOutputFeatureDimension(),
            dimNums.getKernelSpatialDimensions(),
            dimNums.getOutputBatchDimension(),
            dimNums.getOutputFeatureDimension(),
            dimNums.getOutputSpatialDimensions(), newFeatureGroupCount,
            newBatchGroupCount, op.getPrecisionConfig(),
            inferredReturnShapes))) {
      return failure();
    }

    auto inferredResultType = RankedTensorType::get(
        inferredReturnShapes[0].getDims(), op.getType().getElementType());

    // Assert that the spatial/window dimensions do not require post-op padding
    // (i.e. the mathematically inferred size is greater than or equal to the
    // target padded size). Any indivisibility that requires post-op padding
    // must be resolved (made divisible or replicated) by
    // resolve-permutation-factors upstream.
    for (int64_t spatialDim : dimNums.getOutputSpatialDimensions()) {
      if (inferredResultType.getDimSize(spatialDim) <
          paddedResultShaped.getDimSize(spatialDim)) {
        return rewriter.notifyMatchFailure(
            op,
            "inferred convolution output spatial size is smaller than the "
            "target padded size. Spatial sharding must be resolved by "
            "resolve-permutation-factors to be divisible or replicated.");
      }
    }

    // Recreate the convolution operation.
    OperationState state(op->getLoc(), op->getName());
    state.addOperands({paddedLhs, paddedRhs});
    state.addTypes(inferredResultType);
    state.addAttributes(op->getAttrs());
    state.attributes.set(op.getFeatureGroupCountAttrName(),
                         rewriter.getI64IntegerAttr(newFeatureGroupCount));
    state.attributes.set(op.getBatchGroupCountAttrName(),
                         rewriter.getI64IntegerAttr(newBatchGroupCount));
    if (updatedWindowStrides) {
      state.attributes.set(op.getWindowStridesAttrName(),
                           rewriter.getDenseI64ArrayAttr(newWindowStrides));
    }
    if (updatedLhsDilation) {
      state.attributes.set(op.getLhsDilationAttrName(),
                           rewriter.getDenseI64ArrayAttr(newLhsDilation));
    }
    if (updatedPadding) {
      state.attributes.set(op.getPaddingAttrName(), newPaddingAttr);
    }
    Operation* newOp = rewriter.create(state);

    setSharding(newOp->getResult(0), outSharding);

    // Trim the output spatial dimensions back to the target padded size.
    Value finalResult =
        trimOutputForDims(newOp->getResult(0), paddedResultShaped,
                          dimNums.getOutputSpatialDimensions(), outSharding,
                          /*paddingKind=*/std::nullopt, cache, rewriter);

    rewriter.replaceOp(op, finalResult);
    return success();
  }

 private:
  PaddingCache& cache;
};

// Adjusted window attributes and input dimensions requiring init-value masking
// for a divisibility-padded stablehlo.reduce_window op.
struct PaddedReduceWindowAttrs {
  DenseI64ArrayAttr windowStrides;
  DenseIntElementsAttr padding;
  SmallVector<int64_t> dimsToEnforce;
};

// Computes per-dimension stride/high-pad adjustments so paddedInputType
// produces paddedResultType, and collects padded input dimensions whose extra
// slots can affect results and must be masked with the init value.
FailureOr<PaddedReduceWindowAttrs> computePaddedReduceWindowAttrs(
    stablehlo::ReduceWindowOp op, RankedTensorType origInputType,
    RankedTensorType paddedInputType, RankedTensorType origResultType,
    RankedTensorType paddedResultType, OpBuilder& rewriter) {
  int64_t rank = origInputType.getRank();
  ArrayRef<int64_t> windowDims = op.getWindowDimensions();
  ArrayRef<int64_t> strides =
      op.getWindowStrides().value_or(ArrayRef<int64_t>());
  ArrayRef<int64_t> baseDilations =
      op.getBaseDilations().value_or(ArrayRef<int64_t>());
  ArrayRef<int64_t> winDilations =
      op.getWindowDilations().value_or(ArrayRef<int64_t>());

  SmallVector<int64_t> newWindowStrides(strides);
  SmallVector<int64_t> newPadding(rank * 2, 0);
  if (std::optional<DenseIntElementsAttr> padding = op.getPadding()) {
    llvm::copy(padding->getValues<int64_t>(), newPadding.begin());
  }

  PaddedReduceWindowAttrs result;
  bool updatedWindowStrides = false;
  bool updatedPadding = false;
  for (int64_t d = 0; d < rank; ++d) {
    int64_t origIn = origInputType.getDimSize(d);
    int64_t paddedIn = paddedInputType.getDimSize(d);
    FailureOr<bool> padHighChanged = adjustPaddedWindowDim(
        d, origIn, paddedIn, origResultType.getDimSize(d),
        paddedResultType.getDimSize(d), windowDims[d], strides, baseDilations,
        winDilations, newWindowStrides, newPadding, updatedWindowStrides,
        updatedPadding);
    if (failed(padHighChanged)) {
      return failure();
    }
    if (paddedIn > origIn &&
        (*padHighChanged ||
         !isWindowPassthroughDim(op.getPadding(), windowDims, strides, d,
                                 baseDilations, winDilations))) {
      result.dimsToEnforce.push_back(d);
    }
  }

  result.windowStrides = updatedWindowStrides
                             ? rewriter.getDenseI64ArrayAttr(newWindowStrides)
                             : op.getWindowStridesAttr();
  result.padding = updatedPadding ? makeWindowPaddingAttr(rewriter, newPadding)
                                  : op.getPaddingAttr();
  return result;
}

// Pads indivisible sharded stablehlo.reduce_window ops in place by adjusting
// window strides and high-side padding to produce the divisible output shape,
// and masking padded input slots with each operand's init value.
class StablehloReduceWindowOpPattern
    : public OpConversionPattern<stablehlo::ReduceWindowOp> {
 public:
  StablehloReduceWindowOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                 PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      stablehlo::ReduceWindowOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    const PaddedTypeConverter* converter =
        getTypeConverter<PaddedTypeConverter>();
    const SymbolTable& symbolTable = converter->getSymbolTable();

    ValueRange origInputs = op.getInputs();
    ValueRange origResults = op.getResults();
    ValueRange adaptorInputs = adaptor.getInputs();
    ValueRange initValues = adaptor.getInitValues();
    if (origInputs.empty() || origResults.empty() ||
        adaptorInputs.size() != origInputs.size() ||
        initValues.size() != origInputs.size()) {
      return failure();
    }
    auto origInputType = dyn_cast<RankedTensorType>(origInputs[0].getType());
    auto paddedInputType =
        dyn_cast<RankedTensorType>(adaptorInputs[0].getType());
    auto origResultType = dyn_cast<RankedTensorType>(origResults[0].getType());
    if (!origInputType || !paddedInputType || !origResultType) {
      return failure();
    }
    auto paddedResultType = cast<RankedTensorType>(getDivisiblePaddedType(
        origResultType, converter->getSharding(origResults[0]), symbolTable));

    // Verify variadic inputs and padded results have uniform shapes.
    for (auto [origInVal, paddedInVal] : llvm::zip_equal(
             origInputs.drop_front(1), adaptorInputs.drop_front(1))) {
      auto origInTy = dyn_cast<RankedTensorType>(origInVal.getType());
      auto paddedInTy = dyn_cast<RankedTensorType>(paddedInVal.getType());
      if (!origInTy || origInTy.getShape() != origInputType.getShape() ||
          !paddedInTy || paddedInTy.getShape() != paddedInputType.getShape()) {
        return rewriter.notifyMatchFailure(
            op, "variadic reduce_window inputs must have matching shapes");
      }
    }

    SmallVector<Type> newResultTypes;
    newResultTypes.reserve(origResults.size());
    newResultTypes.push_back(paddedResultType);
    for (Value origRes : origResults.drop_front(1)) {
      auto origResTy = dyn_cast<RankedTensorType>(origRes.getType());
      if (!origResTy || origResTy.getShape() != origResultType.getShape()) {
        return rewriter.notifyMatchFailure(
            op, "variadic reduce_window results must have matching shapes");
      }
      auto paddedResTy = cast<RankedTensorType>(getDivisiblePaddedType(
          origResTy, converter->getSharding(origRes), symbolTable));
      if (paddedResTy.getShape() != paddedResultType.getShape()) {
        return rewriter.notifyMatchFailure(
            op,
            "variadic reduce_window padded results must have matching shapes");
      }
      newResultTypes.push_back(paddedResTy);
    }

    // Adjust per-dim stride/high-pad for padded shapes and collect dims
    // needing init-value masking.
    FailureOr<PaddedReduceWindowAttrs> paddedAttrs =
        computePaddedReduceWindowAttrs(op, origInputType, paddedInputType,
                                       origResultType, paddedResultType,
                                       rewriter);
    if (failed(paddedAttrs)) {
      return rewriter.notifyMatchFailure(
          op, "cannot adjust reduce_window padding on dynamic dimension");
    }

    // Mask padded input slots with init values unless the padding cache
    // already matches. Check element types before emitting any ops so a
    // mismatch fails cleanly without partial IR mutations.
    SmallVector<Value> paddedInputs = llvm::to_vector(adaptorInputs);
    if (!paddedAttrs->dimsToEnforce.empty()) {
      SmallVector<size_t> inputsToMask;
      for (auto [idx, input] : llvm::enumerate(paddedInputs)) {
        std::optional<PaddingValueKind> paddingKind =
            getPaddingValueKind(initValues[idx]);
        if (!paddingKind || cache.getPadding(input) != paddingKind) {
          if (getElementTypeOrSelf(initValues[idx]) !=
              cast<RankedTensorType>(origInputs[idx].getType())
                  .getElementType()) {
            return rewriter.notifyMatchFailure(
                op,
                "cannot mask reduce_window input when init value element type "
                "differs");
          }
          inputsToMask.push_back(idx);
        }
      }
      for (size_t idx : inputsToMask) {
        paddedInputs[idx] = ensurePaddingWithValue(
            op.getLoc(), paddedInputs[idx],
            cast<RankedTensorType>(origInputs[idx].getType()), initValues[idx],
            rewriter, paddedAttrs->dimsToEnforce);
      }
    }

    auto newOp = stablehlo::ReduceWindowOp::create(
        rewriter, op.getLoc(), newResultTypes, paddedInputs, initValues,
        op.getWindowDimensionsAttr(), paddedAttrs->windowStrides,
        op.getBaseDilationsAttr(), op.getWindowDilationsAttr(),
        paddedAttrs->padding);
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.inlineRegionBefore(op.getBody(), newOp.getBody(),
                                newOp.getBody().end());
    for (auto [origRes, newRes] :
         llvm::zip_equal(origResults, newOp.getResults())) {
      if (TensorShardingAttr resSharding = converter->getSharding(origRes)) {
        setSharding(newRes, resSharding);
      }
    }
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }

 private:
  PaddingCache& cache;
};

// Widens indices to i32 (or i64 if maxBound does not fit in i32) when maxBound
// cannot be represented in the current element type of indices.
Value maybeWidenIndices(Location loc, Value indices, int64_t maxBound,
                        TensorShardingAttr idxSharding, OpBuilder& builder) {
  auto indicesType = cast<RankedTensorType>(indices.getType());
  if (canRepresentInt(indicesType.getElementType(), maxBound)) {
    return indices;
  }
  Type elemType = getIndexOrOffsetType(builder, requires64BitOffset(maxBound));
  Value widened = stablehlo::ConvertOp::create(
      builder, loc, indicesType.clone(elemType), indices);
  if (idxSharding) {
    setSharding(widened, idxSharding);
  }
  return widened;
}

class StablehloGatherOpPattern
    : public OpConversionPattern<stablehlo::GatherOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      stablehlo::GatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    Value operand = adaptor.getOperand();
    Value startIndices = adaptor.getStartIndices();
    auto origOperandType = op.getOperand().getType();
    auto paddedOperandType = dyn_cast<RankedTensorType>(operand.getType());
    auto startIndicesType = dyn_cast<RankedTensorType>(startIndices.getType());
    if (!origOperandType || !paddedOperandType || !startIndicesType) {
      return failure();
    }

    ArrayRef<int64_t> startIndexMap =
        op.getDimensionNumbers().getStartIndexMap();
    ArrayRef<int64_t> collapsedSliceDims =
        op.getDimensionNumbers().getCollapsedSliceDims();
    ArrayRef<int64_t> operandBatchingDims =
        op.getDimensionNumbers().getOperandBatchingDims();
    int64_t indexVectorDim = op.getDimensionNumbers().getIndexVectorDim();

    // When a full-slice offset dim (not collapsed and not a batching dim) is
    // padded, increase its slice size to the padded operand dim size if it is
    // either unindexed (not in start_index_map) or its corresponding result
    // offset dim is padded to the same size. For padded dims in
    // start_index_map, also widen narrow index types if needed, and clamp
    // start indices when the slice size is not increased.
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    auto paddedResultType = cast<RankedTensorType>(getDivisiblePaddedType(
        op.getType(), outSharding, converter->getSymbolTable()));
    ArrayRef<int64_t> offsetDims = op.getDimensionNumbers().getOffsetDims();

    SmallVector<int64_t> sliceSizes(op.getSliceSizes());
    bool needsIndexWiden = false;
    bool needsIndexClamp = false;
    int64_t offsetDimIdx = 0;
    for (int64_t d = 0; d < origOperandType.getRank(); ++d) {
      bool isOffsetDim = !llvm::is_contained(collapsedSliceDims, d) &&
                         !llvm::is_contained(operandBatchingDims, d);
      int64_t resultDim = isOffsetDim ? offsetDims[offsetDimIdx++] : -1;
      if (paddedOperandType.getDimSize(d) > origOperandType.getDimSize(d)) {
        bool inStartIndexMap = llvm::is_contained(startIndexMap, d);
        needsIndexWiden |= inStartIndexMap;
        if (isOffsetDim && sliceSizes[d] == origOperandType.getDimSize(d) &&
            (!inStartIndexMap || paddedResultType.getDimSize(resultDim) ==
                                     paddedOperandType.getDimSize(d))) {
          sliceSizes[d] = paddedOperandType.getDimSize(d);
        } else if (inStartIndexMap) {
          needsIndexClamp = true;
        }
      }
    }

    Location loc = op.getLoc();
    TensorShardingAttr idxSharding =
        converter->getSharding(op.getStartIndices());
    if (needsIndexWiden) {
      int64_t maxBound = 0;
      for (int64_t d : startIndexMap) {
        maxBound =
            std::max({maxBound, paddedOperandType.getDimSize(d) - 1,
                      origOperandType.getDimSize(d) - op.getSliceSizes()[d]});
      }
      startIndices =
          maybeWidenIndices(loc, startIndices, maxBound, idxSharding, rewriter);
      startIndicesType = cast<RankedTensorType>(startIndices.getType());
    }

    // StableHLO gather clamps out-of-bounds indices for dimension d to:
    //   effective_index[d] = min(max(start_index[d], 0), dim_size(d) -
    //   slice_size(d))
    //
    // If we pad an indexing dim without increasing its slice size, we apply
    // this formula using the unpadded dimension size to preserve the semantics
    // of the original gather.
    if (needsIndexClamp) {
      Type elemType = startIndicesType.getElementType();
      Value maxConst;
      if (indexVectorDim == startIndicesType.getRank()) {
        // Implicit 1-element index vector, splat the single scalar maxIdx to
        // the shape of startIndices.
        int64_t d = startIndexMap[0];
        int64_t maxIdx = origOperandType.getDimSize(d) - op.getSliceSizes()[d];
        auto maxAttr = DenseElementsAttr::get(
            startIndicesType, rewriter.getIntegerAttr(elemType, maxIdx));
        maxConst = stablehlo::ConstantOp::create(rewriter, loc, maxAttr);
      } else {
        // Explicit index vector, create a 1D constant and broadcast it along
        // indexVectorDim to startIndicesType.
        SmallVector<Attribute> maxVals;
        for (size_t k = 0; k < startIndexMap.size(); ++k) {
          int64_t d = startIndexMap[k];
          int64_t maxIdx =
              origOperandType.getDimSize(d) - op.getSliceSizes()[d];
          maxVals.push_back(rewriter.getIntegerAttr(elemType, maxIdx));
        }
        auto vecType = RankedTensorType::get(
            {static_cast<int64_t>(startIndexMap.size())}, elemType);
        Value vecConst = stablehlo::ConstantOp::create(
            rewriter, loc, DenseElementsAttr::get(vecType, maxVals));
        maxConst = stablehlo::BroadcastInDimOp::create(
            rewriter, loc, startIndicesType, vecConst,
            rewriter.getDenseI64ArrayAttr({indexVectorDim}));
      }
      if (idxSharding) setSharding(maxConst, idxSharding);
      startIndices =
          stablehlo::MinOp::create(rewriter, loc, startIndices, maxConst);
      if (idxSharding) setSharding(startIndices, idxSharding);
    }

    SmallVector<ShapedTypeComponents> inferredReturnShapes;
    auto newSliceSizesAttr = rewriter.getDenseI64ArrayAttr(sliceSizes);
    if (failed(mlir::hlo::inferGatherOp(
            op.getLoc(), operand, startIndices,
            op.getDimensionNumbers().getOffsetDims(),
            op.getDimensionNumbers().getCollapsedSliceDims(),
            op.getDimensionNumbers().getOperandBatchingDims(),
            op.getDimensionNumbers().getStartIndicesBatchingDims(),
            op.getDimensionNumbers().getStartIndexMap(),
            op.getDimensionNumbers().getIndexVectorDim(), sliceSizes,
            inferredReturnShapes))) {
      return failure();
    }
    SmallVector<Type> inferredTypes = {RankedTensorType::get(
        inferredReturnShapes[0].getDims(), origOperandType.getElementType())};
    SmallVector<Type> newResultTypes = computeReconciledResultTypes(
        op, inferredTypes, converter->getSymbolTable());
    auto newGather = stablehlo::GatherOp::create(
        rewriter, op.getLoc(), newResultTypes[0], operand, startIndices,
        op.getDimensionNumbersAttr(), newSliceSizesAttr,
        op.getIndicesAreSortedAttr());
    copyPaddedOpAttrs(op, newGather);
    if (outSharding) {
      setSharding(newGather.getResult(), outSharding);
    }
    rewriter.replaceOp(op, newGather.getResult());
    return success();
  }
};

// Clamps a 0D scalar start index to `maxIdx` using the unpadded dimension
// bound. Folds constant start indices in place so downstream patterns that
// inspect constant indices (such as isCommunicationFreeDynamicUpdateSliceDim)
// continue to see a constant operand.
Value clampScalarStartIndex(Location loc, Value startIndex, int64_t maxIdx,
                            ConversionPatternRewriter& rewriter) {
  auto indexType = cast<RankedTensorType>(startIndex.getType());
  Type elemType = indexType.getElementType();
  // If maxIdx is already >= the maximum representable value of elemType (so
  // maxIdx + 1 is not representable), no index value in elemType can exceed
  // maxIdx.
  if (maxIdx == std::numeric_limits<int64_t>::max() ||
      !canRepresentInt(elemType, maxIdx + 1)) {
    return startIndex;
  }
  TensorShardingAttr idxSharding = getSharding(startIndex);
  ElementsAttr constAttr;
  if (auto sdyConst = startIndex.getDefiningOp<sdy::ConstantOp>()) {
    constAttr = sdyConst.getValue();
  } else if (auto shloConst =
                 startIndex.getDefiningOp<stablehlo::ConstantOp>()) {
    constAttr = shloConst.getValue();
  }
  if (constAttr && constAttr.isSplat()) {
    APInt val = constAttr.getSplatValue<APInt>();
    bool isInBounds =
        elemType.isUnsignedInteger() ? val.ule(maxIdx) : val.sle(maxIdx);
    if (isInBounds) {
      return startIndex;
    }
  }
  auto maxConst = stablehlo::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(indexType,
                             rewriter.getIntegerAttr(elemType, maxIdx)));
  if (idxSharding) {
    setSharding(maxConst, idxSharding);
  }
  if (constAttr && constAttr.isSplat()) {
    return maxConst;
  }
  auto clamped = stablehlo::MinOp::create(rewriter, loc, startIndex, maxConst);
  if (idxSharding) {
    setSharding(clamped, idxSharding);
  }
  return clamped;
}

template <typename OpTy>
class DynamicSlicePattern : public OpConversionPattern<OpTy> {
 public:
  using OpConversionPattern<OpTy>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      OpTy op, typename OpTy::Adaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    static_assert(std::is_same_v<OpTy, stablehlo::DynamicSliceOp> ||
                  std::is_same_v<OpTy, stablehlo::DynamicUpdateSliceOp>);
    constexpr bool isDynamicSlice =
        std::is_same_v<OpTy, stablehlo::DynamicSliceOp>;
    auto* converter =
        static_cast<const PaddedTypeConverter*>(this->getTypeConverter());
    Value operand = adaptor.getOperand();
    auto origOperandType = op.getOperand().getType();
    auto paddedOperandType = dyn_cast<RankedTensorType>(operand.getType());
    RankedTensorType origResultType = op.getType();
    if (!origOperandType || !paddedOperandType || !origResultType) {
      return failure();
    }

    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    auto paddedResultType = cast<RankedTensorType>(getDivisiblePaddedType(
        origResultType, outSharding, converter->getSymbolTable()));

    ArrayRef<int64_t> origSliceSizes;
    SmallVector<int64_t> paddedSliceSizes;
    if constexpr (isDynamicSlice) {
      origSliceSizes = op.getSliceSizes();
      paddedSliceSizes.assign(origSliceSizes.begin(), origSliceSizes.end());
      for (int64_t d = 0; d < origOperandType.getRank(); ++d) {
        if (paddedResultType.getDimSize(d) != origResultType.getDimSize(d)) {
          paddedSliceSizes[d] = paddedResultType.getDimSize(d);
        }
      }
    } else {
      auto origUpdateType = op.getUpdate().getType();
      auto paddedUpdateType =
          dyn_cast<RankedTensorType>(adaptor.getUpdate().getType());
      if (!origUpdateType || !paddedUpdateType) {
        return failure();
      }
      origSliceSizes = origUpdateType.getShape();
      paddedSliceSizes.assign(paddedUpdateType.getShape().begin(),
                              paddedUpdateType.getShape().end());
    }

    SmallVector<Value> startIndices(adaptor.getStartIndices());
    for (int64_t d = 0; d < origOperandType.getRank(); ++d) {
      if (paddedOperandType.getDimSize(d) > origOperandType.getDimSize(d) &&
          paddedSliceSizes[d] < paddedOperandType.getDimSize(d)) {
        int64_t maxIdx = origOperandType.getDimSize(d) - origSliceSizes[d];
        startIndices[d] = clampScalarStartIndex(op.getLoc(), startIndices[d],
                                                maxIdx, rewriter);
      }
    }

    OpTy newOp;
    if constexpr (isDynamicSlice) {
      newOp = stablehlo::DynamicSliceOp::create(
          rewriter, op.getLoc(), paddedResultType, operand, startIndices,
          rewriter.getDenseI64ArrayAttr(paddedSliceSizes));
    } else {
      newOp = stablehlo::DynamicUpdateSliceOp::create(
          rewriter, op.getLoc(), paddedResultType, operand, adaptor.getUpdate(),
          startIndices);
    }
    copyPaddedOpAttrs(op, newOp);
    if (outSharding) {
      setSharding(newOp.getResult(), outSharding);
    }
    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

class StablehloReduceOpPattern
    : public OpConversionPattern<stablehlo::ReduceOp> {
 public:
  StablehloReduceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                           PaddingCache& cache)
      : OpConversionPattern(converter, ctx), cache(cache) {}

  LogicalResult matchAndRewrite(
      stablehlo::ReduceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const PaddedTypeConverter*>(getTypeConverter());
    Location loc = op.getLoc();
    int64_t numInputs = op.getInputs().size();

    SmallVector<Value> allOperands;
    allOperands.reserve(numInputs + adaptor.getInitValues().size());
    for (int64_t i = 0; i < numInputs; ++i) {
      Value input = adaptor.getInputs()[i];
      Value initVal = adaptor.getInitValues()[i];
      auto origType = cast<RankedTensorType>(op.getInputs()[i].getType());
      if ((matchPattern(initVal, m_Zero()) ||
           matchPattern(initVal, m_AnyZeroFloat())) &&
          cache.getPadding(input) == PaddingValueKind::kZero) {
        allOperands.push_back(input);
      } else {
        allOperands.push_back(ensurePaddingWithValue(
            loc, input, origType, initVal, rewriter, op.getDimensions()));
      }
    }
    allOperands.append(adaptor.getInitValues().begin(),
                       adaptor.getInitValues().end());

    return padGenericOp(op, allOperands, converter, rewriter);
  }

 private:
  PaddingCache& cache;
};

class StablehloScatterOpPattern
    : public OpConversionPattern<stablehlo::ScatterOp> {
 public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(stablehlo::ScatterOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter& b) const override {
    auto* converter = getTypeConverter<PaddedTypeConverter>();
    SmallVector<Value> values(adaptor.getOperands());
    Value& scatterIndices = values[op.getInputs().size()];
    RankedTensorType origType = op.getScatterIndices().getType();
    bool clearSorted = false;
    if (origType != scatterIndices.getType() && origType.getNumElements() > 0) {
      Type elemType = origType.getElementType();
      if (elemType.isUnsignedInteger()) {
        auto inputType = cast<RankedTensorType>(values.front().getType());
        int64_t maxBound = 0;
        for (int64_t dim :
             op.getScatterDimensionNumbers().getScatterDimsToOperandDims()) {
          maxBound = std::max(maxBound, inputType.getDimSize(dim));
        }
        scatterIndices = maybeWidenIndices(
            op.getLoc(), scatterIndices, maxBound,
            converter->getSharding(op.getScatterIndices()), b);
        elemType = getElementTypeOrSelf(scatterIndices);
        origType = origType.clone(elemType);
      }
      // Masks trailing padded scatter_indices slots with sentinel values out of
      // bounds so zero padding does not scatter phantom updates into index 0.
      IntegerAttr oobAttr = b.getIntegerAttr(elemType, -1);
      auto oobConstant = stablehlo::ConstantOp::create(b, op.getLoc(), oobAttr);
      scatterIndices = ensurePaddingWithValue(op.getLoc(), scatterIndices,
                                              origType, oobConstant, b);
      // Sentinel padding violates StableHLO sortedness and breaks adjacent
      // duplicate index coalescing.
      clearSorted = op.getIndicesAreSorted();
    }
    FailureOr<Operation*> paddedOp = padGenericOp(op, values, converter, b);
    if (failed(paddedOp)) {
      return failure();
    }
    if (clearSorted) {
      b.modifyOpInPlace(*paddedOp, [&]() {
        cast<stablehlo::ScatterOp>(*paddedOp).setIndicesAreSorted(false);
      });
    }
    return success();
  }
};

struct PadForDivisibilityPass
    : public impl::PadForDivisibilityPassBase<PadForDivisibilityPass> {
  using PadForDivisibilityPassBase::PadForDivisibilityPassBase;

 protected:
  void runOnOperation() final {
    PaddingCache paddingCache;
    ModuleOp moduleOp = getOperation();
    SymbolTable symbolTable(moduleOp);

    PaddedTypeConverter typeConverter(symbolTable);
    moduleOp.walk([&](func::FuncOp funcOp) {
      typeConverter.populateArgShardings(funcOp);
    });
    moduleOp.walk<WalkOrder::PreOrder>([&](Operation* op) {
      if (auto dataFlowOp = dyn_cast<ShardableDataFlowOpInterface>(op)) {
        typeConverter.populateArgShardings(dataFlowOp);
      }
      if (auto whileOp = dyn_cast<stablehlo::WhileOp>(op)) {
        typeConverter.populateArgShardings(whileOp);
      }
    });

    RewritePatternSet patterns(&getContext());
    patterns.add<FuncOpSignaturePattern, GenericOpPattern,
                 PartitioningOpInterfacePattern, StablehloGatherOpPattern,
                 StablehloReshapeOpPattern>(typeConverter, &getContext());
    patterns.add<StablehloScatterOpPattern>(typeConverter, &getContext());
    patterns.add<StablehloSliceOpPattern, StablehloPadOpPattern>(
        typeConverter, &getContext(), paddingCache);
    // Sharing the padding cache reference across pattern instances is safe from
    // data races because pattern application within a function is sequential.
    // TODO(b/553579414): remove the pattern for stablehlo.ConstantOp.
    patterns
        .add<AllSliceOpPattern, StablehloDotOpPattern<stablehlo::DotOp>,
             StablehloDotOpPattern<stablehlo::DotGeneralOp>,
             StablehloConvolutionOpPattern, StablehloReduceWindowOpPattern,
             StablehloReduceOpPattern, AllToAllOpPattern, AllGatherOpPattern,
             ReduceScatterOpPattern, ConstantOpPattern<sdy::ConstantOp>,
             ConstantOpPattern<stablehlo::ConstantOp>>(
            typeConverter, &getContext(), paddingCache);
    patterns.add<DynamicSlicePattern<stablehlo::DynamicSliceOp>,
                 DynamicSlicePattern<stablehlo::DynamicUpdateSliceOp>>(
        typeConverter, &getContext());
    ConversionTarget target(getContext());

    auto isLegalType = [&](Type type, TensorShardingAttr sharding) {
      return getDivisiblePaddedType(type, sharding, symbolTable) == type;
    };
    auto isLegalValue = [&](Value value) {
      return isLegalType(value.getType(), typeConverter.getSharding(value));
    };

    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      if (op.isPublic()) {
        for (BlockArgument arg : op.getArguments()) {
          if (!isLegalValue(arg)) return false;
        }
        for (int i = 0; i < op.getNumResults(); ++i) {
          if (!isLegalType(op.getResultTypes()[i],
                           getFuncResultSharding(op, i))) {
            return false;
          }
        }
        return true;
      }
      return llvm::all_of(op.getArguments(), isLegalValue) &&
             llvm::all_of(llvm::seq<int>(0, op.getNumResults()), [&](int i) {
               return isLegalType(op.getResultTypes()[i],
                                  getFuncResultSharding(op, i));
             });
    });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      auto funcOp = op->getParentOfType<func::FuncOp>();
      if (!funcOp) {
        return true;
      }
      return op.getOperandTypes() == funcOp.getResultTypes();
    });
    target.addDynamicallyLegalOp<func::CallOp>([&](func::CallOp op) {
      auto callee = symbolTable.lookup<func::FuncOp>(op.getCallee());
      if (!callee) {
        return true;
      }
      if (op.getNumOperands() != callee.getNumArguments()) {
        return false;
      }
      for (auto [operand, arg] :
           llvm::zip(op.getOperands(), callee.getArguments())) {
        if (operand.getType() != typeConverter.convertArgType(arg)) {
          return false;
        }
      }
      if (op.getNumResults() != callee.getNumResults()) {
        return false;
      }
      for (int i = 0; i < callee.getNumResults(); ++i) {
        if (op.getResult(i).getType() !=
            typeConverter.convertResultType(callee, i)) {
          return false;
        }
      }
      return true;
    });
    target.addDynamicallyLegalDialect<stablehlo::StablehloDialect>(
        [&](Operation* op) {
          return llvm::all_of(op->getResults(), isLegalValue) &&
                 llvm::all_of(op->getOperands(), isLegalValue);
        });

    target.addDynamicallyLegalDialect<SdyDialect>([&](Operation* op) {
      if (auto allSliceOp = dyn_cast<AllSliceOp>(op)) {
        return isLegalType(allSliceOp.getOperand().getType(),
                           allSliceOp.getOutSharding());
      }
      if (auto reduceScatterOp = dyn_cast<ReduceScatterOp>(op)) {
        return isLegalType(reduceScatterOp.getOperand().getType(),
                           reduceScatterOp.getOutSharding());
      }
      if (auto allGatherOp = dyn_cast<AllGatherOp>(op)) {
        return llvm::all_of(op->getOperands(), isLegalValue);
      }
      if (auto allToAllOp = dyn_cast<AllToAllOp>(op)) {
        return llvm::all_of(op->getOperands(), isLegalValue) &&
               llvm::all_of(op->getResults(), isLegalValue);
      }
      if (auto dataFlowOp = dyn_cast<ShardableDataFlowOpInterface>(op)) {
        return llvm::all_of(op->getOperands(), isLegalValue) &&
               llvm::all_of(op->getResults(), isLegalValue) &&
               llvm::all_of(dataFlowOp.getBlockArgumentEdgeOwners(),
                            isLegalValue);
      }
      if (auto returnOp = dyn_cast<ReturnOp>(op)) {
        if (auto dataFlowOp =
                returnOp->getParentOfType<ShardableDataFlowOpInterface>()) {
          for (auto [operand, result, sharding] :
               llvm::zip_equal(returnOp.getOperands(), dataFlowOp->getResults(),
                               dataFlowOp.getOpResultEdgeOwnerShardings())) {
            TensorShardingAttr returnSharding =
                sharding
                    ? dataFlowOp.transformTargetSharding(
                          result, sharding,
                          DataFlowShardingTransformType::kBeforeEdgePropagation)
                    : nullptr;
            if (!isLegalType(operand.getType(), returnSharding)) {
              return false;
            }
          }
        }
        return llvm::all_of(returnOp.getOperands(), isLegalValue);
      }
      if (isa<AllReduceOp, CollectivePermuteOp, ConstantOp>(op)) {
        return llvm::all_of(op->getOperands(), isLegalValue) &&
               llvm::all_of(op->getResults(), isLegalValue);
      }
      return true;
    });

    // Register remaining ops for padding if their operands and results are
    // illegal.
    target.markUnknownOpDynamicallyLegal([&](Operation* op) {
      return llvm::all_of(op->getResults(), isLegalValue) &&
             llvm::all_of(op->getOperands(), isLegalValue);
    });

    target.addIllegalOp<UnrealizedConversionCastOp>();

    if (failed(applyPartialConversion(moduleOp, target, std::move(patterns)))) {
      return signalPassFailure();
    }

    // Unrealizable cast in the context of pad-for-divisibility is typically
    // caused by inconsistent sharding and we want to emit an error to aid
    // debugging.
    auto walkResult = moduleOp.walk([](UnrealizedConversionCastOp op) {
      op.emitOpError(
          "found unrealized_conversion_cast after pad-for-divisibility");
      return WalkResult::interrupt();
    });
    if (walkResult.wasInterrupted()) {
      return signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace sdy
}  // namespace mlir
