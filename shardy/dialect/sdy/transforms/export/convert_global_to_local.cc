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
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/util.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_CONVERTGLOBALTOLOCALPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {

// Computes the local type of a given type and sharding.
//
// If the sharding is not defined or the mesh is not defined, the original
// type is returned. If the sharding is defined and the mesh is defined,
// the local type is computed using the sharding. If the local type
// computation fails, an error is reported.
Type getLocalType(Type type, TensorShardingAttr sharding,
                  const SymbolTable& symbolTable) {
  if (!sharding) {
    return type;
  }
  MeshAttr mesh = sharding.getMesh(symbolTable);
  if (!mesh) {
    return type;
  }

  Type localType =
      sharding.getLocalType(type, mesh, /*allowNonDivisible=*/false);
  SDY_CHECK(localType)
      << "Failed to compute local type due to non-divisible sharding";
  return localType;
}

void copyFrontendAttributes(Operation* from, Operation* to) {
  constexpr StringRef kFrontendAttributesAttr = "mhlo.frontend_attributes";
  if (Attribute frontendAttrs =
          from->getDiscardableAttr(kFrontendAttributesAttr)) {
    to->setDiscardableAttr(kFrontendAttributesAttr, frontendAttrs);
  }
}

// Builds the reduction computation body for AllReduceOp and ReduceScatterOp
// based on the specified ReductionOp (SUM, MIN, MAX).
template <typename OpWithComputation>
void buildReduceComputation(OpWithComputation opWithComputation,
                            Type elementType, ReductionOp reductionOp,
                            OpBuilder& builder) {
  switch (reductionOp) {
    case ReductionOp::SUM:
      return stablehlo::buildReduceBody<stablehlo::AddOp>(
          elementType, opWithComputation.getComputation(), builder);
    case ReductionOp::MIN:
      return stablehlo::buildReduceBody<stablehlo::MinOp>(
          elementType, opWithComputation.getComputation(), builder);
    case ReductionOp::MAX:
      return stablehlo::buildReduceBody<stablehlo::MaxOp>(
          elementType, opWithComputation.getComputation(), builder);
  }
  llvm_unreachable("unknown ReductionOp");
}

struct ConversionState {
  llvm::DenseSet<Operation*> toConvertOps;
  llvm::DenseMap<Operation*, SmallVector<AxisRefAttr>> opToManualAxes;
  int64_t nextChannelId = 0;
  int64_t replicaCount = 1;
  int64_t partitionCount = 1;

  void addToConvertOp(Operation* op) { toConvertOps.insert(op); }
  void removeToConvertOp(Operation* op) { toConvertOps.erase(op); }
  bool needConversion(Operation* op) { return toConvertOps.contains(op); }
  int64_t getNextChannelId() { return nextChannelId++; }
};

Value getDeviceId(Location loc, const ConversionState& conversionState,
                  ConversionPatternRewriter& rewriter) {
  return sdy::getDeviceId(loc, conversionState.replicaCount,
                          conversionState.partitionCount, rewriter);
}

// Returns a channel handle with handle = getNextChannelId() and type = 1
// (CROSS_PARTITION) if usePartitionId is true. Otherwise returns nullptr (to
// perform cross-replica communication without channel handle).
stablehlo::ChannelHandleAttr getChannelHandle(ConversionState& conversionState,
                                              MLIRContext* ctx) {
  return sdy::getChannelHandle(ctx, conversionState.replicaCount,
                               conversionState.partitionCount,
                               conversionState.nextChannelId);
}

class GlobalToLocalTypeConverter : public TypeConverter {
 public:
  explicit GlobalToLocalTypeConverter(SymbolTable& symbolTable)
      : symbolTable(symbolTable) {
    addConversion([](Type type) { return type; });

    // Converts global RankedTensorType to local type.
    addConversion([&](Value value) -> std::optional<Type> {
      if (auto type = dyn_cast<RankedTensorType>(value.getType())) {
        return getLocalType(type, getSharding(value), symbolTable);
      }
      // Pass through to other converters if it is not a RankedTensorType.
      return std::nullopt;
    });

    // Materializations to resolve intermediate casts.
    auto materialize = [](OpBuilder& b, Type t, ValueRange inputs,
                          Location loc) -> Value {
      return UnrealizedConversionCastOp::create(b, loc, t, inputs).getResult(0);
    };
    addSourceMaterialization(materialize);
    addTargetMaterialization(materialize);
  }

  // Constructs a map from block argument to sharding attribute, as the block
  // will be unlinked during the FuncOp signature conversion which prevents us
  // from using the getSharding() utility function.
  void populateArgShardings(func::FuncOp funcOp) {
    for (BlockArgument arg : funcOp.getArguments()) {
      if (auto sharding = funcOp.getArgAttrOfType<TensorShardingAttr>(
              arg.getArgNumber(), "sdy.sharding")) {
        argShardings[arg] = sharding;
      }
    }
  }

  // Collects block arguments for ShardableDataFlowOp, such as
  // manual_computation.
  void populateArgShardings(ShardableDataFlowOpInterface op) {
    for (auto [arg, sharding] :
         llvm::zip(op.getBlockArgumentEdgeOwners(),
                   op.getBlockArgumentEdgeOwnerShardings())) {
      argShardings[arg] = sharding;
    }
  }

  void populateArgShardings(stablehlo::WhileOp whileOp) {
    for (Region* region : whileOp.getRegions()) {
      if (region->empty()) {
        continue;
      }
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

  // Retrieves the sharding of a value, checking the cached argShardings for
  // unlinked block args.
  TensorShardingAttr getSharding(Value value) const {
    if (auto blockArg = dyn_cast<BlockArgument>(value)) {
      // For block arguments, we look up the pre-populated sharding. This is
      // because the block is unlinked from its original function by the
      // conversion framework when FuncOp signature is converted.
      auto it = argShardings.find(blockArg);
      if (it != argShardings.end()) {
        return it->second;
      }
      // The block argument is not sharded.
      return nullptr;
    }
    // For other values, it's safe to call getSharding as we keep the sharding
    // attribute on the converted op.
    return mlir::sdy::getSharding(value);
  };

  SmallVector<Type> convertResultTypes(ValueRange results) const {
    SmallVector<Type> localResultTypes;
    localResultTypes.reserve(results.size());
    llvm::transform(results, std::back_inserter(localResultTypes),
                    [&](Value result) { return convertType(result); });
    return localResultTypes;
  }

  const SymbolTable& getSymbolTable() const { return symbolTable; }

 private:
  const SymbolTable& symbolTable;
  llvm::DenseMap<Value, TensorShardingAttr> argShardings;
};

// Returns the sharding axes along 'dim', or empty if 'sharding' is null,
// 'dim' is negative, or 'dim' exceeds its rank (for example, a rank-0
// single-device sharding).
ArrayRef<AxisRefAttr> getDimAxes(TensorShardingAttr sharding, int64_t dim) {
  return (sharding && dim >= 0 && dim < sharding.getRank())
             ? sharding.getDimShardings()[dim].getAxes()
             : ArrayRef<AxisRefAttr>();
}

// Returns whether all 'shardings' are fully replicated (including null or
// rank-0 single-device shardings).
bool areAllFullyReplicated(ArrayRef<TensorShardingAttr> shardings) {
  return llvm::all_of(shardings, [](TensorShardingAttr sharding) {
    return isFullyReplicated(sharding);
  });
}

// Verifies that 'inAxes' and 'outAxes' match for 'dim', emitting an op error
// otherwise.
LogicalResult verifyMatchingDimAxes(Operation* op, int64_t dim,
                                    ArrayRef<AxisRefAttr> inAxes,
                                    ArrayRef<AxisRefAttr> outAxes) {
  if (inAxes != outAxes) {
    return op->emitOpError()
           << "dimension " << dim << " has mismatched sharding axes ("
           << strippedAttrsString(inAxes) << " vs "
           << strippedAttrsString(outAxes)
           << "). This requires a reshard which should have been handled "
              "by previous passes.";
  }
  return success();
}

Operation* createLocalGenericOp(Operation* op, ValueRange operands,
                                const GlobalToLocalTypeConverter* typeConverter,
                                ConversionPatternRewriter& rewriter) {
  OperationState state(op->getLoc(), op->getName());
  state.addOperands(operands);
  state.addTypes(typeConverter->convertResultTypes(op->getResults()));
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
        signature->addInputs(index, typeConverter->convertType(arg));
      }
    }
    rewriter.inlineRegionBefore(oldRegion, newRegion, newRegion.end());
    if (signature) {
      if (failed(rewriter.convertRegionTypes(&newRegion, *typeConverter,
                                             &*signature))) {
        return nullptr;
      }
    }
  }
  return newOp;
}

// Converts op to its local version by replacing its operands with the already
// converted operands and removing the op from the toConvertOps list.
LogicalResult localizeGenericOp(Operation* op, ValueRange operands,
                                const GlobalToLocalTypeConverter* typeConverter,
                                ConversionState& conversionState,
                                ConversionPatternRewriter& rewriter) {
  Operation* newOp =
      createLocalGenericOp(op, operands, typeConverter, rewriter);
  rewriter.replaceOp(op, newOp->getResults());
  conversionState.removeToConvertOp(op);
  return success();
}

// Pattern for generic ops that do not require special handling beyond type
// conversion, such as StableHLO ops, sdy.all_reduce, etc.
class GenericOpPattern : public ConversionPattern {
 public:
  GenericOpPattern(TypeConverter& converter, MLIRContext* ctx,
                   ConversionState& state)
      : ConversionPattern(converter, MatchAnyOpTypeTag(), 1, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      Operation* op, ArrayRef<Value> operands,
      ConversionPatternRewriter& rewriter) const override {
    if ((isa_and_nonnull<SdyDialect, func::FuncDialect>(op->getDialect()) &&
         !isa<sdy::ReturnOp, func::CallOp, func::ReturnOp>(op)) ||
        isa<stablehlo::ConcatenateOp, stablehlo::ConvolutionOp,
            stablehlo::DotGeneralOp, stablehlo::DotOp,
            stablehlo::DynamicSliceOp, stablehlo::DynamicUpdateSliceOp,
            stablehlo::GatherOp, stablehlo::IotaOp, stablehlo::PadOp,
            stablehlo::ReduceOp, stablehlo::ReduceWindowOp,
            stablehlo::RngBitGeneratorOp, stablehlo::ScatterOp,
            stablehlo::SelectAndScatterOp, stablehlo::SliceOp,
            PartitioningOpInterface>(op)) {
      return failure();
    }
    return localizeGenericOp(
        op, operands,
        static_cast<const GlobalToLocalTypeConverter*>(typeConverter),
        conversionState, rewriter);
  }

 private:
  ConversionState& conversionState;
};

class PartitioningOpInterfacePattern
    : public OpInterfaceConversionPattern<PartitioningOpInterface> {
 public:
  PartitioningOpInterfacePattern(TypeConverter& converter, MLIRContext* ctx,
                                 ConversionState& state)
      : OpInterfaceConversionPattern<PartitioningOpInterface>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      PartitioningOpInterface op, ArrayRef<Value> operands,
      ConversionPatternRewriter& rewriter) const override {
    const auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    if (std::optional<LogicalResult> res = op.convertGlobalToLocal(
            operands, rewriter, *converter, converter->getSymbolTable())) {
      if (failed(*res)) {
        return failure();
      }
      conversionState.removeToConvertOp(op);
      return success();
    }
    return localizeGenericOp(op, operands, converter, conversionState,
                             rewriter);
  }

 private:
  ConversionState& conversionState;
};

class FuncOpSignaturePattern : public OpConversionPattern<func::FuncOp> {
 public:
  FuncOpSignaturePattern(TypeConverter& converter, MLIRContext* ctx,
                         ConversionState& state)
      : OpConversionPattern<func::FuncOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      func::FuncOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    TypeConverter::SignatureConversion signature(op.getNumArguments());
    for (auto [index, arg] : llvm::enumerate(op.getArguments())) {
      signature.addInputs(index, converter->convertType(arg));
    }
    SmallVector<Type> newResultTypes;
    for (int i = 0; i < op.getNumResults(); ++i) {
      Type globalType = op.getResultTypes()[i];
      if (auto rankedType = dyn_cast<RankedTensorType>(globalType)) {
        auto sharding = getFuncResultSharding(op, i);
        newResultTypes.push_back(
            getLocalType(rankedType, sharding, symbolTable));
      } else {
        newResultTypes.push_back(globalType);
      }
    }
    conversionState.removeToConvertOp(op);
    auto newFuncType =
        rewriter.getFunctionType(signature.getConvertedTypes(), newResultTypes);
    // Update the function type.
    rewriter.modifyOpInPlace(op, [&] { op.setType(newFuncType); });

    if (failed(rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter(),
                                           &signature))) {
      return failure();
    }

    return success();
  }

 private:
  ConversionState& conversionState;
};

// Returns the channel ID after the maximum channel ID in the given `moduleOp`.
// TODO(b/419222666): remove dependency on `channel_handle` attribute name.
int64_t getNextChannelId(ModuleOp moduleOp) {
  int64_t maxChannelId = 0;
  moduleOp->walk([&](mlir::Operation* op) {
    if (auto channelHandle =
            op->getAttrOfType<stablehlo::ChannelHandleAttr>("channel_handle")) {
      maxChannelId = std::max(maxChannelId, channelHandle.getHandle());
    }
  });
  return maxChannelId + 1;
}

// Returns a ReplicaGroupMeshAxesAttr based on the provided axes and mesh.
Attribute getReplicaGroupsV3(ArrayRef<AxisRefAttr> axes, MeshAttr mesh,
                             Attribute meshOrRef, OpBuilder& rewriter) {
  MLIRContext* ctx = rewriter.getContext();
  SmallVector<AxisRefAttr> mergedAxes;
  for (AxisRefAttr axis : axes) {
    addAxisOrMerge(mergedAxes, axis, mesh);
  }
  SmallVector<Attribute> shloAxes;
  for (AxisRefAttr axis : mergedAxes) {
    shloAxes.push_back(convertAxisRefAttr(axis));
  }
  return mlir::stablehlo::ReplicaGroupMeshAxesAttr::get(
      ctx, meshOrRef, rewriter.getArrayAttr(shloAxes));
}

Attribute getReplicaGroups(ArrayRef<AxisRefAttr> axes, MeshAttr mesh,
                           Attribute meshOrRef, bool enableRGV3,
                           OpBuilder& rewriter) {
  return enableRGV3 ? getReplicaGroupsV3(axes, mesh, meshOrRef, rewriter)
                    : getReplicaGroups(
                          AxisRefListAttr::get(rewriter.getContext(), axes),
                          mesh, rewriter);
}

// Returns a pair containing the replica groups (as an Attribute) and the
// total number of devices in each group.
std::pair<Attribute, int64_t> getReplicaGroupsAndSize(
    ArrayRef<AxisRefAttr> axes, MeshAttr mesh, Attribute meshOrRef,
    bool enableRGV3, OpBuilder& rewriter) {
  if (enableRGV3) {
    Attribute replicaGroups =
        getReplicaGroupsV3(axes, mesh, meshOrRef, rewriter);
    // Group size is the product of the sizes of the sharding axes.
    int64_t groupSize = getTotalAxesSize(axes, mesh);
    return {replicaGroups, groupSize};
  }

  DenseIntElementsAttr replicaGroups = getReplicaGroups(
      AxisRefListAttr::get(rewriter.getContext(), axes), mesh, rewriter);
  // Group size is the last dimension of the 2D dense tensor.
  int64_t groupSize = replicaGroups.getShapedType().getShape().back();
  return {replicaGroups, groupSize};
}

// Returns the reduction op if the op introduces partial results related to the
// given reductionAxes for its operands with kReduction factors, or std::nullopt
// otherwise.
//
// The op introduces partial results if either:
//   - The result's sharding has unreduced axes containing reductionAxes, or
//   - the result is fed directly into an AllReduce or ReduceScatter on
//     reductionAxes.
//
// We assume if an op that can introduce partial result and produce multiple
// results, all of its results should be sharded the same way. This is the case
// with the current StableHLO ops.
//
// Precondition: 'mesh' must be non-null.
std::optional<ReductionOp> getPartialResultReductionOp(
    Operation* op, ArrayRef<AxisRefAttr> reductionAxes, StringRef opName,
    MeshAttr mesh, const GlobalToLocalTypeConverter* converter) {
  SDY_CHECK(mesh);
  auto containsReductionAxes = [&](ArrayRef<AxisRefAttr> axes) {
    if (axes.empty()) {
      return false;
    }
    SmallVector<AxisRefAttr> missingReductionAxes =
        getAxisSetDiff(reductionAxes, axes, mesh);
    if (missingReductionAxes.empty()) {
      return true;
    }
    // Otherwise, none of the sharded reduction axes of the op should be in
    // `axes` (the axes only come from operands' unreduced axes).
    SDY_CHECK(ArrayRef<AxisRefAttr>(missingReductionAxes) == reductionAxes)
        << "The unreduced or reduction axes for the " << opName.str()
        << " result must either contain all or none of the sharded "
           "reduction dimensions of the "
        << opName.str() << ".";
    return false;
  };

  // All results of a reduction op share the same sharding and unreduced axes,
  // so we only need to inspect the first result.
  Value res = op->getResult(0);
  TensorShardingAttr resSharding = converter->getSharding(res);
  if (resSharding && containsReductionAxes(resSharding.getUnreducedAxes())) {
    return resSharding.getReductionOp();
  }

  // Otherwise, if the op is fed directly into an AllReduce or ReduceScatter on
  // reductionAxes, we consider it to introduce a partial result and the
  // upstream passes forgot to properly annotate the result with unreduced axes.
  for (Operation* user : res.getUsers()) {
    if (auto allReduce = dyn_cast<sdy::AllReduceOp>(user)) {
      if (containsReductionAxes(allReduce.getReductionAxes())) {
        return allReduce.getReductionOp();
      }
    }
    if (auto reduceScatter = dyn_cast<sdy::ReduceScatterOp>(user)) {
      SmallVector<AxisRefAttr> reduceScatterAxes;
      for (AxisRefListAttr axesList : reduceScatter.getReduceScatterAxes()) {
        llvm::append_range(reduceScatterAxes, axesList.getValue());
      }
      if (containsReductionAxes(reduceScatterAxes)) {
        return reduceScatter.getReductionOp();
      }
    }
  }
  return std::nullopt;
}

bool doesOpIntroducePartialResult(Operation* op,
                                  ArrayRef<AxisRefAttr> reductionAxes,
                                  StringRef opName, MeshAttr mesh,
                                  const GlobalToLocalTypeConverter* converter) {
  return getPartialResultReductionOp(op, reductionAxes, opName, mesh, converter)
      .has_value();
}

ValueRange createAllReduceForUnreducedAxes(
    Location loc, ValueRange localResults, Region& computationRegion,
    ArrayRef<AxisRefAttr> reductionAxes, MeshAttr mesh, Attribute meshOrRef,
    bool enableRGV3, ConversionState& conversionState,
    ConversionPatternRewriter& rewriter) {
  Attribute replicaGroups =
      getReplicaGroups(reductionAxes, mesh, meshOrRef, enableRGV3, rewriter);
  auto channelHandle = stablehlo::ChannelHandleAttr::get(
      rewriter.getContext(), conversionState.getNextChannelId(),
      kCrossPartitionChannelHandleType);

  auto allReduce = stablehlo::AllReduceOp::create(
      rewriter, loc, TypeRange(localResults), localResults, replicaGroups,
      channelHandle, /*use_global_device_ids=*/true);
  rewriter.cloneRegionBefore(computationRegion, allReduce.getComputation(),
                             allReduce.getComputation().end());
  return allReduce.getResults();
}

ValueRange createAllReduceForUnreducedAxes(
    Location loc, ValueRange localResults, ArrayRef<AxisRefAttr> reductionAxes,
    MeshAttr mesh, Attribute meshOrRef, bool enableRGV3,
    ConversionState& conversionState, ConversionPatternRewriter& rewriter) {
  Attribute replicaGroups =
      getReplicaGroups(reductionAxes, mesh, meshOrRef, enableRGV3, rewriter);
  auto channelHandle = stablehlo::ChannelHandleAttr::get(
      rewriter.getContext(), conversionState.getNextChannelId(),
      kCrossPartitionChannelHandleType);

  auto allReduce = stablehlo::AllReduceOp::create(
      rewriter, loc, TypeRange(localResults), localResults, replicaGroups,
      channelHandle, /*use_global_device_ids=*/true);
  Type elementType =
      cast<RankedTensorType>(localResults.front().getType()).getElementType();
  buildReduceComputation(allReduce, elementType, ReductionOp::SUM, rewriter);
  return allReduce.getResults();
}

// Splits `combinedDim` of `input` into `factors`, transposes each factor
// immediately before its corresponding dimension in `targetDims`, and reshapes
// to merge each factor into that dimension.
Value distributeCombinedDimToTargetDims(Location loc, Value input,
                                        int64_t combinedDim,
                                        ArrayRef<int64_t> factors,
                                        ArrayRef<int64_t> targetDims,
                                        ConversionPatternRewriter& rewriter) {
  auto inputType = cast<RankedTensorType>(input.getType());
  ArrayRef<int64_t> combinedShape = inputType.getShape();
  Type elementType = inputType.getElementType();
  int64_t rank = combinedShape.size() - 1;
  int64_t numFactors = factors.size();

  // Split `combinedDim` into individual factors.
  SmallVector<int64_t> splitShape =
      llvm::to_vector(combinedShape.take_front(combinedDim));
  llvm::append_range(splitShape, factors);
  llvm::append_range(splitShape, combinedShape.drop_front(combinedDim + 1));
  Value result = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(splitShape, elementType), input);

  // Transpose each factor right before its corresponding target dimension.
  SmallVector<int64_t> perm;
  perm.reserve(rank + numFactors);
  for (int64_t i = 0; i < combinedDim; ++i) {
    perm.push_back(i);
  }
  for (int64_t i = combinedDim; i < rank; ++i) {
    perm.push_back(i + numFactors);
  }
  for (auto [i, targetDim] : llvm::enumerate(targetDims)) {
    auto* it = llvm::find(perm, targetDim + numFactors);
    perm.insert(it, combinedDim + i);
  }
  result = stablehlo::TransposeOp::create(rewriter, loc, result, perm);

  // Merge the factors into their target dimensions.
  SmallVector<int64_t> finalShape =
      llvm::to_vector(combinedShape.take_front(combinedDim));
  llvm::append_range(finalShape, combinedShape.drop_front(combinedDim + 1));
  for (auto [targetDim, factor] : llvm::zip_equal(targetDims, factors)) {
    finalShape[targetDim] *= factor;
  }
  return stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get(finalShape, elementType), result);
}

class AllGatherOpPattern : public OpConversionPattern<AllGatherOp> {
 public:
  AllGatherOpPattern(TypeConverter& converter, MLIRContext* ctx,
                     ConversionState& state, bool perDimAllGather,
                     bool enableRGV3)
      : OpConversionPattern<AllGatherOp>(converter, ctx),
        conversionState(state),
        perDimAllGather(perDimAllGather),
        enableRGV3(enableRGV3) {}

  LogicalResult rewriteAllGatherCombiningDims(
      AllGatherOp op, MeshAttr mesh, Attribute meshOrRef, Value input,
      ConversionPatternRewriter& rewriter) const {
    MLIRContext* ctx = op->getContext();
    auto localType = cast<RankedTensorType>(input.getType());
    ArrayRef<int64_t> localShape = localType.getShape();

    SmallVector<int64_t> gatheringDims;
    SmallVector<int64_t> gatheringFactors;
    SmallVector<AxisRefAttr> allGatheringAxes;

    // Collect all gathering axes, their corresponding dimensions and their
    // gathering factors of the dimensions.
    for (auto [dim, axesList] : llvm::enumerate(op.getGatheringAxes())) {
      ::llvm::ArrayRef<AxisRefAttr> axes = axesList.getValue();
      if (axes.empty()) {
        continue;
      }
      gatheringDims.push_back(dim);
      int64_t factor = 1;
      for (AxisRefAttr axis : axes) {
        factor *= axis.getSize(mesh);
        allGatheringAxes.push_back(axis);
      }
      gatheringFactors.push_back(factor);
    }

    SDY_CHECK(gatheringDims.size() > 1);

    // Always add a leading dimension of size 1 at dimension 0 to perform the
    // All-Gather along dimension 0. Even when firstGatheringDim > 0, gathering
    // along dimension 0 is preferred over gathering along firstGatheringDim
    // because dimension 0 is contiguous in major-to-minor memory layout,
    // allowing the hardware collective engine to transfer full contiguous
    // buffers without strided slice interleaving or memory re-packing.
    SmallVector<int64_t> tmpShape;
    tmpShape.reserve(localShape.size() + 1);
    tmpShape.push_back(1);
    llvm::append_range(tmpShape, localShape);
    Value curInput = stablehlo::ReshapeOp::create(
        rewriter, op.getLoc(),
        RankedTensorType::get(tmpShape, localType.getElementType()), input);

    // Perform All-Gather on dimension 0.
    Attribute replicaGroups;
    std::tie(replicaGroups, tmpShape[0]) = getReplicaGroupsAndSize(
        allGatheringAxes, mesh, meshOrRef, enableRGV3, rewriter);
    auto channelHandle = stablehlo::ChannelHandleAttr::get(
        ctx, /*handle=*/conversionState.getNextChannelId(),
        kCrossPartitionChannelHandleType);
    // Change tmpShape to represent the result of the All-Gather.

    auto allGather = stablehlo::AllGatherOp::create(
        rewriter, op.getLoc(),
        TypeRange{RankedTensorType::get(tmpShape, localType.getElementType())},
        curInput, /*all_gather_dim=*/0, replicaGroups, channelHandle,
        /*use_global_device_ids=*/true);
    curInput = distributeCombinedDimToTargetDims(
        op.getLoc(), allGather.getResult(0), /*combinedDim=*/0,
        gatheringFactors, gatheringDims, rewriter);

    conversionState.removeToConvertOp(op);
    rewriter.replaceOp(op, curInput);
    return success();
  }

  LogicalResult rewriteAllGatherPerDim(
      AllGatherOp op, MeshAttr mesh, Attribute meshOrRef, Value input,
      ConversionPatternRewriter& rewriter) const {
    Value curInput = input;
    ::llvm::ArrayRef<AxisRefListAttr> gatheringAxes = op.getGatheringAxes();
    for (int64_t dim = gatheringAxes.size() - 1; dim >= 0; --dim) {
      AxisRefListAttr axisList = gatheringAxes[dim];
      if (axisList.empty()) {
        continue;
      }

      auto inputType = cast<RankedTensorType>(curInput.getType());
      SmallVector<int64_t> curShape = llvm::to_vector(inputType.getShape());
      Attribute replicaGroups;
      int64_t groupSize;
      std::tie(replicaGroups, groupSize) = getReplicaGroupsAndSize(
          axisList.getValue(), mesh, meshOrRef, enableRGV3, rewriter);
      if (curShape[dim] != ShapedType::kDynamic) {
        curShape[dim] *= groupSize;
      }

      auto channelHandle = stablehlo::ChannelHandleAttr::get(
          op->getContext(), /*handle=*/conversionState.getNextChannelId(),
          kCrossPartitionChannelHandleType);

      auto allGather = stablehlo::AllGatherOp::create(
          rewriter, op.getLoc(),
          TypeRange{
              RankedTensorType::get(curShape, inputType.getElementType())},
          curInput, dim, replicaGroups, channelHandle,
          /*use_global_device_ids=*/true);
      curInput = allGather.getResult(0);
    }

    conversionState.removeToConvertOp(op);
    rewriter.replaceOp(op, curInput);
    return success();
  }

  LogicalResult matchAndRewrite(
      AllGatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    int64_t numGatheringDims = llvm::count_if(
        op.getGatheringAxes(),
        [](AxisRefListAttr axesList) { return !axesList.empty(); });

    SDY_CHECK(numGatheringDims > 0)
        << "No-op AllGatherOp should have been removed by "
           "canonicalization.";

    MeshAttr mesh = op.getOutSharding().getMesh(op);
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }
    Attribute meshOrRef = op.getOutSharding().getMeshOrRef();

    if (perDimAllGather || numGatheringDims == 1) {
      return rewriteAllGatherPerDim(op, mesh, meshOrRef, adaptor.getTensor(),
                                    rewriter);
    }

    return rewriteAllGatherCombiningDims(op, mesh, meshOrRef,
                                         adaptor.getTensor(), rewriter);
  }

 private:
  ConversionState& conversionState;
  bool perDimAllGather;
  bool enableRGV3;
};

class AllReduceOpPattern : public OpConversionPattern<sdy::AllReduceOp> {
 public:
  AllReduceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                     ConversionState& state, bool enableRGV3)
      : OpConversionPattern<sdy::AllReduceOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      sdy::AllReduceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    TensorShardingAttr outSharding = op.getOutSharding();
    SDY_CHECK(outSharding);

    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    MeshAttr mesh = outSharding.getMesh(converter->getSymbolTable());
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    Attribute meshOrRef = outSharding.getMeshOrRef();
    Attribute replicaGroups = getReplicaGroups(op.getReductionAxesAttr(), mesh,
                                               meshOrRef, enableRGV3, rewriter);
    auto channelHandle = stablehlo::ChannelHandleAttr::get(
        op->getContext(), conversionState.getNextChannelId(),
        kCrossPartitionChannelHandleType);

    auto allReduce = stablehlo::AllReduceOp::create(
        rewriter, op.getLoc(), converter->convertResultTypes(op->getResults()),
        adaptor.getOperands(), replicaGroups, channelHandle,
        /*use_global_device_ids=*/true);
    Type elementType = cast<RankedTensorType>(allReduce->getResult(0).getType())
                           .getElementType();
    buildReduceComputation(allReduce, elementType, op.getReductionOp(),
                           rewriter);

    rewriter.replaceOp(op, allReduce.getResults());
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

// Looks up a per-device scalar value from a 1D constant `tableAttr` indexed by
// `deviceId` (or `getDeviceId` if `deviceId` is null).
Value lookupPerDeviceValue(Location loc, DenseElementsAttr tableAttr,
                           const ConversionState& conversionState,
                           ConversionPatternRewriter& rewriter,
                           Value deviceId = nullptr) {
  if (!deviceId) {
    deviceId = getDeviceId(loc, conversionState, rewriter);
  }
  Type elemTy = tableAttr.getElementType();
  auto tableConst = stablehlo::ConstantOp::create(rewriter, loc, tableAttr);
  auto slice = stablehlo::DynamicSliceOp::create(
      rewriter, loc, RankedTensorType::get({1}, elemTy), tableConst,
      ValueRange{deviceId}, rewriter.getDenseI64ArrayAttr({1}));
  return stablehlo::ReshapeOp::create(rewriter, loc,
                                      RankedTensorType::get({}, elemTy), slice);
}

// Returns a 0-rank tensor containing the global offset for the given shard
// axes and local shard size.
Value getDimensionOffset(Location loc, MeshAttr mesh,
                         ArrayRef<AxisRefAttr> axes, int64_t shardSize,
                         const ConversionState& conversionState,
                         ConversionPatternRewriter& rewriter,
                         std::optional<bool> useI64 = std::nullopt) {
  int64_t numDevices = mesh.getTotalSize();
  SmallVector<int64_t> offsetsTable = llvm::map_to_vector(
      llvm::seq<int64_t>(0, numDevices), [&](int64_t devId) {
        return getShardIndex(devId, mesh, axes) * shardSize;
      });
  return lookupPerDeviceValue(
      loc, create1DOffsetsAttr(rewriter, offsetsTable, useI64), conversionState,
      rewriter);
}

Value emitDynamicSliceForAxes(Location loc, Value globalTensor, MeshAttr mesh,
                              ArrayRef<AxisRefListAttr> slicingAxesPerDim,
                              RankedTensorType localResultType,
                              const ConversionState& conversionState,
                              ConversionPatternRewriter& rewriter) {
  // Generate start indices for slicing.
  bool useI64 = requires64BitIndex(globalTensor.getType());
  auto indexTy =
      RankedTensorType::get({}, getIndexOrOffsetType(rewriter, useI64));
  SmallVector<Value> startIndices;
  startIndices.reserve(localResultType.getRank());
  for (int64_t i = 0; i < localResultType.getRank(); ++i) {
    ArrayRef<AxisRefAttr> axes = slicingAxesPerDim[i].getValue();
    if (axes.empty()) {
      startIndices.push_back(createZeroConstant(loc, indexTy, rewriter));
      continue;
    }

    startIndices.push_back(
        getDimensionOffset(loc, mesh, axes, localResultType.getDimSize(i),
                           conversionState, rewriter, useI64));
  }

  return stablehlo::DynamicSliceOp::create(rewriter, loc, localResultType,
                                           globalTensor, startIndices,
                                           localResultType.getShape())
      .getResult();
}

// Masks non-leader shards (where shard index across `axes` !=
// `leaderShardIndex`) to `nonLeaderVals` (or zero for each input if
// `nonLeaderVals` is empty).
SmallVector<Value> maskNonLeaderShards(
    Location loc, ValueRange inputs, MeshAttr mesh, ArrayRef<AxisRefAttr> axes,
    const ConversionState& conversionState, ConversionPatternRewriter& rewriter,
    ValueRange nonLeaderVals = {}, Value deviceId = nullptr,
    int64_t leaderShardIndex = 0) {
  SDY_CHECK(nonLeaderVals.empty() || nonLeaderVals.size() == inputs.size());
  int64_t numDevices = mesh.getTotalSize();
  SmallVector<bool> leaderTable = llvm::map_to_vector(
      llvm::seq<int64_t>(0, numDevices), [&](int64_t devId) {
        return getShardIndex(devId, mesh, axes) == leaderShardIndex;
      });
  bool singleLeader = llvm::count(leaderTable, true) == 1;
  bool onlyDeviceZeroIsLeader = singleLeader && leaderTable[0];
  Value isLeader;
  Value isNonLeader;
  if (singleLeader) {
    if (!deviceId) {
      deviceId = getDeviceId(loc, conversionState, rewriter);
    }
    if (onlyDeviceZeroIsLeader) {
      // For device 0 as sole leader, convert partition ID (ui32) directly to
      // i1. 0 converts to false (not non-leader, i.e. leader), and non-zero
      // device IDs convert to true (isNonLeader = true). We intentionally use
      // convert instead of compare EQ against a 0 constant to avoid
      // materializing an extra constant buffer, which causes performance
      // regressions on hardware (e.g. TPU LLO).
      isNonLeader = stablehlo::ConvertOp::create(rewriter, loc, deviceId,
                                                 rewriter.getI1Type());
    } else {
      int64_t leaderId = llvm::find(leaderTable, true) - leaderTable.begin();
      Value leaderConst =
          createScalarIntConstant(loc, deviceId.getType(), leaderId, rewriter);
      isLeader =
          stablehlo::CompareOp::create(rewriter, loc, deviceId, leaderConst,
                                       stablehlo::ComparisonDirection::EQ);
    }
  } else {
    isLeader = lookupPerDeviceValue(
        loc,
        DenseElementsAttr::get(
            RankedTensorType::get({numDevices}, rewriter.getI1Type()),
            leaderTable),
        conversionState, rewriter, deviceId);
  }
  return llvm::map_to_vector(
      llvm::enumerate(inputs), [&](auto indexedInput) -> Value {
        Value input = indexedInput.value();
        Value nonLeaderVal =
            nonLeaderVals.empty()
                ? createZeroConstant(
                      loc, cast<RankedTensorType>(input.getType()), rewriter)
                : nonLeaderVals[indexedInput.index()];
        if (isNonLeader) {
          // isNonLeader is true for non-leader shards (pid != 0).
          return stablehlo::SelectOp::create(rewriter, loc, isNonLeader,
                                             nonLeaderVal, input);
        }
        return stablehlo::SelectOp::create(rewriter, loc, isLeader, input,
                                           nonLeaderVal);
      });
}

// Masks non-leader shards (where shard index across `axes` !=
// `leaderShardIndex`) to zero.
Value maskNonLeaderShardsToZero(Location loc, Value input, MeshAttr mesh,
                                ArrayRef<AxisRefAttr> axes,
                                const ConversionState& conversionState,
                                ConversionPatternRewriter& rewriter,
                                Value deviceId = nullptr,
                                int64_t leaderShardIndex = 0) {
  return maskNonLeaderShards(loc, input, mesh, axes, conversionState, rewriter,
                             /*nonLeaderVals=*/{}, deviceId, leaderShardIndex)
      .front();
}

class ReshardOpPattern : public OpConversionPattern<ReshardOp> {
 public:
  ReshardOpPattern(TypeConverter& converter, MLIRContext* ctx,
                   ConversionState& state)
      : OpConversionPattern<ReshardOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      ReshardOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr inSharding = converter->getSharding(op.getInput());
    TensorShardingAttr outSharding = op.getSharding();
    if (isFullyReplicatedWithoutUnreducedAxes(inSharding) &&
        isFullyReplicatedWithoutUnreducedAxes(outSharding)) {
      rewriter.replaceOp(op, adaptor.getInput());
      conversionState.removeToConvertOp(op);
      return success();
    }
    return failure();
  }

 private:
  ConversionState& conversionState;
};

class AllSliceOpPattern : public OpConversionPattern<AllSliceOp> {
 public:
  AllSliceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                    ConversionState& state)
      : OpConversionPattern<AllSliceOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      AllSliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    Location loc = op.getLoc();
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();
    MeshAttr mesh = op.getOutSharding().getMesh(symbolTable);

    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    RankedTensorType localResultType =
        cast<RankedTensorType>(converter->convertType(op));

    rewriter.replaceOp(
        op, emitDynamicSliceForAxes(loc, adaptor.getTensor(), mesh,
                                    op.getSlicingAxesAttr(), localResultType,
                                    conversionState, rewriter));
    conversionState.removeToConvertOp(op);

    return success();
  }

 private:
  ConversionState& conversionState;
};

class AllToAllOpPattern : public OpConversionPattern<AllToAllOp> {
 public:
  AllToAllOpPattern(TypeConverter& converter, MLIRContext* ctx,
                    ConversionState& state, bool enableRGV3)
      : OpConversionPattern<AllToAllOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult rewriteAllToAllOneParam(
      AllToAllOp op, MeshAttr mesh, Attribute meshOrRef, Value input,
      ConversionPatternRewriter& rewriter) const {
    AllToAllParamAttr param = op.getParams()[0];
    auto axisList = AxisRefListAttr::get(op->getContext(), param.getAxes());
    if (axisList.empty()) {
      return op.emitOpError("failed to resolve axes");
    }
    Attribute replicaGroups;
    int64_t numDevicesPerGroup;
    std::tie(replicaGroups, numDevicesPerGroup) = getReplicaGroupsAndSize(
        axisList, mesh, meshOrRef, enableRGV3, rewriter);
    auto inputType = cast<RankedTensorType>(input.getType());
    SmallVector<int64_t> resultShape = llvm::to_vector(inputType.getShape());
    int64_t srcDim = param.getSrcDim();
    int64_t tgtDim = param.getTgtDim();

    if (resultShape[srcDim] == ShapedType::kDynamic ||
        resultShape[tgtDim] == ShapedType::kDynamic) {
      return op.emitOpError("dynamic shape not supported");
    }
    if (resultShape[tgtDim] % numDevicesPerGroup != 0) {
      return op.emitOpError("dimension not divisible by num devices per group");
    }
    resultShape[srcDim] *= numDevicesPerGroup;
    resultShape[tgtDim] /= numDevicesPerGroup;

    auto channelHandle = getChannelHandle(conversionState, op->getContext());
    auto allToAll = stablehlo::AllToAllOp::create(
        rewriter, op.getLoc(),
        TypeRange{
            RankedTensorType::get(resultShape, inputType.getElementType())},
        ValueRange{input},
        /*split_dimension=*/tgtDim,
        /*concat_dimension=*/srcDim,
        /*split_count=*/numDevicesPerGroup, replicaGroups, channelHandle);

    conversionState.removeToConvertOp(op);
    rewriter.replaceOp(op, allToAll->getResults());
    return success();
  }

  LogicalResult rewriteAllToAllMultipleParams(
      AllToAllOp op, MeshAttr mesh, Attribute meshOrRef, Value input,
      ConversionPatternRewriter& rewriter) const {
    Location loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(input.getType());
    ArrayRef<int64_t> inputShape = inputType.getShape();
    int64_t rank = inputShape.size();
    ArrayRef<AllToAllParamAttr> params = op.getParams();
    int64_t numParams = params.size();

    // Sort parameters by target_dims.
    SmallVector<int64_t> sortedParamIndices(numParams);
    std::iota(sortedParamIndices.begin(), sortedParamIndices.end(), 0);
    llvm::sort(sortedParamIndices, [&](int64_t a, int64_t b) {
      return params[a].getTgtDim() < params[b].getTgtDim();
    });

    // For each param with index sortedparamIndices[i], compute the number of
    // devices in each param and collect all axes.
    SmallVector<int64_t> numDevicesPerParams;
    SmallVector<int64_t> srcDims;
    SmallVector<AxisRefAttr> allAxes;
    for (int64_t idx : sortedParamIndices) {
      numDevicesPerParams.push_back(
          getTotalAxesSize(params[idx].getAxes(), mesh));
      srcDims.push_back(params[idx].getSrcDim());
      for (auto axis : params[idx].getAxes()) {
        allAxes.push_back(axis);
      }
    }

    // `params` are sorted by `src_dim`, and `sortedParamIndices` is sorted by
    // `tgt_dim`.
    int64_t minAllToAllDim =
        std::min(params.front().getSrcDim(),
                 params[sortedParamIndices.front()].getTgtDim());

    // Split the input on target_dims using the number of devices per param as
    // split factors, transpose the split factors to `minAllToAllDim`,
    // then reshape the split factors to a single dim at `minAllToAllDim`,
    // keeping dimensions 0..minAllToAllDim-1 untouched.

    // The shape after we split the input.
    SmallVector<int64_t> shape0 =
        llvm::to_vector(inputShape.take_front(minAllToAllDim));
    // The permutation on the split input to move the factors to
    // `minAllToAllDim`.
    SmallVector<int64_t> permutation0(minAllToAllDim);
    std::iota(permutation0.begin(), permutation0.end(), 0);
    for (int64_t i = minAllToAllDim; i < rank; ++i) {
      auto* it = llvm::find_if(sortedParamIndices, [&](int64_t idx) {
        return params[idx].getTgtDim() == i;
      });
      if (it == sortedParamIndices.end()) {
        shape0.push_back(inputShape[i]);
        continue;
      }
      int64_t numDevicesPerParam =
          numDevicesPerParams[std::distance(sortedParamIndices.begin(), it)];
      permutation0.push_back(shape0.size());
      shape0.push_back(numDevicesPerParam);
      if (inputShape[i] == ShapedType::kDynamic ||
          inputShape[i] % numDevicesPerParam != 0) {
        return op.emitOpError(
            "dynamic shape or dimension not divisible by num devices per "
            "param");
      }
      shape0.push_back(inputShape[i] / numDevicesPerParam);
    }
    for (int64_t i = minAllToAllDim; i < shape0.size(); ++i) {
      if (!llvm::is_contained(permutation0, i)) {
        permutation0.push_back(i);
      }
    }

    Value reshape0 = stablehlo::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(shape0, inputType.getElementType()), input);
    Value transpose0 =
        stablehlo::TransposeOp::create(rewriter, loc, reshape0, permutation0);
    SmallVector<int64_t> transpose0Shape = llvm::to_vector(
        cast<RankedTensorType>(transpose0.getType()).getShape());
    Attribute replicaGroups;
    int64_t numDevicesPerGroup;
    std::tie(replicaGroups, numDevicesPerGroup) =
        getReplicaGroupsAndSize(allAxes, mesh, meshOrRef, enableRGV3, rewriter);
    // Combine the split factors into `minAllToAllDim`, which has size equal
    // to the number of devices in each replica group.
    SmallVector<int64_t> shape1 = llvm::to_vector(
        ArrayRef<int64_t>(transpose0Shape).take_front(minAllToAllDim));
    shape1.push_back(numDevicesPerGroup);
    llvm::append_range(shape1, ArrayRef<int64_t>(transpose0Shape)
                                   .drop_front(minAllToAllDim + numParams));
    Value reshape1 = stablehlo::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(shape1, inputType.getElementType()), transpose0);

    // Perform all-to-all on the combined `minAllToAllDim`.
    auto channelHandle =
        getChannelHandle(conversionState, rewriter.getContext());
    auto allToAll = stablehlo::AllToAllOp::create(
        rewriter, loc, reshape1.getType(), reshape1,
        /*split_dimension=*/minAllToAllDim, /*concat_dimension=*/minAllToAllDim,
        /*split_count=*/numDevicesPerGroup, replicaGroups, channelHandle);

    Value result = distributeCombinedDimToTargetDims(
        loc, allToAll.getResult(0), minAllToAllDim, numDevicesPerParams,
        srcDims, rewriter);

    rewriter.replaceOp(op, result);
    conversionState.removeToConvertOp(op);
    return success();
  }

  LogicalResult matchAndRewrite(
      AllToAllOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    MeshAttr mesh = op.getOutSharding().getMesh(op);
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }
    Attribute meshOrRef = op.getOutSharding().getMeshOrRef();
    SDY_CHECK(!op.getParams().empty());
    if (op.getParams().size() == 1) {
      return rewriteAllToAllOneParam(op, mesh, meshOrRef, adaptor.getTensor(),
                                     rewriter);
    }
    return rewriteAllToAllMultipleParams(op, mesh, meshOrRef,
                                         adaptor.getTensor(), rewriter);
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

class CollectivePermuteOpPattern
    : public OpConversionPattern<CollectivePermuteOp> {
 public:
  CollectivePermuteOpPattern(TypeConverter& converter, MLIRContext* ctx,
                             ConversionState& state)
      : OpConversionPattern<CollectivePermuteOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      CollectivePermuteOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr outSharding = op.getOutSharding();
    TensorShardingAttr inSharding = converter->getSharding(op.getTensor());

    SDY_CHECK(outSharding != inSharding)
        << "Shardy canonicalizer should have removed no-op collective-permute.";

    // Previous passes guarantee that only sdy.collective_permute may have
    // different meshes in input and output sharding.
    MeshAttr outMesh = outSharding.getMesh(converter->getSymbolTable());
    MeshAttr inMesh = inSharding.getMesh(converter->getSymbolTable());
    if (!outMesh || !inMesh) {
      return op.emitOpError("failed to resolve mesh");
    }
    SDY_CHECK(inMesh.getTotalSize() == outMesh.getTotalSize())
        << "collective-permute between meshes of different sizes is not "
           "supported.";

    int64_t inUnreducedSize =
        getTotalAxesSize(inSharding.getUnreducedAxes(), inMesh);
    int64_t outUnreducedSize =
        getTotalAxesSize(outSharding.getUnreducedAxes(), outMesh);
    if (inUnreducedSize != outUnreducedSize) {
      return op.emitOpError("unreduced axes total size mismatch: input has ")
             << inUnreducedSize << ", output has " << outUnreducedSize;
    }
    if (inUnreducedSize > 1 &&
        inSharding.getReductionOp() != outSharding.getReductionOp()) {
      return op.emitOpError(
          "unreduced reduction op mismatch between input and output sharding");
    }

    // Collect all AxisRef to produce an ordered list of all sharding axes.
    SmallVector<AxisRefAttr> allAxisRefs;
    for (TensorShardingAttr sharding : {inSharding, outSharding}) {
      if (sharding) {
        sharding.forEachAxisRef(
            [&](AxisRefAttr axis) { allAxisRefs.push_back(axis); });
      }
    }
    const size_t numShardingAxes = allAxisRefs.size();
    ArrayRef<AxisRefAttr> manualAxes;
    if (auto it = conversionState.opToManualAxes.find(op);
        it != conversionState.opToManualAxes.end()) {
      manualAxes = it->second;
    }
    for (AxisRefAttr axis : manualAxes) {
      if (!outMesh.hasAxis(axis.getName())) {
        return op.emitOpError("enclosing manual axis \"")
               << axis.getName() << "\" is not in output mesh";
      }
      if (SubAxisInfoAttr sub = axis.getSubAxisInfo()) {
        int64_t axisSize = outMesh.getAxisSize(axis.getName());
        int64_t preSize = sub.getPreSize();
        int64_t size = sub.getSize();
        if (preSize < 1 || size <= 1 || size >= axisSize ||
            axisSize % preSize != 0 || (axisSize / preSize) % size != 0) {
          return op.emitOpError("invalid enclosing manual sub-axis ")
                 << axis.toString() << " for output mesh";
        }
      }
      if (llvm::any_of(allAxisRefs, [&](AxisRefAttr other) {
            return !axis.canCoexist(other);
          })) {
        return op.emitOpError("enclosing manual axis ")
               << axis.toString()
               << " cannot coexist with sharding or manual axes";
      }
      if (llvm::any_of(
              ArrayRef<AxisRefAttr>(allAxisRefs).take_front(numShardingAxes),
              [&](AxisRefAttr other) { return axis.overlaps(other); })) {
        return op.emitOpError("enclosing manual axis ")
               << axis.toString() << " overlaps sharding axis";
      }
      allAxisRefs.push_back(axis);
    }
    // Use outMesh as the reference for axis ordering.
    SmallVector<AxisRefAttr> allOrderedAxes = getOrderedAxisRefs(
        AxisRefListAttr::get(getContext(), allAxisRefs), outMesh);

    // Return the ordered list of axes for a given sharding that is a
    // permutation of allOrderedAxes. This ensures every device ID is mapped to
    // a unique logical ID in the space defined by these sharding axes.
    auto getShardingAxes = [&](TensorShardingAttr sharding) {
      SmallVector<AxisRefAttr> axes;
      auto appendAtomicAxes = [&](ArrayRef<AxisRefAttr> axisRefs) {
        for (AxisRefAttr axis : axisRefs) {
          for (AxisRefAttr atomic : allOrderedAxes) {
            if (axis.getName() == atomic.getName() && axis.contains(atomic)) {
              if (!llvm::is_contained(axes, atomic)) {
                axes.push_back(atomic);
              }
            }
          }
        }
      };
      // Keep enclosing manual axes at identical positions across input and
      // output shardings so collective permute stays within each manual shard.
      for (AxisRefAttr atomic : allOrderedAxes) {
        if (overlaps(atomic, manualAxes)) {
          axes.push_back(atomic);
        }
      }
      for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
        appendAtomicAxes(dimSharding.getAxes());
      }
      // Keep unreduced axes in their own radix tier after dimension axes and
      // before replicated axes so each output unreduced group receives a
      // bijection of input partial sums.
      appendAtomicAxes(sharding.getUnreducedAxes());
      // Add remaining axes not involved in manual, slicing, or unreduced
      // reductions.
      for (AxisRefAttr atomic : allOrderedAxes) {
        if (!llvm::is_contained(axes, atomic)) {
          axes.push_back(atomic);
        }
      }
      return axes;
    };

    SmallVector<AxisRefAttr> outShardingAxes = getShardingAxes(outSharding);
    int64_t numDevices = outMesh.getTotalSize();
    llvm::DenseMap<int64_t, int64_t> logicalIdToOutDevId;
    for (int64_t j = 0; j < numDevices; ++j) {
      logicalIdToOutDevId[getShardIndex(j, outMesh, outShardingAxes)] = j;
    }

    SmallVector<AxisRefAttr> inShardingAxes = getShardingAxes(inSharding);
    SmallVector<int64_t> pairs;
    for (int64_t i = 0; i < numDevices; ++i) {
      pairs.push_back(i);
      pairs.push_back(
          logicalIdToOutDevId[getShardIndex(i, inMesh, inShardingAxes)]);
    }

    auto pairsAttr = DenseIntElementsAttr::get(
        RankedTensorType::get({numDevices, 2}, rewriter.getI64Type()), pairs);
    auto channel = getChannelHandle(conversionState, getContext());
    rewriter.replaceOpWithNewOp<stablehlo::CollectivePermuteOp>(
        op, adaptor.getTensor().getType(), adaptor.getTensor(), pairsAttr,
        channel);

    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

class ConstantOpPattern : public OpConversionPattern<sdy::ConstantOp> {
 public:
  ConstantOpPattern(TypeConverter& converter, MLIRContext* ctx,
                    ConversionState& state)
      : OpConversionPattern<sdy::ConstantOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      sdy::ConstantOp op, OpAdaptor,
      ConversionPatternRewriter& rewriter) const override {
    Type globalType = op.getType();
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    auto localType = cast<RankedTensorType>(converter->convertType(op));
    ElementsAttr elementsAttr = op.getValue();
    Location loc = op.getLoc();
    const SymbolTable& symbolTable = converter->getSymbolTable();
    TensorShardingAttr sharding = getSharding(op.getResult());
    MeshAttr mesh = sharding ? sharding.getMesh(symbolTable) : nullptr;
    if (sharding && !mesh) {
      return op.emitOpError("failed to resolve mesh for constant");
    }
    if (sharding && !sharding.getUnreducedAxes().empty()) {
      return op.emitOpError("constants cannot have unreduced axes");
    }

    Value result;
    // Unsharded or splat constants.
    if (localType == globalType || elementsAttr.isSplat()) {
      Attribute newAttr =
          localType == globalType
              ? elementsAttr
              : SplatElementsAttr::get(localType,
                                       elementsAttr.getSplatValue<Attribute>());

      result = stablehlo::ConstantOp::create(rewriter, loc, localType,
                                             cast<ElementsAttr>(newAttr));
    } else {
      // Sharded dense constants.
      auto globalConst = stablehlo::ConstantOp::create(
          rewriter, loc, globalType, elementsAttr);

      SmallVector<AxisRefListAttr> slicingAxesPerDim;
      slicingAxesPerDim.reserve(localType.getRank());
      for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
        slicingAxesPerDim.push_back(
            AxisRefListAttr::get(op.getContext(), dimSharding.getAxes()));
      }

      result =
          emitDynamicSliceForAxes(loc, globalConst, mesh, slicingAxesPerDim,
                                  localType, conversionState, rewriter);
    }

    rewriter.replaceOp(op, result);
    conversionState.removeToConvertOp(op);

    return success();
  }

 private:
  ConversionState& conversionState;
};

bool isFrameNameLoc(NameLoc nameLoc) {
  return isa<FileLineColLoc>(nameLoc.getChildLoc());
}

// Flattens a CallSiteLoc tree from innermost callee to outermost caller.
void collectCallSiteChain(Location rootLoc, SmallVectorImpl<Location>& chain) {
  constexpr size_t kMaxChainDepth = 256;
  SmallVector<Location, 8> stack = {rootLoc};
  while (!stack.empty() && chain.size() < kMaxChainDepth) {
    Location loc = stack.pop_back_val();
    if (auto callSite = dyn_cast<CallSiteLoc>(loc)) {
      stack.push_back(callSite.getCaller());
      stack.push_back(callSite.getCallee());
    } else {
      chain.push_back(loc);
    }
  }
}

// Unwraps outer FusedLoc and op-type NameLoc wrappers (ending with ':') to
// extract the op name and inner stack-frame Location. When isCaller is true,
// bare stack-frame NameLocs carry no op name.
std::pair<StringRef, Location> unwrapOpNameAndFrameLoc(Location loc,
                                                       bool isCaller) {
  if (auto fusedLoc = dyn_cast<FusedLoc>(loc);
      fusedLoc && !fusedLoc.getLocations().empty()) {
    loc = fusedLoc.getLocations().front();
  }
  while (auto nameLoc = dyn_cast<NameLoc>(loc)) {
    if (isFrameNameLoc(nameLoc)) {
      StringRef name =
          isCaller ? StringRef() : nameLoc.getName().strref().split('@').first;
      return {name, nameLoc};
    }
    StringRef name = nameLoc.getName().strref().split('@').first;
    if (!name.ends_with(":")) {
      return {name, nameLoc.getChildLoc()};
    }
    loc = nameLoc.getChildLoc();
  }
  return {StringRef(), loc};
}

bool hasOpNamePrefix(StringRef calleeName, StringRef callerName) {
  calleeName = calleeName.trim('/');
  callerName = callerName.trim('/');
  if (callerName.empty()) {
    return true;
  }
  return calleeName == callerName || (calleeName.starts_with(callerName) &&
                                      calleeName[callerName.size()] == '/');
}

// Returns true when callee already includes caller's op-name prefix and outer
// stack frames.
bool isRedundantCallerLoc(Location callee, Location caller) {
  if (callee == caller || isa<UnknownLoc>(caller)) {
    return true;
  }
  auto [callerName, callerFrameLoc] =
      unwrapOpNameAndFrameLoc(caller, /*isCaller=*/true);
  if (callerName.empty() && isa<UnknownLoc>(callerFrameLoc)) {
    return false;
  }
  auto [calleeName, calleeFrameLoc] =
      unwrapOpNameAndFrameLoc(callee, /*isCaller=*/false);
  if (!hasOpNamePrefix(calleeName, callerName)) {
    return false;
  }
  if (isa<UnknownLoc>(callerFrameLoc)) {
    return true;
  }
  if (isa<UnknownLoc>(calleeFrameLoc)) {
    return false;
  }
  SmallVector<Location, 8> callerFrames;
  SmallVector<Location, 8> calleeFrames;
  collectCallSiteChain(callerFrameLoc, callerFrames);
  collectCallSiteChain(calleeFrameLoc, calleeFrames);
  return calleeFrames.size() >= callerFrames.size() &&
         ArrayRef<Location>(calleeFrames).take_back(callerFrames.size()) ==
             ArrayRef<Location>(callerFrames);
}

// Combines callee (inside sdy.manual_computation) with caller (the
// sdy.manual_computation op itself), skipping redundant op-name prefixes and
// overlapping CallSiteLoc entries.
Location stackManualComputationLocations(Location callee, Location caller) {
  if (isa<UnknownLoc>(caller) || callee == caller) {
    return callee;
  }
  if (isa<UnknownLoc>(callee)) {
    return caller;
  }

  SmallVector<Location, 8> calleeChain;
  SmallVector<Location, 8> callerChain;
  collectCallSiteChain(callee, calleeChain);
  collectCallSiteChain(caller, callerChain);

  size_t maxOverlap = std::min(calleeChain.size(), callerChain.size());
  size_t overlap = 0;
  for (size_t k = maxOverlap; k > 0; --k) {
    if (ArrayRef<Location>(calleeChain).take_back(k) ==
        ArrayRef<Location>(callerChain).take_front(k)) {
      overlap = k;
      break;
    }
  }

  ArrayRef<Location> extraCallers =
      ArrayRef<Location>(callerChain).drop_front(overlap);
  while (!extraCallers.empty() &&
         isRedundantCallerLoc(calleeChain.back(), extraCallers.front())) {
    extraCallers = extraCallers.drop_front();
  }
  if (extraCallers.empty()) {
    return callee;
  }

  calleeChain.append(extraCallers.begin(), extraCallers.end());
  Location combined = calleeChain.back();
  for (Location loc :
       llvm::reverse(ArrayRef<Location>(calleeChain).drop_back(1))) {
    combined = CallSiteLoc::get(loc, combined);
  }
  return combined;
}

void propagateManualComputationLocations(ModuleOp module) {
  module.walk([](ManualComputationOp manualCompOp) {
    Location callerLoc = manualCompOp.getLoc();
    if (isa<UnknownLoc>(callerLoc) || manualCompOp.getBody().empty()) {
      return;
    }
    AttrTypeReplacer replacer;
    replacer.addReplacement(
        [callerLoc](LocationAttr loc) -> std::pair<LocationAttr, WalkResult> {
          return {stackManualComputationLocations(loc, callerLoc),
                  WalkResult::skip()};
        });
    for (Operation& bodyOp :
         manualCompOp.getBody().front().without_terminator()) {
      replacer.recursivelyReplaceElementsIn(&bodyOp, /*replaceAttrs=*/false,
                                            /*replaceLocs=*/true);
    }
  });
}

class ManualComputationOpPattern
    : public OpConversionPattern<ManualComputationOp> {
 public:
  ManualComputationOpPattern(TypeConverter& converter, MLIRContext* ctx,
                             ConversionState& state)
      : OpConversionPattern<ManualComputationOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      ManualComputationOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());

    // Prepare signature conversion and convert the region.
    TypeConverter::SignatureConversion signature(
        op.getBody().getNumArguments());
    for (auto [index, arg] : llvm::enumerate(op.getBody().getArguments())) {
      signature.addInputs(index, converter->convertType(arg));
    }
    if (failed(rewriter.convertRegionTypes(&op.getBody(), *converter,
                                           &signature))) {
      return failure();
    }

    // Inline the region.
    Block& bodyBlock = op.getBody().front();
    auto sdyReturnOp = cast<sdy::ReturnOp>(bodyBlock.getTerminator());
    SmallVector<Value> results = sdyReturnOp.getResults();
    rewriter.inlineBlockBefore(&bodyBlock, op, adaptor.getTensors());

    // Replace the uses of sdy.manual_computation with the inlined return
    // values.
    rewriter.replaceOp(op, results);
    rewriter.eraseOp(sdyReturnOp);

    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

class ReduceScatterOpPattern : public OpConversionPattern<ReduceScatterOp> {
 public:
  ReduceScatterOpPattern(TypeConverter& converter, MLIRContext* ctx,
                         ConversionState& state,
                         bool combineMultiDimensionReduceScatter,
                         bool enableRGV3)
      : OpConversionPattern<ReduceScatterOp>(converter, ctx),
        conversionState(state),
        combineMultiDimensionReduceScatter(combineMultiDimensionReduceScatter),
        enableRGV3(enableRGV3) {}

  LogicalResult rewriteReduceScatterOneDim(
      ReduceScatterOp op, Value input, int64_t scatterDim, AxisRefListAttr axes,
      MeshAttr mesh, Attribute meshOrRef,
      ConversionPatternRewriter& rewriter) const {
    Location loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(input.getType());
    const auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    auto localResultType = cast<RankedTensorType>(converter->convertType(op));

    auto channelHandle = stablehlo::ChannelHandleAttr::get(
        op->getContext(), conversionState.getNextChannelId(),
        kCrossPartitionChannelHandleType);
    Attribute replicaGroups =
        getReplicaGroups(axes, mesh, meshOrRef, enableRGV3, rewriter);
    auto reduceScatter = stablehlo::ReduceScatterOp::create(
        rewriter, loc, localResultType, input, scatterDim, replicaGroups,
        channelHandle, /*use_global_device_ids=*/true);
    buildReduceComputation(reduceScatter, inputType.getElementType(),
                           op.getReductionOp(), rewriter);

    rewriter.replaceOp(op, reduceScatter.getResult());
    conversionState.removeToConvertOp(op);
    return success();
  }

  LogicalResult rewriteReduceScatterCombiningMultipleDims(
      ReduceScatterOp op, Value input, MeshAttr mesh, Attribute meshOrRef,
      ArrayRef<AxisRefListAttr> slicingAxesPerDim,
      ArrayRef<AxisRefAttr> allReduceAxes,
      ConversionPatternRewriter& rewriter) const {
    Location loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(input.getType());
    ArrayRef<int64_t> inputShape = inputType.getShape();
    int64_t rank = inputShape.size();
    const auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    auto localResultType = cast<RankedTensorType>(converter->convertType(op));

    // Identify the scattering dimensions and calculate their factors.
    SmallVector<int64_t> scatteredDims;
    SmallVector<int64_t> scatteredFactors;
    for (int64_t i = 0; i < rank; ++i) {
      if (!slicingAxesPerDim[i].empty()) {
        scatteredDims.push_back(i);
        scatteredFactors.push_back(
            getTotalAxesSize(slicingAxesPerDim[i], mesh));
      }
    }

    // Reshape to split each scattered dimension into (factor, quotient).
    SmallVector<int64_t> splitShape;
    // Maps the original dimension index to the index of its 'factor' sub-dim in
    // splitShape.
    SmallVector<int64_t> factorDimIndices;
    for (int64_t i = 0; i < rank; ++i) {
      if (inputShape[i] == ShapedType::kDynamic) {
        return op.emitOpError("dynamic shape not supported");
      }
      auto* it = llvm::find(scatteredDims, i);
      if (it == scatteredDims.end()) {
        splitShape.push_back(inputShape[i]);
        continue;
      }
      int64_t factor =
          scatteredFactors[std::distance(scatteredDims.begin(), it)];
      factorDimIndices.push_back(splitShape.size());
      splitShape.push_back(factor);
      if (inputShape[i] % factor != 0) {
        return op.emitOpError("dimension not divisible by scattering factor");
      }
      splitShape.push_back(inputShape[i] / factor);
    }
    Value curInput = stablehlo::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(splitShape, inputType.getElementType()), input);

    // Transpose to move all scattering factor dimensions to the front.
    SmallVector<int64_t> permutation = factorDimIndices;
    for (int64_t i = 0; i < static_cast<int64_t>(splitShape.size()); ++i) {
      if (!llvm::is_contained(factorDimIndices, i)) {
        permutation.push_back(i);
      }
    }
    curInput = stablehlo::TransposeOp::create(
        rewriter, loc, curInput, rewriter.getDenseI64ArrayAttr(permutation));

    // Reshape to combine all factor dimensions into a single leading dimension
    // 0.
    int64_t totalFactor =
        llvm::accumulate(scatteredFactors, 1, std::multiplies<int64_t>());
    SmallVector<int64_t> combinedShape = {totalFactor};
    llvm::append_range(combinedShape, localResultType.getShape());
    curInput = stablehlo::ReshapeOp::create(
        rewriter, loc,
        RankedTensorType::get(combinedShape, inputType.getElementType()),
        curInput);

    // Perform one stablehlo.reduce_scatter on dimension 0.
    Attribute replicaGroups =
        getReplicaGroups(allReduceAxes, mesh, meshOrRef, enableRGV3, rewriter);
    auto channelHandle = stablehlo::ChannelHandleAttr::get(
        op->getContext(), conversionState.getNextChannelId(),
        kCrossPartitionChannelHandleType);

    // The result of the reduce-scatter will have dimension 0 reduced to size 1.
    combinedShape[0] = 1;
    auto rsType =
        RankedTensorType::get(combinedShape, inputType.getElementType());
    auto reduceScatter = stablehlo::ReduceScatterOp::create(
        rewriter, loc, rsType, curInput, /*scatter_dimension=*/0, replicaGroups,
        channelHandle, /*use_global_device_ids=*/true);
    buildReduceComputation(reduceScatter, inputType.getElementType(),
                           op.getReductionOp(), rewriter);

    // Reshape to remove the leading dimension of size 1, matching the final
    // local shape.
    rewriter.replaceOp(
        op, stablehlo::ReshapeOp::create(rewriter, loc, localResultType,
                                         reduceScatter.getResult()));
    conversionState.removeToConvertOp(op);

    return success();
  }

  LogicalResult rewriteReduceScatterWithAllReduceAndDynamicSlice(
      ReduceScatterOp op, Value input, MeshAttr mesh, Attribute meshOrRef,
      ArrayRef<AxisRefListAttr> slicingAxesPerDim,
      ArrayRef<AxisRefAttr> allReduceAxes,
      ConversionPatternRewriter& rewriter) const {
    Location loc = op.getLoc();
    auto inputType = cast<RankedTensorType>(input.getType());
    const auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    auto localResultType = cast<RankedTensorType>(converter->convertType(op));

    // Perform one All-Reduce across all involved axes.
    auto channelHandle = stablehlo::ChannelHandleAttr::get(
        op->getContext(), conversionState.getNextChannelId(),
        kCrossPartitionChannelHandleType);
    Attribute replicaGroups =
        getReplicaGroups(allReduceAxes, mesh, meshOrRef, enableRGV3, rewriter);

    auto allReduce = stablehlo::AllReduceOp::create(
        rewriter, loc, inputType, input, replicaGroups, channelHandle,
        /*use_global_device_ids=*/true);
    buildReduceComputation(allReduce, inputType.getElementType(),
                           op.getReductionOp(), rewriter);

    // Perform the "Scatter" part using a multi-dimensional DynamicSlice.
    Value localPiece = emitDynamicSliceForAxes(
        loc, allReduce.getResult(0), mesh, slicingAxesPerDim, localResultType,
        conversionState, rewriter);

    rewriter.replaceOp(op, localPiece);
    conversionState.removeToConvertOp(op);
    return success();
  }

  LogicalResult matchAndRewrite(
      ReduceScatterOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();
    TensorShardingAttr sharding = converter->getSharding(op.getTensor());
    MeshAttr mesh = sharding.getMesh(symbolTable);
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    // Collect axes and count dimensions involved in the scatter.
    SmallVector<AxisRefAttr> allReduceAxes;
    int64_t lastSlicingDim;
    int64_t numSlicingDims = 0;
    for (auto [dim, axesList] : llvm::enumerate(op.getReduceScatterAxes())) {
      if (!axesList.empty()) {
        lastSlicingDim = dim;
        numSlicingDims++;
        allReduceAxes.append(axesList.getValue().begin(),
                             axesList.getValue().end());
      }
    }

    SDY_CHECK(numSlicingDims > 0)
        << "Shardy should have canonicalized no-op reduce-scatter.";

    if (numSlicingDims == 1) {
      return rewriteReduceScatterOneDim(
          op, adaptor.getTensor(), lastSlicingDim,
          op.getReduceScatterAxes()[lastSlicingDim], mesh,
          sharding.getMeshOrRef(), rewriter);
    }
    if (combineMultiDimensionReduceScatter) {
      return rewriteReduceScatterCombiningMultipleDims(
          op, adaptor.getTensor(), mesh, sharding.getMeshOrRef(),
          op.getReduceScatterAxesAttr(), allReduceAxes, rewriter);
    }
    return rewriteReduceScatterWithAllReduceAndDynamicSlice(
        op, adaptor.getTensor(), mesh, sharding.getMeshOrRef(),
        op.getReduceScatterAxesAttr(), allReduceAxes, rewriter);
  }

 private:
  ConversionState& conversionState;
  bool combineMultiDimensionReduceScatter;
  bool enableRGV3;
};

class StablehloConcatenateOpPattern
    : public OpConversionPattern<stablehlo::ConcatenateOp> {
 public:
  StablehloConcatenateOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                ConversionState& state)
      : OpConversionPattern<stablehlo::ConcatenateOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::ConcatenateOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    SmallVector<TensorShardingAttr> operandShardings = llvm::map_to_vector(
        op.getOperands(), [&](Value v) { return converter->getSharding(v); });
    if (isFullyReplicated(outSharding) &&
        areAllFullyReplicated(operandShardings)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    int64_t concatDim = op.getDimension();
    int64_t rank = op.getType().getRank();

    // While Shardy sharding rules make concatenating dims as kReduction
    // in some cases, and allow such dimensions to be sharded, we expected
    // previous passes to have resharded the operands to concatenate along a
    // replicated dimension.
    if (!getDimAxes(outSharding, concatDim).empty()) {
      return op.emitOpError()
             << "dimension " << concatDim
             << " is sharded but the concatenation is on this dimension.";
    }

    for (auto [index, inSharding] : llvm::enumerate(operandShardings)) {
      if (!getDimAxes(inSharding, concatDim).empty()) {
        return op.emitOpError() << "operand " << index
                                << " is sharded on concatenation dimension "
                                << concatDim << ". This is not supported.";
      }

      // Verify that sharding on all other dimensions is consistent across the
      // op.
      for (int64_t i = 0; i < rank; ++i) {
        if (i == concatDim) {
          continue;
        }
        if (failed(verifyMatchingDimAxes(op, i, getDimAxes(inSharding, i),
                                         getDimAxes(outSharding, i)))) {
          return failure();
        }
      }
    }

    if (!getCommonMesh(operandShardings, {outSharding},
                       converter->getSymbolTable())) {
      return op.emitOpError("failed to resolve mesh");
    }

    // Since the concat dimension is replicated and others are consistent,
    // we can safely perform a local concatenation.
    return localizeGenericOp(op, adaptor.getOperands(), converter,
                             conversionState, rewriter);
  }

 private:
  ConversionState& conversionState;
};

// Returns the group count through dividing the global group count by the size
// of the axes sharding the corresponding factor.
int64_t getLocalGroupCount(int64_t globalCount, ArrayRef<AxisRefAttr> axes,
                           MeshAttr mesh) {
  if (globalCount <= 1 || axes.empty()) {
    return globalCount;
  }
  int64_t totalAxesSize = getTotalAxesSize(axes, mesh);
  // The 'divisor' is the sharding size applied to globalCount.
  int64_t divisor = std::min(globalCount, totalAxesSize);
  SDY_CHECK(globalCount % divisor == 0)
      << "global group count is not divisible by total axes size";
  return globalCount / divisor;
}

// Pre-op pad and per-device dynamic_slice plan for communication-free window
// dimensions where base dilation cannot stay fused inside the local op.
struct PreOpWindowSlice {
  SmallVector<int64_t> padLow;
  SmallVector<int64_t> padHigh;
  SmallVector<int64_t> padInterior;
  SmallVector<int64_t> sliceSizes;
  // Per-dimension offset table: size 1 means uniform, size numDevices means
  // per-device lookup.
  SmallVector<SmallVector<int64_t>> offsetsPerDim;

  bool needsPad() const {
    for (size_t d = 0; d < padLow.size(); ++d) {
      if (padLow[d] != 0 || padHigh[d] != 0 || padInterior[d] != 0) {
        return true;
      }
    }
    return false;
  }
};

// Local execution plan for communication-free sharded window dimensions of
// stablehlo.convolution and stablehlo.reduce_window.
struct LocalWindowLoweringPlan {
  std::optional<PreOpWindowSlice> preOp;
  bool updatedPadding = false;
  SmallVector<int64_t> localPadding;
  bool updatedBaseDilations = false;
  SmallVector<int64_t> localBaseDilations;
  SmallVector<int64_t> localOpOutShape;
  // Non-empty when post-op dynamic_slice is needed; per-dimension offset table
  // where size 1 means uniform and size numDevices means per-device lookup.
  SmallVector<SmallVector<int64_t>> postOpOffsetsPerDim;
};

// Computes local padding and optional per-device pre-op or post-op dynamic
// slices for communication-free sharded window dimensions. Callers must ensure
// every non-skipped sharded dimension was communication-free before
// sdy-pad-for-divisibility ran; this helper intentionally does not re-check
// isCommunicationFreeWindowDim because that predicate is not invariant across
// divisibility padding.
FailureOr<LocalWindowLoweringPlan> buildLocalWindowLoweringPlan(
    MeshAttr mesh, TensorShardingAttr inSharding,
    TensorShardingAttr outSharding, RankedTensorType localInType,
    RankedTensorType localOutType, ArrayRef<int64_t> inWindowDims,
    ArrayRef<int64_t> outWindowDims, ArrayRef<int64_t> windowDimSizes,
    ArrayRef<int64_t> windowStrides, ArrayRef<int64_t> baseDilations,
    ArrayRef<int64_t> winDilations,
    std::optional<DenseIntElementsAttr> paddingAttr,
    llvm::function_ref<bool(int64_t)> skipWindowDim = nullptr) {
  int64_t inRank = localInType.getRank();
  int64_t outRank = localOutType.getRank();
  int64_t numWindowDims = inWindowDims.size();
  int64_t numDevices = mesh.getTotalSize();

  LocalWindowLoweringPlan plan;
  plan.localPadding.assign(numWindowDims * 2, 0);
  if (paddingAttr) {
    llvm::copy(paddingAttr->getValues<int64_t>(), plan.localPadding.begin());
  }
  plan.localBaseDilations.assign(numWindowDims, 1);
  if (!baseDilations.empty()) {
    llvm::copy(baseDilations, plan.localBaseDilations.begin());
  }
  plan.localOpOutShape = llvm::to_vector(localOutType.getShape());

  for (int64_t wIdx = 0; wIdx < numWindowDims; ++wIdx) {
    if (skipWindowDim && skipWindowDim(wIdx)) {
      continue;
    }
    int64_t inDim = inWindowDims[wIdx];
    int64_t outDim = outWindowDims[wIdx];
    ArrayRef<AxisRefAttr> inAxes = getDimAxes(inSharding, inDim);
    ArrayRef<AxisRefAttr> outAxes = getDimAxes(outSharding, outDim);
    int64_t inShardCount = getTotalAxesSize(inAxes, mesh);
    int64_t outShardCount = getTotalAxesSize(outAxes, mesh);
    if (inShardCount <= 1 && outShardCount <= 1) {
      continue;
    }
    SDY_CHECK(inAxes == outAxes)
        << "window dimension has mismatched sharding axes ("
        << strippedAttrsString(inAxes) << " vs " << strippedAttrsString(outAxes)
        << ").";
    int64_t shardCount = inShardCount;

    int64_t sIn = localInType.getDimSize(inDim);
    int64_t sOut = localOutType.getDimSize(outDim);
    int64_t winSize = windowDimSizes[wIdx];
    if (ShapedType::isDynamic(sIn) || ShapedType::isDynamic(sOut) ||
        ShapedType::isDynamic(winSize)) {
      return failure();
    }
    int64_t stride = windowStrides.empty() ? 1 : windowStrides[wIdx];
    int64_t baseDil = plan.localBaseDilations[wIdx];
    int64_t winDil = winDilations.empty() ? 1 : winDilations[wIdx];
    int64_t padLow = plan.localPadding[2 * wIdx];
    int64_t padHigh = plan.localPadding[2 * wIdx + 1];
    int64_t dilatedWin = getDilatedDimSize(winSize, winDil - 1);
    int64_t sInDilated = getDilatedDimSize(sIn, baseDil - 1);

    auto setLocalPadding = [&](int64_t lLow, int64_t lHigh) {
      if (lLow != padLow || lHigh != padHigh) {
        plan.localPadding[2 * wIdx] = lLow;
        plan.localPadding[2 * wIdx + 1] = lHigh;
        plan.updatedPadding = true;
      }
    };
    auto buildPerDeviceOffsets =
        [&](llvm::function_ref<int64_t(int64_t)> offsetForShard) {
          SmallVector<int64_t> offsets(numDevices);
          for (int64_t devId = 0; devId < numDevices; ++devId) {
            offsets[devId] = offsetForShard(getShardIndex(devId, mesh, inAxes));
          }
          return offsets;
        };

    if (sOut == 0) {
      int64_t origPaddedLen = padLow + sInDilated + padHigh;
      if (origPaddedLen < 0 || origPaddedLen >= dilatedWin) {
        if (sInDilated < dilatedWin) {
          setLocalPadding(0, 0);
        } else {
          setLocalPadding(0, -sInDilated);
        }
      }
      continue;
    }

    int64_t sFootprintDilated = (sOut - 1) * stride + dilatedWin;
    if (sIn == 0) {
      setLocalPadding(0, sFootprintDilated);
      continue;
    }

    int64_t diff = sIn * baseDil - sOut * stride;
    if (diff == 0) {
      continue;
    }

    bool usePostOp = (sIn * baseDil) % stride == 0;
    // Clamp local low padding for shards that only read padding (whose
    // footprint lies outside [0, sInDilated)) so the local buffer does not grow
    // with shardCount. On the post-op path, keep the value congruent modulo
    // stride so every offset shift stays a multiple of stride. When usePostOp
    // is true, stride divides sIn * baseDil and therefore divides diff, so
    // every padLow + t * diff shares the same residue modulo stride and
    // clampLocalPadLow is monotonic across shards.
    auto clampLocalPadLow = [&](int64_t lLow) -> int64_t {
      if (lLow >= sFootprintDilated) {
        return usePostOp
                   ? sFootprintDilated + (lLow - sFootprintDilated) % stride
                   : sFootprintDilated;
      }
      if (lLow <= -sInDilated) {
        return usePostOp ? -sInDilated - (-sInDilated - lLow) % stride
                         : -sInDilated;
      }
      return lLow;
    };

    int64_t clampedFirst = clampLocalPadLow(padLow);
    int64_t clampedLast = clampLocalPadLow(padLow + (shardCount - 1) * diff);
    int64_t maxLow = std::max(clampedFirst, clampedLast);
    int64_t minLow = std::min(clampedFirst, clampedLast);
    if (maxLow == minLow) {
      // Every shard clamped to the same all-padding side, so uniform local
      // padding produces sOut directly without a dynamic_slice or a remainder
      // modulo stride.
      if (maxLow >= sFootprintDilated) {
        setLocalPadding(sFootprintDilated,
                        sInDilated < stride ? 0 : -sInDilated);
      } else {
        setLocalPadding(-sInDilated, sFootprintDilated);
      }
      continue;
    }

    if (usePostOp) {
      if (!localOutType.hasStaticShape()) {
        return failure();
      }
      // Every shard's dilated offset shift is a multiple of stride, so we keep
      // base dilation fused inside the window op and slice the local output.
      int64_t safePadLow = maxLow;
      int64_t safePadHigh = sFootprintDilated - minLow - sInDilated;
      if (safePadHigh < 0 && safePadHigh > -stride) {
        safePadHigh = 0;
      }
      setLocalPadding(safePadLow, safePadHigh);
      int64_t safeDilatedLen = safePadLow + sInDilated + safePadHigh;
      plan.localOpOutShape[outDim] = (safeDilatedLen - dilatedWin) / stride + 1;
      if (plan.postOpOffsetsPerDim.empty()) {
        plan.postOpOffsetsPerDim.assign(outRank, SmallVector<int64_t>(1, 0));
      }
      plan.postOpOffsetsPerDim[outDim] = buildPerDeviceOffsets([&](int64_t t) {
        int64_t shift = safePadLow - clampLocalPadLow(padLow + t * diff);
        SDY_CHECK_EQ(shift % stride, 0);
        return shift / stride;
      });
    } else {
      if (!localInType.hasStaticShape()) {
        return failure();
      }
      // Pad and slice the local input before running the window op.
      if (!plan.preOp) {
        plan.preOp = PreOpWindowSlice{SmallVector<int64_t>(inRank, 0),
                                      SmallVector<int64_t>(inRank, 0),
                                      SmallVector<int64_t>(inRank, 0),
                                      llvm::to_vector(localInType.getShape()),
                                      SmallVector<SmallVector<int64_t>>(
                                          inRank, SmallVector<int64_t>(1, 0))};
      }
      int64_t kLow = std::max<int64_t>(0, maxLow);
      int64_t kHigh =
          std::max<int64_t>(0, sFootprintDilated - minLow - sInDilated);
      plan.preOp->padLow[inDim] = kLow;
      plan.preOp->padHigh[inDim] = kHigh;
      plan.preOp->padInterior[inDim] = baseDil - 1;
      plan.preOp->sliceSizes[inDim] = sFootprintDilated;
      plan.preOp->offsetsPerDim[inDim] = buildPerDeviceOffsets([&](int64_t t) {
        return kLow - clampLocalPadLow(padLow + t * diff);
      });
      setLocalPadding(0, 0);
      if (baseDil != 1) {
        plan.localBaseDilations[wIdx] = 1;
        plan.updatedBaseDilations = true;
      }
    }
  }
  return plan;
}

// Builds per-dimension dynamic slice offset scalars from per-device offset
// tables (where size 1 denotes a uniform scalar offset), reusing deviceId
// across dimensions.
SmallVector<Value> buildPerDeviceSliceOffsets(
    Location loc, ArrayRef<SmallVector<int64_t>> offsetsPerDim,
    const ConversionState& conversionState, ConversionPatternRewriter& rewriter,
    Value& deviceId) {
  bool useI64 = llvm::any_of(offsetsPerDim, [](ArrayRef<int64_t> offsets) {
    return requires64BitOffset(offsets);
  });
  Type offsetElemTy = getIndexOrOffsetType(rewriter, useI64);
  if (!deviceId) {
    deviceId = getDeviceId(loc, conversionState, rewriter);
  }
  Value zeroOffset;
  SmallVector<Value> sliceOffsets;
  sliceOffsets.reserve(offsetsPerDim.size());
  for (ArrayRef<int64_t> offsets : offsetsPerDim) {
    if (offsets.size() == 1) {
      if (offsets[0] == 0) {
        if (!zeroOffset) {
          zeroOffset = createScalarIntConstant(loc, offsetElemTy, 0, rewriter);
        }
        sliceOffsets.push_back(zeroOffset);
      } else {
        sliceOffsets.push_back(
            createScalarIntConstant(loc, offsetElemTy, offsets[0], rewriter));
      }
    } else {
      sliceOffsets.push_back(lookupPerDeviceValue(
          loc, create1DOffsetsAttr(rewriter, offsets, useI64), conversionState,
          rewriter, deviceId));
    }
  }
  return sliceOffsets;
}

// Returns true if every value of element type 'from' can be represented
// without loss of precision or special values in element type 'to'.
bool canWidenElementTypeLosslessly(Type from, Type to) {
  if (from == to) {
    return true;
  }
  if (auto fromInt = dyn_cast<IntegerType>(from)) {
    auto toInt = dyn_cast<IntegerType>(to);
    return toInt && fromInt.getSignedness() == toInt.getSignedness() &&
           fromInt.getWidth() <= toInt.getWidth();
  }
  if (auto fromFloat = dyn_cast<FloatType>(from)) {
    auto toFloat = dyn_cast<FloatType>(to);
    if (!toFloat) {
      return false;
    }
    const llvm::fltSemantics& fromSem = fromFloat.getFloatSemantics();
    const llvm::fltSemantics& toSem = toFloat.getFloatSemantics();
    int64_t fromPrec = llvm::APFloatBase::semanticsPrecision(fromSem);
    int64_t toPrec = llvm::APFloatBase::semanticsPrecision(toSem);
    int64_t fromMinExp = llvm::APFloatBase::semanticsMinExponent(fromSem);
    int64_t toMinExp = llvm::APFloatBase::semanticsMinExponent(toSem);
    if (toPrec < fromPrec ||
        llvm::APFloatBase::semanticsMaxExponent(toSem) <
            llvm::APFloatBase::semanticsMaxExponent(fromSem) ||
        toMinExp - toPrec > fromMinExp - fromPrec) {
      return false;
    }
    if (llvm::APFloatBase::semanticsHasZero(fromSem)) {
      if (!llvm::APFloatBase::semanticsHasZero(toSem)) {
        return false;
      }
      if (llvm::APFloat::getZero(fromSem, /*Negative=*/true).isNegative() &&
          !llvm::APFloat::getZero(toSem, /*Negative=*/true).isNegative()) {
        return false;
      }
    }
    if (llvm::APFloatBase::semanticsHasSignedRepr(fromSem) &&
        !llvm::APFloatBase::semanticsHasSignedRepr(toSem)) {
      return false;
    }
    if (llvm::APFloatBase::semanticsHasInf(fromSem) &&
        !llvm::APFloatBase::semanticsHasInf(toSem)) {
      return false;
    }
    if (llvm::APFloatBase::semanticsHasNaN(fromSem) &&
        !llvm::APFloatBase::semanticsHasNaN(toSem)) {
      return false;
    }
    bool losesInfo = false;
    llvm::APFloat largest = llvm::APFloat::getLargest(fromSem);
    largest.convert(toSem, llvm::APFloat::rmNearestTiesToEven, &losesInfo);
    return !losesInfo;
  }
  if (auto fromComplex = dyn_cast<ComplexType>(from)) {
    auto toComplex = dyn_cast<ComplexType>(to);
    return toComplex &&
           canWidenElementTypeLosslessly(fromComplex.getElementType(),
                                         toComplex.getElementType());
  }
  return false;
}

// Applies the pre-op pad and dynamic_slice from preOp in place to localInputs
// using padValues (or scalar zero when padValues is empty). When
// targetElemTypes is non-empty, widens localInputs and padValues to the
// corresponding target element type before padding; otherwise, when padding is
// needed, each pad value must already match the element type of its input.
void applyPreOpWindowPadAndSlice(
    Location loc, MutableArrayRef<Value> localInputs, ValueRange padValues,
    ArrayRef<Type> targetElemTypes, const PreOpWindowSlice& preOp,
    const ConversionState& conversionState, ConversionPatternRewriter& rewriter,
    Value& deviceId) {
  SDY_CHECK(padValues.empty() || padValues.size() == localInputs.size());
  SDY_CHECK(targetElemTypes.empty() ||
            targetElemTypes.size() == localInputs.size());
  SmallVector<Value> sliceOffsets = buildPerDeviceSliceOffsets(
      loc, preOp.offsetsPerDim, conversionState, rewriter, deviceId);
  bool needsPad = preOp.needsPad();
  SmallVector<int64_t> safePadShape;
  if (needsPad) {
    auto firstType = cast<RankedTensorType>(localInputs[0].getType());
    int64_t rank = firstType.getRank();
    safePadShape.resize(rank);
    for (int64_t d = 0; d < rank; ++d) {
      int64_t expanded =
          getDilatedDimSize(firstType.getDimSize(d), preOp.padInterior[d]);
      safePadShape[d] = preOp.padLow[d] + expanded + preOp.padHigh[d];
    }
  }
  for (auto [idx, localInput] : llvm::enumerate(localInputs)) {
    auto localInTy = cast<RankedTensorType>(localInput.getType());
    Type elemTy = localInTy.getElementType();
    Value sliceSource = localInput;
    if (needsPad) {
      Value padValue =
          padValues.empty()
              ? createZeroConstant(loc, RankedTensorType::get({}, elemTy),
                                   rewriter)
              : padValues[idx];
      auto padValueTy = cast<RankedTensorType>(padValue.getType());
      SDY_CHECK_EQ(padValueTy.getRank(), 0);
      Type padElemTy = padValueTy.getElementType();
      if (targetElemTypes.empty()) {
        SDY_CHECK(padElemTy == elemTy);
      } else {
        Type targetElemTy = targetElemTypes[idx];
        if (elemTy != targetElemTy) {
          sliceSource = stablehlo::ConvertOp::create(
              rewriter, loc, localInTy.clone(targetElemTy), sliceSource);
          elemTy = targetElemTy;
        }
        if (padElemTy != targetElemTy) {
          padValue = stablehlo::ConvertOp::create(
              rewriter, loc, padValueTy.clone(targetElemTy), padValue);
        }
      }
      sliceSource = stablehlo::PadOp::create(
          rewriter, loc, RankedTensorType::get(safePadShape, elemTy),
          sliceSource, padValue, preOp.padLow, preOp.padHigh,
          preOp.padInterior);
    }
    localInput =
        stablehlo::DynamicSliceOp::create(
            rewriter, loc, RankedTensorType::get(preOp.sliceSizes, elemTy),
            sliceSource, sliceOffsets, preOp.sliceSizes)
            .getResult();
  }
}

// Applies the post-op dynamic_slice in place to results to match
// finalResultTypes.
void applyPostOpWindowSlice(Location loc, MutableArrayRef<Value> results,
                            ArrayRef<RankedTensorType> finalResultTypes,
                            ArrayRef<SmallVector<int64_t>> postOpOffsetsPerDim,
                            const ConversionState& conversionState,
                            ConversionPatternRewriter& rewriter,
                            Value& deviceId) {
  SmallVector<Value> postOffsets = buildPerDeviceSliceOffsets(
      loc, postOpOffsetsPerDim, conversionState, rewriter, deviceId);
  for (auto [idx, res] : llvm::enumerate(results)) {
    res = stablehlo::DynamicSliceOp::create(
              rewriter, loc, finalResultTypes[idx], res, postOffsets,
              finalResultTypes[idx].getShape())
              .getResult();
  }
}

class StablehloConvolutionOpPattern
    : public OpConversionPattern<stablehlo::ConvolutionOp> {
 public:
  StablehloConvolutionOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::ConvolutionOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::ConvolutionOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    const SymbolTable& symbolTable = converter->getSymbolTable();

    TensorShardingAttr lhsSharding = converter->getSharding(op.getLhs());
    TensorShardingAttr rhsSharding = converter->getSharding(op.getRhs());
    TensorShardingAttr resultSharding = converter->getSharding(op.getResult());

    if (isFullyReplicated(lhsSharding) && isFullyReplicated(rhsSharding) &&
        isFullyReplicated(resultSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    Attribute meshOrRef = getCommonMeshOrRef({lhsSharding, rhsSharding},
                                             {resultSharding}, symbolTable);
    MeshAttr mesh =
        meshOrRef ? getMeshOrLookup(symbolTable, meshOrRef) : nullptr;
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    // Verify that sharding of reduction axes are handled by an sdy.all_reduce.
    SmallVector<AxisRefAttr> reductionAxes;
    auto addRhsReductionAxes = [&](int64_t dim) {
      for (auto axis : getDimAxes(rhsSharding, dim)) {
        if (!llvm::is_contained(reductionAxes, axis)) {
          reductionAxes.push_back(axis);
        }
      }
    };

    stablehlo::ConvDimensionNumbersAttr dimNums = op.getDimensionNumbers();
    // Check Kernel Input Feature dimension (Contracting).
    addRhsReductionAxes(dimNums.getKernelInputFeatureDimension());
    // Check Kernel Spatial dimensions (Contracting, unless it is an
    // embarrassingly parallel batch-as-spatial dimension sharded identically on
    // LHS, RHS, and output).
    auto localLhsType = cast<RankedTensorType>(adaptor.getLhs().getType());
    auto localRhsType = cast<RankedTensorType>(adaptor.getRhs().getType());
    auto localResultType =
        cast<RankedTensorType>(converter->convertType(op.getResult()));
    SmallVector<int64_t> newWindowStrides(
        op.getWindowStrides().value_or(ArrayRef<int64_t>()));
    SmallVector<int64_t> newLhsDilation(
        op.getLhsDilation().value_or(ArrayRef<int64_t>()));
    bool updatedWindowAttrs = false;
    SmallVector<bool> isBatchAsSpatial(
        dimNums.getInputSpatialDimensions().size(), false);
    for (auto [i, dims] : llvm::enumerate(
             llvm::zip_equal(dimNums.getInputSpatialDimensions(),
                             dimNums.getKernelSpatialDimensions(),
                             dimNums.getOutputSpatialDimensions()))) {
      auto [lhsDim, rhsDim, outDim] = dims;
      if (isBatchAsSpatialDim(op, i) &&
          getDimAxes(lhsSharding, lhsDim) == getDimAxes(rhsSharding, rhsDim) &&
          getDimAxes(resultSharding, outDim) ==
              getDimAxes(rhsSharding, rhsDim)) {
        isBatchAsSpatial[i] = true;
        int64_t localB = localLhsType.getDimSize(lhsDim);
        if (localB > 0 && localB != op.getLhs().getType().getDimSize(lhsDim) &&
            localB == localRhsType.getDimSize(rhsDim)) {
          if (newWindowStrides.empty()) {
            newWindowStrides.assign(dimNums.getInputSpatialDimensions().size(),
                                    1);
          }
          if (newLhsDilation.empty()) {
            newLhsDilation.assign(dimNums.getInputSpatialDimensions().size(),
                                  1);
          }
          newWindowStrides[i] = std::max<int64_t>(1, localB - 1);
          newLhsDilation[i] = localB;
          updatedWindowAttrs = true;
        }
        continue;
      }
      addRhsReductionAxes(rhsDim);
    }

    SmallVector<int64_t> kernelSpatialSizes = llvm::map_to_vector(
        dimNums.getKernelSpatialDimensions(),
        [&](int64_t rhsDim) { return localRhsType.getDimSize(rhsDim); });
    FailureOr<LocalWindowLoweringPlan> windowPlan =
        buildLocalWindowLoweringPlan(
            mesh, lhsSharding, resultSharding, localLhsType, localResultType,
            dimNums.getInputSpatialDimensions(),
            dimNums.getOutputSpatialDimensions(), kernelSpatialSizes,
            newWindowStrides, newLhsDilation,
            op.getRhsDilation().value_or(ArrayRef<int64_t>()), op.getPadding(),
            [&](int64_t i) {
              return isBatchAsSpatial[i] ||
                     getTotalAxesSize(
                         getDimAxes(rhsSharding,
                                    dimNums.getKernelSpatialDimensions()[i]),
                         mesh) > 1;
            });
    if (failed(windowPlan)) {
      return rewriter.notifyMatchFailure(
          op, "dynamic shape not supported for sharded convolution window");
    }
    if (windowPlan->preOp && windowPlan->preOp->needsPad() &&
        !getZeroAttr(RankedTensorType::get({}, localLhsType.getElementType()),
                     rewriter)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported element type for convolution pre-op zero padding");
    }

    bool introducesPartialResult = true;
    if (!reductionAxes.empty()) {
      sortAndMergeAxes(reductionAxes, mesh);
      introducesPartialResult = doesOpIntroducePartialResult(
          op, reductionAxes, "convolution", mesh, converter);
    }

    // feature_group_count constrains the input feature dimension (LHS) and the
    // kernel output feature dimension (RHS). We only look at the kernel
    // sharding here, as sdy-insert-explicit-reshards guarantees they are
    // sharded the same way.
    int64_t localFeatureGroupCount = getLocalGroupCount(
        op.getFeatureGroupCount(),
        getDimAxes(rhsSharding, dimNums.getKernelOutputFeatureDimension()),
        mesh);
    // batch_group_count constrains the input batch dimension (LHS) and the
    // kernel output feature dimension (RHS). We only inspect the LHS batch
    // dimension for the same reason.
    int64_t localBatchGroupCount = getLocalGroupCount(
        op.getBatchGroupCount(),
        getDimAxes(lhsSharding, dimNums.getInputBatchDimension()), mesh);

    Location loc = op.getLoc();
    Value deviceId;
    Value localLhs = adaptor.getLhs();
    if (windowPlan->preOp) {
      applyPreOpWindowPadAndSlice(loc, localLhs, /*padValues=*/{},
                                  /*targetElemTypes=*/{}, *windowPlan->preOp,
                                  conversionState, rewriter, deviceId);
    }

    DenseI64ArrayAttr windowStridesAttr =
        updatedWindowAttrs ? rewriter.getDenseI64ArrayAttr(newWindowStrides)
                           : op.getWindowStridesAttr();
    DenseI64ArrayAttr lhsDilationAttr = op.getLhsDilationAttr();
    if (windowPlan->updatedBaseDilations) {
      lhsDilationAttr =
          rewriter.getDenseI64ArrayAttr(windowPlan->localBaseDilations);
    } else if (updatedWindowAttrs) {
      lhsDilationAttr = rewriter.getDenseI64ArrayAttr(newLhsDilation);
    }
    DenseIntElementsAttr paddingAttr =
        windowPlan->updatedPadding
            ? makeWindowPaddingAttr(rewriter, windowPlan->localPadding)
            : op.getPaddingAttr();

    auto localConvResultType =
        localResultType.clone(windowPlan->localOpOutShape);
    auto localConv = stablehlo::ConvolutionOp::create(
        rewriter, loc, localConvResultType, localLhs, adaptor.getRhs(),
        windowStridesAttr, paddingAttr, lhsDilationAttr,
        op.getRhsDilationAttr(), op.getWindowReversalAttr(), dimNums,
        localFeatureGroupCount, localBatchGroupCount,
        op.getPrecisionConfigAttr());

    Value convResult = localConv.getResult();
    if (!windowPlan->postOpOffsetsPerDim.empty()) {
      applyPostOpWindowSlice(loc, convResult, localResultType,
                             windowPlan->postOpOffsetsPerDim, conversionState,
                             rewriter, deviceId);
    }

    ValueRange results = convResult;
    if (!reductionAxes.empty() && !introducesPartialResult) {
      results = createAllReduceForUnreducedAxes(loc, results, reductionAxes,
                                                mesh, meshOrRef, enableRGV3,
                                                conversionState, rewriter);
    }
    rewriter.replaceOp(op, results);

    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

class StablehloDotOpPattern : public OpConversionPattern<stablehlo::DotOp> {
 public:
  StablehloDotOpPattern(TypeConverter& converter, MLIRContext* ctx,
                        ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::DotOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::DotOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    Value lhs = op.getLhs();
    TensorShardingAttr lhsSharding = converter->getSharding(lhs);

    if (!isFullyReplicated(lhsSharding)) {
      const SymbolTable& symbolTable = converter->getSymbolTable();
      MeshAttr mesh = lhsSharding.getMesh(symbolTable);
      if (!mesh) {
        return op.emitOpError("failed to resolve mesh.");
      }

      // Identify the sharded contracting dimension axes in the LHS, which is
      // the last dimension.
      auto lhsType = cast<RankedTensorType>(lhs.getType());
      int64_t lhsContractingDim = lhsType.getRank() - 1;
      ArrayRef<AxisRefAttr> contractingAxes =
          lhsSharding.getDimShardings()[lhsContractingDim].getAxes();

      if (!contractingAxes.empty()) {
        int64_t totalAxesSize = getTotalAxesSize(contractingAxes, mesh);

        // Check divisibility of sharded contracting dimensions. Upstream
        // `sdy-pad-for-divisibility` guarantees zero-valued divisibility
        // padding on contracting dims.
        SDY_CHECK(lhsType.getDimSize(lhsContractingDim) % totalAxesSize == 0)
            << "Sharded contracting dimension must be divisible by the total "
               "size "
               "of the axes sharding it.";

        // Verify that an AllReduce has been inserted by a previous pass unless
        // the result is explicitly unreduced.
        if (!doesOpIntroducePartialResult(op, contractingAxes, "dot", mesh,
                                          converter)) {
          Operation* localDot = createLocalGenericOp(op, adaptor.getOperands(),
                                                     converter, rewriter);
          ValueRange results = createAllReduceForUnreducedAxes(
              op.getLoc(), localDot->getResults(), contractingAxes, mesh,
              lhsSharding.getMeshOrRef(), enableRGV3, conversionState,
              rewriter);
          rewriter.replaceOp(op, results);
          conversionState.removeToConvertOp(op);
          return success();
        }
      }
    }

    return localizeGenericOp(op, adaptor.getOperands(), converter,
                             conversionState, rewriter);
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

class StablehloDotGeneralOpPattern
    : public OpConversionPattern<stablehlo::DotGeneralOp> {
 public:
  StablehloDotGeneralOpPattern(TypeConverter& converter, MLIRContext* ctx,
                               ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::DotGeneralOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::DotGeneralOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());

    Value lhs = op.getLhs();
    TensorShardingAttr lhsSharding = converter->getSharding(lhs);

    if (!isFullyReplicated(lhsSharding)) {
      const SymbolTable& symbolTable = converter->getSymbolTable();
      MeshAttr mesh = lhsSharding.getMesh(symbolTable);
      if (!mesh) {
        return op.emitError("failed to resolve mesh.");
      }

      // Identify sharded contracting dimension axes in the LHS. Upstream
      // `sdy-pad-for-divisibility` guarantees zero-valued divisibility padding
      // on contracting dims.
      stablehlo::DotDimensionNumbersAttr dimNums = op.getDotDimensionNumbers();
      auto lhsType = cast<RankedTensorType>(lhs.getType());
      SmallVector<AxisRefAttr> reductionAxes;
      for (int64_t lhsDim : dimNums.getLhsContractingDimensions()) {
        ArrayRef<AxisRefAttr> axes =
            lhsSharding.getDimShardings()[lhsDim].getAxes();
        if (axes.empty()) {
          continue;
        }
        int64_t totalAxesSize = getTotalAxesSize(axes, mesh);
        SDY_CHECK(lhsType.getDimSize(lhsDim) % totalAxesSize == 0)
            << "Sharded contracting dimension must be divisible by axes size.";
        reductionAxes.append(axes.begin(), axes.end());
      }

      if (!reductionAxes.empty()) {
        sortAndMergeAxes(reductionAxes, mesh);

        // Verify that an AllReduce has been inserted by a previous pass unless
        // the result is explicitly unreduced.
        if (!doesOpIntroducePartialResult(op, reductionAxes, "dot_general",
                                          mesh, converter)) {
          Operation* localDotGeneral = createLocalGenericOp(
              op, adaptor.getOperands(), converter, rewriter);
          ValueRange results = createAllReduceForUnreducedAxes(
              op.getLoc(), localDotGeneral->getResults(), reductionAxes, mesh,
              lhsSharding.getMeshOrRef(), enableRGV3, conversionState,
              rewriter);
          rewriter.replaceOp(op, results);
          conversionState.removeToConvertOp(op);
          return success();
        }
      }
    }

    return localizeGenericOp(op, adaptor.getOperands(), converter,
                             conversionState, rewriter);
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

class StablehloDynamicSliceOpPattern
    : public OpConversionPattern<stablehlo::DynamicSliceOp> {
 public:
  StablehloDynamicSliceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                 ConversionState& state)
      : OpConversionPattern<stablehlo::DynamicSliceOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::DynamicSliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr inSharding = converter->getSharding(op.getOperand());
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());

    if (isFullyReplicated(inSharding) && isFullyReplicated(outSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    auto globalInputType = op.getOperand().getType();
    auto localResultType =
        cast<RankedTensorType>(converter->convertType(op.getResult()));
    MeshAttr mesh =
        getCommonMesh({inSharding}, {outSharding}, converter->getSymbolTable());

    for (int64_t i = 0; i < globalInputType.getRank(); ++i) {
      ArrayRef<AxisRefAttr> inAxes = getDimAxes(inSharding, i);
      if (failed(verifyMatchingDimAxes(op, i, inAxes,
                                       getDimAxes(outSharding, i)))) {
        return failure();
      }
      if (inAxes.empty()) {
        continue;
      }
      if (!mesh) {
        return op.emitOpError("failed to resolve mesh");
      }

      int64_t globalSliceSize = op.getSliceSizes()[i];
      if (globalSliceSize != globalInputType.getDimSize(i) &&
          inSharding.getDimShardings()[i].getShardedSize(mesh) > 1) {
        return op.emitOpError() << "dimension " << i
                                << " is sharded but the slice is not a full "
                                   "slice and requires device communication.";
      }
    }

    auto newOp = stablehlo::DynamicSliceOp::create(
        rewriter, op.getLoc(), localResultType, adaptor.getOperand(),
        adaptor.getStartIndices(), localResultType.getShape());
    copyFrontendAttributes(op, newOp);
    rewriter.replaceOp(op, newOp.getResult());
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

// Computes the predicate indicating whether the current shard owns the
// update slice in a single dimension:
// `(clampedIndex >= offset) && (clampedIndex + sliceDim <= offset +
// shardDim)`.
Value computeOwnershipPredicate(Location loc, Value clampedIndex, Value offset,
                                int64_t sliceDim, int64_t shardDim,
                                RankedTensorType scalarIndexType,
                                ConversionPatternRewriter& rewriter) {
  Value sliceSizeConst =
      createScalarIntConstant(loc, scalarIndexType, sliceDim, rewriter);
  Value clampedPlusSlice = stablehlo::AddOp::create(
      rewriter, loc, scalarIndexType, clampedIndex, sliceSizeConst);

  Value shardSizeConst =
      createScalarIntConstant(loc, scalarIndexType, shardDim, rewriter);
  Value offsetPlusShard = stablehlo::AddOp::create(
      rewriter, loc, scalarIndexType, offset, shardSizeConst);

  Value ge = stablehlo::CompareOp::create(rewriter, loc, clampedIndex, offset,
                                          stablehlo::ComparisonDirection::GE);
  Value le = stablehlo::CompareOp::create(rewriter, loc, clampedPlusSlice,
                                          offsetPlusShard,
                                          stablehlo::ComparisonDirection::LE);
  return stablehlo::AndOp::create(rewriter, loc, ge, le);
}

struct LocalIndexAndOwnership {
  Value safeShardStartIndex;
  Value isOwner;
};

// Prepares the local start index and ownership predicate for a single
// partitioned dimension.
LocalIndexAndOwnership computeLocalIndexAndOwnershipForDim(
    Location loc, Value rawIndex, int64_t globalDim, int64_t sliceDim,
    int64_t shardDim, MeshAttr mesh, ArrayRef<AxisRefAttr> axes,
    const ConversionState& conversionState,
    ConversionPatternRewriter& rewriter) {
  RankedTensorType rawIndexType = cast<RankedTensorType>(rawIndex.getType());
  Type indexEltTy = rawIndexType.getElementType();
  RankedTensorType scalarIndexType = RankedTensorType::get({}, indexEltTy);

  // Clamp the start index to [0, globalDim - sliceDim].
  Value zeroConst = createScalarIntConstant(loc, scalarIndexType, 0, rewriter);
  Value maxConst = createScalarIntConstant(loc, scalarIndexType,
                                           globalDim - sliceDim, rewriter);
  Value clampedIndex = stablehlo::ClampOp::create(
      rewriter, loc, scalarIndexType, zeroConst, rawIndex, maxConst);

  // Retrieve the current device's shard offset (as i32 or i64) and convert it
  // to the start index element type.
  Value shardOffset =
      getDimensionOffset(loc, mesh, axes, shardDim, conversionState, rewriter);
  Value offset =
      stablehlo::ConvertOp::create(rewriter, loc, scalarIndexType, shardOffset);

  Value isOwner = computeOwnershipPredicate(
      loc, clampedIndex, offset, sliceDim, shardDim, scalarIndexType, rewriter);

  // Compute `clampedIndex - offset` for the local shard coordinate. On
  // non-owning shards, `clampedIndex - offset` could be negative or exceed
  // shardDim; select `zeroConst` as a safe index.
  Value localStartIndex = stablehlo::SubtractOp::create(
      rewriter, loc, scalarIndexType, clampedIndex, offset);
  Value safeShardStartIndex = stablehlo::SelectOp::create(
      rewriter, loc, scalarIndexType, isOwner, localStartIndex, zeroConst);

  return {safeShardStartIndex, isOwner};
}

// Masks output with ownership predicates. For non-owning shards, the output
// retains the original operand value.
stablehlo::SelectOp maskNonOwningShards(Location loc, Value updatedOperand,
                                        Value originalOperand,
                                        ArrayRef<Value> predicates,
                                        ConversionPatternRewriter& rewriter) {
  SDY_CHECK(!predicates.empty());

  // Create an AND tree for all ownership predicates.
  Value ownsAllDims = predicates.front();
  for (size_t i = 1; i < predicates.size(); ++i) {
    ownsAllDims =
        stablehlo::AndOp::create(rewriter, loc, ownsAllDims, predicates[i]);
  }

  // Emit `select(broadcast(owns_all_dims), updatedOperand, originalOperand)` to
  // mask the final output.
  RankedTensorType operandType =
      cast<RankedTensorType>(originalOperand.getType());
  RankedTensorType maskType =
      RankedTensorType::get(operandType.getShape(), rewriter.getI1Type());
  Value bcastMask = stablehlo::BroadcastInDimOp::create(
      rewriter, loc, maskType, ownsAllDims, rewriter.getDenseI64ArrayAttr({}));
  return stablehlo::SelectOp::create(rewriter, loc, bcastMask, updatedOperand,
                                     originalOperand);
}

// Rewrites DynamicUpdateSlice when the update slice can be contained in a
// single shard.
Value rewriteSingleShardUpdate(stablehlo::DynamicUpdateSliceOp op,
                               stablehlo::DynamicUpdateSliceOp::Adaptor adaptor,
                               RankedTensorType globalOperandType,
                               RankedTensorType globalUpdateType,
                               RankedTensorType localOperandType,
                               TensorShardingAttr operandSharding,
                               MeshAttr mesh,
                               const BitVector& isPartitionedSliceDim,
                               const ConversionState& conversionState,
                               ConversionPatternRewriter& rewriter) {
  Location loc = op.getLoc();
  int64_t rank = globalOperandType.getRank();
  SmallVector<Value> localStartIndices;
  localStartIndices.reserve(rank);
  SmallVector<Value> ownershipPredicates;

  // For each dimension, compute the local start index and ownership predicate.
  bool useI64 = requires64BitIndex(globalOperandType);
  bool promoteNarrowIndex =
      cast<RankedTensorType>(adaptor.getStartIndices().front().getType())
          .getElementType()
          .getIntOrFloatBitWidth() < (useI64 ? 64u : 32u);
  Type promotedScalarElemTy =
      promoteNarrowIndex ? getIndexOrOffsetType(rewriter, useI64) : Type();
  for (int64_t d = 0; d < rank; ++d) {
    Value rawIndex = adaptor.getStartIndices()[d];
    if (promoteNarrowIndex) {
      rawIndex = stablehlo::ConvertOp::create(
          rewriter, loc, RankedTensorType::get({}, promotedScalarElemTy),
          rawIndex);
    }
    if (!isPartitionedSliceDim.test(d)) {
      localStartIndices.push_back(rawIndex);
      continue;
    }

    int64_t globalDim = globalOperandType.getDimSize(d);
    int64_t sliceDim = globalUpdateType.getDimSize(d);
    int64_t shardDim = localOperandType.getDimSize(d);
    ArrayRef<AxisRefAttr> axes = operandSharding.getDimSharding(d).getAxes();

    LocalIndexAndOwnership dimInfo = computeLocalIndexAndOwnershipForDim(
        loc, rawIndex, globalDim, sliceDim, shardDim, mesh, axes,
        conversionState, rewriter);
    localStartIndices.push_back(dimInfo.safeShardStartIndex);
    ownershipPredicates.push_back(dimInfo.isOwner);
  }

  auto updatedOp = stablehlo::DynamicUpdateSliceOp::create(
      rewriter, loc, localOperandType, adaptor.getOperand(),
      adaptor.getUpdate(), localStartIndices);
  stablehlo::SelectOp resultOp = maskNonOwningShards(
      loc, updatedOp, adaptor.getOperand(), ownershipPredicates, rewriter);
  // Preserve discardable attributes outside the sdy dialect on both local ops,
  // skipping mhlo.original_value on the intermediate unmasked update and
  // stripping disjoint region markers invalidated by shard masking.
  static constexpr std::array<StringRef, 2> kDisjointReadWriteRegionAttrs = {
      "xla_disjoint_read_write_regions",
      "xla.disjoint_read_write_regions",
  };
  for (NamedAttribute attr : op->getDiscardableAttrs()) {
    StringAttr name = attr.getName();
    if (name.strref().starts_with("sdy.")) {
      continue;
    }
    Attribute value = attr.getValue();
    if (name == "mhlo.frontend_attributes") {
      if (auto dict = dyn_cast<DictionaryAttr>(value)) {
        auto kvs = llvm::filter_to_vector(dict, [](NamedAttribute entry) {
          return !llvm::is_contained(kDisjointReadWriteRegionAttrs,
                                     entry.getName().strref());
        });
        if (kvs.size() != dict.size()) {
          if (kvs.empty()) {
            continue;
          }
          value = DictionaryAttr::get(value.getContext(), kvs);
        }
      }
    }
    if (name != "mhlo.original_value") {
      updatedOp->setDiscardableAttr(name, value);
    }
    resultOp->setDiscardableAttr(name, value);
  }
  return resultOp;
}

class StablehloDynamicUpdateSliceOpPattern
    : public OpConversionPattern<stablehlo::DynamicUpdateSliceOp> {
 public:
  StablehloDynamicUpdateSliceOpPattern(TypeConverter& converter,
                                       MLIRContext* ctx, ConversionState& state)
      : OpConversionPattern<stablehlo::DynamicUpdateSliceOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::DynamicUpdateSliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());

    // If the operand is fully replicated, fall back to the generic pattern.
    TensorShardingAttr operandSharding =
        converter->getSharding(op.getOperand());
    if (!operandSharding || isFullyReplicated(operandSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    MeshAttr mesh = operandSharding.getMesh(converter->getSymbolTable());
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    RankedTensorType globalOperandType = op.getOperand().getType();
    RankedTensorType globalUpdateType = op.getUpdate().getType();
    int64_t rank = globalOperandType.getRank();

    // Verify that the update is not sharded along sliced dimensions and that
    // any partitioned sliced dimension is communication-free.
    TensorShardingAttr updateSharding = converter->getSharding(op.getUpdate());
    BitVector isPartitionedSliceDim(rank);
    for (int64_t i = 0; i < rank; ++i) {
      if (globalOperandType.getDimSize(i) == globalUpdateType.getDimSize(i)) {
        continue;
      }
      if (updateSharding && !updateSharding.getDimSharding(i).emptyAxes()) {
        return op.emitOpError(
            "update tensor should not be sharded along sliced dimensions and "
            "upstream resharding/replication is required");
      }
      if (!operandSharding.getDimSharding(i).emptyAxes()) {
        if (!isCommunicationFreeDynamicUpdateSliceDim(i, op, operandSharding,
                                                      mesh)) {
          return op.emitOpError(
              "partitioned dynamic-update-slice crossing shard boundaries "
              "requires upstream resharding/replication");
        }
        isPartitionedSliceDim.set(i);
      }
    }
    if (isPartitionedSliceDim.none()) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    RankedTensorType localOperandType =
        cast<RankedTensorType>(adaptor.getOperand().getType());
    Value result = rewriteSingleShardUpdate(
        op, adaptor, globalOperandType, globalUpdateType, localOperandType,
        operandSharding, mesh, isPartitionedSliceDim, conversionState,
        rewriter);
    rewriter.replaceOp(op, result);
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

class StablehloReduceOpPattern
    : public OpConversionPattern<stablehlo::ReduceOp> {
 public:
  StablehloReduceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                           ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::ReduceOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::ReduceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());

    SmallVector<AxisRefAttr> reductionAxes;
    MeshAttr mesh;
    Attribute meshOrRef;

    // Inspect the first input as sharding rule guarantees that all inputs have
    // the same sharding.
    TensorShardingAttr inputSharding =
        converter->getSharding(op.getInputs().front());
    if (inputSharding && !isFullyReplicated(inputSharding)) {
      mesh = inputSharding.getMesh(converter->getSymbolTable());
      if (!mesh) {
        return op.emitOpError("failed to resolve mesh");
      }
      meshOrRef = inputSharding.getMeshOrRef();

      for (int64_t dim : op.getDimensions()) {
        if (dim >= 0 && dim < inputSharding.getDimShardings().size()) {
          ArrayRef<AxisRefAttr> axes =
              inputSharding.getDimShardings()[dim].getAxes();
          reductionAxes.append(axes.begin(), axes.end());
        }
      }
      if (!reductionAxes.empty()) {
        sortAndMergeAxes(reductionAxes, mesh);
      }
    }

    if (!reductionAxes.empty() &&
        !doesOpIntroducePartialResult(op, reductionAxes, "reduce", mesh,
                                      converter)) {
      auto localReduceOp = cast<stablehlo::ReduceOp>(
          createLocalGenericOp(op, adaptor.getOperands(), converter, rewriter));
      Operation* finalOp = nullptr;
      if (op.getNumResults() == 1) {
        ValueRange results = createAllReduceForUnreducedAxes(
            op.getLoc(), localReduceOp.getResults(), localReduceOp.getBody(),
            reductionAxes, mesh, meshOrRef, enableRGV3, conversionState,
            rewriter);
        finalOp = results.front().getDefiningOp();
      } else {
        // Stablehlo.all_reduce requires a 2-parameter reduction region and
        // does not support a variadic 2*N-parameter reduction computation.
        // On the other hand, the reduction region of variadic stablehlo.reduce
        // may not be separable, which prevents us from splitting the op to
        // use multiple all_reduce ops. As such, we append a size-1 dimension
        // to each partial result, all-gather across reductionAxes along this
        // new dimension, and apply a second local reduce across the dimension.
        auto [replicaGroups, numShards] = getReplicaGroupsAndSize(
            reductionAxes, mesh, meshOrRef, enableRGV3, rewriter);
        auto firstResType =
            cast<RankedTensorType>(localReduceOp.getResult(0).getType());
        int64_t gatherDim = firstResType.getRank();
        SmallVector<Value> gatheredInputs;
        for (int64_t i = 0; i < op.getNumResults(); ++i) {
          Value localRes = localReduceOp.getResult(i);
          auto localResType = cast<RankedTensorType>(localRes.getType());
          SmallVector<int64_t> expandedShape(localResType.getShape());
          expandedShape.push_back(1);
          Value expanded = stablehlo::ReshapeOp::create(
              rewriter, op.getLoc(),
              RankedTensorType::get(expandedShape,
                                    localResType.getElementType()),
              localRes);
          SmallVector<int64_t> gatheredShape = expandedShape;
          gatheredShape[gatherDim] = numShards;
          auto channelHandle = stablehlo::ChannelHandleAttr::get(
              rewriter.getContext(), conversionState.getNextChannelId(),
              kCrossPartitionChannelHandleType);
          auto allGatherOp = stablehlo::AllGatherOp::create(
              rewriter, op.getLoc(),
              RankedTensorType::get(gatheredShape,
                                    localResType.getElementType()),
              expanded, gatherDim, replicaGroups, channelHandle,
              /*use_global_device_ids=*/true);
          gatheredInputs.push_back(allGatherOp.getResult(0));
        }
        auto finalReduceOp = stablehlo::ReduceOp::create(
            rewriter, op.getLoc(), localReduceOp.getResultTypes(),
            gatheredInputs, adaptor.getInitValues(),
            rewriter.getDenseI64ArrayAttr({gatherDim}));
        rewriter.cloneRegionBefore(localReduceOp.getBody(),
                                   finalReduceOp.getBody(),
                                   finalReduceOp.getBody().end());
        finalOp = finalReduceOp;
      }
      constexpr StringRef kFrontendAttributesAttr = "mhlo.frontend_attributes";
      if (Attribute frontendAttrs =
              op->getDiscardableAttr(kFrontendAttributesAttr)) {
        finalOp->setDiscardableAttr(kFrontendAttributesAttr, frontendAttrs);
      }
      rewriter.replaceOp(op, finalOp->getResults());
      conversionState.removeToConvertOp(op);
      return success();
    }

    return localizeGenericOp(op, adaptor.getOperands(), converter,
                             conversionState, rewriter);
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

SmallVector<int64_t> computeLocalSliceSizes(stablehlo::GatherOp op,
                                            TensorShardingAttr operandSharding,
                                            MeshAttr mesh) {
  SmallVector<int64_t> localSliceSizes = llvm::to_vector(op.getSliceSizes());
  if (isFullyReplicated(operandSharding)) {
    return localSliceSizes;
  }
  auto globalOperandType = op.getOperand().getType();
  auto operandBatchingDims = op.getDimensionNumbers().getOperandBatchingDims();

  for (int64_t i = 0; i < localSliceSizes.size(); ++i) {
    // Skip operand batching dimensions and trivial slice dimensions.
    if (localSliceSizes[i] == 1 || llvm::is_contained(operandBatchingDims, i)) {
      continue;
    }

    ArrayRef<AxisRefAttr> axes = operandSharding.getDimShardings()[i].getAxes();
    if (axes.empty()) {
      continue;
    }

    // It should be a full slice dimension with size divisible by the total axes
    // size.
    int64_t totalAxesSize = getTotalAxesSize(axes, mesh);
    SDY_CHECK(localSliceSizes[i] == globalOperandType.getDimSize(i) &&
              (localSliceSizes[i] % totalAxesSize) == 0);
    localSliceSizes[i] /= totalAxesSize;
  }
  return localSliceSizes;
}

// Returns the min and max for the indices in a scatter/gather:
//
// Is a indexed dim is not a trivial slice dimension, the bounds are (0,
// global_dim_size - 1).
// Otherwise,  the bounds are (offset, offset + shard_size - 1).
std::pair<SmallVector<Value>, SmallVector<Value>> getTrivialSliceDimBounds(
    Location loc, MeshAttr mesh, TensorShardingAttr operandSharding,
    RankedTensorType globalOperandType, RankedTensorType localOperandType,
    ArrayRef<int64_t> startIndexMap, ArrayRef<int64_t> trivialSliceDims,
    Type indexEltTy, const ConversionState& conversionState, bool computeMask,
    ConversionPatternRewriter& rewriter) {
  SmallVector<Value> minBounds, maxBounds;
  minBounds.reserve(startIndexMap.size());
  if (computeMask) {
    maxBounds.reserve(startIndexMap.size());
  }

  for (int64_t indexedDim : startIndexMap) {
    if (!llvm::is_contained(trivialSliceDims, indexedDim)) {
      // For non-trivial dims, the bounds cover the entire global range.
      minBounds.push_back(createZeroConstant(
          loc, RankedTensorType::get({}, indexEltTy), rewriter));
      if (computeMask) {
        maxBounds.push_back(createScalarIntConstant(
            loc, indexEltTy, globalOperandType.getDimSize(indexedDim) - 1,
            rewriter));
      }
      continue;
    }
    ArrayRef<AxisRefAttr> axes =
        operandSharding.getDimShardings()[indexedDim].getAxes();
    int64_t shardSize = localOperandType.getDimSize(indexedDim);
    Value offset = getDimensionOffset(loc, mesh, axes, shardSize,
                                      conversionState, rewriter);
    // Ensure offset matches the index element type (e.g., i32 or i64).
    offset = stablehlo::ConvertOp::create(
        rewriter, loc, RankedTensorType::get({}, indexEltTy), offset);

    minBounds.push_back(offset);
    if (computeMask) {
      Value shardSizeMinus1 =
          createScalarIntConstant(loc, indexEltTy, shardSize - 1, rewriter);
      maxBounds.push_back(stablehlo::AddOp::create(
          rewriter, loc, RankedTensorType::get({}, indexEltTy), offset,
          shardSizeMinus1));
    }
  }

  return {minBounds, maxBounds};
}

// Creates a global clamp to [0, global_dim_size - 1] for all indexed dims.
Value clampGatherIndices(Location loc, Value indices,
                         RankedTensorType globalOperandType,
                         ArrayRef<int64_t> startIndexMap, int64_t ivd,
                         ConversionPatternRewriter& rewriter) {
  auto indicesType = cast<RankedTensorType>(indices.getType());
  Type indexEltTy = indicesType.getElementType();

  auto buildIndicesLikeTensor = [&](ArrayRef<int64_t> values) -> Value {
    unsigned bitWidth = indexEltTy.getIntOrFloatBitWidth();
    auto apValues = llvm::map_to_vector(
        values, [&](int64_t v) { return APInt(bitWidth, v); });
    if (ivd < indicesType.getRank() && values.size() > 1) {
      auto attr = DenseIntElementsAttr::get(
          RankedTensorType::get(values.size(), indexEltTy), apValues);
      Value valuesConst = stablehlo::ConstantOp::create(rewriter, loc, attr);
      return stablehlo::BroadcastInDimOp::create(
          rewriter, loc, indicesType, valuesConst,
          rewriter.getDenseI64ArrayAttr({ivd}));
    }
    return stablehlo::ConstantOp::create(
        rewriter, loc, DenseIntElementsAttr::get(indicesType, apValues[0]));
  };

  SmallVector<int64_t> globalMaxValues =
      llvm::map_to_vector(startIndexMap, [&](int64_t indexedDim) {
        return globalOperandType.getDimSize(indexedDim) - 1;
      });

  return stablehlo::ClampOp::create(
      rewriter, loc, indicesType,
      createZeroConstant(loc, indicesType, rewriter), indices,
      buildIndicesLikeTensor(globalMaxValues));
}

// Computes the local indices and mask for a scatter or gather op with trivial
// slice dimensions.
//
// If there is any trivial slice dimension are in start_index_map, we need to
// adjust the start_indices to be local and compute a mask based on whether the
// original indices are in the local shard.
//
// If there is any trivial slice dimension is not in start_index_map, we need to
// compute a mask based on whether the global offset of the shard is 0.
template <typename DimNumbersOp>
std::pair<Value, Value> computeLocalIndicesAndMask(
    Location loc, Value indices, MeshAttr mesh,
    TensorShardingAttr operandSharding, RankedTensorType globalOperandType,
    RankedTensorType localOperandType, DimNumbersOp dimNumbers,
    ArrayRef<int64_t> trivialSliceDims, const ConversionState& conversionState,
    ConversionPatternRewriter& rewriter, bool computeMask = true,
    bool indicesAreSorted = false) {
  int64_t ivd = dimNumbers.getIndexVectorDim();
  ArrayRef<int64_t> startIndexMap;
  if constexpr (std::is_same_v<DimNumbersOp,
                               stablehlo::ScatterDimensionNumbersAttr>) {
    startIndexMap = dimNumbers.getScatterDimsToOperandDims();
  } else {
    startIndexMap = dimNumbers.getStartIndexMap();
  }
  auto indicesType = cast<RankedTensorType>(indices.getType());
  Type indexEltTy = indicesType.getElementType();
  Value adjustedIndices = indices;
  Value mask = nullptr;

  bool needIndicesBasedPred = llvm::any_of(trivialSliceDims, [&](int64_t d) {
    return llvm::is_contained(startIndexMap, d);
  });
  if (needIndicesBasedPred) {
    // Widen narrow indices so bounds and shard offset shifts cannot wrap, and
    // cap same width unsigned indices before signed conversion so high bit
    // values do not reinterpret as negative.
    int64_t maxDim = 0;
    for (int64_t dim : startIndexMap) {
      maxDim = std::max(maxDim, globalOperandType.getDimSize(dim));
    }
    unsigned bitWidth = indexEltTy.getIntOrFloatBitWidth();
    bool wasUnsigned = indexEltTy.isUnsignedInteger();
    bool useI32 = maxDim <= INT32_MAX && bitWidth <= 32;
    Type computeType = useI32 ? rewriter.getI32Type() : rewriter.getI64Type();
    if (wasUnsigned && bitWidth == (useI32 ? 32 : 64)) {
      APInt maxSigned = APInt::getSignedMaxValue(bitWidth);
      Value cap = stablehlo::ConstantOp::create(
          rewriter, loc, DenseIntElementsAttr::get(indicesType, maxSigned));
      indices = stablehlo::MinOp::create(rewriter, loc, indices, cap);
    }
    if (computeType != indexEltTy) {
      indexEltTy = computeType;
      indicesType = RankedTensorType::get(indicesType.getShape(), computeType);
      indices =
          stablehlo::ConvertOp::create(rewriter, loc, indicesType, indices);
    }
    Value baseIndices;
    if constexpr (std::is_same_v<DimNumbersOp,
                                 stablehlo::ScatterDimensionNumbersAttr>) {
      // Clamp negative OOB indices to -1 on 1D sorted scatters so subtracting
      // indicesMin cannot underflow signed computeType and break
      // indices_are_sorted.
      if (indicesAreSorted && !wasUnsigned && startIndexMap.size() == 1) {
        APInt negOneVal = APInt::getAllOnes(useI32 ? 32 : 64);
        Value negOne = stablehlo::ConstantOp::create(
            rewriter, loc, DenseIntElementsAttr::get(indicesType, negOneVal));
        baseIndices = stablehlo::MaxOp::create(rewriter, loc, indices, negOne);
      } else {
        baseIndices = indices;
      }
    } else {
      // Use globally clamped indices for gather semantics.
      baseIndices = clampGatherIndices(loc, indices, globalOperandType,
                                       startIndexMap, ivd, rewriter);
    }
    auto [minBounds, maxBounds] = getTrivialSliceDimBounds(
        loc, mesh, operandSharding, globalOperandType, localOperandType,
        startIndexMap, trivialSliceDims, indexEltTy, conversionState,
        computeMask, rewriter);

    // Builds bounds tensors matching the indices tensor type.
    auto buildBoundsTensor = [&](ArrayRef<Value> bounds) -> Value {
      if (ivd >= indicesType.getRank() || indicesType.getDimSize(ivd) == 1) {
        // Scalar or single-element vector: uses the direct broadcast.
        return stablehlo::BroadcastInDimOp::create(
            rewriter, loc, indicesType, bounds[0],
            rewriter.getDenseI64ArrayAttr({}));
      }

      // Multi-element bound values, reshape, concatenate, then broadcast.
      SmallVector<Value> reshaped =
          llvm::map_to_vector(bounds, [&](Value b) -> Value {
            return stablehlo::ReshapeOp::create(
                       rewriter, loc, RankedTensorType::get({1}, indexEltTy), b)
                .getResult();
          });
      Value concat = stablehlo::ConcatenateOp::create(
          rewriter, loc,
          RankedTensorType::get({(int64_t)bounds.size()}, indexEltTy), reshaped,
          0);
      return stablehlo::BroadcastInDimOp::create(
          rewriter, loc, indicesType, concat,
          rewriter.getDenseI64ArrayAttr({ivd}));
    };

    Value indicesMin = buildBoundsTensor(minBounds);
    Value indicesMax = computeMask ? buildBoundsTensor(maxBounds) : nullptr;
    if (operandSharding && operandSharding.getMeshOrRef()) {
      TensorShardingAttr replicatedIndices =
          TensorShardingAttr::getFullyReplicated(
              indicesType.getContext(), indicesType.getRank(),
              operandSharding.getMeshOrRef(), /*isClosed=*/true);
      setSharding(indicesMin, replicatedIndices);
      if (indicesMax) {
        setSharding(indicesMax, replicatedIndices);
      }
    }

    adjustedIndices =
        stablehlo::SubtractOp::create(rewriter, loc, baseIndices, indicesMin);

    if (computeMask) {
      Value ge =
          stablehlo::CompareOp::create(rewriter, loc, baseIndices, indicesMin,
                                       stablehlo::ComparisonDirection::GE);
      Value le =
          stablehlo::CompareOp::create(rewriter, loc, baseIndices, indicesMax,
                                       stablehlo::ComparisonDirection::LE);
      mask = stablehlo::AndOp::create(rewriter, loc, ge, le);
    }
  }

  if (!computeMask) {
    return {adjustedIndices, nullptr};
  }

  bool needPartitionBasedPred = llvm::any_of(trivialSliceDims, [&](int64_t d) {
    return !llvm::is_contained(startIndexMap, d);
  });
  if (needPartitionBasedPred) {
    // For unindexed sharded dims, the shard is only valid if global offset 0 is
    // in-shard. This is equivalent to checking if the shard's global dimension
    // offset is 0.
    Value partitionMask = nullptr;

    for (int64_t dim : trivialSliceDims) {
      if (!llvm::is_contained(startIndexMap, dim)) {
        ArrayRef<AxisRefAttr> axes =
            operandSharding.getDimShardings()[dim].getAxes();
        int64_t shardSize = localOperandType.getDimSize(dim);
        Value offset = getDimensionOffset(loc, mesh, axes, shardSize,
                                          conversionState, rewriter);
        Value zero = createZeroConstant(loc, offset.getType(), rewriter);
        Value eqZero = stablehlo::CompareOp::create(
            rewriter, loc, offset, zero, stablehlo::ComparisonDirection::EQ);
        partitionMask =
            partitionMask
                ? stablehlo::AndOp::create(rewriter, loc, partitionMask, eqZero)
                : eqZero;
      }
    }
    if (mask) {
      // Broadcast scalar partitionMask to match the rank of indices-based mask.
      partitionMask = stablehlo::BroadcastInDimOp::create(
          rewriter, loc, mask.getType(), partitionMask,
          rewriter.getDenseI64ArrayAttr({}));
      mask = stablehlo::AndOp::create(rewriter, loc, mask, partitionMask);
    } else {
      mask = partitionMask;
    }
  }

  return {adjustedIndices, mask};
}

class StablehloGatherOpPattern
    : public OpConversionPattern<stablehlo::GatherOp> {
 public:
  StablehloGatherOpPattern(TypeConverter& converter, MLIRContext* ctx,
                           ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::GatherOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::GatherOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr operandSharding =
        converter->getSharding(op.getOperand());

    if (isFullyReplicated(operandSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    MeshAttr mesh = operandSharding.getMesh(converter->getSymbolTable());
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    // Identify trivial slice dimensions (sharded, non-batching, slice size 1).
    auto globalOperandType = op.getOperand().getType();
    stablehlo::GatherDimensionNumbersAttr dimNumbers = op.getDimensionNumbers();
    ArrayRef<int64_t> sliceSizes = op.getSliceSizes();
    SmallVector<int64_t> trivialSliceDims;
    SmallVector<AxisRefAttr> reductionAxes;
    for (int64_t i = 0; i < globalOperandType.getRank(); ++i) {
      auto axes = operandSharding.getDimShardings()[i].getAxes();
      if (!axes.empty() && getTotalAxesSize(axes, mesh) > 1 &&
          sliceSizes[i] == 1 &&
          !llvm::is_contained(dimNumbers.getOperandBatchingDims(), i)) {
        trivialSliceDims.push_back(i);
        reductionAxes.append(axes.begin(), axes.end());
      }
    }
    if (!reductionAxes.empty()) {
      sortAndMergeAxes(reductionAxes, mesh);
    }

    SmallVector<int64_t> localSliceSizes =
        computeLocalSliceSizes(op, operandSharding, mesh);
    SmallVector<StringRef> attrsToExclude = {"dimension_numbers", "slice_sizes",
                                             "indices_are_sorted"};
    Location loc = op.getLoc();
    if (trivialSliceDims.empty()) {
      // No trivial slice dimensions. We only need to adjust the slice sizes
      // for sharded dimensions and construct the local gather.
      Value result = stablehlo::GatherOp::create(
          rewriter, loc, converter->convertType(op.getResult()),
          adaptor.getOperand(), adaptor.getStartIndices(), dimNumbers,
          rewriter.getDenseI64ArrayAttr(localSliceSizes),
          op.getIndicesAreSorted());
      copyAttributes(op, result.getDefiningOp(), attrsToExclude);
      rewriter.replaceOp(op, result);
      conversionState.removeToConvertOp(op);
      return success();
    }

    // There are trivial slice dimensions. We need to adjust the start_indices,
    // and compute a mask.
    auto [adjustedIndices, mask] = computeLocalIndicesAndMask(
        loc, adaptor.getStartIndices(), mesh, operandSharding,
        globalOperandType,
        cast<RankedTensorType>(adaptor.getOperand().getType()), dimNumbers,
        trivialSliceDims, conversionState, rewriter);
    Value result = stablehlo::GatherOp::create(
        rewriter, loc, converter->convertType(op.getResult()),
        adaptor.getOperand(), adjustedIndices, dimNumbers,
        rewriter.getDenseI64ArrayAttr(localSliceSizes),
        op.getIndicesAreSorted());
    copyAttributes(op, result.getDefiningOp(), attrsToExclude);

    // Reduce the mask along the index_vector_dim.
    auto maskType = cast<RankedTensorType>(mask.getType());
    int64_t ivd = dimNumbers.getIndexVectorDim();
    if (maskType.getRank() > 0 && ivd < maskType.getRank()) {
      SmallVector<int64_t> reducedShape = llvm::to_vector(maskType.getShape());
      reducedShape.erase(reducedShape.begin() + ivd);

      auto reducedMaskType =
          RankedTensorType::get(reducedShape, rewriter.getI1Type());
      Value initValue = stablehlo::ConstantOp::create(
          rewriter, loc,
          DenseIntElementsAttr::get(
              RankedTensorType::get({}, rewriter.getI1Type()), true));
      auto reduceOp = stablehlo::ReduceOp::create(
          rewriter, loc, reducedMaskType, mask, initValue,
          rewriter.getDenseI64ArrayAttr({ivd}));
      stablehlo::buildReduceBody<stablehlo::AndOp>(
          rewriter.getI1Type(), reduceOp.getOperation()->getRegion(0),
          rewriter);

      mask = reduceOp.getResult(0);
      maskType = cast<RankedTensorType>(mask.getType());
    }

    // Broadcast the mask to the result shape. We need to determine the
    // broadcast dimensions based on the mask rank.
    RankedTensorType resultType = cast<RankedTensorType>(result.getType());
    DenseI64ArrayAttr bcastDims;
    if (maskType.getRank() == 0) {
      // The mask is a scalar.
      bcastDims = rewriter.getDenseI64ArrayAttr({});
    } else {
      // The mask has a shape containing all the batching dims.
      SmallVector<int64_t> gatherBatchDims;
      for (int64_t i = 0; i < resultType.getRank(); ++i) {
        if (!llvm::is_contained(dimNumbers.getOffsetDims(), i)) {
          gatherBatchDims.push_back(i);
        }
      }
      bcastDims = rewriter.getDenseI64ArrayAttr(gatherBatchDims);
    }
    Value bcastMask = stablehlo::BroadcastInDimOp::create(
        rewriter, loc,
        RankedTensorType::get(resultType.getShape(), rewriter.getI1Type()),
        mask, bcastDims);

    std::optional<ReductionOp> partialReductionOp = getPartialResultReductionOp(
        op, reductionAxes, "gather", mesh, converter);
    bool introducesPartialResult = partialReductionOp.has_value();
    ReductionOp reductionOp = partialReductionOp.value_or(ReductionOp::SUM);

    RankedTensorType origType = resultType;
    if (!introducesPartialResult) {
      resultType = getZeroMaskedSumType(origType, rewriter);
      result = bitcastToType(loc, result, resultType, rewriter);
    }

    // Fill the out-of-bounds positions with the reduction identity.
    Value identityVal =
        reductionOp == ReductionOp::SUM
            ? createZeroConstant(loc, resultType, rewriter)
            : stablehlo::ConstantOp::create(
                  rewriter, loc,
                  DenseElementsAttr::get(
                      resultType,
                      getReductionIdentityAttr(resultType.getElementType(),
                                               reductionOp, rewriter)));
    result = stablehlo::SelectOp::create(rewriter, loc, bcastMask, result,
                                         identityVal);

    if (!introducesPartialResult) {
      result =
          createAllReduceForUnreducedAxes(loc, result, reductionAxes, mesh,
                                          operandSharding.getMeshOrRef(),
                                          enableRGV3, conversionState, rewriter)
              .front();
      result = bitcastToType(loc, result, origType, rewriter);
    }

    rewriter.replaceOp(op, result);

    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

class StablehloIotaOpPattern : public OpConversionPattern<stablehlo::IotaOp> {
 public:
  StablehloIotaOpPattern(TypeConverter& converter, MLIRContext* ctx,
                         ConversionState& state)
      : OpConversionPattern<stablehlo::IotaOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::IotaOp op, OpAdaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr sharding = converter->getSharding(op->getResult(0));
    if (isFullyReplicated(sharding)) {
      conversionState.removeToConvertOp(op);
      return success();
    }

    MeshAttr mesh = sharding.getMesh(converter->getSymbolTable());
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }
    auto localType = cast<RankedTensorType>(converter->convertType(op));
    Location loc = op.getLoc();
    int64_t iotaDim = op.getIotaDimension();
    // Compute the local iota and shard offset sum in an exact integer type
    // before converting when indices exceed float significand precision or zero
    // is unrepresentable.
    int64_t dim = op.getType().getDimSize(iotaDim);
    std::optional<bool> useI64;
    Type elemTy = localType.getElementType();
    auto cTy = dyn_cast<ComplexType>(elemTy);
    if (auto fTy = dyn_cast<FloatType>(cTy ? cTy.getElementType() : elemTy);
        fTy && !sharding.getDimShardings()[iotaDim].getAxes().empty()) {
      const llvm::fltSemantics& sem = fTy.getFloatSemantics();
      if (!APFloat::semanticsHasZero(sem) ||
          dim > (1LL << std::min(62U, APFloat::semanticsPrecision(sem)))) {
        useI64 = requires64BitOffset(dim);
        localType = localType.clone(getIndexOrOffsetType(rewriter, *useI64));
      }
    }
    // Create the local iota.
    Value localIota =
        stablehlo::IotaOp::create(rewriter, loc, localType, iotaDim);
    if (sharding.getDimShardings()[iotaDim].getAxes().empty()) {
      rewriter.replaceOp(op, localIota);
      conversionState.removeToConvertOp(op);
      return success();
    }

    // Calculate and apply the global offset for this shard.
    int64_t shardSize = localType.getDimSize(iotaDim);
    Type convertedOffsetType =
        RankedTensorType::get({}, localType.getElementType());
    Value offset = getDimensionOffset(
        loc, mesh, sharding.getDimShardings()[iotaDim].getAxes(), shardSize,
        conversionState, rewriter, useI64);
    Value offsetConverted = stablehlo::ConvertOp::create(
        rewriter, loc, convertedOffsetType, offset);
    Value broadcastOffset = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, localType, offsetConverted,
        rewriter.getDenseI64ArrayAttr({}));
    Value sum =
        stablehlo::AddOp::create(rewriter, loc, localIota, broadcastOffset);
    rewriter.replaceOp(op, useI64.has_value() ? stablehlo::ConvertOp::create(
                                                    rewriter, loc, sum, elemTy)
                                              : sum);

    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

// Hashes a shard ordinal using the 64-bit MurmurHash3 finalizer (fmix64) to
// perturb per-shard PRNG initial state.
APInt hashShardOrdinal(int64_t ordinal, unsigned bitWidth) {
  constexpr int kMurmurShift = 33;
  constexpr uint64_t kMurmurMix1 = 0xff51afd7ed558ccdULL;
  constexpr uint64_t kMurmurMix2 = 0xc4ceb9fe1a85ec53ULL;
  constexpr uint64_t kLow32Mask = 0xFFFFFFFFULL;

  uint64_t h = static_cast<uint64_t>(ordinal);
  h ^= h >> kMurmurShift;
  h *= kMurmurMix1;
  h ^= h >> kMurmurShift;
  h *= kMurmurMix2;
  h ^= h >> kMurmurShift;
  uint64_t val =
      (bitWidth == 64) ? ((h & kLow32Mask) | (h << 32)) : (h & kLow32Mask);
  return APInt(bitWidth, val);
}

class StablehloRngBitGeneratorOpPattern
    : public OpConversionPattern<stablehlo::RngBitGeneratorOp> {
 public:
  StablehloRngBitGeneratorOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                    ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::RngBitGeneratorOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::RngBitGeneratorOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr dataSharding = converter->getSharding(op.getOutput());
    if (!dataSharding || isFullyReplicated(dataSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    MeshAttr mesh = dataSharding.getMesh(converter->getSymbolTable());
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    SmallVector<AxisRefAttr> dataAxes;
    for (DimensionShardingAttr dimSharding : dataSharding.getDimShardings()) {
      llvm::append_range(dataAxes, dimSharding.getAxes());
    }
    SDY_CHECK(!dataAxes.empty());

    Value initialState = adaptor.getInitialState();
    auto stateType = cast<RankedTensorType>(initialState.getType());
    Type stateElemTy = stateType.getElementType();
    SDY_CHECK(stateElemTy.isInteger(32) || stateElemTy.isInteger(64));

    int64_t numDevices = mesh.getTotalSize();

    // Compute per-device tile ordinal hash table.
    unsigned bitWidth = stateElemTy.getIntOrFloatBitWidth();
    SmallVector<APInt> hashTable = llvm::map_to_vector(
        llvm::seq<int64_t>(0, numDevices), [&](int64_t devId) {
          return hashShardOrdinal(getShardIndex(devId, mesh, dataAxes),
                                  bitWidth);
        });

    Location loc = op.getLoc();
    Value deviceId = getDeviceId(loc, conversionState, rewriter);
    Value scalarHash = lookupPerDeviceValue(
        loc,
        DenseIntElementsAttr::get(
            RankedTensorType::get({numDevices}, stateElemTy), hashTable),
        conversionState, rewriter, deviceId);
    Value broadcastHash = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, stateType, scalarHash,
        rewriter.getDenseI64ArrayAttr({}));
    Value adjustedState =
        stablehlo::AddOp::create(rewriter, loc, initialState, broadcastHash);

    auto localStateType =
        cast<RankedTensorType>(converter->convertType(op.getOutputState()));
    auto localDataType =
        cast<RankedTensorType>(converter->convertType(op.getOutput()));
    auto localRng = stablehlo::RngBitGeneratorOp::create(
        rewriter, loc, localStateType, localDataType, op.getRngAlgorithm(),
        adjustedState);

    Value finalState = localRng.getOutputState();
    if (!op.getOutputState().use_empty()) {
      TensorShardingAttr outStateSharding =
          converter->getSharding(op.getOutputState());
      SDY_CHECK(!outStateSharding || isFullyReplicated(outStateSharding));

      // Mask non-leader shards (where shard index across dataAxes != 0) to zero
      // and all-reduce across dataAxes so all partitions receive device 0's
      // updated output_state.
      Value maskedState = maskNonLeaderShardsToZero(
          loc, finalState, mesh, dataAxes, conversionState, rewriter, deviceId);

      finalState = createAllReduceForUnreducedAxes(
                       loc, ValueRange{maskedState}, dataAxes, mesh,
                       dataSharding.getMeshOrRef(), enableRGV3, conversionState,
                       rewriter)
                       .front();
    }

    rewriter.replaceOp(op, {finalState, localRng.getOutput()});
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

class StablehloPadOpPattern : public OpConversionPattern<stablehlo::PadOp> {
 public:
  StablehloPadOpPattern(TypeConverter& converter, MLIRContext* ctx,
                        ConversionState& state)
      : OpConversionPattern<stablehlo::PadOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::PadOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr inSharding = converter->getSharding(op.getOperand());
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    if (isFullyReplicated(inSharding) && isFullyReplicated(outSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    auto globalInputType = op.getOperand().getType();
    auto globalResultType = op.getType();
    int64_t rank = globalInputType.getRank();
    MeshAttr mesh =
        getCommonMesh({inSharding}, {outSharding}, converter->getSymbolTable());
    for (int64_t i = 0; i < rank; ++i) {
      if (failed(verifyMatchingDimAxes(op, i, getDimAxes(inSharding, i),
                                       getDimAxes(outSharding, i)))) {
        return failure();
      }
    }
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    int64_t numDevices = mesh.getTotalSize();
    ArrayRef<int64_t> edgePaddingLow = op.getEdgePaddingLow();
    ArrayRef<int64_t> interiorPaddingAttr = op.getInteriorPadding();
    // Calculate device-specific local offsets and check for uniformity.
    SmallVector<SmallVector<int64_t>> allOffsets(
        rank, SmallVector<int64_t>(numDevices));
    // Whether all devices have the same offset for a given dimension.
    BitVector isDimUniform(rank, true);
    for (int64_t i = 0; i < rank; ++i) {
      ArrayRef<AxisRefAttr> inAxes = getDimAxes(inSharding, i);
      int64_t pLow = edgePaddingLow[i];
      if (inAxes.empty()) {
        llvm::fill(allOffsets[i], pLow);
        continue;
      }

      int64_t pInt = interiorPaddingAttr[i];
      int64_t totalAxesSize = getTotalAxesSize(inAxes, mesh);
      // The input and output slice sizes per device.
      int64_t sIn = globalInputType.getDimSize(i) / totalAxesSize;
      int64_t sOut = globalResultType.getDimSize(i) / totalAxesSize;

      for (int64_t devId = 0; devId < numDevices; ++devId) {
        int64_t shardIndex = getShardIndex(devId, mesh, inAxes);
        // offset = (GlobalStartOfInputData) - (GlobalStartOfOutputShard)
        //        = shardIndex * sIn * (pInt + 1) + pLow - shardIndex * sOut
        allOffsets[i][devId] = shardIndex * (sIn * (pInt + 1) - sOut) + pLow;
        if (allOffsets[i][devId] != allOffsets[i][0]) {
          isDimUniform[i] = false;
        }
      }
    }

    Location loc = op.getLoc();
    auto localResultType =
        cast<RankedTensorType>(typeConverter->convertType(op.getResult()));
    auto localInput = adaptor.getOperand();
    auto localInputType = cast<RankedTensorType>(localInput.getType());
    // If ALL dimensions are uniform, use a stablehlo.pad.
    if (isDimUniform.all()) {
      SmallVector<int64_t> localLow, localHigh;
      localLow.reserve(rank);
      localHigh.reserve(rank);
      for (int64_t i = 0; i < rank; ++i) {
        int64_t lLow = allOffsets[i][0];
        localLow.push_back(lLow);
        int64_t sInLocal = localInputType.getDimSize(i);
        int64_t expandedInputSize =
            getDilatedDimSize(sInLocal, interiorPaddingAttr[i]);
        localHigh.push_back(localResultType.getDimSize(i) -
                            (expandedInputSize + lLow));
      }
      rewriter.replaceOp(
          op, stablehlo::PadOp::create(rewriter, loc, localResultType,
                                       localInput, adaptor.getPaddingValue(),
                                       localLow, localHigh, interiorPaddingAttr)
                  .getResult());
      conversionState.removeToConvertOp(op);
      return success();
    }

    // For non-uniform cases, we pad the input enough to cover all possible
    // shifts to produce a safePad, then slice the localResultType piece from
    // the safePad.
    SmallVector<int64_t> kLow, kHigh, safePadShape;
    kLow.reserve(rank);
    kHigh.reserve(rank);
    safePadShape.reserve(rank);
    for (int64_t i = 0; i < rank; ++i) {
      int64_t maxO = *llvm::max_element(allOffsets[i]);
      int64_t minO = *llvm::min_element(allOffsets[i]);
      int64_t sInLocal = localInputType.getDimSize(i);
      int64_t sInExpanded = getDilatedDimSize(sInLocal, interiorPaddingAttr[i]);

      // We pad the input on the left by maxO so that the slice start (maxO -
      // offset) is always >= 0.
      int64_t lowPad = std::max<int64_t>(0, maxO);
      kLow.push_back(lowPad);

      // We pad on the right so that the slice (size localResultSize) is always
      // in bounds.
      int64_t highPad = std::max<int64_t>(
          0, localResultType.getDimSize(i) - minO - sInExpanded);
      kHigh.push_back(highPad);
      safePadShape.push_back(lowPad + sInExpanded + highPad);
    }

    auto safePadType =
        RankedTensorType::get(safePadShape, localInputType.getElementType());
    Value safePad = stablehlo::PadOp::create(
        rewriter, loc, safePadType, localInput, adaptor.getPaddingValue(), kLow,
        kHigh, interiorPaddingAttr);

    Value partitionId = getDeviceId(loc, conversionState, rewriter);

    SmallVector<Value> sliceOffsets;
    sliceOffsets.reserve(rank);
    bool useI64 = false;
    for (int64_t i = 0; i < rank; ++i) {
      for (int64_t o : allOffsets[i]) {
        if (requires64BitOffset(kLow[i] - o)) {
          useI64 = true;
          break;
        }
      }
      if (useI64) break;
    }
    Type offsetElemTy = getIndexOrOffsetType(rewriter, useI64);

    for (int64_t i = 0; i < rank; ++i) {
      // The relative offset in the safePad is (kLow[i] - O_local(k)).
      SmallVector<int64_t> sliceTable = llvm::map_to_vector(
          allOffsets[i], [&](int64_t o) { return kLow[i] - o; });
      if (isDimUniform[i]) {
        sliceOffsets.push_back(createScalarIntConstant(
            loc, offsetElemTy, sliceTable[0], rewriter));
      } else {
        sliceOffsets.push_back(lookupPerDeviceValue(
            loc, create1DOffsetsAttr(rewriter, sliceTable, useI64),
            conversionState, rewriter, partitionId));
      }
    }

    // Extract the final local result from safePad.
    rewriter.replaceOp(op, stablehlo::DynamicSliceOp::create(
                               rewriter, loc, localResultType, safePad,
                               sliceOffsets, localResultType.getShape())
                               .getResult());
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

// Collects axes sharding implicit batch dims in updates.
SmallVector<AxisRefAttr> getScatterReductionAxes(
    stablehlo::ScatterOp op, TensorShardingAttr updatesSharding,
    TensorShardingAttr operandSharding, MeshAttr mesh) {
  SmallVector<AxisRefAttr> reductionAxes;
  if (isFullyReplicated(updatesSharding)) {
    return reductionAxes;
  }
  stablehlo::ScatterDimensionNumbersAttr dnums =
      op.getScatterDimensionNumbers();
  ArrayRef<int64_t> updateWinDims = dnums.getUpdateWindowDims();

  // Implicit/explicit batch dimensions in updates are those not in
  // update_window_dims.
  auto updateType = cast<RankedTensorType>(op.getUpdates().front().getType());
  for (int64_t i = 0; i < updateType.getRank(); ++i) {
    if (llvm::is_contained(updateWinDims, i)) {
      continue;
    }

    // Collective sharding axes on implicit batch dimensions.
    for (AxisRefAttr axis : updatesSharding.getDimShardings()[i].getAxes()) {
      // If this axis is also used to shard the operand, it is an explicit not
      // implicit batching dimension.
      bool shardedInOperand =
          !isFullyReplicated(operandSharding) &&
          llvm::any_of(operandSharding.getDimShardings(),
                       [&](DimensionShardingAttr dimSharding) {
                         return llvm::is_contained(dimSharding.getAxes(), axis);
                       });

      if (!shardedInOperand) {
        reductionAxes.push_back(axis);
      }
    }
  }

  sortAndMergeAxes(reductionAxes, mesh);
  return reductionAxes;
}

// Returns the scalar identity constant for `reductionOp` and `elementType`.
Value getScatterReductionIdentity(Location loc, Operation* reductionOp,
                                  Type elementType, OpBuilder& b) {
  auto scalarType = RankedTensorType::get({}, elementType);

  return llvm::TypeSwitch<Operation*, Value>(reductionOp)
      .Case([&](stablehlo::AddOp) -> Value {
        if (auto floatType = dyn_cast<FloatType>(elementType)) {
          const llvm::fltSemantics& sem = floatType.getFloatSemantics();
          if (!APFloat::semanticsHasZero(sem)) {
            return nullptr;
          }
          APFloat negZero = APFloat::getZero(
              sem, /*Negative=*/APFloat::semanticsHasSignedRepr(sem));
          return stablehlo::ConstantOp::create(
              b, loc, DenseElementsAttr::get(scalarType, negZero));
        }
        return createZeroConstant(loc, scalarType, b);
      })
      .Case([&](stablehlo::AndOp) {
        return stablehlo::ConstantOp::create(
            b, loc,
            DenseElementsAttr::get(scalarType,
                                   b.getIntegerAttr(elementType, 1)));
      })
      .Case([&](stablehlo::OrOp) {
        return createZeroConstant(loc, scalarType, b);
      })
      .Case([&](stablehlo::MulOp) {
        if (isa<FloatType>(elementType)) {
          return stablehlo::ConstantOp::create(
              b, loc,
              DenseElementsAttr::get(scalarType,
                                     b.getFloatAttr(elementType, 1.0)));
        }
        if (auto complexType = dyn_cast<ComplexType>(elementType)) {
          // Complex multiplicative identity is (1, 0).
          Type compType = complexType.getElementType();
          return stablehlo::ConstantOp::create(
              b, loc,
              DenseElementsAttr::get(
                  scalarType, b.getArrayAttr({b.getFloatAttr(compType, 1.0),
                                              b.getFloatAttr(compType, 0.0)})));
        }
        return stablehlo::ConstantOp::create(
            b, loc,
            DenseElementsAttr::get(scalarType,
                                   b.getIntegerAttr(elementType, 1)));
      })
      .Case([&](stablehlo::MaxOp) {
        Attribute minAttr;
        if (isa<FloatType, IntegerType>(elementType)) {
          Attribute id =
              getReductionIdentityAttr(elementType, ReductionOp::MAX, b);
          minAttr = id ? DenseElementsAttr::get(scalarType, id) : Attribute();
        }
        return minAttr ? stablehlo::ConstantOp::create(b, loc, minAttr)
                       : nullptr;
      })
      .Case([&](stablehlo::MinOp) {
        Attribute maxAttr;
        if (isa<FloatType, IntegerType>(elementType)) {
          Attribute id =
              getReductionIdentityAttr(elementType, ReductionOp::MIN, b);
          maxAttr = id ? DenseElementsAttr::get(scalarType, id) : Attribute();
        }
        return maxAttr ? stablehlo::ConstantOp::create(b, loc, maxAttr)
                       : nullptr;
      })
      .Default([](auto) { return nullptr; });
}

// Builds a 2-argument reduction body for a single variadic scatter result.
void buildScatterAllReduceBody(Operation* reductionOp, Type elementType,
                               Region& body, OpBuilder& builder) {
  llvm::TypeSwitch<Operation*>(reductionOp)
      .Case([&](stablehlo::AddOp) {
        stablehlo::buildReduceBody<stablehlo::AddOp>(elementType, body,
                                                     builder);
      })
      .Case([&](stablehlo::MulOp) {
        stablehlo::buildReduceBody<stablehlo::MulOp>(elementType, body,
                                                     builder);
      })
      .Case([&](stablehlo::MaxOp) {
        stablehlo::buildReduceBody<stablehlo::MaxOp>(elementType, body,
                                                     builder);
      })
      .Case([&](stablehlo::MinOp) {
        stablehlo::buildReduceBody<stablehlo::MinOp>(elementType, body,
                                                     builder);
      })
      .Case([&](stablehlo::AndOp) {
        stablehlo::buildReduceBody<stablehlo::AndOp>(elementType, body,
                                                     builder);
      })
      .Case([&](stablehlo::OrOp) {
        stablehlo::buildReduceBody<stablehlo::OrOp>(elementType, body, builder);
      })
      .Default([](auto) { llvm_unreachable("unsupported scatter reduction"); });
}

class StablehloScatterOpPattern
    : public OpConversionPattern<stablehlo::ScatterOp> {
 public:
  StablehloScatterOpPattern(TypeConverter& converter, MLIRContext* ctx,
                            ConversionState& state, bool enableRGV3)
      : OpConversionPattern<stablehlo::ScatterOp>(converter, ctx),
        conversionState(state),
        enableRGV3(enableRGV3) {}

  LogicalResult matchAndRewrite(
      stablehlo::ScatterOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    SmallVector<TensorShardingAttr> operandShardings = llvm::map_to_vector(
        op->getOperands(), [&](Value v) { return converter->getSharding(v); });
    SmallVector<TensorShardingAttr> resultShardings = llvm::map_to_vector(
        op->getResults(), [&](Value v) { return converter->getSharding(v); });
    if (areAllFullyReplicated(operandShardings) &&
        areAllFullyReplicated(resultShardings)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    Value input = op.getInputs().front();
    Value update = op.getUpdates().front();
    TensorShardingAttr inputSharding = converter->getSharding(input);
    TensorShardingAttr updateSharding = converter->getSharding(update);
    const SymbolTable& symbolTable = converter->getSymbolTable();
    Attribute meshOrRef =
        getCommonMeshOrRef(operandShardings, resultShardings, symbolTable);
    MeshAttr mesh =
        meshOrRef ? getMeshOrLookup(symbolTable, meshOrRef) : nullptr;
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    SmallVector<AxisRefAttr> reductionAxes =
        getScatterReductionAxes(op, updateSharding, inputSharding, mesh);
    if (reductionAxes.empty() && isFullyReplicated(inputSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    Location loc = op.getLoc();
    SmallVector<Value> localInputs = adaptor.getInputs();
    auto localInputType = cast<RankedTensorType>(localInputs.front().getType());
    Operation* reductionOp = nullptr;
    if (!reductionAxes.empty()) {
      reductionOp = getCommonSupportedReductionOp(op);
      if (!reductionOp) {
        return op.emitError("failed to get scatter reduction identity.");
      }
      SmallVector<Value> broadcastIdentities;
      broadcastIdentities.reserve(localInputs.size());
      for (Value localInput : localInputs) {
        auto type = cast<RankedTensorType>(localInput.getType());
        Value identity = getScatterReductionIdentity(
            loc, reductionOp, type.getElementType(), rewriter);
        if (!identity) {
          return op.emitError("failed to get scatter reduction identity.");
        }
        broadcastIdentities.push_back(stablehlo::BroadcastInDimOp::create(
            rewriter, loc, type, identity, rewriter.getDenseI64ArrayAttr({})));
      }
      localInputs =
          maskNonLeaderShards(loc, localInputs, mesh, reductionAxes,
                              conversionState, rewriter, broadcastIdentities);
    }

    auto globalInputType = cast<RankedTensorType>(input.getType());
    auto globalUpdateType = cast<RankedTensorType>(update.getType());
    auto dnums = op.getScatterDimensionNumbers();
    // Identify sharded trivial slice indexed dimensions in the input. Pass
    // through update window dimensions already shard updates alongside the
    // input, so their local window starts at local offset 0 without shifting
    // scatter_indices by the shard offset.
    SmallVector<int64_t> indexedInputDims;
    if (!isFullyReplicated(inputSharding)) {
      int64_t updateWinIdx = 0;
      for (int64_t i = 0; i < globalInputType.getRank(); ++i) {
        bool isInserted = llvm::is_contained(dnums.getInsertedWindowDims(), i);
        bool isBatching = llvm::is_contained(dnums.getInputBatchingDims(), i);
        bool isPassthroughWindowDim = false;
        if (!isInserted && !isBatching) {
          int64_t updateWinDim = dnums.getUpdateWindowDims()[updateWinIdx++];
          isPassthroughWindowDim =
              globalUpdateType.getDimSize(updateWinDim) ==
                  globalInputType.getDimSize(i) &&
              !isFullyReplicated(updateSharding) &&
              updateSharding.getDimShardings()[updateWinDim].getAxes() ==
                  inputSharding.getDimShardings()[i].getAxes();
        }
        if (!inputSharding.getDimShardings()[i].getAxes().empty()) {
          SDY_CHECK(getTotalAxesSize(
                        inputSharding.getDimShardings()[i].getAxes(), mesh) > 1)
              << "We should have removed trivial sharding in a previous pass.";
          if (!isPassthroughWindowDim &&
              llvm::is_contained(dnums.getScatterDimsToOperandDims(), i)) {
            indexedInputDims.push_back(i);
          } else if (isInserted) {
            // TODO(b/496605332): Support this case.
            return op.emitOpError() << "sharding operand dimension " << i
                                    << " that is not indexed but in inserted "
                                       "window dimension is not supported.";
          }
        }
      }
    }

    // If no indexed dims are sharded and there is no reduction axes, just
    // localize the types.
    if (indexedInputDims.empty() && reductionAxes.empty()) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    // Componentwise clamping breaks lexicographical order on multi-dim
    // scatters, so clear indices_are_sorted when sharding multi-dim scatters.
    bool indicesAreSorted =
        op.getIndicesAreSorted() &&
        (indexedInputDims.empty() ||
         dnums.getScatterDimsToOperandDims().size() == 1);
    // Adjust indices for sharded dimensions (Disjoint writes are parallel).
    Value adjustedIndices = adaptor.getScatterIndices();
    if (!isFullyReplicated(inputSharding)) {
      adjustedIndices =
          computeLocalIndicesAndMask(loc, adjustedIndices, mesh, inputSharding,
                                     globalInputType, localInputType, dnums,
                                     indexedInputDims, conversionState,
                                     rewriter, /*computeMask=*/false,
                                     indicesAreSorted)
              .first;
    }

    // Create the local scatter using adjusted indices and the original updates.
    auto localScatter = stablehlo::ScatterOp::create(
        rewriter, loc, converter->convertResultTypes(op.getResults()),
        localInputs, adjustedIndices, adaptor.getUpdates(), dnums,
        indicesAreSorted, op.getUniqueIndices());
    copyAttributes(
        op, localScatter, /*attributesToExclude=*/
        {"scatter_dimension_numbers", "indices_are_sorted", "unique_indices"});
    // Inline the original reduction region.
    rewriter.inlineRegionBefore(op.getUpdateComputation(),
                                localScatter.getUpdateComputation(),
                                localScatter.getUpdateComputation().end());

    SmallVector<Value> results(localScatter.getResults());
    if (!reductionAxes.empty() &&
        !doesOpIntroducePartialResult(op, reductionAxes, "scatter", mesh,
                                      converter)) {
      if (results.size() == 1) {
        results = llvm::to_vector(createAllReduceForUnreducedAxes(
            loc, results, localScatter.getUpdateComputation(), reductionAxes,
            mesh, meshOrRef, enableRGV3, conversionState, rewriter));
      } else {
        // stablehlo.all_reduce requires a 2-parameter reduction region; emit
        // one per variadic result matching its element type.
        Attribute replicaGroups = getReplicaGroups(
            reductionAxes, mesh, meshOrRef, enableRGV3, rewriter);
        for (Value& result : results) {
          auto channelHandle = stablehlo::ChannelHandleAttr::get(
              rewriter.getContext(), conversionState.getNextChannelId(),
              kCrossPartitionChannelHandleType);
          auto allReduce = stablehlo::AllReduceOp::create(
              rewriter, loc, TypeRange{result.getType()}, result, replicaGroups,
              channelHandle, /*use_global_device_ids=*/true);
          Type elementType =
              cast<RankedTensorType>(result.getType()).getElementType();
          buildScatterAllReduceBody(reductionOp, elementType,
                                    allReduce.getComputation(), rewriter);
          result = allReduce.getResult(0);
        }
      }
    }

    rewriter.replaceOp(op, results);
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
  bool enableRGV3;
};

// Implements:
//   all_gather (single-user) => slice [k*K : (k+1)*K]
// where the all_gather only gathers on the slicing dimension, turns that
// dimension into a replicated dimension, and K equals the all_gather
// local operand size on that dimension, with:
//   maskNonLeaderShardsToZero (select) => stablehlo.all_reduce (SUM)
//
// This is because the op chains effectively broadcast the local shard k from
// that shard to all shards.
class AllGatherAndSliceViaAllReducePattern
    : public OpConversionPattern<stablehlo::SliceOp> {
 public:
  AllGatherAndSliceViaAllReducePattern(TypeConverter& converter,
                                       MLIRContext* ctx, ConversionState& state)
      : OpConversionPattern<stablehlo::SliceOp>(converter, ctx, /*benefit=*/2),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::SliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr inSharding = converter->getSharding(op.getOperand());
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    auto localResultType =
        cast<RankedTensorType>(converter->convertType(op.getResult()));

    if (inSharding != outSharding &&
        !(isFullyReplicated(inSharding) && isFullyReplicated(outSharding))) {
      return failure();
    }
    auto sdyAllGather = op.getOperand().getDefiningOp<AllGatherOp>();
    auto shloAllGather =
        adaptor.getOperand().getDefiningOp<stablehlo::AllGatherOp>();
    // sdyAllGather->hasOneUse() is the primary guard; the shloAllGather use
    // check is a defensive guard during dialect conversion.
    if (!sdyAllGather || !shloAllGather || !sdyAllGather->hasOneUse() ||
        (!shloAllGather->use_empty() && !shloAllGather->hasOneUse())) {
      return failure();
    }
    int64_t numGatheringDims = llvm::count_if(
        sdyAllGather.getGatheringAxes(),
        [](AxisRefListAttr axesList) { return !axesList.empty(); });
    if (numGatheringDims != 1) {
      return failure();
    }
    Value agInput = shloAllGather.getOperand(0);
    auto agInputType = cast<RankedTensorType>(agInput.getType());
    int64_t gatherDim = shloAllGather.getAllGatherDim();
    Type elemTy = agInputType.getElementType();
    TensorShardingAttr agOutSharding = sdyAllGather.getOutSharding();
    MeshAttr mesh = agOutSharding.getMesh(converter->getSymbolTable());
    ArrayRef<AxisRefAttr> axes =
        sdyAllGather.getGatheringAxes()[gatherDim].getValue();
    if (!mesh || axes.empty() ||
        !agOutSharding.getDimSharding(gatherDim).emptyAxes() ||
        agInputType != localResultType ||
        (!isa<FloatType, IntegerType, ComplexType>(elemTy) ||
         elemTy.isInteger(1))) {
      return failure();
    }
    ArrayRef<int64_t> starts = op.getStartIndices();
    ArrayRef<int64_t> limits = op.getLimitIndices();
    ArrayRef<int64_t> strides = op.getStrides();
    ArrayRef<int64_t> globalInShape = op.getOperand().getType().getShape();
    int64_t shardSize = agInputType.getDimSize(gatherDim);
    if (shardSize <= 0 || starts[gatherDim] < 0 ||
        starts[gatherDim] % shardSize != 0 ||
        limits[gatherDim] - starts[gatherDim] != shardSize) {
      return failure();
    }
    for (int64_t d = 0; d < agInputType.getRank(); ++d) {
      if (strides[d] != 1) {
        return failure();
      }
      if (d != gatherDim && (starts[d] != 0 || limits[d] != globalInShape[d])) {
        return failure();
      }
    }

    Location loc = op.getLoc();
    RankedTensorType reduceType =
        getZeroMaskedSumType(localResultType, rewriter);
    Value reduceInput = bitcastToType(loc, agInput, reduceType, rewriter);
    Value masked = maskNonLeaderShardsToZero(
        loc, reduceInput, mesh, axes, conversionState, rewriter,
        /*deviceId=*/nullptr,
        /*leaderShardIndex=*/starts[gatherDim] / shardSize);
    auto allReduce = stablehlo::AllReduceOp::create(
        rewriter, loc, TypeRange{reduceType}, ValueRange{masked},
        shloAllGather.getReplicaGroupsAttr(),
        shloAllGather.getChannelHandleAttr(),
        shloAllGather.getUseGlobalDeviceIds());
    buildReduceComputation(allReduce, reduceType.getElementType(),
                           ReductionOp::SUM, rewriter);
    Value result =
        bitcastToType(loc, allReduce.getResult(0), localResultType, rewriter);
    rewriter.replaceOp(op, result);
    rewriter.eraseOp(shloAllGather);
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

class StablehloSliceOpPattern : public OpConversionPattern<stablehlo::SliceOp> {
 public:
  StablehloSliceOpPattern(TypeConverter& converter, MLIRContext* ctx,
                          ConversionState& state)
      : OpConversionPattern<stablehlo::SliceOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::SliceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    TensorShardingAttr inSharding = converter->getSharding(op.getOperand());
    TensorShardingAttr outSharding = converter->getSharding(op.getResult());
    auto localResultType =
        cast<RankedTensorType>(converter->convertType(op.getResult()));

    if (isFullyReplicated(inSharding) && isFullyReplicated(outSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    auto localInType = cast<RankedTensorType>(adaptor.getOperand().getType());
    int64_t rank = localInType.getRank();
    MeshAttr mesh =
        getCommonMesh({inSharding}, {outSharding}, converter->getSymbolTable());
    int64_t numDevices = mesh ? mesh.getTotalSize() : 1;

    SmallVector<int64_t> staticStarts(rank, 0);
    SmallVector<int64_t> staticLimits(rank, 0);
    SmallVector<int64_t> staticStrides(rank, 1);
    SmallVector<int64_t> dynSliceSizes =
        llvm::to_vector(localInType.getShape());
    SmallVector<SmallVector<int64_t>> dynSliceOffsetsPerDevice(
        rank, SmallVector<int64_t>(1, 0));
    bool needsDynamicSlice = false;

    for (int64_t i = 0; i < rank; ++i) {
      ArrayRef<AxisRefAttr> inAxes = getDimAxes(inSharding, i);
      if (failed(verifyMatchingDimAxes(op, i, inAxes,
                                       getDimAxes(outSharding, i)))) {
        return failure();
      }

      int64_t globalStart = op.getStartIndices()[i];
      int64_t globalLimit = op.getLimitIndices()[i];
      int64_t stride = op.getStrides()[i];
      if (!inAxes.empty() && !mesh) {
        return op.emitOpError("failed to resolve mesh");
      }
      int64_t shardCount = inAxes.empty() ? 1 : getTotalAxesSize(inAxes, mesh);
      if (shardCount <= 1) {
        // Unsharded or size-1 sharded dimension: use global indices directly.
        staticStarts[i] = globalStart;
        staticLimits[i] = globalLimit;
        staticStrides[i] = stride;
        continue;
      }

      int64_t sIn = localInType.getDimSize(i);
      int64_t sOut = localResultType.getDimSize(i);
      if (ShapedType::isDynamic(sIn) || ShapedType::isDynamic(sOut)) {
        return op.emitOpError()
               << "dimension " << i
               << " is sharded with dynamic size and cannot be sliced locally.";
      }
      if (sOut == 0) {
        staticStarts[i] = 0;
        staticLimits[i] = 0;
        staticStrides[i] = 1;
        dynSliceSizes[i] = 0;
        continue;
      }

      int64_t localFootprint = (sOut - 1) * stride + 1;
      int64_t delta = sOut * stride - sIn;
      // The smallest pre-padding output size that yields
      // sOut = ceil(origOut / shardCount) is (sOut - 1) * shardCount + 1. Its
      // last active output index is (sOut - 1) * shardCount, which falls on
      // shard minLastActiveShard. Shards past minLastActiveShard may contain
      // only padding when delta < 0.
      int64_t minLastActiveShard = ((sOut - 1) * shardCount) / sOut;
      if (globalStart < 0 || globalStart + localFootprint > sIn ||
          (delta < 0 && globalStart + minLastActiveShard * delta < 0)) {
        return op.emitOpError() << "dimension " << i
                                << " is sharded but the slice is not a full "
                                   "slice and requires device communication.";
      }

      if (delta == 0 || (sOut == 1 && globalStart + delta < 0)) {
        // Every active shard uses the same local start offset: either delta is
        // 0 (so sOut * stride == sIn and the local limit is sIn for sOut > 1),
        // or sOut == 1 and only shard 0 holds real output.
        staticStarts[i] = globalStart;
        staticLimits[i] = sOut == 1 ? globalStart + 1 : sIn;
        staticStrides[i] = sOut == 1 ? 1 : stride;
      } else {
        // Shards read different local offsets inside their own local shard.
        needsDynamicSlice = true;
        dynSliceSizes[i] = localFootprint;
        dynSliceOffsetsPerDevice[i].resize(numDevices);
        for (int64_t devId = 0; devId < numDevices; ++devId) {
          int64_t t = getShardIndex(devId, mesh, inAxes);
          int64_t localStart = globalStart + t * delta;
          dynSliceOffsetsPerDevice[i][devId] =
              std::clamp<int64_t>(localStart, 0, sIn - localFootprint);
        }
        staticStarts[i] = 0;
        staticLimits[i] = localFootprint;
        staticStrides[i] = sOut == 1 ? 1 : stride;
      }
    }

    if (needsDynamicSlice) {
      for (int64_t i = 0; i < rank; ++i) {
        if (!ShapedType::isDynamic(dynSliceSizes[i])) {
          continue;
        }
        int64_t outDim = localResultType.getDimSize(i);
        if (ShapedType::isDynamic(outDim)) {
          return op.emitOpError()
                 << "dimension " << i
                 << " has dynamic output size and cannot be sliced alongside a "
                    "non-uniform sharded dimension.";
        }
        if (outDim == 0) {
          dynSliceSizes[i] = 0;
          dynSliceOffsetsPerDevice[i] = {0};
          staticStarts[i] = 0;
          staticLimits[i] = 0;
          staticStrides[i] = 1;
        } else {
          int64_t footprint = (outDim - 1) * staticStrides[i] + 1;
          dynSliceSizes[i] = footprint;
          dynSliceOffsetsPerDevice[i] = {staticStarts[i]};
          staticStarts[i] = 0;
          staticLimits[i] = footprint;
          staticStrides[i] = outDim == 1 ? 1 : staticStrides[i];
        }
      }
    }

    Value result = adaptor.getOperand();
    if (needsDynamicSlice) {
      Value deviceId;
      SmallVector<Value> offsets =
          buildPerDeviceSliceOffsets(op.getLoc(), dynSliceOffsetsPerDevice,
                                     conversionState, rewriter, deviceId);
      auto dynResultType = RankedTensorType::get(
          dynSliceSizes, localResultType.getElementType());
      result = stablehlo::DynamicSliceOp::create(
          rewriter, op.getLoc(), dynResultType, result, offsets, dynSliceSizes);
    }

    auto currentType = cast<RankedTensorType>(result.getType());
    bool needsStaticSlice = !needsDynamicSlice;
    for (int64_t i = 0; i < rank && !needsStaticSlice; ++i) {
      if (staticStarts[i] != 0 ||
          staticLimits[i] != currentType.getDimSize(i) ||
          staticStrides[i] != 1) {
        needsStaticSlice = true;
      }
    }
    if (needsStaticSlice) {
      result = stablehlo::SliceOp::create(rewriter, op.getLoc(),
                                          localResultType, result, staticStarts,
                                          staticLimits, staticStrides)
                   .getResult();
    }

    copyFrontendAttributes(op, result.getDefiningOp());
    rewriter.replaceOp(op, result);

    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

class StablehloReduceWindowOpPattern
    : public OpConversionPattern<stablehlo::ReduceWindowOp> {
 public:
  StablehloReduceWindowOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                 ConversionState& state)
      : OpConversionPattern<stablehlo::ReduceWindowOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::ReduceWindowOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    ValueRange origInputs = op.getInputs();
    ValueRange origResults = op.getResults();
    ValueRange adaptorInputs = adaptor.getInputs();
    ValueRange initValues = adaptor.getInitValues();

    auto localInType = cast<RankedTensorType>(adaptorInputs[0].getType());
    auto localOutType =
        cast<RankedTensorType>(converter->convertType(origResults[0]));
    int64_t rank = localInType.getRank();
    const SymbolTable& symbolTable = converter->getSymbolTable();
    TensorShardingAttr inSharding = converter->getSharding(origInputs[0]);
    TensorShardingAttr outSharding = converter->getSharding(origResults[0]);

    auto hasSameDimAxes = [rank, &symbolTable](TensorShardingAttr lhs,
                                               TensorShardingAttr rhs) {
      if (lhs == rhs) {
        return true;
      }
      if (isFullyReplicated(lhs) && isFullyReplicated(rhs)) {
        return true;
      }
      if (!lhs || !rhs ||
          lhs.getMesh(symbolTable) != rhs.getMesh(symbolTable) ||
          lhs.getRank() != rank || rhs.getRank() != rank) {
        return false;
      }
      for (int64_t d = 0; d < rank; ++d) {
        if (lhs.getDimShardings()[d].getAxes() !=
            rhs.getDimShardings()[d].getAxes()) {
          return false;
        }
      }
      return true;
    };

    for (auto [origIn, localIn] : llvm::zip_equal(origInputs, adaptorInputs)) {
      auto inTy = cast<RankedTensorType>(localIn.getType());
      if (inTy.getShape() != localInType.getShape() ||
          !hasSameDimAxes(converter->getSharding(origIn), inSharding)) {
        return rewriter.notifyMatchFailure(
            op,
            "variadic reduce_window inputs must have matching local shapes and "
            "sharding axes");
      }
    }

    SmallVector<RankedTensorType> finalResultTypes;
    finalResultTypes.reserve(origResults.size());
    for (Value origRes : origResults) {
      auto resTy = cast<RankedTensorType>(converter->convertType(origRes));
      if (resTy.getShape() != localOutType.getShape() ||
          !hasSameDimAxes(converter->getSharding(origRes), outSharding)) {
        return rewriter.notifyMatchFailure(
            op,
            "variadic reduce_window results must have matching local shapes "
            "and sharding axes");
      }
      finalResultTypes.push_back(resTy);
    }

    if (isFullyReplicated(inSharding) && isFullyReplicated(outSharding)) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }

    MeshAttr mesh;
    for (TensorShardingAttr sharding : {inSharding, outSharding}) {
      if (!sharding) {
        continue;
      }
      MeshAttr shardingMesh = sharding.getMesh(symbolTable);
      if (!shardingMesh) {
        return op.emitOpError("failed to resolve mesh");
      }
      if (mesh && mesh != shardingMesh) {
        return rewriter.notifyMatchFailure(
            op, "reduce_window input and output shardings must share a mesh");
      }
      mesh = shardingMesh;
    }
    if (!mesh) {
      return op.emitOpError("failed to resolve mesh");
    }

    for (int64_t dim = 0; dim < rank; ++dim) {
      ArrayRef<AxisRefAttr> inAxes = getDimAxes(inSharding, dim);
      ArrayRef<AxisRefAttr> outAxes = getDimAxes(outSharding, dim);
      if (getTotalAxesSize(inAxes, mesh) <= 1 &&
          getTotalAxesSize(outAxes, mesh) <= 1) {
        continue;
      }
      if (failed(verifyMatchingDimAxes(op, dim, inAxes, outAxes))) {
        return failure();
      }
    }

    SmallVector<int64_t> allDims = llvm::to_vector(llvm::seq<int64_t>(0, rank));
    FailureOr<LocalWindowLoweringPlan> plan = buildLocalWindowLoweringPlan(
        mesh, inSharding, outSharding, localInType, localOutType, allDims,
        allDims, op.getWindowDimensions(),
        op.getWindowStrides().value_or(ArrayRef<int64_t>()),
        op.getBaseDilations().value_or(ArrayRef<int64_t>()),
        op.getWindowDilations().value_or(ArrayRef<int64_t>()), op.getPadding());
    if (failed(plan)) {
      return rewriter.notifyMatchFailure(
          op, "dynamic shape not supported for sharded reduce_window");
    }
    if (!plan->updatedPadding && !plan->updatedBaseDilations && !plan->preOp &&
        plan->postOpOffsetsPerDim.empty()) {
      return localizeGenericOp(op, adaptor.getOperands(), converter,
                               conversionState, rewriter);
    }
    SmallVector<Type> preOpTargetElemTypes;
    if (plan->preOp) {
      size_t numInputs = origInputs.size();
      bool needsPad = plan->preOp->needsPad();
      Block& body = op.getBody().front();
      if (needsPad) {
        preOpTargetElemTypes.reserve(numInputs);
      }
      for (size_t idx = 0; idx < numInputs; ++idx) {
        auto initTy = dyn_cast<RankedTensorType>(initValues[idx].getType());
        if (!initTy || initTy.getRank() != 0) {
          return rewriter.notifyMatchFailure(
              op,
              "expected scalar init_values for reduce_window pre-op padding");
        }
        if (!needsPad) {
          continue;
        }
        Type inElemTy = cast<RankedTensorType>(adaptorInputs[idx].getType())
                            .getElementType();
        Type padElemTy = initTy.getElementType();
        if (inElemTy == padElemTy) {
          preOpTargetElemTypes.push_back(inElemTy);
          continue;
        }
        Type bodyElemTy =
            cast<RankedTensorType>(body.getArgument(numInputs + idx).getType())
                .getElementType();
        if (!canWidenElementTypeLosslessly(inElemTy, bodyElemTy) ||
            !canWidenElementTypeLosslessly(padElemTy, bodyElemTy)) {
          return rewriter.notifyMatchFailure(
              op,
              "mixed-precision reduce_window pre-op padding cannot widen input "
              "and init_value losslessly to reducer element type");
        }
        preOpTargetElemTypes.push_back(bodyElemTy);
      }
    }

    Location loc = op.getLoc();
    Value deviceId;
    SmallVector<Value> localInputs = llvm::to_vector(adaptorInputs);
    if (plan->preOp) {
      applyPreOpWindowPadAndSlice(loc, localInputs, initValues,
                                  preOpTargetElemTypes, *plan->preOp,
                                  conversionState, rewriter, deviceId);
    }
    SmallVector<Type> localOpResultTypes;
    localOpResultTypes.reserve(finalResultTypes.size());
    for (RankedTensorType finalTy : finalResultTypes) {
      localOpResultTypes.push_back(finalTy.clone(plan->localOpOutShape));
    }
    DenseI64ArrayAttr baseDilationsAttr =
        plan->updatedBaseDilations
            ? rewriter.getDenseI64ArrayAttr(plan->localBaseDilations)
            : op.getBaseDilationsAttr();
    DenseIntElementsAttr paddingAttr =
        plan->updatedPadding
            ? makeWindowPaddingAttr(rewriter, plan->localPadding)
            : op.getPaddingAttr();
    auto newRwOp = stablehlo::ReduceWindowOp::create(
        rewriter, loc, localOpResultTypes, localInputs, initValues,
        op.getWindowDimensionsAttr(), op.getWindowStridesAttr(),
        baseDilationsAttr, op.getWindowDilationsAttr(), paddingAttr);
    copyAttributes(op, newRwOp, /*attributesToExclude=*/
                   {"window_dimensions", "window_strides", "base_dilations",
                    "window_dilations", "padding"});
    rewriter.inlineRegionBefore(op.getBody(), newRwOp.getBody(),
                                newRwOp.getBody().end());

    SmallVector<Value> results(newRwOp.getResults().begin(),
                               newRwOp.getResults().end());
    if (!plan->postOpOffsetsPerDim.empty()) {
      applyPostOpWindowSlice(loc, results, finalResultTypes,
                             plan->postOpOffsetsPerDim, conversionState,
                             rewriter, deviceId);
    }
    rewriter.replaceOp(op, results);
    conversionState.removeToConvertOp(op);
    return success();
  }

 private:
  ConversionState& conversionState;
};

class StablehloSelectAndScatterOpPattern
    : public OpConversionPattern<stablehlo::SelectAndScatterOp> {
 public:
  StablehloSelectAndScatterOpPattern(TypeConverter& converter, MLIRContext* ctx,
                                     ConversionState& state)
      : OpConversionPattern<stablehlo::SelectAndScatterOp>(converter, ctx),
        conversionState(state) {}

  LogicalResult matchAndRewrite(
      stablehlo::SelectAndScatterOp op, OpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto* converter =
        static_cast<const GlobalToLocalTypeConverter*>(getTypeConverter());
    Value input = op.getOperand();
    TensorShardingAttr inSharding = converter->getSharding(input);
    if (inSharding && !isFullyReplicated(inSharding)) {
      MeshAttr mesh = inSharding.getMesh(converter->getSymbolTable());
      if (!mesh) {
        return op.emitOpError("failed to resolve mesh");
      }
      auto operandType = cast<RankedTensorType>(input.getType());
      std::optional<DenseIntElementsAttr> padding = op.getPadding();
      ArrayRef<int64_t> windowDimensions =
          op.getWindowDimensions().value_or(ArrayRef<int64_t>());
      ArrayRef<int64_t> windowStrides =
          op.getWindowStrides().value_or(ArrayRef<int64_t>());

      for (int64_t dim = 0; dim < operandType.getRank(); ++dim) {
        ArrayRef<AxisRefAttr> axes =
            inSharding.getDimShardings()[dim].getAxes();
        if (axes.empty()) continue;

        int64_t shardedSize = getTotalAxesSize(axes, mesh);
        if (shardedSize > 1) {
          auto [padLow, padHigh] = getWindowPadding(padding, dim);
          bool isPassthrough = padLow == 0 && padHigh == 0;

          if (isPassthrough) {
            isPassthrough =
                (windowStrides.empty() || windowStrides[dim] == 1 ||
                 (!windowDimensions.empty() &&
                  windowStrides[dim] >= windowDimensions[dim])) &&
                (windowDimensions.empty() || windowDimensions[dim] == 1 ||
                 (!windowStrides.empty() &&
                  windowStrides[dim] >= windowDimensions[dim]));
          }

          SDY_CHECK(isPassthrough)
              << "In op " << op->getName().getStringRef().str() << " dimension "
              << dim << " is sharded but is not a pass-through dimension.";
        }
      }
    }

    return localizeGenericOp(op, adaptor.getOperands(), converter,
                             conversionState, rewriter);
  }

 private:
  ConversionState& conversionState;
};

void recordMainFuncShardingsOnModule(ModuleOp module, func::FuncOp mainFunc,
                                     const SymbolTable& symbolTable) {
  MLIRContext* ctx = module.getContext();
  MeshOp globalMeshOp = getGlobalMeshOp(module);
  MeshAttr defaultMesh =
      globalMeshOp ? globalMeshOp.getMesh() : MeshAttr::get(ctx, /*axes=*/{});

  SmallVector<TensorShardingAttr> paramShardings;
  paramShardings.reserve(mainFunc.getNumArguments());
  for (Value arg : mainFunc.getArguments()) {
    paramShardings.push_back(
        getOrCreateSharding(arg, defaultMesh, /*closedIfMissing=*/true));
  }

  SmallVector<TensorShardingAttr> outputShardings;
  outputShardings.reserve(mainFunc.getNumResults());
  for (auto [j, operand] :
       llvm::enumerate(getBodyTerminatorOperands(mainFunc))) {
    TensorShardingAttr sharding = getFuncResultSharding(mainFunc, j);
    if (!sharding) {
      sharding =
          getOrCreateSharding(operand, defaultMesh, /*closedIfMissing=*/true);
    }
    // The token result of stablhlo.send preserses its SingleDevice sharding
    // for the XLA compilation pipeline, but expects fully replicated sharding
    // in the Shardy module meta data.
    if (isa<stablehlo::TokenType>(operand.getType()) &&
        isSingleDeviceSharding(sharding, symbolTable)) {
      sharding = TensorShardingAttr::getFullyReplicated(
          ctx, /*rank=*/0, defaultMesh, /*isClosed=*/true);
    }
    outputShardings.push_back(sharding);
  }

  // Inline MeshAttr into sdy.parameters_shardings and sdy.output_shardings
  // because inline-meshes and drop-sharding-and-mesh currently do not
  // inspect attributes attached to ModuleOp.
  module->setAttr(kParametersShardingsAttr,
                  inlineMesh(symbolTable, TensorShardingPerValueAttr::get(
                                              ctx, paramShardings)));
  module->setAttr(kOutputShardingsAttr,
                  inlineMesh(symbolTable, TensorShardingPerValueAttr::get(
                                              ctx, outputShardings)));
}

// Collects enclosing manual axes for CollectivePermuteOps before conversion
// inlines and erases ManualComputationOps, propagating across function calls.
// Only functions that directly or transitively contain a CollectivePermuteOp
// are tracked so shared helpers without CollectivePermuteOps are unaffected.
LogicalResult recordManualAxes(ModuleOp module, const SymbolTable& symbolTable,
                               ConversionState& conversionState) {
  llvm::DenseSet<Operation*> funcsReachingCollectivePermute;
  llvm::DenseMap<Operation*, SmallVector<Operation*>> calleeToCallers;
  SmallVector<Operation*> reachWorklist;
  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    funcOp.walk([&](Operation* op) {
      if (isa<CollectivePermuteOp>(op)) {
        if (funcsReachingCollectivePermute.insert(funcOp).second) {
          reachWorklist.push_back(funcOp);
        }
      } else if (auto call = dyn_cast<func::CallOp>(op)) {
        if (func::FuncOp callee =
                symbolTable.lookup<func::FuncOp>(call.getCallee())) {
          calleeToCallers[callee].push_back(funcOp);
        }
      }
    });
  }
  while (!reachWorklist.empty()) {
    Operation* callee = reachWorklist.pop_back_val();
    if (auto it = calleeToCallers.find(callee); it != calleeToCallers.end()) {
      for (Operation* caller : it->second) {
        if (funcsReachingCollectivePermute.insert(caller).second) {
          reachWorklist.push_back(caller);
        }
      }
    }
  }
  if (funcsReachingCollectivePermute.empty()) {
    return success();
  }

  llvm::DenseMap<Operation*, SmallVector<AxisRefAttr>> funcToManualAxes;
  SmallVector<func::FuncOp> worklist;
  auto drainWorklist = [&]() -> LogicalResult {
    for (size_t i = 0; i < worklist.size(); ++i) {
      func::FuncOp funcOp = worklist[i];
      const SmallVector<AxisRefAttr> funcAxes = funcToManualAxes[funcOp];
      bool hasConflict = false;
      funcOp.walk([&](Operation* op) {
        auto call = dyn_cast<func::CallOp>(op);
        func::FuncOp callee;
        if (call) {
          callee = symbolTable.lookup<func::FuncOp>(call.getCallee());
          if (!callee || !funcsReachingCollectivePermute.contains(callee)) {
            return WalkResult::advance();
          }
        } else if (!isa<CollectivePermuteOp>(op)) {
          return WalkResult::advance();
        }
        SmallVector<AxisRefAttr> axes = funcAxes;
        for (auto m = op->getParentOfType<ManualComputationOp>(); m;
             m = m->getParentOfType<ManualComputationOp>()) {
          llvm::append_range(axes, m.getManualAxes());
        }
        if (call) {
          llvm::sort(axes);
          if (auto it = funcToManualAxes.find(callee);
              it == funcToManualAxes.end()) {
            funcToManualAxes.try_emplace(callee, std::move(axes));
            worklist.push_back(callee);
          } else if (it->second != axes) {
            call.emitOpError() << "calls @" << call.getCallee()
                               << " with conflicting enclosing manual axes";
            hasConflict = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        }
        if (!axes.empty()) {
          conversionState.opToManualAxes[op] = std::move(axes);
        }
        return WalkResult::advance();
      });
      if (hasConflict) {
        return failure();
      }
    }
    worklist.clear();
    return success();
  };

  // Seed from entry functions (no callers in module) first so call cycles
  // entered from an outer manual_computation inherit its axes.
  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    if (funcsReachingCollectivePermute.contains(funcOp) &&
        !calleeToCallers.contains(funcOp)) {
      funcToManualAxes.try_emplace(funcOp);
      worklist.push_back(funcOp);
    }
  }
  if (failed(drainWorklist())) {
    return failure();
  }
  // Handle any remaining unvisited functions (e.g., unreachable call cycles).
  for (func::FuncOp funcOp : module.getOps<func::FuncOp>()) {
    if (funcsReachingCollectivePermute.contains(funcOp) &&
        !funcToManualAxes.contains(funcOp)) {
      funcToManualAxes.try_emplace(funcOp);
      worklist.push_back(funcOp);
      if (failed(drainWorklist())) {
        return failure();
      }
    }
  }
  return success();
}

// This pass converts a Shardy module with consistent sharding notations and
// global tensor types to a module with local tensor types.
//
// The conversion is based on TensorShardingAttr which is not part of a type
// representation. For example, in order to convert the type of a value into a
// local type, we use getSharding(value) to retreat the TensorShardingAttr from
// its defining op or its owning op (for block arguments). The problem of not
// having TensorShardingAttr as part of the type is that we can't just look at
// the type and its associated TensorShardingAttr to tell whether the type for
// a given value has already been converted and become "legal". To resolve this,
// we keep track of the converted ops in the state of the converter and consider
// only ops in the set as legal.
//
// When a FuncOp is converted, the function body is unlinked by the conversion
// framework. After that, when an op of the function body is converted, we can
// no longer use getSharding() to retrieve the sharding attribute for a function
// argument. To resolve this, we collect a map from function arguments to
// sharding attributes before we start to convert any ops.
//
struct ConvertGlobalToLocalPass
    : public impl::ConvertGlobalToLocalPassBase<ConvertGlobalToLocalPass> {
  using ConvertGlobalToLocalPassBase::ConvertGlobalToLocalPassBase;

 protected:
  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (replicaCount > 1 && partitionCount > 1) {
      module.emitError(
          "Shardy partitioner convert_global_to_local does not support "
          "both replica_count > 1 and partition_count > 1 yet.");
      return signalPassFailure();
    }
    SymbolTable symbolTable(module);
    GlobalToLocalTypeConverter typeConverter(symbolTable);

    auto mainFunc = module.lookupSymbol<func::FuncOp>(kMainFuncName);
    if (mainFunc) {
      recordMainFuncShardingsOnModule(module, mainFunc, symbolTable);
    }

    module.walk<WalkOrder::PreOrder>([&](Operation* op) {
      if (auto funcOp = dyn_cast<func::FuncOp>(op)) {
        typeConverter.populateArgShardings(funcOp);
      } else if (auto dataFlowOp = dyn_cast<ShardableDataFlowOpInterface>(op)) {
        typeConverter.populateArgShardings(dataFlowOp);
      }
      if (auto whileOp = dyn_cast<stablehlo::WhileOp>(op)) {
        typeConverter.populateArgShardings(whileOp);
      }
    });

    propagateManualComputationLocations(module);

    ConversionState conversionState;
    conversionState.replicaCount = replicaCount;
    conversionState.partitionCount = partitionCount;
    // Walk the module and collect the set of ops that need to be converted.
    // We use the set to determine whether a given op is legal or not during
    // conversion.
    module.walk([&](Operation* op) {
      if (isa<MeshOp, ModuleOp>(op)) {
        // Ops that are always legal do not need to be converted.
        return;
      }
      conversionState.addToConvertOp(op);
    });
    conversionState.nextChannelId = getNextChannelId(module);

    if (failed(recordManualAxes(module, symbolTable, conversionState))) {
      return signalPassFailure();
    }

    RewritePatternSet patterns(&getContext());
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    patterns.add<AllGatherAndSliceViaAllReducePattern, AllSliceOpPattern,
                 CollectivePermuteOpPattern, ConstantOpPattern,
                 FuncOpSignaturePattern, GenericOpPattern,
                 ManualComputationOpPattern, PartitioningOpInterfacePattern,
                 ReshardOpPattern, StablehloConcatenateOpPattern,
                 StablehloDynamicSliceOpPattern,
                 StablehloDynamicUpdateSliceOpPattern, StablehloIotaOpPattern,
                 StablehloPadOpPattern, StablehloReduceWindowOpPattern,
                 StablehloSelectAndScatterOpPattern, StablehloSliceOpPattern>(
        typeConverter, &getContext(), conversionState);
    patterns.add<AllReduceOpPattern, AllToAllOpPattern,
                 StablehloConvolutionOpPattern, StablehloDotGeneralOpPattern,
                 StablehloDotOpPattern, StablehloGatherOpPattern,
                 StablehloReduceOpPattern, StablehloRngBitGeneratorOpPattern,
                 StablehloScatterOpPattern>(typeConverter, &getContext(),
                                            conversionState, enableRGV3);
    patterns.add<AllGatherOpPattern>(typeConverter, &getContext(),
                                     conversionState, perDimAllGather,
                                     enableRGV3);
    patterns.add<ReduceScatterOpPattern>(
        typeConverter, &getContext(), conversionState,
        combineMultiDimensionReduceScatter, enableRGV3);

    ConversionTarget target(getContext());
    target.addDynamicallyLegalOp<func::FuncOp>(
        [&](func::FuncOp op) { return !conversionState.needConversion(op); });
    target.addDynamicallyLegalOp<func::ReturnOp>(
        [&](func::ReturnOp op) { return !conversionState.needConversion(op); });

    target.addDynamicallyLegalDialect<stablehlo::StablehloDialect>(
        [&](Operation* op) { return !conversionState.needConversion(op); });

    target.addDynamicallyLegalDialect<SdyDialect>(
        [&](Operation* op) { return !conversionState.needConversion(op); });
    // Enable type conversion for ops from unknown dialects.
    target.markUnknownOpDynamicallyLegal(
        [&](Operation* op) { return !conversionState.needConversion(op); });

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace sdy
}  // namespace mlir
