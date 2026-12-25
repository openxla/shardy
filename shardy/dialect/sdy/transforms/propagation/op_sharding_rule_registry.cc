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

#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Threading.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/util.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_builder.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

namespace {

bool isTranspose(stablehlo::Transpose transpose) {
  switch (transpose) {
    case stablehlo::Transpose::TRANSPOSE:
    case stablehlo::Transpose::ADJOINT:
      return true;
    case stablehlo::Transpose::NO_TRANSPOSE:
    case stablehlo::Transpose::TRANSPOSE_INVALID:
      return false;
  }
  llvm_unreachable("unknown stablehlo::Transpose");
}

// Returns a vector with `numInputs` copies of `inputDim`, followed by a single
// `indicesDim`, then `numInputs` copies of `updateDim`, which matches the order
// and quantity of scatter operands.
SmallVector<int64_t> createOperandDimsForScatter(int64_t numInputs,
                                                 int64_t inputDim,
                                                 int64_t indicesDim,
                                                 int64_t updateDim) {
  SmallVector<int64_t> operandDims;
  operandDims.reserve(2 * numInputs + 1);

  operandDims.insert(operandDims.end(), numInputs, inputDim);
  operandDims.push_back(indicesDim);
  operandDims.insert(operandDims.end(), numInputs, updateDim);
  return operandDims;
}

using GatherScatterAddFactorFn = std::function<void(
    int64_t inputDim, int64_t indicesDim, int64_t slicesDim, int64_t factorSize,
    FactorType factorType, bool isBlocked)>;

// Adds factors for either a gather or scatter op, as they have a similar
// structure.
void addGatherScatterFactors(mlir::Operation* op, RankedTensorType inputType,
                             RankedTensorType slicesType,
                             RankedTensorType startIndices,
                             int64_t indexVectorDim,
                             ArrayRef<int64_t> offsetDims,
                             ArrayRef<int64_t> collapsedSliceDims,
                             ArrayRef<int64_t> inputBatchingDims,
                             ArrayRef<int64_t> indicesBatchingDims,
                             GatherScatterAddFactorFn addFactorFn) {
  bool isScatter = isa<stablehlo::ScatterOp>(op);
  auto addUnblockedFactorFn =
      [addFactorFn](int64_t inputDim, int64_t indicesDim, int64_t slicesDim,
                    int64_t factorSize, FactorType factorType) {
        return addFactorFn(inputDim, indicesDim, slicesDim, factorSize,
                           factorType, /*isBlocked=*/false);
      };

  int64_t inputDim = 0;
  int64_t batchDimPos = 0;
  for (auto [slicesDim, slicesDimSize] :
       llvm::enumerate(slicesType.getShape())) {
    if (llvm::is_contained(offsetDims, slicesDim)) {
      // `slicesDim` is an offset dimension.
      // We look up the non-collapsed/batching input dimension that corresponds
      // to this slices offset dimension in the input.
      while (llvm::is_contained(collapsedSliceDims, inputDim) ||
             llvm::is_contained(inputBatchingDims, inputDim)) {
        ++inputDim;
      }
      assert(inputDim < inputType.getRank());
      int64_t inputDimSize = inputType.getDimSize(inputDim);

      // If this dimension is unsliced, we add a common factor for `inputDim`
      // and `slicesDim`. Otherwise, we add a unique factor for `inputDim` and
      // `slicesDim` respectively.
      if (inputDimSize == slicesDimSize) {
        addUnblockedFactorFn(inputDim, /*indicesDim=*/kNullDim, slicesDim,
                             inputDimSize, FactorType::kPassThrough);
      } else if (isScatter) {
        addUnblockedFactorFn(inputDim, /*indicesDim=*/kNullDim,
                             /*slicesDim=*/kNullDim, inputDimSize,
                             FactorType::kNeedReplication);
        addUnblockedFactorFn(/*inputDim=*/kNullDim, /*indicesDim=*/kNullDim,
                             slicesDim, slicesDimSize,
                             FactorType::kNeedReplication);
      } else if (slicesDimSize == 1) {
        // If this dimension is sharded on the operand, we need an all-reduce on
        // the result.
        addUnblockedFactorFn(inputDim, /*indicesDim=*/kNullDim,
                             /*slicesDim=*/kNullDim, inputDimSize,
                             FactorType::kReduction);
        addUnblockedFactorFn(/*inputDim=*/kNullDim, /*indicesDim=*/kNullDim,
                             slicesDim, slicesDimSize,
                             FactorType::kNeedReplication);
      } else {
        addFactorFn(inputDim, /*indicesDim=*/kNullDim, slicesDim, inputDimSize,
                    FactorType::kNeedReplication, /*isBlocked=*/true);
      }
      ++inputDim;
    } else {
      // `dim` is a batch dimension.
      // We must now look up which one it is in `indicesType`.
      auto indicesDim =
          batchDimPos < indexVectorDim ? batchDimPos : batchDimPos + 1;
      assert(indicesDim < startIndices.getRank());

      // If `indicesDim` is in `indicesBatchingDims`, This is an explicit batch
      // dimension across input, indices, and result. Otherwise, it is an
      // implicit batch dimension across input and result only.
      const auto* batchingDimIt = llvm::find(indicesBatchingDims, indicesDim);
      bool isExplicitBatchDim = batchingDimIt != indicesBatchingDims.end();
      int64_t inputBatchDim =
          isExplicitBatchDim
              ? inputBatchingDims[batchingDimIt - indicesBatchingDims.begin()]
              : kNullDim;
      // If the dimension exists only in the indices and slices, we need to add
      // all-reduce on the scatter results.
      FactorType factorType = FactorType::kPassThrough;
      if (isScatter && !isExplicitBatchDim) {
        factorType = getCommonSupportedReductionOp(
                         dyn_cast<stablehlo::ScatterOp>(op)) != nullptr
                         ? FactorType::kReduction
                         : FactorType::kNeedReplication;
      }
      addUnblockedFactorFn(inputBatchDim, indicesDim, slicesDim, slicesDimSize,
                           factorType);
      ++batchDimPos;
    }
  }

  // We add factors for all collapsed slice dimensions.
  for (int64_t collapsedSliceDim : collapsedSliceDims) {
    int64_t dimSize = inputType.getDimSize(collapsedSliceDim);
    FactorType type;
    if (isScatter) {
      type = FactorType::kPassThrough;
    } else {
      // For gather, if the dimension size is 1, we replicate it directly since
      // it is meaningless to shard a dimension of size 1. Otherwise, we can
      // shard this dimension, which triggers an all-reduce on the result.
      type =
          dimSize == 1 ? FactorType::kNeedReplication : FactorType::kReduction;
    }
    addUnblockedFactorFn(collapsedSliceDim, /*indicesDim=*/kNullDim,
                         /*slicesDim=*/kNullDim, dimSize, type);
  }

  // Add a factor for the index-vector-dim, if it's present.
  if (indexVectorDim < startIndices.getRank()) {
    addUnblockedFactorFn(kNullDim, /*indicesDim=*/indexVectorDim,
                         /*slicesDim=*/kNullDim,
                         startIndices.getDimSize(indexVectorDim),
                         FactorType::kNeedReplication);
  }
}

Value findOperandBeforeSlice(Value operand) {
  if (Operation* definingOp = operand.getDefiningOp<stablehlo::SliceOp>();
      definingOp) {
    return definingOp->getOperand(0);
  }
  return operand;
}

// The first (n - 2) dimensions are batch dimensions. The last 2 dimensions are
// decomposition dimensions, which need replication.
OpShardingRuleAttr buildCholeskyShardingRule(Operation* op,
                                             ArrayRef<int64_t> shape) {
  auto getFactorType = [n = static_cast<int64_t>(shape.size()) - 2](int64_t d) {
    return d < n ? FactorType::kPassThrough : FactorType::kNeedReplication;
  };
  return OpShardingRuleBuilder(op).addPointwise(shape, getFactorType).build();
}

// Returns the reduction dimension for an ApproxTopK custom call if it is a
// non-boolean integer in [0, rank). Reads from backend_config first and falls
// back to mhlo.backend_config when backend_config is absent, is not a
// dictionary, or does not contain reduction_dim.
std::optional<int64_t> getApproxTopKReductionDim(
    stablehlo::CustomCallOp customCall, int64_t rank) {
  auto backendConfig =
      dyn_cast_or_null<DictionaryAttr>(customCall.getBackendConfigAttr());
  if (!backendConfig || !backendConfig.contains("reduction_dim")) {
    backendConfig =
        customCall->getAttrOfType<DictionaryAttr>("mhlo.backend_config");
  }
  if (!backendConfig) {
    return std::nullopt;
  }
  auto dimAttr = backendConfig.getAs<IntegerAttr>("reduction_dim");
  if (!dimAttr || isa<BoolAttr>(dimAttr)) {
    return std::nullopt;
  }
  std::optional<int64_t> val = dimAttr.getValue().trySExtValue();
  if (!val || *val < 0 || *val >= rank) {
    return std::nullopt;
  }
  return *val;
}

// Infers the reduction dimension of an ApproxTopK custom call when
// reduction_dim is absent or invalid by returning the unique dimension whose
// input and output sizes differ.
std::optional<int64_t> inferUniqueMismatchedDim(ArrayRef<int64_t> inShape,
                                                ArrayRef<int64_t> outShape) {
  std::optional<int64_t> mismatchDim;
  for (auto [dim, dimSizes] :
       llvm::enumerate(llvm::zip_equal(inShape, outShape))) {
    auto [inDimSize, outDimSize] = dimSizes;
    if (inDimSize == outDimSize) {
      continue;
    }
    if (mismatchDim.has_value()) {
      return std::nullopt;
    }
    mismatchDim = dim;
  }
  return mismatchDim;
}

}  // namespace

bool isWindowPassthroughDim(std::optional<DenseIntElementsAttr> operandPadding,
                            ArrayRef<int64_t> windowDimensions,
                            ArrayRef<int64_t> windowStrides, int64_t dim,
                            ArrayRef<int64_t> lhsDilations,
                            ArrayRef<int64_t> rhsDilations) {
  auto [padLow, padHigh] = getWindowPadding(operandPadding, dim);
  if (padLow != 0 || padHigh != 0) {
    return false;
  }
  // strides, dilations, and window dimensions are 1.
  return (windowStrides.empty() || windowStrides[dim] == 1) &&
         (windowDimensions.empty() || windowDimensions[dim] == 1) &&
         (lhsDilations.empty() || lhsDilations[dim] == 1) &&
         (rhsDilations.empty() || rhsDilations[dim] == 1);
}

bool isBatchAsSpatialDim(stablehlo::ConvolutionOp conv, int64_t spatialDimIdx) {
  stablehlo::ConvDimensionNumbersAttr dimNums = conv.getDimensionNumbers();
  SDY_CHECK(spatialDimIdx >= 0 &&
            spatialDimIdx < dimNums.getInputSpatialDimensions().size() &&
            spatialDimIdx < dimNums.getKernelSpatialDimensions().size() &&
            spatialDimIdx < dimNums.getOutputSpatialDimensions().size());
  int64_t lhsDim = dimNums.getInputSpatialDimensions()[spatialDimIdx];
  int64_t rhsDim = dimNums.getKernelSpatialDimensions()[spatialDimIdx];
  int64_t outDim = dimNums.getOutputSpatialDimensions()[spatialDimIdx];
  int64_t lhsDimSize = conv.getLhs().getType().getDimSize(lhsDim);
  int64_t rhsDimSize = conv.getRhs().getType().getDimSize(rhsDim);
  int64_t outDimSize = conv.getType().getDimSize(outDim);
  if (lhsDimSize <= 1 || lhsDimSize != rhsDimSize || lhsDimSize != outDimSize) {
    return false;
  }
  auto [padLow, padHigh] = getWindowPadding(conv.getPadding(), spatialDimIdx);
  if (padLow != 0 || padHigh != 0) {
    return false;
  }
  ArrayRef<int64_t> windowStrides =
      conv.getWindowStrides().value_or(ArrayRef<int64_t>());
  int64_t stride = windowStrides.empty() ? 1 : windowStrides[spatialDimIdx];
  if (stride != lhsDimSize - 1) {
    return false;
  }
  ArrayRef<int64_t> lhsDilation =
      conv.getLhsDilation().value_or(ArrayRef<int64_t>());
  int64_t lhsDil = lhsDilation.empty() ? 1 : lhsDilation[spatialDimIdx];
  if (lhsDil != lhsDimSize) {
    return false;
  }
  ArrayRef<int64_t> rhsDilation =
      conv.getRhsDilation().value_or(ArrayRef<int64_t>());
  int64_t rhsDil = rhsDilation.empty() ? 1 : rhsDilation[spatialDimIdx];
  if (rhsDil != 1) {
    return false;
  }
  ArrayRef<bool> windowReversal =
      conv.getWindowReversal().value_or(ArrayRef<bool>());
  return windowReversal.empty() || !windowReversal[spatialDimIdx];
}

OpShardingRuleAttr getOrCreateShardingRule(Operation* op,
                                           bool conservativePropagation,
                                           bool setShardingRuleOnOp,
                                           bool shardyGeneratesDeviceCode) {
  if (auto shardingRule =
          op->getAttrOfType<OpShardingRuleAttr>(kShardingRuleAttr)) {
    return shardingRule;
  }
  OpShardingRuleAttr shardingRule = createOpShardingRule(
      op, conservativePropagation, shardyGeneratesDeviceCode);
  if (setShardingRuleOnOp && shardingRule) {
    op->setAttr(kShardingRuleAttr, shardingRule);
  }
  return shardingRule;
}

OpShardingRuleAttr createOpShardingRule(Operation* op,
                                        const bool conservativePropagation,
                                        const bool shardyGeneratesDeviceCode) {
  return TypeSwitch<Operation*, OpShardingRuleAttr>(op)
      .Case<ShardingConstraintOp, stablehlo::AbsOp, stablehlo::AddOp,
            stablehlo::AllReduceOp, stablehlo::AndOp, stablehlo::Atan2Op,
            stablehlo::CbrtOp, stablehlo::CeilOp, stablehlo::ClzOp,
            stablehlo::CollectiveBroadcastOp, stablehlo::CollectivePermuteOp,
            stablehlo::CompareOp, stablehlo::ComplexOp, stablehlo::ConvertOp,
            stablehlo::CosineOp, stablehlo::CrossReplicaSumOp, stablehlo::DivOp,
            stablehlo::Exp2Op, stablehlo::ExpOp, stablehlo::Expm1Op,
            stablehlo::FloorOp, stablehlo::FmaOp, stablehlo::ImagOp,
            stablehlo::IsFiniteOp, stablehlo::Log1pOp, stablehlo::Log2Op,
            stablehlo::LogOp, stablehlo::LogisticOp, stablehlo::MapOp,
            stablehlo::MaxOp, stablehlo::MinOp, stablehlo::MulOp,
            stablehlo::NegOp, stablehlo::NotOp, stablehlo::OrOp,
            stablehlo::PopulationCountOp, stablehlo::PowOp, stablehlo::RealOp,
            stablehlo::ReducePrecisionOp, stablehlo::RemOp,
            stablehlo::RoundNearestEvenOp, stablehlo::RoundOp,
            stablehlo::RsqrtOp, stablehlo::ShiftLeftOp,
            stablehlo::ShiftRightArithmeticOp, stablehlo::ShiftRightLogicalOp,
            stablehlo::SignOp, stablehlo::SineOp, stablehlo::SqrtOp,
            stablehlo::SubtractOp, stablehlo::TanOp, stablehlo::TanhOp,
            stablehlo::XorOp>([](Operation* pointwiseOp) {
        return OpShardingRuleBuilder::buildPointwise(pointwiseOp);
      })
      //===----------------------------------------------------------------===//
      // NOTE: Please keep the order of cases alphabetical.
      //===----------------------------------------------------------------===//
      .Case([](stablehlo::AllGatherOp allGather) {
        ArrayRef<int64_t> operandShape =
            getTensorShape(allGather.getOperand(0));
        return OpShardingRuleBuilder(allGather)
            .addPointwiseIf(
                operandShape,
                [&](int64_t dim) { return dim != allGather.getAllGatherDim(); })
            .addFactorSameForAllOperands(
                allGather.getAllGatherDim(),
                operandShape[allGather.getAllGatherDim()],
                FactorType::kNeedReplication)
            .addFactorSameForAllResults(allGather.getAllGatherDim(),
                                        getTensorShape(allGather.getResult(
                                            0))[allGather.getAllGatherDim()],
                                        FactorType::kNeedReplication)
            .build();
      })
      .Case([](stablehlo::AllToAllOp allToAll) {
        ArrayRef<int64_t> operandShape = getTensorShape(allToAll.getOperand(0));
        ArrayRef<int64_t> resultShape = getTensorShape(allToAll.getResult(0));
        auto builder = OpShardingRuleBuilder(allToAll)
                           .addPointwiseIf(
                               getTensorShape(allToAll.getOperand(0)),
                               [&](int64_t dim) {
                                 return (dim != allToAll.getSplitDimension()) &&
                                        (dim != allToAll.getConcatDimension());
                               })
                           .addFactorSameForAllOperands(
                               allToAll.getSplitDimension(),
                               operandShape[allToAll.getSplitDimension()],
                               FactorType::kNeedReplication)
                           .addFactorSameForAllResults(
                               allToAll.getSplitDimension(),
                               resultShape[allToAll.getSplitDimension()],
                               FactorType::kNeedReplication);
        if (allToAll.getSplitDimension() != allToAll.getConcatDimension()) {
          builder
              .addFactorSameForAllOperands(
                  allToAll.getConcatDimension(),
                  operandShape[allToAll.getConcatDimension()],
                  FactorType::kNeedReplication)
              .addFactorSameForAllResults(
                  allToAll.getConcatDimension(),
                  resultShape[allToAll.getConcatDimension()],
                  FactorType::kNeedReplication);
        }
        return builder.build();
      })
      .Case([](stablehlo::BitcastConvertOp bitcastConvert) {
        ArrayRef<int64_t> inShape = getTensorShape(bitcastConvert.getOperand());
        ArrayRef<int64_t> outShape = getTensorShape(bitcastConvert.getResult());
        // Can shard on any dimension other than the additional
        // innermost dimension of the shape with the smaller element
        // bitwidth.
        ArrayRef<int64_t> shape =
            inShape.size() < outShape.size() ? inShape : outShape;
        OpShardingRuleBuilder builder(bitcastConvert);
        builder.addPointwise(shape);
        if (inShape.size() < outShape.size()) {
          builder.addFactor(kNullDim, outShape.size() - 1, outShape.back(),
                            FactorType::kNeedReplication);
        } else if (inShape.size() > outShape.size()) {
          builder.addFactor(inShape.size() - 1, kNullDim, inShape.back(),
                            FactorType::kNeedReplication);
        }
        return builder.build();
      })
      .Case([](stablehlo::BatchNormInferenceOp batchNormInference) {
        OpShardingRuleBuilder builder(batchNormInference);
        uint64_t featureIndex = batchNormInference.getFeatureIndex();
        for (auto [dim, dimSize] : llvm::enumerate(
                 batchNormInference.getOperand().getType().getShape())) {
          SmallVector<int64_t> opDims(
              batchNormInference.getNumOperands(),
              /*value=*/dim == featureIndex ? 0 : kNullDim);
          opDims[0] = dim;
          builder.addFactor(opDims, dim, dimSize);
        }
        return builder.build();
      })
      .Case([](stablehlo::BroadcastInDimOp broadcast) {
        OpShardingRuleBuilder builder(broadcast);

        RankedTensorType inType = broadcast.getOperand().getType();
        RankedTensorType outType = broadcast.getType();

        // We can shard any dimension of the output, and the dimension map
        // tells us how.
        SmallVector<int64_t> outDimToInDim(outType.getRank(), kNullDim);
        for (auto [inDim, outDim] :
             llvm::enumerate(broadcast.getBroadcastDimensions())) {
          outDimToInDim[outDim] = inDim;
        }

        for (auto [outDim, outDimSize] : llvm::enumerate(outType.getShape())) {
          int64_t inDim = outDimToInDim[outDim];
          if (inDim != kNullDim) {
            int64_t inDimSize = inType.getDimSize(inDim);
            if (inDimSize == 1 && outDimSize != 1) {
              // `inDim` is expanded in-place in `outDim`.
              builder.addFactor(inDim, kNullDim, 1,
                                FactorType::kNeedReplication);
              inDim = kNullDim;
            } else {
              // `inDim` and `outDim` are identical, thus they should be
              // sharded in the same way.
              assert(outDimSize == inDimSize);
            }
          }
          // Otherwise, `inDim == kNullDim`, which means `outDim` is
          // broadcasted.

          builder.addFactor(inDim, outDim, outDimSize);
        }
        return builder.build();
      })
      .Case([](stablehlo::CholeskyOp cholesky) {
        return buildCholeskyShardingRule(cholesky, getTensorShape(cholesky));
      })
      .Case([](stablehlo::ClampOp clamp) {
        // The `min` and `max` operands may be scalars.
        return OpShardingRuleBuilder(clamp)
            .addPointwise(getTensorShape(clamp.getOperand()))
            .build();
      })
      .Case([conservativePropagation](stablehlo::ConcatenateOp concat) {
        // TODO(tomnatan): once strided-view is supported, consider adding
        // compound factors using GCD.

        std::function<bool(int64_t)> pred = [&](int64_t dim) {
          // If we are in conservative propagation, we do not add a factor
          // for the concat dimension.
          return !conservativePropagation || dim != concat.getDimension();
        };
        std::function<FactorType(int64_t)> getFactorType = [&](int64_t dim) {
          if (dim != concat.getDimension()) {
            return FactorType::kPassThrough;
          }

          // In the pattern concat(slice(l), slice(r)), it needs
          // permutation.
          if (llvm::all_of(concat->getOperands(), [](Value operand) {
                return operand.getDefiningOp<stablehlo::SliceOp>();
              })) {
            return FactorType::kPermutation;
          }
          // In the pattern concat(slice(x), x, slice(x)), it needs
          // permutation.
          Value sameOperand = findOperandBeforeSlice(concat->getOperand(0));
          if (llvm::all_of(concat->getOperands(),
                           [&](Value operand) {
                             return sameOperand ==
                                    findOperandBeforeSlice(operand);
                           }) &&
              llvm::any_of(concat->getOperands(), [&](Value operand) {
                return operand.getDefiningOp<stablehlo::SliceOp>() != nullptr;
              })) {
            return FactorType::kPermutation;
          }
          return FactorType::kNeedReplication;
        };
        return OpShardingRuleBuilder(concat)
            .addPointwiseIf(getTensorShape(concat.getResult()), pred,
                            getFactorType)
            .build();
      })
      .Case([conservativePropagation,
             shardyGeneratesDeviceCode](stablehlo::ConvolutionOp conv) {
        stablehlo::ConvDimensionNumbersAttr dimNums =
            conv.getDimensionNumbers();

        RankedTensorType lhsType = conv.getLhs().getType();
        RankedTensorType rhsType = conv.getRhs().getType();
        RankedTensorType outType = conv.getType();

        OpShardingRuleBuilder builder(
            conv,
            /*reserveNumFactors=*/outType.getRank() +
                dimNums.getInputSpatialDimensions().size() + 1);

        if (conv.getBatchGroupCount() > 1) {
          assert(conv.getFeatureGroupCount() == 1);
          // Add the number of batch groups factor.
          builder.addFactor({dimNums.getInputBatchDimension(),
                             dimNums.getKernelOutputFeatureDimension()},
                            dimNums.getOutputFeatureDimension(),
                            conv.getBatchGroupCount());
        }

        // Add the per-group batch size factor.
        int64_t outBatchSize =
            outType.getDimSize(dimNums.getOutputBatchDimension());
        if (conv.getBatchGroupCount() > 1 && outBatchSize == 1) {
          // Input batch is already mapped to the batch group count factor, so
          // output batch is a standalone size-1 factor that needs replication.
          builder.addFactor({kNullDim, kNullDim},
                            dimNums.getOutputBatchDimension(), outBatchSize,
                            FactorType::kNeedReplication);
        } else {
          builder.addFactor({dimNums.getInputBatchDimension(), kNullDim},
                            dimNums.getOutputBatchDimension(), outBatchSize);
        }

        // Spatial halo exchange materializes zero padding, which zeroless
        // floats like f8E8M0FNU cannot represent.
        auto hasZero = [](RankedTensorType t) {
          auto ft = dyn_cast<FloatType>(t.getElementType());
          return !ft || llvm::APFloat::semanticsHasZero(ft.getFloatSemantics());
        };
        bool hasZeroPad = hasZero(lhsType) && hasZero(rhsType);
        if (!conservativePropagation) {
          // Only add a factor for spatial dimensions if we are not in
          // conservative mode.
          SmallVector<int64_t> kernelSpatialDims = llvm::map_to_vector(
              dimNums.getKernelSpatialDimensions(),
              [&](int64_t rhsDim) { return rhsType.getDimSize(rhsDim); });
          ArrayRef<int64_t> windowStrides =
              conv.getWindowStrides().value_or(ArrayRef<int64_t>());
          ArrayRef<int64_t> lhsDilation =
              conv.getLhsDilation().value_or(ArrayRef<int64_t>());
          ArrayRef<int64_t> rhsDilation =
              conv.getRhsDilation().value_or(ArrayRef<int64_t>());
          for (auto [spatialDimIdx, dims] : llvm::enumerate(
                   llvm::zip_equal(dimNums.getInputSpatialDimensions(),
                                   dimNums.getKernelSpatialDimensions(),
                                   dimNums.getOutputSpatialDimensions()))) {
            auto [lhsDim, rhsDim, outDim] = dims;
            if (shardyGeneratesDeviceCode &&
                isBatchAsSpatialDim(conv, spatialDimIdx)) {
              builder.addFactor({lhsDim, rhsDim}, outDim,
                                outType.getDimSize(outDim),
                                FactorType::kPassThrough);
              continue;
            }
            // The input spatial dimension can be sharded along either the
            // number of windows (corresponds to the output spatial dimension)
            // or the window size (corresponds to the kernel spatial dimension),
            // so we create a factor for each. However, we need to decide which
            // factor is the major-most, which will determine whether to
            // propagate the input dimension sharding to the kernel or output
            // (or both if the sharding size is greater than the major-most
            // factor). We prefer the factor with the greater size.
            int64_t numWindows = outType.getDimSize(outDim);
            int64_t windowSize = rhsType.getDimSize(rhsDim);
            int64_t remainingLhsSize = lhsType.getDimSize(lhsDim);
            FactorType nonContractingFactorType =
                isWindowPassthroughDim(conv.getPadding(), kernelSpatialDims,
                                       windowStrides, spatialDimIdx,
                                       lhsDilation, rhsDilation)
                    ? FactorType::kPassThrough
                    : (hasZeroPad ? FactorType::kPermutation
                                  : FactorType::kNeedReplication);
            // Map every spatial dimension explicitly so OpShardingRuleBuilder
            // never synthesizes an unlinked size 1 kPassThrough factor.
            bool lhsMapped = false;
            auto addSpatialFactor = [&, lhsDim = lhsDim, rhsDim = rhsDim,
                                     outDim = outDim](int64_t factorSize,
                                                      bool isContracting) {
              if ((remainingLhsSize <= 1 || factorSize <= 1) &&
                  (isContracting || lhsMapped ||
                   nonContractingFactorType != FactorType::kPassThrough)) {
                // Create a single sided kPermutation or kNeedReplication
                // factor.
                builder.addFactor({kNullDim, isContracting ? rhsDim : kNullDim},
                                  isContracting ? kNullDim : outDim, factorSize,
                                  hasZeroPad && factorSize > 1
                                      ? FactorType::kPermutation
                                      : FactorType::kNeedReplication);
              } else {
                int64_t lhsFactorSize = std::min(remainingLhsSize, factorSize);
                // TODO(tomnatan): A sharded spatial dimension that needs
                // reduction also needs permutation (halo-swap), so perhaps we
                // should add combined type or allow having both types.
                builder.addFactor(
                    {lhsDim, isContracting ? rhsDim : kNullDim},
                    isContracting ? kNullDim : outDim, lhsFactorSize,
                    isContracting && hasZeroPad ? FactorType::kReduction
                                                : nonContractingFactorType);
                if (lhsFactorSize > 1) {
                  remainingLhsSize /= lhsFactorSize;
                }
                lhsMapped = true;
              }
            };
            auto addNumWindowsFactor = [&]() {
              addSpatialFactor(numWindows, /*isReduction=*/false);
            };
            auto addWindowSizeFactor = [&]() {
              addSpatialFactor(windowSize, /*isReduction=*/true);
            };
            if (numWindows >= windowSize) {
              addNumWindowsFactor();
              addWindowSizeFactor();
            } else {
              addWindowSizeFactor();
              addNumWindowsFactor();
            }
            if (!lhsMapped) {
              builder.addFactor({lhsDim, kNullDim}, kNullDim, remainingLhsSize,
                                FactorType::kNeedReplication);
            }
          }
        }

        if (conv.getFeatureGroupCount() > 1) {
          assert(conv.getBatchGroupCount() == 1);
          // Add the number of feature groups factor.
          builder.addFactor({dimNums.getInputFeatureDimension(),
                             dimNums.getKernelOutputFeatureDimension()},
                            dimNums.getOutputFeatureDimension(),
                            conv.getFeatureGroupCount());
        }

        // Add the per-group input feature size factor.
        int64_t kernelInputFeatureSize =
            rhsType.getDimSize(dimNums.getKernelInputFeatureDimension());
        if (conv.getFeatureGroupCount() > 1 && kernelInputFeatureSize == 1) {
          // Input feature is already mapped to the feature group count factor,
          // so kernel input feature is a standalone size-1 factor that needs
          // replication rather than reduction.
          builder.addFactor(
              {kNullDim, dimNums.getKernelInputFeatureDimension()}, kNullDim,
              kernelInputFeatureSize, FactorType::kNeedReplication);
        } else {
          builder.addFactor({dimNums.getInputFeatureDimension(),
                             dimNums.getKernelInputFeatureDimension()},
                            kNullDim, kernelInputFeatureSize,
                            FactorType::kReduction);
        }

        // Add the output feature size factor.
        if (int64_t outputFeatureSize =
                (outType.getDimSize(dimNums.getOutputFeatureDimension()) /
                 (conv.getBatchGroupCount() * conv.getFeatureGroupCount()));
            outputFeatureSize > 1 || (conv.getBatchGroupCount() == 1 &&
                                      conv.getFeatureGroupCount() == 1)) {
          builder.addFactor(
              {kNullDim, dimNums.getKernelOutputFeatureDimension()},
              dimNums.getOutputFeatureDimension(), outputFeatureSize);
        }

        return builder.build();
      })
      .Case([](stablehlo::CustomCallOp customCall) {
        StringRef callTargetName = customCall.getCallTargetName();
        // TODO(b/327191011): output unregistered op stats instead.
        if (callTargetName == "sdy_testonly" ||
            callTargetName == "tpu_custom_call" ||
            callTargetName == "xla_python_cpu_callback" ||
            callTargetName == "xla_python_gpu_callback" ||
            callTargetName == "xla_ffi_python_cpu_callback" ||
            callTargetName == "xla_ffi_python_gpu_callback" ||
            callTargetName == "xla.debug.Log") {
          return OpShardingRuleAttr();
        }
        if (callTargetName == "annotate_device_placement" ||
            callTargetName == "InspectSharding" ||
            callTargetName == "LayoutConstraint" ||
            callTargetName == "mhlo.erf" || callTargetName == "MoveToDevice" ||
            callTargetName == "MoveToHost" || callTargetName == "PinToDevice" ||
            callTargetName == "PinToDeviceSram" ||
            callTargetName == "xla.megascale.provide_metadata") {
          return OpShardingRuleBuilder::buildPointwise(customCall);
        }
        if (callTargetName == "Cholesky") {
          TypeRange in = customCall->getOperandTypes();
          ShapedType t = in.empty() ? nullptr : dynCastStaticShapedType(in[0]);
          return (t && t.getRank() >= 2 && llvm::all_equal(in) &&
                  t.getDimSize(t.getRank() - 2) == t.getShape().back() &&
                  llvm::equal(in, customCall->getResultTypes()))
                     ? buildCholeskyShardingRule(customCall, t.getShape())
                     : OpShardingRuleAttr();
        }
        if (callTargetName == "Eigh") {
          assert(customCall.getNumOperands() == 1 &&
                 customCall.getNumResults() == 2);
          // See `jax.lax.linalg.eigh` for more information.
          //
          // All but the last two dimensions of the input are batch dimensions,
          // but we can also propagate through the non-batch dimensions as they
          // correspond between input and results, even though that would
          // require communication. The 2nd result (eigenvalues) has a single
          // non-batch dimension that corresponds to the last dimension of the
          // input and 1st result (eigenvectors).
          ArrayRef<int64_t> inShape = getTensorShape(customCall.getOperand(0));
          int64_t nonBatchDim1 = inShape.size() - 2;
          int64_t nonBatchDim2 = inShape.size() - 1;
          return OpShardingRuleBuilder(customCall)
              .addPointwise(inShape.drop_back(2))
              .addFactor(nonBatchDim1, {nonBatchDim1, kNullDim},
                         inShape[nonBatchDim1], FactorType::kNeedReplication)
              .addFactor(nonBatchDim2, {nonBatchDim2, nonBatchDim1},
                         inShape[nonBatchDim2], FactorType::kNeedReplication)
              .build();
        }
        if (callTargetName == "Qr") {
          assert(customCall.getNumOperands() == 1 &&
                 customCall.getNumResults() == 2);
          // See `jax.lax.linalg.qr` for more information.
          //
          // All but the last two dimensions of the input are batch dimensions,
          // but we can also propagate through the non-batch dimensions as they
          // correspond between input and 1st result, even though that would
          // require communication. The 2nd result has a single non-batch
          // dimension that has size equal to the minimum between the two
          // non-batch dimensions of the input, but we wouldn't benefit from
          // sharding it in the same way, given how QR decomposition is
          // computed.
          ArrayRef<int64_t> inShape = getTensorShape(customCall.getOperand(0));
          ArrayRef<int64_t> outShapeRhs =
              getTensorShape(customCall.getResult(1));
          int64_t nonBatchDim1 = inShape.size() - 2;
          int64_t nonBatchDim2 = inShape.size() - 1;
          return OpShardingRuleBuilder(customCall)
              .addPointwise(inShape.drop_back(2))
              .addFactor(nonBatchDim1, {nonBatchDim1, kNullDim},
                         inShape[nonBatchDim1], FactorType::kNeedReplication)
              .addFactor(nonBatchDim2, {nonBatchDim2, kNullDim},
                         inShape[nonBatchDim2], FactorType::kNeedReplication)
              .addFactor(kNullDim, {kNullDim, nonBatchDim1},
                         outShapeRhs[nonBatchDim1],
                         FactorType::kNeedReplication)
              .build();
        }
        if (callTargetName == "LuDecomposition") {
          int64_t numOperands = customCall.getNumOperands();
          assert(numOperands >= 1 &&
                 customCall.getNumResults() == numOperands + 2);
          // See `jax.lax.linalg.lu` for more information.
          //
          // All but the last two dimensions of the inputs (`[...batch, M, N]`)
          // are batch dimensions, shared with the `lu` results (`[...batch, M,
          // N]`), `pivots` (`[...batch, min(M, N)]`), and `permutation`
          // (`[...batch, M]`). The non-batch dimensions require replication.
          ArrayRef<int64_t> inShape = getTensorShape(customCall.getOperand(0));
          ArrayRef<int64_t> pivotsShape =
              getTensorShape(customCall.getResult(numOperands));
          int64_t nonBatchDim1 = inShape.size() - 2;
          int64_t nonBatchDim2 = inShape.size() - 1;
          SmallVector<int64_t> nonBatchDim1Operands(numOperands, nonBatchDim1);
          SmallVector<int64_t> nonBatchDim1Results(numOperands + 2,
                                                   nonBatchDim1);
          nonBatchDim1Results[numOperands] = kNullDim;
          SmallVector<int64_t> nonBatchDim2Operands(numOperands, nonBatchDim2);
          SmallVector<int64_t> nonBatchDim2Results(numOperands + 2,
                                                   nonBatchDim2);
          nonBatchDim2Results[numOperands] = kNullDim;
          nonBatchDim2Results[numOperands + 1] = kNullDim;
          SmallVector<int64_t> pivotsOperands(numOperands, kNullDim);
          SmallVector<int64_t> pivotsResults(numOperands + 2, kNullDim);
          pivotsResults[numOperands] = nonBatchDim1;
          return OpShardingRuleBuilder(customCall)
              .addPointwise(inShape.drop_back(2))
              .addFactor(nonBatchDim1Operands, nonBatchDim1Results,
                         inShape[nonBatchDim1], FactorType::kNeedReplication)
              .addFactor(nonBatchDim2Operands, nonBatchDim2Results,
                         inShape[nonBatchDim2], FactorType::kNeedReplication)
              .addFactor(pivotsOperands, pivotsResults,
                         pivotsShape[nonBatchDim1],
                         FactorType::kNeedReplication)
              .build();
        }
        if (callTargetName == "ProductOfElementaryHouseholderReflectors") {
          // See `jax.lax.linalg.householder_product` for more information.
          //
          // All but the last two dimensions of the input are batch dimensions,
          // but we can also propagate through the non-batch dimensions as they
          // correspond between the 1st input and result, even though that
          // would require communication. The 2nd input (taus) has a single
          // non-batch dimension that doesn't correspond to any dimension in the
          // other tensors.
          ArrayRef<int64_t> inShapeLhs =
              getTensorShape(customCall.getOperand(0));
          ArrayRef<int64_t> inShapeRhs =
              getTensorShape(customCall.getOperand(1));
          int64_t nonBatchDim1 = inShapeLhs.size() - 2;
          int64_t nonBatchDim2 = inShapeLhs.size() - 1;
          return OpShardingRuleBuilder(customCall)
              .addPointwise(inShapeLhs.drop_back(2))
              .addFactor({nonBatchDim1, kNullDim}, nonBatchDim1,
                         inShapeLhs[nonBatchDim1], FactorType::kNeedReplication)
              .addFactor({nonBatchDim2, kNullDim}, nonBatchDim2,
                         inShapeLhs[nonBatchDim2], FactorType::kNeedReplication)
              .addFactor({kNullDim, nonBatchDim1}, kNullDim,
                         inShapeRhs[nonBatchDim1], FactorType::kNeedReplication)
              .build();
        }
        if (callTargetName == "mhlo.topk") {
          assert(customCall.getNumOperands() == 1 &&
                 customCall.getNumResults() == 2);
          // See `jax.lax.top_k` for more information.
          //
          // Operands: [operand (array like)]
          // Results: [values, indices]
          ArrayRef<int64_t> inShape = getTensorShape(customCall.getOperand(0));
          OpShardingRuleBuilder builder(customCall);
          if (!inShape.empty()) {
            builder.addPointwise(inShape.drop_back())
                .addFactor(inShape.size() - 1, inShape.back(),
                           FactorType::kNeedReplication, /*isBlocked=*/true);
          }
          return builder.build();
        }
        if (callTargetName == "ApproxTopK") {
          assert(customCall.getNumOperands() == 4 &&
                 customCall.getNumResults() == 2);
          // See `jax.lax.approx_max_k` for more information.
          //
          // Operands: [operand, iota, init_val (scalar), init_arg (scalar)]
          // Results: [values, indices]
          ArrayRef<int64_t> inShape = getTensorShape(customCall.getOperand(0));
          ArrayRef<int64_t> outShape = getTensorShape(customCall.getResult(0));
          if (inShape.size() != outShape.size()) {
            return OpShardingRuleAttr();
          }
          std::optional<int64_t> reductionDim = getApproxTopKReductionDim(
              customCall, static_cast<int64_t>(inShape.size()));
          if (!reductionDim) {
            reductionDim = inferUniqueMismatchedDim(inShape, outShape);
          }
          if (!reductionDim) {
            return OpShardingRuleAttr();
          }
          OpShardingRuleBuilder builder(customCall);
          for (auto [dim, dimSizes] :
               llvm::enumerate(llvm::zip_equal(inShape, outShape))) {
            auto [inDimSize, outDimSize] = dimSizes;
            int64_t dimIndex = dim;
            if (dimIndex != *reductionDim) {
              if (inDimSize != outDimSize) {
                return OpShardingRuleAttr();
              }
              builder.addFactor(dimIndex, inDimSize);
            } else {
              // A size-1 reduction dimension on the input requires replication
              // so that InsertExplicitReshardsPass does not leave it sharded on
              // an operand-only factor.
              builder.addFactor({dimIndex, dimIndex, kNullDim, kNullDim},
                                {kNullDim, kNullDim}, inDimSize,
                                inDimSize == 1 ? FactorType::kNeedReplication
                                               : FactorType::kPassThrough);
              builder.addFactor({kNullDim, kNullDim, kNullDim, kNullDim},
                                {dimIndex, dimIndex}, outDimSize,
                                FactorType::kNeedReplication,
                                /*isBlocked=*/true);
            }
          }
          return builder.build();
        }
        // Delegate external custom calls (e.g. XLA-internal targets) to an
        // attached `ShardingRuleOpInterface` when registered.
        // TODO(b/513227167): Change `ShardingRuleOpInterface::getShardingRule`
        // to return `std::optional<OpShardingRuleAttr>` (matching
        // `PartitioningOpInterface`) so custom hooks can take precedence, fall
        // back to built-in rules when `std::nullopt`, and share the unknown-op
        // warning below.
        if (auto shardingRuleOp =
                dyn_cast<ShardingRuleOpInterface>(customCall.getOperation())) {
          return shardingRuleOp.getShardingRule();
        }
        // TODO(b/327191011): output unregistered op stats instead.
        static llvm::once_flag onceFlag;
        emitOpWarningOnce(
            onceFlag, customCall,
            llvm::formatv(
                "custom call @{0} is unknown to SDY sharding rule registry",
                customCall.getCallTargetName())
                .str());
        return OpShardingRuleAttr();
      })
      .Case([](stablehlo::DotGeneralOp dotGeneral) {
        if (dotGeneral.hasExtensions()) {
          // TODO(b/587604140): Support sharding block-scaled and sparse dots.
          // Replicate each dimension separately so free axes are gathered.
          OpShardingRuleBuilder builder(dotGeneral);
          SmallVector<int64_t> operandDims(dotGeneral.getNumOperands(),
                                           kNullDim);
          for (auto [operandIdx, operand] :
               llvm::enumerate(dotGeneral.getOperands())) {
            for (auto [dim, dimSize] :
                 llvm::enumerate(getTensorShape(operand))) {
              operandDims[operandIdx] = dim;
              builder.addFactor(operandDims, kNullDim, dimSize,
                                FactorType::kNeedReplication);
            }
            operandDims[operandIdx] = kNullDim;
          }
          for (auto [dim, dimSize] :
               llvm::enumerate(getTensorShape(dotGeneral.getResult()))) {
            builder.addFactorSameForAllResults(dim, dimSize,
                                               FactorType::kNeedReplication);
          }
          return builder.build();
        }
        stablehlo::DotDimensionNumbersAttr dimNums =
            dotGeneral.getDotDimensionNumbers();
        ArrayRef<int64_t> lhsBatchingDims = dimNums.getLhsBatchingDimensions();
        ArrayRef<int64_t> rhsBatchingDims = dimNums.getRhsBatchingDimensions();
        ArrayRef<int64_t> lhsContractingDims =
            dimNums.getLhsContractingDimensions();
        ArrayRef<int64_t> rhsContractingDims =
            dimNums.getRhsContractingDimensions();

        RankedTensorType lhsType = dotGeneral.getLhs().getType();
        RankedTensorType rhsType = dotGeneral.getRhs().getType();

        const int64_t lhsRank = lhsType.getRank();
        const int64_t rhsRank = rhsType.getRank();

        OpShardingRuleBuilder builder(dotGeneral,
                                      /*reserveNumFactors=*/lhsRank + rhsRank -
                                          lhsBatchingDims.size() -
                                          lhsContractingDims.size());

        int64_t outputDim = 0;

        for (auto [lhsDim, rhsDim] :
             llvm::zip_equal(lhsBatchingDims, rhsBatchingDims)) {
          builder.addFactor({lhsDim, rhsDim}, outputDim++,
                            lhsType.getDimSize(lhsDim));
        }

        for (int64_t i = 0; i < lhsRank; i++) {
          if (!llvm::is_contained(lhsContractingDims, i) &&
              !llvm::is_contained(lhsBatchingDims, i)) {
            builder.addFactor({i, kNullDim}, outputDim++,
                              lhsType.getDimSize(i));
          }
        }
        for (int64_t i = 0; i < rhsRank; i++) {
          if (!llvm::is_contained(rhsContractingDims, i) &&
              !llvm::is_contained(rhsBatchingDims, i)) {
            builder.addFactor({kNullDim, i}, outputDim++,
                              rhsType.getDimSize(i));
          }
        }
        for (auto [lhsDim, rhsDim] :
             llvm::zip_equal(lhsContractingDims, rhsContractingDims)) {
          builder.addFactor({lhsDim, rhsDim}, kNullDim,
                            lhsType.getDimSize(lhsDim), FactorType::kReduction);
        }

        return builder.build();
      })
      .Case([](stablehlo::DotOp dot) {
        OpShardingRuleBuilder builder(dot);
        RankedTensorType lhsType = dot.getLhs().getType();
        RankedTensorType rhsType = dot.getRhs().getType();

        bool isLhsMatrix = lhsType.getRank() == 2;
        bool isRhsMatrix = rhsType.getRank() == 2;

        // LHS non-contracting.
        if (isLhsMatrix) {
          builder.addFactor({0, kNullDim}, 0, lhsType.getDimSize(0));
        }

        // RHS non-contracting.
        if (isRhsMatrix) {
          builder.addFactor({kNullDim, 1}, isLhsMatrix ? 1 : 0,
                            rhsType.getDimSize(1));
        }

        // Contracting dimension.
        builder.addFactor({isLhsMatrix ? 1 : 0, 0}, kNullDim,
                          rhsType.getDimSize(0), FactorType::kReduction);

        return builder.build();
      })
      .Case([](stablehlo::DynamicSliceOp dynamicSlice) {
        return OpShardingRuleBuilder(dynamicSlice)
            .addPointwiseWithDiffTypeForMismatch(
                getTensorShape(dynamicSlice.getOperand()),
                getTensorShape(dynamicSlice.getResult()),
                FactorType::kNeedReplication,
                /*mismatchFactorIsBlocked=*/true)
            .build();
      })
      .Case([](stablehlo::DynamicUpdateSliceOp dynamicUpdateSlice) {
        ArrayRef<int64_t> operandShape =
            getTensorShape(dynamicUpdateSlice.getOperand());
        ArrayRef<int64_t> updateShape =
            getTensorShape(dynamicUpdateSlice.getUpdate());
        SmallVector<int64_t> operandDims(dynamicUpdateSlice->getNumOperands(),
                                         kNullDim);
        OpShardingRuleBuilder builder(dynamicUpdateSlice);

        for (auto [dim, dimSizes] :
             llvm::enumerate(llvm::zip_equal(operandShape, updateShape))) {
          auto [operandDimSize, updateDimSize] = dimSizes;
          if (operandDimSize == updateDimSize) {
            // Non-sliced dimensions are just kPassThrough by default.
            builder.addFactor(dim, operandDimSize);
          } else {
            // For slicing dimensions, factors for both the operand/result and
            // the update are marked as kPermutation. This allows the tensors to
            // stay partitioned for sharding consistency and the partitioner to
            // implement the partitioned op, such as with Enzyme comm opt or
            // replicate the tensors.

            operandDims[0] = dim;
            operandDims[1] = kNullDim;
            builder.addFactor(operandDims, dim, operandDimSize,
                              FactorType::kPermutation);

            operandDims[0] = kNullDim;
            operandDims[1] = dim;
            builder.addFactor(operandDims, kNullDim, updateDimSize,
                              FactorType::kPermutation);
          }
        }
        return builder.build();
      })
      .Case([](stablehlo::FftOp fft) {
        ArrayRef<int64_t> inShape = getTensorShape(fft.getOperand());
        ArrayRef<int64_t> outShape = getTensorShape(fft.getResult());
        OpShardingRuleBuilder builder(fft);
        for (auto [dim, dimSize] : llvm::enumerate(inShape)) {
          if (dim < inShape.size() - fft.getFftLength().size()) {
            // Non-fft dimensions are batch dimensions.
            builder.addFactor(dim, dimSize);
          } else if (dim < inShape.size() - 1) {
            // Fft dimensions need replication.
            builder.addFactor(dim, dimSize, FactorType::kNeedReplication);
          } else {
            // Propation is blocked along last dimension, if truncated.
            builder.addFactor(dim, dimSize, FactorType::kNeedReplication,
                              /*isBlocked=*/inShape.back() != outShape.back());
          }
        }
        return builder.build();
      })
      .Case([](stablehlo::GatherOp gather) {
        OpShardingRuleBuilder builder(gather);

        RankedTensorType inputType = gather.getOperand().getType();
        RankedTensorType slicesType = gather.getType();
        stablehlo::GatherDimensionNumbersAttr dimNums =
            gather.getDimensionNumbers();

        addGatherScatterFactors(
            gather, inputType, slicesType, gather.getStartIndices().getType(),
            dimNums.getIndexVectorDim(), dimNums.getOffsetDims(),
            dimNums.getCollapsedSliceDims(), dimNums.getOperandBatchingDims(),
            dimNums.getStartIndicesBatchingDims(),
            [&](int64_t inputDim, int64_t indicesDim, int64_t slicesDim,
                int64_t factorSize, FactorType factorType, bool isBlocked) {
              builder.addFactor({inputDim, indicesDim}, slicesDim, factorSize,
                                factorType, isBlocked);
            });

        return builder.build();
      })
      .Case([conservativePropagation](stablehlo::PadOp pad) {
        // If `conservativePropagation` is false, we propagate through padded
        // dimensions, even though that would require communication.
        ArrayRef<int64_t> inShape = getTensorShape(pad.getOperand());
        ArrayRef<int64_t> outShape = getTensorShape(pad.getResult());
        ArrayRef<int64_t> low = pad.getEdgePaddingLow();
        ArrayRef<int64_t> high = pad.getEdgePaddingHigh();
        ArrayRef<int64_t> interior = pad.getInteriorPadding();
        OpShardingRuleBuilder builder(pad);
        for (int64_t dim = 0; dim < inShape.size(); ++dim) {
          FactorType factorType =
              (low[dim] == 0 && high[dim] == 0 && interior[dim] == 0)
                  ? FactorType::kPassThrough
                  : FactorType::kPermutation;
          bool isBlocked =
              (inShape[dim] != outShape[dim]) && conservativePropagation;
          builder.addFactor(dim, inShape[dim], factorType, isBlocked);
        }
        return builder.build();
      })
      .Case([](stablehlo::ReduceOp reduce) {
        OpShardingRuleBuilder builder(reduce);
        // Since all inputs and results have compatible shapes, we can look at
        // the first.
        ArrayRef<int64_t> inputShape =
            getTensorShape(reduce.getInputs().front());
        auto resultType =
            cast<RankedTensorType>(reduce.getResultTypes().front());
        // NOTE: resultType is only used by vanilla C++ asserts, so during opt
        // builds it will be marked as unused.
        // TODO(bartchr): define our own asserts that are kept during opt
        // builds.
        (void)resultType;

        ArrayRef<int64_t> dimensions = reduce.getDimensions();
        size_t numInputs = reduce.getInputs().size();

        int64_t outDim = 0;
        SmallVector<int64_t> operandDims(reduce->getNumOperands(), kNullDim);
        SmallVector<int64_t> resultDims(numInputs, kNullDim);
        for (auto [inDim, dimSize] : llvm::enumerate(inputShape)) {
          // The first `numInputs` operands are the inputs and the next
          // `numInputs` operands are the init values.
          std::fill_n(operandDims.begin(), numInputs, inDim);

          if (llvm::is_contained(dimensions, inDim)) {
            // Dimension that is being reduced. Can have a mapping for the
            // inputs.
            resultDims.assign(numInputs, kNullDim);
            builder.addFactor(operandDims, resultDims, dimSize,
                              FactorType::kReduction);
          } else {
            // Not a reduced dimension. So have a mapping b/w the operand and
            // result.
            assert(resultType.getDimSize(outDim) == dimSize);
            resultDims.assign(numInputs, outDim++);
            builder.addFactor(operandDims, resultDims, dimSize);
          }
        }
        assert(outDim == resultType.getRank());
        return builder.build();
      })
      .Case([](stablehlo::ReduceScatterOp reduceScatter) {
        ArrayRef<int64_t> operandShape =
            getTensorShape(reduceScatter.getOperand());
        return OpShardingRuleBuilder(reduceScatter)
            .addPointwiseIf(operandShape,
                            [&](int64_t dim) {
                              return dim != reduceScatter.getScatterDimension();
                            })
            .addFactorSameForAllOperands(
                reduceScatter.getScatterDimension(),
                operandShape[reduceScatter.getScatterDimension()],
                FactorType::kNeedReplication)
            .addFactorSameForAllResults(
                reduceScatter.getScatterDimension(),
                reduceScatter.getResult().getType().getDimSize(
                    reduceScatter.getScatterDimension()),
                FactorType::kNeedReplication)
            .build();
      })
      .Case([conservativePropagation](stablehlo::ReduceWindowOp reduceWindow) {
        // Since all results have compatible shapes, we can look at the
        // first. The size of each result dimension is the number of input
        // windows reduced along that dimension. The corresponding input
        // dimension size can be sharded along the number of windows,
        // therefore we add a factor with that size.
        return OpShardingRuleBuilder(reduceWindow)
            .addPointwise(
                getTensorShape(reduceWindow.getResult(0)),
                [&](int64_t dim) {
                  return isWindowPassthroughDim(
                             reduceWindow.getPadding(),
                             reduceWindow.getWindowDimensions(),
                             reduceWindow.getWindowStrides().value_or(
                                 ArrayRef<int64_t>()),
                             dim,
                             reduceWindow.getBaseDilations().value_or(
                                 ArrayRef<int64_t>()),
                             reduceWindow.getWindowDilations().value_or(
                                 ArrayRef<int64_t>()))
                             ? FactorType::kPassThrough
                             : FactorType::kPermutation;
                },
                [&](FactorType factorType) {
                  return conservativePropagation &&
                         (factorType == FactorType::kPermutation);
                })
            .build();
      })
      .Case([](stablehlo::ReshapeOp reshape) {
        RankedTensorType inType = reshape.getOperand().getType();
        RankedTensorType outType = reshape.getType();

        if (inType.getNumElements() == 0) {
          // This reshape has a dimension with size 0, in which case we return
          // an empty rule as the algorithm can't handle it. There is no point
          // in propagating through an op with 0 elements.
          return OpShardingRuleAttr();
        }

        int64_t inRank = inType.getRank();
        int64_t outRank = outType.getRank();

        int64_t inDim = 0;
        int64_t outDim = 0;

        int64_t prodDimSizesIn = 1;
        int64_t prodDimSizesOut = 1;

        int64_t prodFactorsIn = 1;
        int64_t prodFactorsOut = 1;

        OpShardingRuleBuilder builder(reshape);

        while (inDim < inRank || outDim < outRank) {
          if (inDim < inRank && inType.getDimSize(inDim) == 1) {
            builder.addFactor(inDim++, kNullDim, 1,
                              FactorType::kNeedReplication);
            continue;
          }
          if (outDim < outRank && outType.getDimSize(outDim) == 1) {
            builder.addFactor(kNullDim, outDim++, 1,
                              FactorType::kNeedReplication);
            continue;
          }

          if (inDim < inRank && prodDimSizesIn == prodFactorsIn) {
            prodDimSizesIn *= inType.getDimSize(inDim);
          }
          if (outDim < outRank && prodDimSizesOut == prodFactorsOut) {
            prodDimSizesOut *= outType.getDimSize(outDim);
          }

          int64_t nextInFactor = prodDimSizesIn / prodFactorsIn;
          int64_t nextOutFactor = prodDimSizesOut / prodFactorsOut;

          int64_t nextFactorGcd = std::gcd(nextInFactor, nextOutFactor);

          auto getNextFactorIfDiverged = [nextFactorGcd](
                                             int64_t nextFactor,
                                             int64_t smallerProdFactors,
                                             int64_t largerProdFactors) {
            if (largerProdFactors % smallerProdFactors == 0 &&
                nextFactor % (largerProdFactors / smallerProdFactors) == 0) {
              // We can add a smaller factor that would converge the in and out
              // factors.
              return largerProdFactors / smallerProdFactors;
            }
            if (nextFactor > nextFactorGcd) {
              // We can add a smaller factor that would preserve the next factor
              // GCD for the next iteration.
              return nextFactor / nextFactorGcd;
            }
            return nextFactor;
          };

          if (prodFactorsIn == prodFactorsOut) {
            // The current in and out accumulated factors match.
            if (nextFactorGcd > 1) {
              // The next in and out factors have a GCD greater than 1,
              // therefore we can add the GCD as a common factor.
              builder.addFactor(inDim, outDim, nextFactorGcd);
              prodFactorsIn *= nextFactorGcd;
              prodFactorsOut *= nextFactorGcd;
            } else {
              // Otherwise, the in and out factors are coprime (nextFactorGcd ==
              // 1). Add a single shared factor of type kPermutation between
              // inDim and outDim to allow HALO exchange implementation.
              assert(nextInFactor > 1 && nextOutFactor > 1);
              builder.addFactor(inDim, outDim, nextInFactor,
                                FactorType::kPermutation);
              prodFactorsIn *= nextInFactor;
              prodFactorsOut *= nextOutFactor;
            }
          } else if (prodFactorsIn < prodFactorsOut) {
            // In and out factors have already diverged. Add a factor for the
            // input if its factors are behind the output factors.
            nextInFactor = getNextFactorIfDiverged(nextInFactor, prodFactorsIn,
                                                   prodFactorsOut);
            builder.addFactor(inDim, kNullDim, nextInFactor,
                              FactorType::kNeedReplication);
            prodFactorsIn *= nextInFactor;
          } else {
            // Similarly, add a factor for the output if its factors are behind
            // the input factors.
            nextOutFactor = getNextFactorIfDiverged(
                nextOutFactor, prodFactorsOut, prodFactorsIn);
            builder.addFactor(kNullDim, outDim, nextOutFactor,
                              FactorType::kNeedReplication);
            prodFactorsOut *= nextOutFactor;
          }

          if (inDim < inRank && prodDimSizesIn == prodFactorsIn) {
            inDim++;
          }
          if (outDim < outRank && prodDimSizesOut == prodFactorsOut) {
            outDim++;
          }
        }

        return builder.build();
      })
      .Case([](stablehlo::ReverseOp reverse) {
        std::function<FactorType(int64_t)> getFactorType = [&](int64_t dim) {
          return llvm::is_contained(reverse.getDimensions(), dim)
                     ? FactorType::kPermutation
                     : FactorType::kPassThrough;
        };
        return OpShardingRuleBuilder(reverse)
            .addPointwise(getTensorShape(reverse.getResult()), getFactorType)
            .build();
      })
      .Case([](stablehlo::RngBitGeneratorOp rngBitGenerator) {
        OpShardingRuleBuilder builder(rngBitGenerator);
        // Both the initial state and output state must be replicated, and
        // we don't want to propagate shardings between them.
        for (auto [dim, dimSize] : llvm::enumerate(
                 getTensorShape(rngBitGenerator.getInitialState()))) {
          builder.addFactor(dim, {static_cast<int64_t>(dim), kNullDim}, dimSize,
                            FactorType::kNeedReplication,
                            /*isBlocked=*/true);
        }
        for (auto [dim, dimSize] :
             llvm::enumerate(getTensorShape(rngBitGenerator.getOutput()))) {
          builder.addFactor(kNullDim, {kNullDim, static_cast<int64_t>(dim)},
                            dimSize);
        }
        return builder.build();
      })
      .Case([](stablehlo::ScatterOp scatter) {
        OpShardingRuleBuilder builder(scatter);

        // Since all inputs and results have compatible shapes, we can look at
        // the first.
        auto inputType =
            cast<RankedTensorType>(scatter.getInputs()[0].getType());
        auto slicesType =
            cast<RankedTensorType>(scatter.getUpdates()[0].getType());
        size_t numInputs = scatter.getInputs().size();
        stablehlo::ScatterDimensionNumbersAttr dimNums =
            scatter.getScatterDimensionNumbers();

        addGatherScatterFactors(
            scatter, inputType, slicesType,
            scatter.getScatterIndices().getType(), dimNums.getIndexVectorDim(),
            /*offsetDims=*/dimNums.getUpdateWindowDims(),
            /*collapsedSliceDims=*/dimNums.getInsertedWindowDims(),
            dimNums.getInputBatchingDims(),
            dimNums.getScatterIndicesBatchingDims(),
            [&](int64_t inputDim, int64_t indicesDim, int64_t slicesDim,
                int64_t factorSize, FactorType factorType, bool isBlocked) {
              builder.addFactor(
                  createOperandDimsForScatter(numInputs, inputDim, indicesDim,
                                              /*updateDim=*/slicesDim),
                  /*resultDims=*/SmallVector<int64_t>(numInputs, inputDim),
                  factorSize, factorType, isBlocked);
            });
        return builder.build();
      })
      .Case([conservativePropagation](
                stablehlo::SelectAndScatterOp selectAndScatter) {
        // The size of each source dimension is the number of input windows
        // reduced along that dimension. The corresponding input dimension
        // size can be sharded along the number of windows, therefore we add
        // a factor with that size.
        OpShardingRuleBuilder builder(selectAndScatter);
        for (auto [dim, outDimSize] :
             llvm::enumerate(getTensorShape(selectAndScatter.getResult()))) {
          if (isWindowPassthroughDim(
                  selectAndScatter.getPadding(),
                  selectAndScatter.getWindowDimensions().value_or(
                      ArrayRef<int64_t>()),
                  selectAndScatter.getWindowStrides().value_or(
                      ArrayRef<int64_t>()),
                  dim)) {
            builder.addFactor(dim, outDimSize);
            continue;
          }
          // replicate the factor from the source
          builder.addFactor(
              {kNullDim, static_cast<int64_t>(dim), kNullDim}, kNullDim,
              selectAndScatter.getSource().getType().getDimSize(dim),
              FactorType::kNeedReplication,
              /*isBlocked=*/conservativePropagation);
          // permute the factor from input to result
          builder.addFactor({static_cast<int64_t>(dim), kNullDim, kNullDim},
                            dim, outDimSize, FactorType::kPermutation,
                            /*isBlocked=*/conservativePropagation);
        }
        return builder.build();
      })
      .Case([](stablehlo::SelectOp select) {
        // Case 1: `pred` is a scalar in which case it is broadcasted and must
        //   therefore not be partitioned. The other two inputs behave like
        //   pointwise ops.
        // Case 2: all three inputs have the same shape and behave like
        //   pointwise ops.
        return OpShardingRuleBuilder(select)
            .addPointwise(getTensorShape(select.getResult()))
            .build();
      })
      .Case([conservativePropagation](stablehlo::SliceOp slice) {
        // If `conservativePropagation` is false, we propagate through
        // sliced dimensions, even though that would require communication.
        //
        // This is different from `DynamicSliceOp`, where we don't
        // propagate through sliced dimensions regardless of
        // `conservativePropagation`, and the reason is that for `SliceOp`
        // the start indices are static, so we know how to shift the data
        // to keep the sliced dimension sharded.
        return OpShardingRuleBuilder(slice)
            .addPointwiseWithDiffTypeForMismatch(
                getTensorShape(slice.getOperand()),
                getTensorShape(slice.getResult()), FactorType::kPermutation,
                /*mismatchFactorIsBlocked=*/conservativePropagation)
            .build();
      })
      .Case([](stablehlo::SortOp sort) {
        ArrayRef<int64_t> shape = getTensorShape(sort.getInputs().front());
        bool blockedPropagationAlongSortDim =
            llvm::all_of(llvm::enumerate(shape), [&](auto dimAndSize) {
              return dimAndSize.index() == sort.getDimension() ||
                     dimAndSize.value() == 1;
            });
        OpShardingRuleBuilder builder(sort);
        for (auto [dim, dimSize] : llvm::enumerate(shape)) {
          if (dim == sort.getDimension()) {
            // the sort dimension
            builder.addFactor(dim, dimSize, FactorType::kNeedReplication,
                              /*isBlocked=*/blockedPropagationAlongSortDim);
          } else {
            // batch dimensions
            builder.addFactor(dim, dimSize);
          }
        }
        return builder.build();
      })
      .Case([](stablehlo::TransposeOp transpose) {
        OpShardingRuleBuilder builder(transpose);
        RankedTensorType inType = transpose.getOperand().getType();
        for (auto [outDim, inDim] :
             llvm::enumerate(transpose.getPermutation())) {
          builder.addFactor(inDim, outDim, inType.getDimSize(inDim));
        }
        return builder.build();
      })
      .Case([](stablehlo::TriangularSolveOp triangularSolve) {
        OpShardingRuleBuilder builder(triangularSolve);
        ArrayRef<int64_t> aShape = getTensorShape(triangularSolve.getA());
        ArrayRef<int64_t> bShape = getTensorShape(triangularSolve.getB());
        // All dimensions except the last two are batch dimensions.
        builder.addPointwise(aShape.drop_back(2));

        int64_t dim1 = aShape.size() - 2;
        int64_t dim2 = aShape.size() - 1;
        bool isATransposed = isTranspose(triangularSolve.getTransposeA());
        if (triangularSolve.getLeftSide()) {
          // The equation is `op(a) @ result = b`, where op(a) is determined
          // by `isATransposed`.
          int64_t aNonContractingDim = isATransposed ? dim2 : dim1;
          int64_t aContractingDim = isATransposed ? dim1 : dim2;
          builder
              // A non-contracting dim
              .addFactor({aNonContractingDim, dim1}, kNullDim,
                         aShape[aNonContractingDim],
                         FactorType::kNeedReplication)
              // Result non-contracting dim
              .addFactor({kNullDim, dim2}, dim2, bShape[dim2],
                         FactorType::kNeedReplication)
              // Contracting dim
              .addFactor({aContractingDim, kNullDim}, dim1,
                         aShape[aContractingDim], FactorType::kNeedReplication);
        } else {
          // The equation is `result @ op(a) = b`, where op(a) is determined
          // by `isATransposed`.
          int64_t aNonContractingDim = isATransposed ? dim1 : dim2;
          int64_t aContractingDim = isATransposed ? dim2 : dim1;
          builder
              // Result non-contracting dim
              .addFactor({kNullDim, dim1}, dim1, bShape[dim1],
                         FactorType::kNeedReplication)
              // A non-contracting dim
              .addFactor({aNonContractingDim, dim2}, kNullDim,
                         aShape[aNonContractingDim],
                         FactorType::kNeedReplication)
              // Contracting dim
              .addFactor({aContractingDim, kNullDim}, dim2,
                         aShape[aContractingDim], FactorType::kNeedReplication);
        }
        return builder.build();
      })
      // Ops that shouldn't be registered as they are either handled separately
      // (e.g., `stablehlo::WhileOp`) or don't require any propagation
      // (`stablehlo::ConstantOp`).
      // TODO(b/327191011): output unregistered op stats instead.
      .Case<ModuleOp, func::FuncOp, func::CallOp, ConstantOp, DataFlowEdgeOp,
            FuncDataFlowEdgeOp, ManualComputationOp, MeshOp,
            PropagationBarrierOp, ShardableDataFlowOpInterface, ShardingGroupOp,
            ReshardOp, stablehlo::AfterAllOp, stablehlo::CaseOp,
            stablehlo::ConstantOp, stablehlo::CreateTokenOp,
            stablehlo::GetTupleElementOp, stablehlo::IfOp, stablehlo::InfeedOp,
            stablehlo::IotaOp, stablehlo::OutfeedOp,
            stablehlo::OptimizationBarrierOp, stablehlo::PartitionIdOp,
            stablehlo::RecvOp, stablehlo::SendOp, stablehlo::WhileOp>(
          [](Operation* op) { return OpShardingRuleAttr(); })
      .Case([](ShardingRuleOpInterface shardingRuleOp) {
        return shardingRuleOp.getShardingRule();
      })
      .Default([](Operation* op) {
        if (op->hasTrait<OpTrait::IsTerminator>()) {
          return OpShardingRuleAttr();
        }
        static llvm::once_flag onceFlag;
        emitOpWarningOnce(
            onceFlag, op,
            llvm::formatv("op '{0}' is unknown to SDY sharding rule registry",
                          op->getName())
                .str());
        return OpShardingRuleAttr();
      });
}

}  // namespace sdy
}  // namespace mlir
