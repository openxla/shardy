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

#include "shardy/dialect/sdy/transforms/propagation/debugging/source_sharding.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Action.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_projection.h"

namespace mlir {
namespace sdy {

using SourceToTargetsMap =
    llvm::SmallDenseMap<EdgeValueRefAttr, llvm::DenseSet<EdgeValueRefAttr>>;
using AxisToPropagationEdgeMap =
    llvm::SmallDenseMap<AxisRefAttr, SourceToTargetsMap>;
using StepToAxisPropagationDetailsMap =
    DenseMap<int64_t, AxisToPropagationEdgeMap>;

using TargetToPropagationEdgeMap =
    llvm::DenseMap<EdgeValueRefAttr, PropagationEdge>;
using SourceToTargetToPropagationEdgeMap =
    llvm::DenseMap<EdgeValueRefAttr,
                   llvm::DenseMap<EdgeValueRefAttr, PropagationEdge>>;
using AxisToPairPropagationEdgeMap =
    llvm::DenseMap<AxisRefAttr, SourceToTargetToPropagationEdgeMap>;

namespace {

// The map from factor to edge source for operands and results.
struct FactorsToEdgeMap {
  llvm::SmallVector<AxisToEdgeMap> operands, results;
};

// Finds what operand/result the new sharding axes came from for a given
// `factorIndex`.
std::optional<int64_t> findNewAxisRefMatch(
    ArrayRef<AxisRefAttr> newAxisRefs, int64_t factorIndex,
    ArrayRef<TensorFactorShardings> oldTensorFactorShardings) {
  for (auto [valueIndex, tensorFactorSharding] :
       llvm::enumerate(oldTensorFactorShardings)) {
    auto oldAxisRefsIt =
        tensorFactorSharding.factorIndexToSharding.find(factorIndex);
    if (oldAxisRefsIt != tensorFactorSharding.factorIndexToSharding.end() &&
        isAxisListPrefixOf(newAxisRefs, oldAxisRefsIt->second.axisRefs) !=
            PrefixStatus::NOT_A_PREFIX) {
      return valueIndex;
    }
  }
  return std::nullopt;
}

// Creates a map from factor to edge source for operands and results.
//
// This only saves any newly introduced factor shardings, not any pre-existing
// ones. So if no operand/result sharding changes, the map will be empty.
FactorsToEdgeMap createSourceMap(
    const ShardingProjection& oldShardingProjection,
    const ShardingProjection& newShardingProjection,
    OpShardingRuleAttr shardingRule, MeshAttr mesh,
    const int64_t propagationStep) {
  FactorsToEdgeMap axisToEdgeMap{
      llvm::SmallVector<AxisToEdgeMap>(oldShardingProjection.getNumOperands(),
                                       AxisToEdgeMap()),
      llvm::SmallVector<AxisToEdgeMap>(oldShardingProjection.getNumResults(),
                                       AxisToEdgeMap())};

  // Saves the `axisRefs` to the specified `valueSourceMap` of
  // `axisToEdgeMap`.
  auto saveEdges = [&](ArrayRef<AxisRefAttr> newAxisRefs,
                       ArrayRef<AxisRefAttr> oldAxisRefs, EdgeNode source,
                       EdgeNode target, AxisToEdgeMap& valueSourceMap) {
    // To avoid iterating over all the new axes, only compare the very last old
    // axis (since there could have been a sub-axis update) and then the
    // trailing new axes.
    int64_t oldAxisIndex = oldAxisRefs.size() - 1;
    if (!oldAxisRefs.empty() &&
        oldAxisRefs[oldAxisIndex] != newAxisRefs[oldAxisIndex]) {
      valueSourceMap.try_emplace(
          newAxisRefs[oldAxisIndex],
          PropagationEdge{source, target, propagationStep});
    }
    for (AxisRefAttr axisRef : newAxisRefs.drop_front(oldAxisRefs.size())) {
      valueSourceMap.try_emplace(
          axisRef, PropagationEdge{source, target, propagationStep});
    }
  };

  auto visitValue = [&](const TensorFactorShardings& oldValue,
                        const TensorFactorShardings& newValue,
                        EdgeNodeType valueType, int64_t valueIndex,
                        TensorMappingAttr tensorMapping,
                        llvm::SmallVector<AxisToEdgeMap>& valueSourceMap) {
    for (DimMappingAttr dimMapping : tensorMapping.getDimMappings()) {
      AxisRefAttr previousAxis;
      for (int64_t factorIndex : dimMapping.getFactorIndices()) {
        const FactorSharding& oldFactorSharding =
            oldValue.factorIndexToSharding.at(factorIndex);
        const FactorSharding& newFactorSharding =
            newValue.factorIndexToSharding.at(factorIndex);
        if (oldFactorSharding.axisRefs == newFactorSharding.axisRefs) {
          // No new axes introduced.
          continue;
        }
        // This factor sharding has changed, let's find who changed it.
        //
        // But first merge any sub-axes.
        AxisRefAttr lastNewAxis = newFactorSharding.axisRefs.back();
        if (previousAxis && previousAxis.canMerge(lastNewAxis)) {
          valueSourceMap[valueIndex].erase(previousAxis);
          lastNewAxis = previousAxis.merge(lastNewAxis, mesh);
        }
        previousAxis = newFactorSharding.axisRefs.back();
        SmallVector<AxisRefAttr> newlyIntroducedAxes =
            newFactorSharding.axisRefs;
        newlyIntroducedAxes.back() = lastNewAxis;
        if (std::optional<int64_t> operandSource =
                findNewAxisRefMatch(newFactorSharding.axisRefs, factorIndex,
                                    oldShardingProjection.getOperands())) {
          saveEdges(newlyIntroducedAxes, oldFactorSharding.axisRefs,
                    EdgeNode{EdgeNodeType::OPERAND, *operandSource},
                    EdgeNode{valueType, valueIndex},
                    valueSourceMap[valueIndex]);
        } else if (std::optional<int64_t> resultSource = findNewAxisRefMatch(
                       newFactorSharding.axisRefs, factorIndex,
                       oldShardingProjection.getResults())) {
          saveEdges(newlyIntroducedAxes, oldFactorSharding.axisRefs,
                    EdgeNode{EdgeNodeType::RESULT, *resultSource},
                    EdgeNode{valueType, valueIndex},
                    valueSourceMap[valueIndex]);
        }
      }
    }
  };

  for (auto [i, packedOperands] :
       llvm::enumerate(llvm::zip_equal(oldShardingProjection.getOperands(),
                                       newShardingProjection.getOperands()))) {
    auto [oldOperand, newOperand] = packedOperands;
    visitValue(oldOperand, newOperand, EdgeNodeType::OPERAND, i,
               shardingRule.getOperandMapping(i), axisToEdgeMap.operands);
  }
  for (auto [i, packedResults] :
       llvm::enumerate(llvm::zip_equal(oldShardingProjection.getResults(),
                                       newShardingProjection.getResults()))) {
    auto [oldResult, newResult] = packedResults;
    visitValue(oldResult, newResult, EdgeNodeType::RESULT, i,
               shardingRule.getResultMapping(i), axisToEdgeMap.results);
  }

  return axisToEdgeMap;
}

std::string manualComputationOriginName(OriginShardingType type, StringRef name,
                                        int64_t index) {
  switch (type) {
    case OriginShardingType::MC_INPUT: {
      return llvm::formatv("{0}_input: {1}", name, index);
    }
    case OriginShardingType::MC_OUTPUT: {
      return llvm::formatv("{0}_output: {1}", name, index);
    }
    default:
      unreachableFormatv(
          "Passed in type {0} for manual computation origin name. Only "
          "MC_INPUT and MC_OUTPUT are supported.",
          type);
  }
  llvm_unreachable("unknown OriginShardingType");
}

std::string manualComputationOriginName(OriginShardingType type,
                                        int64_t sourceId, int64_t index) {
  return manualComputationOriginName(
      type, llvm::formatv("mc_{0}", sourceId).str(), index);
}

// Converts the `source` to a `StringAttr`.
StringAttr shardingOriginToString(OriginSharding source, MLIRContext* context) {
  std::string typeString;
  switch (source.type) {
    case OriginShardingType::INPUT: {
      typeString = "input";
      break;
    }
    case OriginShardingType::CONSTRAINT: {
      return StringAttr::get(context,
                             llvm::formatv("constraint_{0}", source.sourceId));
    }
    case OriginShardingType::OUTPUT: {
      typeString = "output";
      break;
    }
    case OriginShardingType::MC_INPUT:
    case OriginShardingType::MC_OUTPUT: {
      return StringAttr::get(
          context, manualComputationOriginName(source.type, source.sourceId,
                                               source.index));
    }
  }
  return StringAttr::get(context,
                         llvm::formatv("{0}: {1}", typeString, source.index));
}

// Avoid printing the string with escaping quotes, aka "\22".
void eraseDoubleQuotesInAxisRefString(std::string& axisRefString) {
  axisRefString.erase(remove(axisRefString.begin(), axisRefString.end(), '"'),
                      axisRefString.end());
}

// Create a list of entries from the `axisToOriginSharding` map to save as a
// `DictionaryAttr`.
SmallVector<NamedAttribute> createOriginShardingEntries(
    const AxisToOriginShardingMap& axisToOriginSharding, MLIRContext* context) {
  SmallVector<NamedAttribute> entries;
  entries.reserve(axisToOriginSharding.size());
  for (const auto& [axisRef, shardingOrigin] : axisToOriginSharding) {
    std::string axisRefString = axisRef.toString();
    eraseDoubleQuotesInAxisRefString(axisRefString);
    entries.emplace_back(
        NamedAttribute(StringAttr::get(context, axisRefString),
                       shardingOriginToString(shardingOrigin, context)));
  }
  return entries;
}

// Gets the existing `kShardingOriginsAttr` on the `op` or creates a new
// `ArrayAttr` with `op->getNumResults()` dictionaries.
SmallVector<Attribute> getOriginShardingDicts(Operation* op, Builder& builder) {
  auto resultDicts = op->getAttrOfType<ArrayAttr>(kShardingOriginsAttr);
  if (!resultDicts) {
    SmallVector<Attribute> newResultDicts(op->getNumResults(),
                                          builder.getDictionaryAttr({}));
    resultDicts = builder.getArrayAttr(newResultDicts);
  }
  return SmallVector<Attribute>(resultDicts.getValue());
}

// Gets the `OpOperand` of the `value` in the `funcOp` terminator if the Value
// is used in the terminator. Else returns `nullptr`.
OpOperand* getTerminatorOperand(Value value, func::FuncOp funcOp) {
  ArrayRef<OpOperand> terminatorOperands =
      getBodyTerminator(funcOp)->getOpOperands();
  if (auto it = llvm::find_if(value.getUses(),
                              [&](const OpOperand& use) {
                                return llvm::is_contained(terminatorOperands,
                                                          use);
                              });
      it != value.getUses().end()) {
    return it.getOperand();
  }
  return nullptr;
}

// Saves the originating sharding debug information on each `Value` in
// `valueToOriginShardingMap`.
void saveShardingOriginsOnModule(
    MLIRContext* context,
    const ValueToOriginShardingMap& valueToOriginShardingMap) {
  Builder builder(context);
  for (auto& [value, axisToOriginSharding] : valueToOriginShardingMap) {
    Operation* owningOp = getOwningOp(value);

    func::FuncOp funcOp = getEnclosingOfType<func::FuncOp>(owningOp);

    // TODO(bartchr): Swap the map to store `ValueOrFuncResult` to avoid having
    // to do this terminator finding logic just to set the func result attr.
    OpOperand* terminatorOperand = getTerminatorOperand(value, funcOp);

    SmallVector<NamedAttribute> entries =
        createOriginShardingEntries(axisToOriginSharding, context);

    if (terminatorOperand) {
      int64_t operandNumber = terminatorOperand->getOperandNumber();
      funcOp.setResultAttr(operandNumber, kShardingOriginsAttr,
                           builder.getDictionaryAttr(entries));
    }
    TypeSwitch<Operation*, void>(owningOp)
        .Case([&, value = value](func::FuncOp funcOp) {
          funcOp.setArgAttr(cast<BlockArgument>(value).getArgNumber(),
                            kShardingOriginsAttr,
                            builder.getDictionaryAttr(entries));
        })
        .Case<ShardingConstraintOp, DataFlowEdgeOp>([&](Operation* op) {
          op->setAttr(kShardingOriginsAttr, builder.getDictionaryAttr(entries));
        })
        .Default([&, value = value](Operation* op) {
          auto result = cast<OpResult>(value);
          // Need to handle the case where the generic `op` has multiple
          // results, so multiple dictionaries.
          SmallVector<Attribute> newResultDicts =
              getOriginShardingDicts(op, builder);
          newResultDicts[result.getResultNumber()] =
              builder.getDictionaryAttr(entries);
          op->setAttr(kShardingOriginsAttr,
                      builder.getArrayAttr(newResultDicts));
        });
  }
}

PropagationEdgesAttr createPropagationEdges(Operation* op,
                                            const AxisToEdgesMap& axisToEdges,
                                            MLIRContext* context) {
  Builder builder(context);
  StepToAxisPropagationDetailsMap perStepEdgesForAxis;

  // Build a temporary map to keep track of the edge with the minimum step
  // index for each source/target/axis combination. Due to sharding constraints
  // we have logic to specifically add edges outside of propagation. If similar
  // edges are then re-included during propagation, we need to filter them out.
  AxisToPairPropagationEdgeMap minStepEdges;
  for (const auto& [axisRef, edges] : axisToEdges) {
    for (const PropagationEdge& edge : edges) {
      auto sourceAttr =
          EdgeValueRefAttr::get(context, edge.source.type, edge.source.index);
      auto targetAttr =
          EdgeValueRefAttr::get(context, edge.target.type, edge.target.index);
      SourceToTargetToPropagationEdgeMap& sourceMap = minStepEdges[axisRef];
      TargetToPropagationEdgeMap& targetMap = sourceMap[sourceAttr];
      auto [it, inserted] = targetMap.try_emplace(targetAttr, edge);
      if (!inserted) {
        if (edge.propagationStep < it->second.propagationStep) {
          it->second = edge;
        }
      }
    }
  }

  // Regroup the edges (with the minimum step index per Axis) by step index.
  for (const auto& [axisRef, sourceMap] : minStepEdges) {
    for (const auto& [sourceAttr, targetMap] : sourceMap) {
      for (const auto& [targetAttr, edge] : targetMap) {
        perStepEdgesForAxis[edge.propagationStep][axisRef][sourceAttr].insert(
            targetAttr);
      }
    }
  }

  SmallVector<PropagationOneStepAttr> perStepEdges;
  for (const auto& [step, edgesForAxis] : perStepEdgesForAxis) {
    SmallVector<AxisToPropagationDetailsAttr> axisEntries;
    for (const auto& [axisRef, edges] : edgesForAxis) {
      for (const auto& [source, targets] : edges) {
        // Sort the targets for deterministic ordering in the output attr.
        SmallVector<EdgeValueRefAttr> targetsArray(targets.begin(),
                                                   targets.end());
        llvm::stable_sort(targetsArray,
                          [](EdgeValueRefAttr a, EdgeValueRefAttr b) {
                            if (a.getType() == b.getType()) {
                              return a.getIndex() < b.getIndex();
                            }
                            return a.getType() < b.getType();
                          });
        AxisToPropagationDetailsAttr axisToPropagationDetails =
            AxisToPropagationDetailsAttr::get(context, axisRef, source,
                                              targetsArray);
        axisEntries.push_back(axisToPropagationDetails);
      }
    }
    // Sort the axes by name for deterministic ordering in the output attr.
    llvm::stable_sort(axisEntries, [](AxisToPropagationDetailsAttr a,
                                      AxisToPropagationDetailsAttr b) {
      return a.getAxisName() < b.getAxisName();
    });
    perStepEdges.push_back(
        PropagationOneStepAttr::get(context, step, axisEntries));
  }

  // Sort the edges by step index.
  llvm::stable_sort(perStepEdges,
                    [](PropagationOneStepAttr a, PropagationOneStepAttr b) {
                      return a.getStepIndex() < b.getStepIndex();
                    });
  return PropagationEdgesAttr::get(context, perStepEdges);
}

// Saves the originating sharding debug information on each `op` in
// `mappings->operationToEdgesMap`.
//
// This works by having each `Operation*` save a source/target edge, which is
// always composed of at least one operand. This is because results
// can be used several times, but an operand only ever has one defining op. So
// these edges always look "backwards" - never forwards towards a use of a
// result.
//
// As such, the `FuncOp` args don't contain edge source information: only the
// ops that use them.
void saveEdgesOnModule(MLIRContext* context,
                       const OperationToEdgesMap& operationToEdgesMap) {
  Builder builder(context);
  for (auto [op, axisToEdges] : operationToEdgesMap) {
    if (isa<func::FuncOp>(op)) {
      continue;
    }
    PropagationEdgesAttr propagationEdges =
        createPropagationEdges(op, axisToEdges, context);
    if (!propagationEdges.empty()) {
      op->setAttr(kPropagationEdgesAttr, propagationEdges);
    }
  }
}

// Saves the edge source sharding debug information on the result attrs of
// `funcOp`.
//
// Since only the uses of a sharding save the edge, for `FuncOp` results which
// have been updated, we save the edges in each result's `resultAttr`. If the
// function has multiple results, then each `edge_source` on the func result
// attributes will have index 0. This is because of how propagation works with
// running propagation on each returned result. Having them have the right index
// would make sense if the `sdy.edge_sources` were saved as a top level
// attribute on the func, but since one is saved per result, then an index of 0
// makes most sense.
void saveEdgesOnFuncResults(func::FuncOp funcOp,
                            const FuncResultToEdgesMap& funcResultToEdgesMap) {
  for (auto [funcOp, resultToEdgesMap] : funcResultToEdgesMap) {
    for (auto [resultIndex, axisToEdgesMap] :
         llvm::enumerate(resultToEdgesMap)) {
      PropagationEdgesAttr propagationEdges =
          createPropagationEdges(funcOp, axisToEdgesMap, funcOp->getContext());
      if (!propagationEdges.empty()) {
        funcOp.setResultAttr(resultIndex, kPropagationEdgesAttr,
                             propagationEdges);
      }
    }
  }
}

// Saves the sharding origin information on the `value` to the `handler`.
void saveShardingOrigins(ValueToOriginShardingMap& valueToOriginShardingMap,
                         TensorShardingAttr sharding, OriginShardingType type,
                         Value value, int64_t valueIndex,
                         int64_t sourceId = 0) {
  if (!sharding) {
    return;
  }
  for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
    for (AxisRefAttr axisRef : dimSharding.getAxes()) {
      valueToOriginShardingMap[getShardableValue(value)].try_emplace(
          axisRef, OriginSharding{type, valueIndex, sourceId});
    }
  }
}

// Creates a new dictionary for `kShardingOriginsAttr` on the function inputs
// and outputs, setting the origin to `self` if the previous origin was the
// same as the `valueIndex` for the given `type`.
DictionaryAttr convertFuncOriginsToSelf(int64_t valueIndex,
                                        OriginShardingType type,
                                        DictionaryAttr dictAttr) {
  if (!dictAttr) {
    return {};
  }
  MLIRContext* context = dictAttr.getContext();
  StringAttr originName =
      shardingOriginToString(OriginSharding{type, valueIndex}, context);
  SmallVector<NamedAttribute> entries(dictAttr.getValue());
  for (auto& entry : entries) {
    if (cast<StringAttr>(entry.getValue()) == originName) {
      entry = NamedAttribute(entry.getName(), StringAttr::get(context, "self"));
    }
  }
  return DictionaryAttr::get(context, entries);
}

void setOpOriginsToSelf(Operation* op, StringRef originName) {
  // `op` may be nullptr when `DataFlowEdgeOp::lookup` returns nullptr, e.g.,
  // for non-shaped values such as `!stablehlo.token` in `ManualComputationOp`.
  if (!op) {
    return;
  }
  MLIRContext* context = op->getContext();
  if (auto dictAttr = op->getAttrOfType<DictionaryAttr>(kShardingOriginsAttr)) {
    SmallVector<NamedAttribute> entries(dictAttr.getValue());
    for (auto& entry : entries) {
      if (cast<StringAttr>(entry.getValue()) == originName) {
        entry =
            NamedAttribute(entry.getName(), StringAttr::get(context, "self"));
      }
    }
    op->setAttr(kShardingOriginsAttr, DictionaryAttr::get(context, entries));
  }
}

// For `ShardingConstraintOp`s and `FuncOp` inputs/outputs, instead of saying
// that the existing axes at the start came from `constraint_0` or `input: 0`,
// we say that they came from `self`. Then it's not circular/clearer to
// understand.
void overrideOriginsToSelf(ModuleOp moduleOp) {
  moduleOp.walk([&](ShardingConstraintOp shardingConstraintOp) {
    setOpOriginsToSelf(shardingConstraintOp,
                       shardingConstraintOp->getAttrOfType<StringAttr>(
                           kShardingOriginNameAttr));
  });
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    for (int64_t operandIndex = 0; operandIndex < funcOp.getNumArguments();
         ++operandIndex) {
      if (DictionaryAttr newDict = convertFuncOriginsToSelf(
              operandIndex, OriginShardingType::INPUT,
              funcOp.getArgAttrOfType<DictionaryAttr>(operandIndex,
                                                      kShardingOriginsAttr))) {
        funcOp.setArgAttr(operandIndex, kShardingOriginsAttr, newDict);
      }
    }
    for (int64_t resultIndex = 0; resultIndex < funcOp.getNumResults();
         ++resultIndex) {
      if (DictionaryAttr newDict = convertFuncOriginsToSelf(
              resultIndex, OriginShardingType::OUTPUT,
              funcOp.getResultAttrOfType<DictionaryAttr>(
                  resultIndex, kShardingOriginsAttr))) {
        funcOp.setResultAttr(resultIndex, kShardingOriginsAttr, newDict);
      }
    }
  }
  moduleOp.walk([&](ManualComputationOp manualComputationOp) {
    auto originName =
        manualComputationOp->getAttrOfType<StringAttr>(kShardingOriginNameAttr);
    for (BlockArgument blockArg :
         manualComputationOp.getBody().getArguments()) {
      setOpOriginsToSelf(DataFlowEdgeOp::lookup(blockArg),
                         manualComputationOriginName(
                             OriginShardingType::MC_INPUT,
                             originName.getValue(), blockArg.getArgNumber()));
    }
    for (OpResult result : manualComputationOp.getResults()) {
      setOpOriginsToSelf(DataFlowEdgeOp::lookup(result),
                         manualComputationOriginName(
                             OriginShardingType::MC_OUTPUT,
                             originName.getValue(), result.getResultNumber()));
    }
  });
}

int64_t maximumPropagationStep(ModuleOp moduleOp) {
  int64_t maxStep = -1;
  moduleOp.walk([&](Operation* op) {
    if (auto propagationEdges =
            op->getAttrOfType<PropagationEdgesAttr>(kPropagationEdgesAttr)) {
      for (auto propagationEdge : propagationEdges) {
        maxStep = std::max(maxStep, propagationEdge.getStepIndex());
      }
    }
  });
  return maxStep;
}

// Looks up the origin of `axisRef` in `axisToOriginSharding`, falling back to
// a containing or contained axis (e.g., when a full axis was split into a
// sub-axis by `ManualComputationOp` or a `(AC,)->(A, C)` reshape, or merged by
// a `(A, C)->(AC)` reshape).
std::optional<OriginSharding> findAxisOriginSharding(
    const AxisToOriginShardingMap& axisToOriginSharding, AxisRefAttr axisRef) {
  if (auto it = axisToOriginSharding.find(axisRef);
      it != axisToOriginSharding.end()) {
    return it->second;
  }
  for (auto [otherAxis, originSharding] : axisToOriginSharding) {
    if (otherAxis.contains(axisRef) || axisRef.contains(otherAxis)) {
      return originSharding;
    }
  }
  return std::nullopt;
}

// Copies origin entries for axes in `edgeAxes` from `src` to
// `edgeOp.getResult()`. Returns true if any new axis origin was inserted.
bool copyMatchingOrigins(Value src, FuncDataFlowEdgeOp edgeOp,
                         ArrayRef<AxisRefAttr> edgeAxes,
                         ValueToOriginShardingMap& valueToOriginShardingMap) {
  Value srcKey = getShardableValue(src);
  if (!srcKey) {
    return false;
  }
  auto srcIt = valueToOriginShardingMap.find(srcKey);
  if (srcIt == valueToOriginShardingMap.end()) {
    return false;
  }
  // Buffer entries before indexing `valueToOriginShardingMap` since insertion
  // can rehash the DenseMap and invalidate `srcIt`.
  SmallVector<std::pair<AxisRefAttr, OriginSharding>> toInsert;
  for (AxisRefAttr axisRef : edgeAxes) {
    if (std::optional<OriginSharding> origin =
            findAxisOriginSharding(srcIt->second, axisRef)) {
      toInsert.emplace_back(axisRef, *origin);
    }
  }
  if (toInsert.empty()) {
    return false;
  }
  AxisToOriginShardingMap& dstMap =
      valueToOriginShardingMap[edgeOp.getResult()];
  bool changed = false;
  for (const auto& [axisRef, origin] : toInsert) {
    changed |= dstMap.try_emplace(axisRef, origin).second;
  }
  return changed;
}

// Seeds `valueToOriginShardingMap` for `FuncDataFlowEdgeOp`s that already carry
// a sharding (e.g., from `AddFuncDataFlowEdgesPass` or prior import passes) by
// copying matching-axis origins from their operands and call-boundary sources.
void seedFuncDataFlowEdgeOrigins(
    ModuleOp moduleOp, ValueToOriginShardingMap& valueToOriginShardingMap) {
  struct ShardedEdge {
    FuncDataFlowEdgeOp edgeOp;
    SmallVector<AxisRefAttr> axes;
  };
  SmallVector<ShardedEdge> shardedEdges;
  llvm::SmallDenseSet<Value> shardedEdgeValues;
  for (func::FuncOp funcOp : moduleOp.getOps<func::FuncOp>()) {
    funcOp.walk([&](FuncDataFlowEdgeOp edgeOp) {
      TensorShardingAttr sharding = getSharding(edgeOp);
      if (!sharding) {
        return;
      }
      SmallVector<AxisRefAttr> axes;
      for (DimensionShardingAttr dimSharding : sharding.getDimShardings()) {
        llvm::append_range(axes, dimSharding.getAxes());
      }
      if (axes.empty()) {
        return;
      }
      shardedEdgeValues.insert(edgeOp.getResult());
      shardedEdges.push_back(ShardedEdge{edgeOp, std::move(axes)});
    });
  }
  if (shardedEdges.empty()) {
    return;
  }

  SymbolTable symbolTable(moduleOp);
  llvm::SmallDenseMap<func::FuncOp, SmallVector<func::CallOp>> calleeToCalls;
  for (func::FuncOp funcOp : moduleOp.getOps<func::FuncOp>()) {
    funcOp.walk([&](func::CallOp callOp) {
      if (func::FuncOp callee =
              symbolTable.lookup<func::FuncOp>(callOp.getCallee())) {
        calleeToCalls[callee].push_back(callOp);
      }
    });
  }

  llvm::SmallDenseMap<Value, SmallVector<size_t>> dependents;
  SmallVector<size_t> worklist;
  SmallVector<bool> inWorklist(shardedEdges.size(), false);

  auto enqueueIfChanged = [&](size_t idx, bool changed) {
    if (changed && !inWorklist[idx]) {
      inWorklist[idx] = true;
      worklist.push_back(idx);
    }
  };

  for (size_t i = 0; i < shardedEdges.size(); ++i) {
    FuncDataFlowEdgeOp edgeOp = shardedEdges[i].edgeOp;
    ArrayRef<AxisRefAttr> edgeAxes = shardedEdges[i].axes;
    Value operand = edgeOp.getOperand();
    bool seeded = false;

    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
      auto funcOp =
          dyn_cast_or_null<func::FuncOp>(blockArg.getOwner()->getParentOp());
      if (!funcOp || !blockArg.getOwner()->isEntryBlock()) {
        continue;
      }
      seeded |= copyMatchingOrigins(operand, edgeOp, edgeAxes,
                                    valueToOriginShardingMap);
      int64_t argNum = blockArg.getArgNumber();
      if (auto callsIt = calleeToCalls.find(funcOp);
          callsIt != calleeToCalls.end()) {
        for (func::CallOp callOp : callsIt->second) {
          Value src = callOp.getOperand(argNum);
          if (shardedEdgeValues.contains(src)) {
            dependents[src].push_back(i);
          } else {
            seeded |= copyMatchingOrigins(src, edgeOp, edgeAxes,
                                          valueToOriginShardingMap);
          }
        }
      }
    } else if (auto callOp = operand.getDefiningOp<func::CallOp>()) {
      seeded |= copyMatchingOrigins(operand, edgeOp, edgeAxes,
                                    valueToOriginShardingMap);
      func::FuncOp callee =
          symbolTable.lookup<func::FuncOp>(callOp.getCallee());
      if (callee && !callee.isExternal() && callee.getBody().hasOneBlock()) {
        if (auto returnOp = dyn_cast_or_null<func::ReturnOp>(
                callee.getBody().front().getTerminator())) {
          Value src =
              returnOp.getOperand(cast<OpResult>(operand).getResultNumber());
          if (shardedEdgeValues.contains(src)) {
            dependents[src].push_back(i);
          } else {
            seeded |= copyMatchingOrigins(src, edgeOp, edgeAxes,
                                          valueToOriginShardingMap);
          }
        }
      }
    }
    enqueueIfChanged(
        i, seeded || valueToOriginShardingMap.contains(edgeOp.getResult()));
  }

  while (!worklist.empty()) {
    size_t srcIdx = worklist.pop_back_val();
    inWorklist[srcIdx] = false;
    Value srcVal = shardedEdges[srcIdx].edgeOp.getResult();
    auto it = dependents.find(srcVal);
    if (it == dependents.end()) {
      continue;
    }
    for (size_t dstIdx : it->second) {
      enqueueIfChanged(dstIdx,
                       copyMatchingOrigins(srcVal, shardedEdges[dstIdx].edgeOp,
                                           shardedEdges[dstIdx].axes,
                                           valueToOriginShardingMap));
    }
  }
}

// Sets up `valueToOriginShardingMap` with the initial sharding origin
// information on the `moduleOp`.
//
// The `SourceShardingHandler` will keep `valueToOriginShardingMap` up to date
// with the origin sharding information on the module during the propagation
// rewrite patterns.
void prepareShardingOriginsHandler(
    ModuleOp moduleOp, ValueToOriginShardingMap& valueToOriginShardingMap) {
  MLIRContext* context = moduleOp.getContext();
  // Build the initial sharding origin map.
  // NOTE: all `ManualComputationOp`s and `ShardingConstraintOp`s will have a
  // unique source name, no matter if they aren't in the same `FuncOp`.
  int64_t sourceId = 0;
  moduleOp.walk([&](ShardingConstraintOp shardingConstraintOp) {
    saveShardingOrigins(valueToOriginShardingMap,
                        shardingConstraintOp.getSharding(),
                        OriginShardingType::CONSTRAINT,
                        shardingConstraintOp.getResult(), 0, sourceId);
    shardingConstraintOp->setAttr(
        kShardingOriginNameAttr,
        shardingOriginToString(OriginSharding{OriginShardingType::CONSTRAINT,
                                              /*index=*/0, sourceId},
                               context));

    // Handle operand of ShardingConstraintOp. Skip `FuncDataFlowEdgeOp` because
    // `ApplyShardingConstraintsPass` never writes a constraint's sharding onto
    // it (it replaces uses with the constraint op instead), so any existing
    // sharding on it comes from the function/call boundary.
    Value operand = shardingConstraintOp.getOperand();
    if (!operand.getDefiningOp<FuncDataFlowEdgeOp>()) {
      if (TensorShardingAttr operandSharding = getSharding(operand)) {
        // valueIndex is always 0 because ShardingConstraintOp can have only
        // operand.
        saveShardingOrigins(valueToOriginShardingMap, operandSharding,
                            OriginShardingType::CONSTRAINT, operand,
                            /*valueIndex=*/0, sourceId);
      }
    }
    ++sourceId;
  });
  sourceId = 0;
  moduleOp.walk([&](ManualComputationOp manualComputationOp) {
    for (auto [i, sharding] :
         llvm::enumerate(manualComputationOp.getInShardings().getShardings())) {
      // Assuming that the edges live as the only use of the block arguments.
      auto edge =
          DataFlowEdgeOp::lookup(manualComputationOp.getBody().getArgument(i));
      if (!edge) {
        continue;
      }
      saveShardingOrigins(valueToOriginShardingMap, sharding,
                          OriginShardingType::MC_INPUT, edge.getResult(), i,
                          sourceId);

      // Handle input sources of ManualComputationOp. Skip `FuncDataFlowEdgeOp`
      // for the same reason as `ShardingConstraintOp`.
      if (edge.getSources().size() == 1) {
        Value src = edge.getSources().front();
        if (!src.getDefiningOp<FuncDataFlowEdgeOp>()) {
          if (TensorShardingAttr srcSharding = getSharding(src)) {
            saveShardingOrigins(valueToOriginShardingMap, srcSharding,
                                OriginShardingType::MC_INPUT, src, i, sourceId);
          }
        }
      }
    }
    for (auto [i, sharding] : llvm::enumerate(
             manualComputationOp.getOutShardings().getShardings())) {
      // Assuming that the edges live as the only use of the op results.
      auto edge = DataFlowEdgeOp::lookup(manualComputationOp.getResult(i));
      if (!edge) {
        continue;
      }
      saveShardingOrigins(valueToOriginShardingMap, sharding,
                          OriginShardingType::MC_OUTPUT, edge.getResult(), i,
                          sourceId);
    }
    manualComputationOp->setAttr(
        kShardingOriginNameAttr,
        StringAttr::get(context, llvm::formatv("mc_{0}", sourceId)));
    ++sourceId;
  });

  // NOTE(bartchr): This assumes that we do not propagate across different
  // functions. As all func inputs/outputs have the same source name. Update
  // this if we do propagate across `FuncOp`s.
  // FuncOp walk has to be done after ShardingConstraintOp and
  // ManualComputationOp walks because the sharding origins of the func
  // inputs/outputs could be updated by the above walks.
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    for (BlockArgument arg : funcOp.getArguments()) {
      saveShardingOrigins(valueToOriginShardingMap, getSharding(arg),
                          OriginShardingType::INPUT, arg, arg.getArgNumber());
    }
    for (OpOperand& returnOperand : getBodyTerminatorOpOperands(funcOp)) {
      int64_t valueIndex = returnOperand.getOperandNumber();
      saveShardingOrigins(
          valueToOriginShardingMap, getFuncResultSharding(funcOp, valueIndex),
          OriginShardingType::OUTPUT, returnOperand.get(), valueIndex);
    }
  }
  seedFuncDataFlowEdgeOrigins(moduleOp, valueToOriginShardingMap);
}

// Sets up `funcResultToEdgesMap` for saving the edge source information
// on the `moduleOp`.
//
// The `SourceShardingHandler` will keep `funcResultToEdgesMap` up to date
// with the source sharding information on the module during the propagation
// rewrite patterns.
void prepareFuncResultToEdgesHandler(
    ModuleOp moduleOp, FuncResultToEdgesMap& funcResultToEdgesMap) {
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    funcResultToEdgesMap[funcOp] =
        SmallVector<AxisToEdgesMap>(funcOp.getNumResults());
  }
}

std::optional<OriginSharding> lookUpValueOriginSharding(
    Value value, AxisRefAttr axisRef,
    const ValueToOriginShardingMap& valueToOriginShardingMap) {
  // NOTE: need to call `getShardableValue` in case the operand/result is
  // part of a `ShardableDataFlowOpInterface` and the `Value` the sharding
  // lives on is a `DataFlowEdgeOp` instead of the `edge` itself.
  auto valueIt = valueToOriginShardingMap.find(getShardableValue(value));
  if (valueIt == valueToOriginShardingMap.end()) {
    SDY_LOG(WARNING) << "Couldn't find sharding origin for value";
    return std::nullopt;
  }
  if (std::optional<OriginSharding> origin =
          findAxisOriginSharding(valueIt->second, axisRef)) {
    return origin;
  }
  SDY_LOG(WARNING) << "Couldn't find sharding origin";
  return std::nullopt;
}

}  // namespace

ShardingDebugMappings::ShardingDebugMappings(bool debugShardingOrigins,
                                             bool debugPropagationEdgeSharding)
    : debugShardingOrigins(debugShardingOrigins),
      debugPropagationEdgeSharding(debugPropagationEdgeSharding) {}

SourceShardingHandler::SourceShardingHandler(ShardingDebugMappings* mappings)
    : mappings(mappings) {}

void SourceShardingHandler::operator()(function_ref<void()> transform,
                                       const tracing::Action& action) {
  // NOTE: need to call `transform` first so that the `newShardingProjection`
  // is up to date.
  transform();
  if (action.getTag() != SourceShardingAction::tag) {
    return;
  }

  auto sourceShardingAction = cast<SourceShardingAction>(action);
  if (!sourceShardingAction.anyUpdated) {
    return;
  }

  FactorsToEdgeMap factorsToEdges =
      createSourceMap(sourceShardingAction.oldShardingProjection,
                      sourceShardingAction.newShardingProjection,
                      sourceShardingAction.shardingRule,
                      sourceShardingAction.mesh, propagationStep);
  propagationStep++;
  // If the new and old shardings are different, something was propagated to it.
  // Find and save it.
  auto lookUpOriginSharding =
      [&](EdgeNode edgeNode,
          AxisRefAttr axisRef) -> std::optional<OriginSharding> {
    switch (edgeNode.type) {
      case EdgeNodeType::OPERAND:
        return lookUpValueOriginSharding(
            sourceShardingAction.operands[edgeNode.index], axisRef,
            mappings->valueToOriginShardingMap);
      case EdgeNodeType::RESULT:
        return lookUpValueOriginSharding(
            sourceShardingAction.results[edgeNode.index], axisRef,
            mappings->valueToOriginShardingMap);
    }
    llvm_unreachable("unknown EdgeNode");
  };

  auto updateMappings = [&](int64_t i, AxisRefAttr axisRef,
                            PropagationEdge edge, Value value) {
    if (mappings->debugPropagationEdgeSharding) {
      if (auto funcOp = dyn_cast<func::FuncOp>(sourceShardingAction.op)) {
        mappings->funcResultToEdgesMap[funcOp][i][axisRef].push_back(edge);
      } else {
        mappings->operationToEdgesMap[sourceShardingAction.op][axisRef]
            .push_back(edge);
      }
    }
    if (mappings->debugShardingOrigins) {
      if (std::optional<OriginSharding> originSharding =
              lookUpOriginSharding(edge.source, axisRef)) {
        mappings->valueToOriginShardingMap[getShardableValue(value)]
            .try_emplace(axisRef, *originSharding);
      }
    }
  };

  for (auto [i, operand] : llvm::enumerate(sourceShardingAction.operands)) {
    for (auto [axisRef, edge] : factorsToEdges.operands[i]) {
      updateMappings(i, axisRef, edge, operand);
    }
  }

  for (auto [i, result] : llvm::enumerate(sourceShardingAction.results)) {
    for (auto [axisRef, edge] : factorsToEdges.results[i]) {
      updateMappings(i, axisRef, edge, result);
    }
  }
}

void SourceShardingHandler::prepareHandler(ModuleOp moduleOp) {
  propagationStep = maximumPropagationStep(moduleOp) + 1;
  if (mappings->debugShardingOrigins) {
    prepareShardingOriginsHandler(moduleOp, mappings->valueToOriginShardingMap);
  }
  if (mappings->debugPropagationEdgeSharding) {
    prepareFuncResultToEdgesHandler(moduleOp, mappings->funcResultToEdgesMap);
  }
  if (mappings->debugShardingOrigins ||
      mappings->debugPropagationEdgeSharding) {
    moduleOp->getContext()->registerActionHandler(*this);
  }
}

void SourceShardingHandler::saveOnModule(ModuleOp moduleOp) {
  MLIRContext* context = moduleOp.getContext();
  if (mappings->debugShardingOrigins ||
      mappings->debugPropagationEdgeSharding) {
    context->registerActionHandler(nullptr);
  }
  if (mappings->debugShardingOrigins) {
    saveShardingOriginsOnModule(context, mappings->valueToOriginShardingMap);
    overrideOriginsToSelf(moduleOp);
  }
  if (mappings->debugPropagationEdgeSharding) {
    saveEdgesOnModule(context, mappings->operationToEdgesMap);
    for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
      saveEdgesOnFuncResults(funcOp, mappings->funcResultToEdgesMap);
    }
  }
}

namespace {

// Looks for the debug info dictionary on the `dataFlowEdgeOp` called
// `debugAttrName` and pushes it back to the `debugInfoDict`. If the dictionary
// doesn't exist, pushes an empty dictionary.
void pushBackDictionaryToDebugInfo(DataFlowEdgeOp dataFlowEdgeOp,
                                   StringRef debugAttrName,
                                   SmallVector<Attribute>& debugInfoDict,
                                   IRRewriter& rewriter) {
  assert(dataFlowEdgeOp);
  if (auto edgeDebugInfo =
          dataFlowEdgeOp->getAttrOfType<DictionaryAttr>(debugAttrName)) {
    debugInfoDict.push_back(edgeDebugInfo);
  } else {
    debugInfoDict.push_back(rewriter.getDictionaryAttr({}));
  }
}

// Looks for the PropagationEdgesAttr on the `dataFlowEdgeOp` called
// `debugAttrName` and pushes it back to the `debugInfoDict` if there are
// any propagation edges.
void pushBackPropagationEdgesToDebugInfo(DataFlowEdgeOp dataFlowEdgeOp,
                                         StringRef debugAttrName,
                                         SmallVector<Attribute>& debugInfoDict,
                                         IRRewriter& rewriter) {
  assert(dataFlowEdgeOp);
  if (auto edgeDebugInfo =
          dataFlowEdgeOp->getAttrOfType<PropagationEdgesAttr>(debugAttrName)) {
    if (!edgeDebugInfo.empty()) {
      debugInfoDict.push_back(edgeDebugInfo);
      return;
    }
  }
  debugInfoDict.push_back(
      PropagationEdgesAttr::get(rewriter.getContext(), {}));
}

}  // namespace

void saveDebugInfoDictsFromDataFlowEdges(ValueRange edgeOwners, Operation* op,
                                         bool sinkDebugShardingOrigins,
                                         bool sinkDebugPropagationEdgeSharding,
                                         EdgeNodeType edgeNodeType,
                                         IRRewriter& rewriter) {
  if (!sinkDebugShardingOrigins && !sinkDebugPropagationEdgeSharding) {
    return;
  }

  SmallVector<Attribute> originShardingDicts;
  if (sinkDebugShardingOrigins) {
    originShardingDicts.reserve(edgeOwners.size());
  }
  SmallVector<Attribute> propagationEdgeDicts;
  if (sinkDebugPropagationEdgeSharding) {
    propagationEdgeDicts.reserve(edgeOwners.size());
  }

  for (Value edgeOwner : edgeOwners) {
    if (auto dataFlowEdgeOp = DataFlowEdgeOp::lookup(edgeOwner)) {
      if (sinkDebugShardingOrigins) {
        pushBackDictionaryToDebugInfo(dataFlowEdgeOp, kShardingOriginsAttr,
                                      originShardingDicts, rewriter);
      }
      if (sinkDebugPropagationEdgeSharding) {
        pushBackPropagationEdgesToDebugInfo(dataFlowEdgeOp,
                                            kPropagationEdgesAttr,
                                            propagationEdgeDicts, rewriter);
      }
    }
  }

  if (sinkDebugShardingOrigins) {
    op->setAttr(edgeNodeType == EdgeNodeType::OPERAND
                    ? kBlockArgShardingOriginsAttr
                    : kResultShardingOriginsAttr,
                rewriter.getArrayAttr(originShardingDicts));
  }
  if (sinkDebugPropagationEdgeSharding) {
    op->setAttr(edgeNodeType == EdgeNodeType::OPERAND
                    ? kBlockArgPropagationEdgesAttr
                    : kResultPropagationEdgesAttr,
                rewriter.getArrayAttr(propagationEdgeDicts));
  }
}

}  // namespace sdy
}  // namespace mlir
