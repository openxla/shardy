/* Copyright 2025 The Shardy Authors.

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

#include "shardy/dialect/sdy/transforms/export/explicit_reshards_util.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/axis_list_ref.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_projection.h"

namespace mlir {
namespace sdy {

namespace {
// Returns the common axes per factor if the factor sharding is compatible.
// Otherwise, returns empty AxesPerFactor.
//
// The factor sharding is compatible if it satisfies:
// 1. Factors are sharded the same way across operands and results.
// 2. Factors that need replication are unsharded.
// 3. There is no overlap between the sharding axes across different factors,
//    and all axes across different factors can coexist.
//
// Assumes factor shardings do not have overflow axes.
AxesPerFactor getCompatibleFactorShardings(
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule) {
  AxesPerFactor commonAxesPerFactor(shardingRule.getNumFactors());
  SmallVector<AxisRefAttr> seenAxisRefs;
  for (int64_t factorIndex = 0; factorIndex < shardingRule.getNumFactors();
       ++factorIndex) {
    std::optional<ArrayRef<AxisRefAttr>> compatibleSharding =
        getCompatibleFactorSharding(shardingProjection, factorIndex);
    if (!compatibleSharding) {
      return {};
    }

    // Factors that need replication should be unsharded to be compatible.
    if (shardingRule.isNeedReplicationFactor(factorIndex)) {
      if (!compatibleSharding->empty()) {
        return {};
      }
      continue;
    }

    if (!canCoexistWithoutOverlap(*compatibleSharding, seenAxisRefs)) {
      return {};
    }

    commonAxesPerFactor[factorIndex] = llvm::to_vector(*compatibleSharding);
    seenAxisRefs.append(compatibleSharding->begin(), compatibleSharding->end());
  }

  return commonAxesPerFactor;
}

void insertExplicitReshardsOnOperand(
    Operation* op, const int64_t operandIndex,
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule, MeshOp meshOp, IRRewriter& rewriter) {
  auto operand = op->getOperand(operandIndex);
  auto newTensorSharding = shardingProjection.getOperand(operandIndex)
                               .createTensorShardingAttr(
                                   meshOp->getContext(),
                                   shardingRule.getOperandMapping(operandIndex),
                                   shardingRule.getFactorSizes(),
                                   meshOp.getName(), meshOp.getMesh());
  auto reshardOp =
      ReshardOp::create(rewriter, operand.getLoc(), operand, newTensorSharding);
  op->setOperand(operandIndex, reshardOp);
}

void insertExplicitReshardsOnResult(
    Operation* op, const int64_t resultIndex,
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule, MeshOp meshOp, IRRewriter& rewriter) {
  auto result = op->getResult(resultIndex);
  auto newTensorSharding =
      shardingProjection.getResult(resultIndex)
          .createTensorShardingAttr(meshOp->getContext(),
                                    shardingRule.getResultMapping(resultIndex),
                                    shardingRule.getFactorSizes(),
                                    meshOp.getName(), meshOp.getMesh());
  auto reshardOp = ReshardOp::create(
      rewriter, result.getLoc(), result,
      getOrCreateSharding(result, meshOp.getName(), /*closedIfMissing=*/true));
  rewriter.replaceAllUsesExcept(result, reshardOp, reshardOp);
  setSharding(result, newTensorSharding);
}

// Returns true if 'sharding' should be explicitly resharded to align with
// 'meshOp' even when factor shardings already agree (for an operand:
// resharding from 'sharding' onto 'meshOp' before the op; for a result:
// setting the op's result to 'meshOp' and resharding users back to
// 'sharding').
//
// Returns false for unannotated (null) shardings. When 'enableFullVersion' is
// true, returns false for non-RankedTensorType values (such as tokens) and
// true for any tensor mesh reference other than the symbol of 'meshOp'
// (including fully replicated shardings on other meshes) so the op stays on a
// single mesh; any communication-free cross-mesh optimization belongs
// downstream in collective lowering. Otherwise skips replicated shardings
// without unreduced axes and only checks device_ids inequality.
bool shouldReshardToCommonMesh(Type type, TensorShardingAttr sharding,
                               MeshOp meshOp, const SymbolTable& symbolTable,
                               const bool enableFullVersion) {
  if (!sharding) {
    return false;
  }
  SDY_CHECK(!isa<MeshAttr>(sharding.getMeshOrRef()))
      << "unexpected inlined mesh in export; run -sdy-lift-inlined-meshes";
  if (enableFullVersion) {
    if (!isa<RankedTensorType>(type)) {
      return false;
    }
    return sharding.getMeshName() != meshOp.getName();
  }
  // TODO(enver): Detect cases where two meshes are indeed equivalent when
  // device orders are different only on replicated axes, for example:
  // mesh1 = [x:2, y:2]
  // mesh2 = [x:2, y:2], device_ids=[1,0,3,2].
  // If we replicate along y and only use the x in sharding.
  return !isFullyReplicatedWithoutUnreducedAxes(sharding) &&
         sharding.getMesh(symbolTable).getDeviceIds() !=
             meshOp.getMesh().getDeviceIds();
}
}  // namespace

std::optional<ArrayRef<AxisRefAttr>> getCompatibleFactorSharding(
    const ShardingProjection& shardingProjection, int64_t factorIndex) {
  std::optional<ArrayRef<AxisRefAttr>> compatibleSharding;
  bool factorSeen = false;
  for (const TensorFactorShardings& tensorFactorSharding :
       llvm::concat<const TensorFactorShardings>(
           shardingProjection.getOperands(), shardingProjection.getResults())) {
    if (std::optional<ArrayRef<AxisRefAttr>> factorSharding =
            getFactorSharding(tensorFactorSharding, factorIndex)) {
      if (factorSeen) {
        if (compatibleSharding != factorSharding) {
          return std::nullopt;
        }
      } else {
        compatibleSharding = *factorSharding;
        factorSeen = true;
      }
    }
  }
  return compatibleSharding.value_or(ArrayRef<AxisRefAttr>());
}

void insertExplicitReshards(Operation* op,
                            ArrayRef<TensorShardingAttr> inShardings,
                            ArrayRef<TensorShardingAttr> outShardings,
                            const ShardingProjection& shardingProjection,
                            UpdateTensorShardings updateTensorShardings,
                            IRRewriter& rewriter,
                            OpShardingRuleAttr shardingRule,
                            const SymbolTable& symbolTable, MeshOp meshOp,
                            const bool enableFullVersion) {
  rewriter.setInsertionPoint(op);
  for (const auto& [operandIndex, operandSharding] :
       llvm::enumerate(inShardings)) {
    if (updateTensorShardings.updateOperands.test(operandIndex) ||
        shouldReshardToCommonMesh(op->getOperand(operandIndex).getType(),
                                  operandSharding, meshOp, symbolTable,
                                  enableFullVersion)) {
      insertExplicitReshardsOnOperand(op, operandIndex, shardingProjection,
                                      shardingRule, meshOp, rewriter);
    }
  }
  rewriter.setInsertionPointAfter(op);
  for (const auto& [resultIndex, resultSharding] :
       llvm::enumerate(outShardings)) {
    if (updateTensorShardings.updateResults.test(resultIndex) ||
        shouldReshardToCommonMesh(op->getResult(resultIndex).getType(),
                                  resultSharding, meshOp, symbolTable,
                                  enableFullVersion)) {
      insertExplicitReshardsOnResult(op, resultIndex, shardingProjection,
                                     shardingRule, meshOp, rewriter);
    }
  }
}

namespace {
struct FactorAxesPair {
  constexpr static int64_t kEmptyFactorIndex = -1;

  int64_t factorIndex = kEmptyFactorIndex;
  AxisListRef axes;

  FactorAxesPair(int64_t factorIndex, ArrayRef<AxisRefAttr> axisRefs)
      : factorIndex(factorIndex), axes(AxisListRef(axisRefs)) {}

  // TODO(enver): Define EmptyFactorAxesPair class with overloaded methods and
  // use it when the axes is empty.
  explicit FactorAxesPair(int64_t factorIndex) : factorIndex(factorIndex) {}
  FactorAxesPair() = default;

  bool operator<(const FactorAxesPair& rhs) const {
    if (factorIndex != rhs.factorIndex) {
      return factorIndex < rhs.factorIndex;
    }
    return axes < rhs.axes;
  }

  bool operator==(const FactorAxesPair& rhs) const {
    return factorIndex == rhs.factorIndex && axes == rhs.axes;
  }

  bool empty() const { return factorIndex == kEmptyFactorIndex; }

  bool isFullySharded(OpShardingRuleAttr shardingRule, MeshAttr mesh) const {
    return axes.getShardingSize(mesh) ==
           shardingRule.getFactorSizes()[factorIndex];
  }
};

struct FactorAxesPairInfo : public llvm::DenseMapInfo<FactorAxesPair> {
  static unsigned getHashValue(const FactorAxesPair& m) {
    return llvm::hash_combine(m.factorIndex, m.axes.toPair());
  }
  static bool isEqual(const FactorAxesPair& lhs, const FactorAxesPair& rhs) {
    return lhs == rhs;
  }

  static FactorAxesPair getEmptyKey() { return FactorAxesPair(); }
};

struct FactorAxesCandidate {
  FactorAxesPair factorAxes;
  // The total global size of the source tensors.
  int64_t totalGlobalSourceTensorSize = 0;
  // The size of axes to shard further. Hence, if the factor is already assigned
  // to axes A, and this factor-axes pair has axes B, the size of further
  // sharding is size(B)/size(A), and where A is a strict prefix of B.
  int64_t shardingSize = 0;
  int64_t factorTypePrecedence = 0;

  FactorAxesCandidate(FactorAxesPair factorAxes, int64_t shardingSize,
                      FactorType factorType)
      : factorAxes(factorAxes),
        shardingSize(shardingSize),
        factorTypePrecedence(precedence(factorType)) {}

  FactorAxesCandidate() = default;

  // Multi-level comparison.
  // 1. totalGlobalSourceTensorSize
  // 2. factorTypePrecedence
  // 3. shardingSize
  // 4. factorAxes: If A is a strict prefix of B, then A is smaller than B.
  bool operator<(const FactorAxesCandidate& rhs) const {
    auto makeComparisonTuple = [](const FactorAxesCandidate& candidate) {
      return std::make_tuple(candidate.totalGlobalSourceTensorSize,
                             candidate.factorTypePrecedence,
                             candidate.shardingSize, candidate.factorAxes);
    };
    return makeComparisonTuple(*this) < makeComparisonTuple(rhs);
  }

  // A candidate with a higher precedence will be preferred (given their source
  // tensor sizes are the same) to a candidate with a lower precedence when
  // finding the best candidate to extend the factor sharding assignment.
  int64_t precedence(FactorType factorType) const {
    switch (factorType) {
      case FactorType::kPassThrough:
        return 3;
      case FactorType::kReduction:
        return 2;
      case FactorType::kPermutation:
        return 1;
      case FactorType::kNeedReplication:
        return 0;
    }
  }

  bool empty() const { return factorAxes.empty(); }
};

// A container for FactorAxesCandidates where the order of iteration does not
// matter, and provides methods to insert and remove candidates in constant-time
// while maintaining the best candidate.
class FactorAxesCandidateBag {
 public:
  FactorAxesCandidateBag(MeshAttr mesh, OpShardingRuleAttr shardingRule)
      : factorSizes(shardingRule.getFactorSizes()),
        nonMinorMostFactors(shardingRule.getNumFactors()),
        mesh(mesh) {
    initFactorDependencies(shardingRule);
  }

  // Returns whether the bag is empty.
  bool empty() const { return candidates.empty(); }

  // Inserts a new candidate to the bag. Performs in constant-time.
  void insert(const FactorAxesPair& factorAxes,
              OpShardingRuleAttr shardingRule) {
    candidates.emplace_back(factorAxes, factorAxes.axes.getShardingSize(mesh),
                            shardingRule.getFactorType(factorAxes.factorIndex));
  }

  // Updates the sharding size of the one at index as the  product of the
  // sharding sizes of all individual axes excluding the `prefix`.
  //
  // Assumes `prefix` is a prefix of the axes of the candidate at index.
  void updateShardingSizeAt(const int64_t index,
                            const AxisListRef& prefix = AxisListRef()) {
    FactorAxesCandidate& candidate = candidates[index];
    candidate.shardingSize =
        candidate.factorAxes.axes.getExpandedShardingSize(mesh, prefix);
  }

  // TODO(enver): Optimize by grouping candidates on the same factors.
  void updateTotalGlobalSourceTensorSizes(
      const int64_t sourceFactorIndex,
      ArrayRef<AxisRefAttr> sourceFactorAxisRefs,
      const int64_t sourceTensorSize) {
    AxisListRef sourceFactorAxes(sourceFactorAxisRefs);
    for (FactorAxesCandidate& candidate : candidates) {
      FactorAxesPair& factorAxesPair = candidate.factorAxes;
      if (factorAxesPair.factorIndex == sourceFactorIndex &&
          (sourceFactorAxes == factorAxesPair.axes ||
           factorAxesPair.axes.strictPrefixOf(sourceFactorAxes))) {
        candidate.totalGlobalSourceTensorSize += sourceTensorSize;
      }
    }
  }

  FactorAxesCandidate findBestCandidate() const {
    FactorAxesCandidate bestCandidate;
    for (const FactorAxesCandidate& candidate : candidates) {
      // The axes on replication factors are distributed to batching dimensions
      // after the common axes are found for all non-replication factors.
      if (isValid(candidate)) {
        bestCandidate = std::max(bestCandidate, candidate);
      }
    }
    return bestCandidate;
  }

  void dropFactorDependencies(const int64_t factorIndex) {
    for (auto& [_, factorDependencies] : factorDependenciesMap) {
      factorDependencies.reset(factorIndex);
    }
  }

  // Removes candidate at index. Performs in constant-time. After the
  // operation, the candidates before the index keep being before the index, and
  // the candidates after the index (except the removed one) keep being after
  // the index. Assumes that the index is within the bounds and the removed one
  // is not the best one.
  //
  // Since the order of iteration does not matter, it simply swaps the candidate
  // at index with the last one, hence in the constant time.
  void removeAt(const int64_t index) {
    candidates[index] = candidates.back();
    candidates.pop_back();
  }

  // Returns the candidate at index. Performs in constant-time.
  FactorAxesCandidate& at(const int64_t index) { return candidates[index]; }
  // Returns the number of candidates in the bag.
  int64_t size() const { return candidates.size(); }
  bool isValid(const FactorAxesCandidate& candidate) const {
    const int64_t factorIndex = candidate.factorAxes.factorIndex;
    // Factors that are not minor most in every tensor dimension must be
    // divisible by the sharding size to avoid strided views.
    if (nonMinorMostFactors.test(factorIndex) &&
        factorSizes[factorIndex] %
                candidate.factorAxes.axes.getShardingSize(mesh) !=
            0) {
      return false;
    }
    auto it = factorDependenciesMap.find(factorIndex);
    return it == factorDependenciesMap.end() || it->second.none();
  }

 private:
  void initFactorDependencies(OpShardingRuleAttr shardingRule) {
    for (const TensorMappingAttr& tensorMapping :
         llvm::concat<const TensorMappingAttr>(
             shardingRule.getOperandMappings(),
             shardingRule.getResultMappings())) {
      for (DimMappingAttr dimMapping : tensorMapping.getDimMappings()) {
        ArrayRef<int64_t> factorIndices = dimMapping.getFactorIndices();
        for (int64_t index = 1; index < factorIndices.size(); index++) {
          int64_t factorIndex = factorIndices[index];
          int64_t dependsOn = factorIndices[index - 1];
          nonMinorMostFactors.set(dependsOn);
          factorDependenciesMap
              .try_emplace(factorIndex, shardingRule.getNumFactors())
              .first->second.set(dependsOn);
        }
      }
    }
  }

  // A factor is non-full if its sharding size is smaller than the size of the
  // factor. `factorDependenciesMap` is a map from factor indices to bitvectors,
  // each bitvector is associated with a factor f, and represents the set of
  // non-full factor indices that factor f depends on. A factor f depends on
  // factor g if two factors appear together in any tensor dimension, and g
  // appears immediately before f. This list is used to determine if a
  // factor-axes candidate is valid yet since a factor should not be sharded
  // until it does have zero dependencies, that is, all factors that appear, in
  // any tensor dimension, before the factor needs to be fully-sharded,
  // otherwise it would introduce a strided view which is not supported yet.
  // Note that a factor may depend on separate factors on separate dimensions,
  // hence it may depend on multiple factors.
  llvm::SmallDenseMap<int64_t, BitVector> factorDependenciesMap;
  ArrayRef<int64_t> factorSizes;
  // Factors that appear before another factor in at least one tensor dimension.
  BitVector nonMinorMostFactors;
  SmallVector<FactorAxesCandidate> candidates;
  // Used for recalculating sharding size of a candidate.
  MeshAttr mesh;
};

FactorAxesCandidateBag findFactorAxesCandidates(
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule, ArrayRef<int64_t> tensorSizes,
    MeshAttr mesh) {
  // TODO(enver): For two factor-axes pairs, if both have the same factor and
  // the same count, and one is the prefix of the other, drop the prefix one.

  // Count factor-axes pairs by iterating through each sharding, and for each
  // sharding, update candidate for the sharding and all its prefixes.
  DenseSet<FactorAxesPair, FactorAxesPairInfo> factorAxesPairs;
  for (const auto& [tensorSize, tensorFactorSharding] :
       llvm::zip_equal(tensorSizes, llvm::concat<const TensorFactorShardings>(
                                        shardingProjection.getOperands(),
                                        shardingProjection.getResults()))) {
    for (const auto& [factorIndex, factorSharding] :
         tensorFactorSharding.factorIndexToSharding) {
      ArrayRef<AxisRefAttr> axisRefs = factorSharding.axisRefs;
      while (!axisRefs.empty()) {
        factorAxesPairs.insert(FactorAxesPair(factorIndex, axisRefs));
        axisRefs = axisRefs.drop_back();
      }
    }
  }

  FactorAxesCandidateBag factorAxesCandidates(mesh, shardingRule);
  for (const FactorAxesPair& factorAxes : factorAxesPairs) {
    factorAxesCandidates.insert(factorAxes, shardingRule);
  }

  // Set total global source tensor sizes of candidates.
  for (const auto& [tensorSize, tensorFactorSharding] :
       llvm::zip_equal(tensorSizes, llvm::concat<const TensorFactorShardings>(
                                        shardingProjection.getOperands(),
                                        shardingProjection.getResults()))) {
    for (const auto& [factorIndex, factorSharding] :
         tensorFactorSharding.factorIndexToSharding) {
      factorAxesCandidates.updateTotalGlobalSourceTensorSizes(
          factorIndex, factorSharding.axisRefs, tensorSize);
    }
  }

  return factorAxesCandidates;
}

AxesPerFactor toAxesPerFactor(const SmallVector<AxisListRef>& factorAxisRefs) {
  AxesPerFactor factorCommonAxes(factorAxisRefs.size());
  for (const auto& [factorCommonAxesOfFactor, factorAxisRef] :
       llvm::zip_equal(factorCommonAxes, factorAxisRefs)) {
    factorCommonAxesOfFactor = factorAxisRef.toVector();
  }
  return factorCommonAxes;
}

// Broadly the algorithm is, at each iteration, to pick a {factor,axis} pair
// with the largest count from a list that is initialized with all the
// pairs with non-zero count, assign the picked axis to the picked factor, and
// delete all the pairs from the list that is either with the picked factor,
// or with an axis that overlaps with the picked axis. Continue iterating
// until the list is empty.
//
// Guarantees to return a non-empty AxesPerFactor.
AxesPerFactor findCommonAxesHeuristic(
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule, ArrayRef<int64_t> tensorSizes,
    MeshOp meshOp) {
  SmallVector<AxisListRef> factorAxisRefs(shardingRule.getNumFactors());
  FactorAxesCandidateBag factorAxesCandidates = findFactorAxesCandidates(
      shardingProjection, shardingRule, tensorSizes, meshOp.getMesh());
  while (!factorAxesCandidates.empty()) {
    FactorAxesCandidate bestCandidate =
        factorAxesCandidates.findBestCandidate();
    // TODO(enver): If there is no best canditate at this point, it means the
    // candidate set is nonempty but all invalid. Investigate how this happens.
    if (bestCandidate.empty()) {
      return toAxesPerFactor(factorAxisRefs);
    }
    // TODO(enver): Instead of finding the best candidate by a linear search at
    // the beginning of each iteration, keep the best on `factorAxesCandidates`
    // bag, through an internal priority queue, when a candidate becomes valid
    // and/or gets modified.
    FactorAxesPair bestFactorAxes = bestCandidate.factorAxes;
    factorAxisRefs[bestFactorAxes.factorIndex] = bestFactorAxes.axes;
    if (bestFactorAxes.isFullySharded(shardingRule, meshOp.getMesh())) {
      factorAxesCandidates.dropFactorDependencies(bestFactorAxes.factorIndex);
    }
    // Invalidate axes that overlaps with the picked one across all unseen
    // factors. During the iteration, also find the new best.
    int64_t candidateIndex = 0;
    while (candidateIndex < factorAxesCandidates.size()) {
      FactorAxesCandidate& candidate = factorAxesCandidates.at(candidateIndex);
      // TODO(enver): Relax the overlap check. We need to erase in case of an
      // overlap only if the factor indices appear together in any of the
      // operands or results.
      if (candidate.factorAxes.factorIndex == bestFactorAxes.factorIndex) {
        // Drop any factor-axis pair that can not extend on the best one, for
        // the best factor, which is a (not necessarily strict) prefix of an
        // existing sharding of the factor.
        // Drops when the iterated axes is the same as the best one, as a
        // result the best factor-axis pair removed from the map.
        if (!bestFactorAxes.axes.strictPrefixOf(candidate.factorAxes.axes)) {
          factorAxesCandidates.removeAt(candidateIndex);
        } else {
          // At each iteration, we pick a factor-axes pair that expands
          // on the existing assignment on `factorAxisRefs`. In order to
          // use the part that we expand, we exclude the existing
          // assignment when taking the sharding size. Note, for a
          // factor-axes pair in the map, it is guaranteed that the
          // existing assignment is always a prefix of the axes of the
          // factor-axes pair, as we remove all factor-axes pair who can
          // not expand from the picked axes for the picked factor from
          // map at each iteration.
          factorAxesCandidates.updateShardingSizeAt(
              candidateIndex++, /*prefix=*/bestFactorAxes.axes);
        }
        continue;
      }
      if (candidate.factorAxes.axes.truncateWithoutOverlap(
              bestFactorAxes.axes)) {
        // In case the axes is trimmed up to the current assignment then we
        // can drop it from the list as it would not be expanding on the current
        // assignment.
        // Note that it is guaranteed that the current assignment of candidate's
        // factor is a prefix of `prefixAxes` as
        //   1. We only keep the candidates with axes that can expand on the
        //   current assignment of its factor, and
        //   2. We trim the axes of candidates that overlaps with any of the
        //   current assignment (and hence the picked axes do not overlap with
        //   the current assignment of candidate's factor).
        if (candidate.factorAxes.axes ==
            factorAxisRefs[candidate.factorAxes.factorIndex]) {
          factorAxesCandidates.removeAt(candidateIndex);
        } else {
          // Trim the axes to use the largest prefix that does not overlap
          // with the picked one.
          factorAxesCandidates.updateShardingSizeAt(
              candidateIndex++,
              /*prefix=*/factorAxisRefs[candidate.factorAxes.factorIndex]);
        }
        continue;
      }
      factorAxesCandidates.updateShardingSizeAt(candidateIndex++);
    }
  }

  // TODO(enver): Consider to keep factorAxisRefs for longer until actual
  // needed to call toVector.
  return toAxesPerFactor(factorAxisRefs);
}

// Returns a pair of tensor indices sorted by preference for a unary operation.
// The first element is the preferred tensor index. The preference is determined
// by the following criteria in order:
// 1. The tensor without sharded permutation factors.
// 2. The tensor with a larger size.
// 3. The tensor without sharded need-replication factors.
// 4. The tensor with a larger sharding size on non-need-replication factors.
std::pair<int64_t, int64_t> sortedTensorIndicesOnUnaryOperation(
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule, ArrayRef<int64_t> tensorSizes,
    MeshOp meshOp) {
  SmallVector<int64_t> tensorIndices = shardingRule.getNonScalarTensorIndices();
  const int64_t lhs = tensorIndices[0];
  const int64_t rhs = tensorIndices[1];
  MeshAttr mesh = meshOp.getMesh();

  auto getPreferenceTuple =
      [&](int64_t tensorIndex) -> std::tuple<bool, int64_t, bool, int64_t> {
    const TensorFactorShardings& tensor =
        shardingProjection.getTensor(tensorIndex);
    bool hasShardedPerm = false;
    bool hasShardedNeedRep = false;
    int64_t effectiveShardingSize = 1;
    for (const auto& [factorIndex, factorSharding] :
         tensor.factorIndexToSharding) {
      if (factorSharding.axisRefs.empty()) {
        continue;
      }
      if (shardingRule.isPermutationFactor(factorIndex)) {
        hasShardedPerm = true;
      } else if (shardingRule.isNeedReplicationFactor(factorIndex)) {
        hasShardedNeedRep = true;
        continue;
      }
      effectiveShardingSize *=
          AxisListRef(factorSharding.axisRefs).getShardingSize(mesh);
    }
    return {!hasShardedPerm, tensorSizes[tensorIndex], !hasShardedNeedRep,
            effectiveShardingSize};
  };

  if (getPreferenceTuple(lhs) >= getPreferenceTuple(rhs)) {
    return {lhs, rhs};
  }
  return {rhs, lhs};
}

// Assumes that:
// 1. Any factors that need replication are single-sided size-1 factors (whose
//    axes are always cleared rather than distributed to batching factors).
// 2. Both tensors have the same mesh but may have different device orders.
// 3. The factor shardings are not compatible.
//
// Guarantees to return a non-empty AxesPerFactor.
AxesPerFactor findCommonAxesOnUnaryOperation(
    const ShardingProjection& shardingProjection,
    OpShardingRuleAttr shardingRule, ArrayRef<int64_t> tensorSizes,
    MeshOp meshOp) {
  const auto [preferredTensor, otherTensor] =
      sortedTensorIndicesOnUnaryOperation(shardingProjection, shardingRule,
                                          tensorSizes, meshOp);
  const FactorIndexToSharding& preferredFactorSharding =
      shardingProjection.getTensor(preferredTensor).factorIndexToSharding;
  const FactorIndexToSharding& otherFactorSharding =
      shardingProjection.getTensor(otherTensor).factorIndexToSharding;

  AxesPerFactor factorAxisRefs(shardingRule.getNumFactors());
  SmallVector<AxisRefAttr> axesInPreferredTensor;
  for (const auto& [factorIndex, factorSharding] : preferredFactorSharding) {
    if (shardingRule.isNeedReplicationFactor(factorIndex)) {
      continue;
    }
    factorAxisRefs[factorIndex] = factorSharding.axisRefs;
    axesInPreferredTensor.append(factorSharding.axisRefs.begin(),
                                 factorSharding.axisRefs.end());
  }

  for (const auto& [factorIndex, factorSharding] : otherFactorSharding) {
    if (shardingRule.isNeedReplicationFactor(factorIndex)) {
      continue;
    }
    if (!preferredFactorSharding.contains(factorIndex)) {
      factorAxisRefs[factorIndex] = factorSharding.axisRefs;
      truncateAxesByRemovingOverlaps(factorAxisRefs[factorIndex],
                                     axesInPreferredTensor);
    }
  }

  return factorAxisRefs;
}

// Distributes the common axes of factors that need replication onto batching
// factors. Whole axes are placed first, minor-to-major, and then the minor part
// of an axis if the remaining capacity divides its size. Only a minor suffix of
// each factor's axes is moved, since moving a middle axis needs a
// collective_permute. Axes of one factor keep their relative order on each
// batching factor.
void distributeAxisRefsToBatchingFactors(OpShardingRuleAttr shardingRule,
                                         MeshOp meshOp,
                                         AxesPerFactor& factorCommonAxes) {
  MeshAttr mesh = meshOp.getMesh();
  MLIRContext* ctx = meshOp.getContext();
  // Axes to distribute per need-replication factor, with original positions.
  using IndexedAxis = std::pair<int, AxisRefAttr>;
  SmallVector<SmallVector<IndexedAxis>> sources;
  bool hasSizeOneAxis = false;
  for (const int64_t factorIndex : shardingRule.getNeedReplicationFactors()) {
    SmallVector<AxisRefAttr> axes = std::move(factorCommonAxes[factorIndex]);
    factorCommonAxes[factorIndex].clear();
    if (!shardingRule.isFactorInAllNonScalarTensors(factorIndex) ||
        axes.empty()) {
      continue;
    }
    SmallVector<IndexedAxis>& source = sources.emplace_back();
    for (auto [index, axis] : llvm::enumerate(axes)) {
      source.push_back({index, axis});
      hasSizeOneAxis |= axis.getSize(mesh) == 1;
    }
  }
  if (sources.empty()) {
    return;
  }

  // TODO(enver): Instead iterate batching factors in the order of their
  // available capacity, the one with largest available capacity being the
  // first one.
  SmallVector<int64_t> batchingFactors;
  SmallVector<int64_t> capacities;
  for (const int64_t factorIndex : shardingRule.getBatchingFactors()) {
    const int64_t factorSize = shardingRule.getFactorSizes()[factorIndex];
    // Skip factors of zero-sized or dynamic dimensions.
    if (factorSize <= 0) {
      continue;
    }
    const int64_t factorShardingSize =
        AxisListRef(factorCommonAxes[factorIndex]).getShardingSize(mesh);
    // NOTE: `factorSize` can be smaller than `factorShardingSize`. Skip the
    // factor if a new axis can not be appended properly.
    if (factorSize % factorShardingSize != 0) {
      continue;
    }
    const int64_t capacity = factorSize / factorShardingSize;
    // A size-one axis still needs a batching factor, even one without capacity.
    if (capacity > 1 || (hasSizeOneAxis && batchingFactors.empty())) {
      batchingFactors.push_back(factorIndex);
      capacities.push_back(capacity);
    }
  }
  if (batchingFactors.empty()) {
    return;
  }

  const size_t numSources = sources.size();
  const size_t numBatching = batchingFactors.size();
  // placed[s][b] holds the axes of source `s` placed on batching factor `b`.
  SmallVector<SmallVector<SmallVector<IndexedAxis>>> placed(
      numSources, SmallVector<SmallVector<IndexedAxis>>(numBatching));
  for (bool allowSplitting : {false, true}) {
    const bool placeSizeOneAxes = !allowSplitting && hasSizeOneAxis;
    for (size_t s = 0; s < numSources; ++s) {
      SmallVector<IndexedAxis>& source = sources[s];
      // Source `s` starts at batching factor `s`, so that different sources
      // prefer different batching factors.
      for (size_t step = 0; step < numBatching; ++step) {
        const size_t b = (s + step) % numBatching;
        int64_t& capacity = capacities[b];
        for (int i = static_cast<int>(source.size()) - 1;
             i >= 0 && (capacity > 1 || placeSizeOneAxes); --i) {
          auto [index, axis] = source[i];
          const int64_t axisSize = axis.getSize(mesh);
          if (capacity % axisSize == 0) {
            placed[s][b].push_back(source[i]);
            capacity /= axisSize;
            source.erase(source.begin() + i);
          } else if (allowSplitting && axisSize % capacity == 0) {
            // Only split an axis when `capacity` divides `axisSize`, so the
            // batching dimension has per-shard size 1. Take the minor part.
            const int64_t majorSize = axisSize / capacity;
            placed[s][b].push_back(
                {index, AxisRefAttr::get(ctx, axis.getName(),
                                         axis.getSubAxisPreSize() * majorSize,
                                         capacity)});
            source[i].second = AxisRefAttr::get(
                ctx, axis.getName(), axis.getSubAxisPreSize(), majorSize);
            capacity = 1;
          } else {
            break;
          }
        }
      }
    }
  }
  for (size_t b = 0; b < numBatching; ++b) {
    for (size_t s = 0; s < numSources; ++s) {
      llvm::stable_sort(placed[s][b], llvm::less_first());
      for (const auto& [_, axis] : placed[s][b]) {
        addAxisOrMerge(factorCommonAxes[batchingFactors[b]], axis, mesh);
      }
    }
  }
}
}  // namespace

AxesPerFactor findCommonAxes(const ShardingProjection& shardingProjection,
                             OpShardingRuleAttr shardingRule,
                             ArrayRef<int64_t> tensorSizes, MeshOp meshOp) {
  if (AxesPerFactor compatibleFactorShardings =
          getCompatibleFactorShardings(shardingProjection, shardingRule);
      !compatibleFactorShardings.empty()) {
    return compatibleFactorShardings;
  }

  // Handle the special case of unary operations where any factors that need
  // replication are single-sided size-1 factors (which cannot be distributed
  // to batching factors and are simply replicated). Reshard only one of the
  // tensors when possible.
  auto isSingleSidedSizeOneFactor = [&](int64_t factorIndex) {
    return shardingRule.getFactorSizes()[factorIndex] == 1 &&
           !shardingRule.isFactorInAllNonScalarTensors(factorIndex);
  };
  if (shardingRule.getNonScalarTensorIndices().size() == 2 &&
      llvm::all_of(shardingRule.getNeedReplicationFactors(),
                   isSingleSidedSizeOneFactor) &&
      !shardingRule.hasDimensionsWithMultipleFactors()) {
    return findCommonAxesOnUnaryOperation(shardingProjection, shardingRule,
                                          tensorSizes, meshOp);
  }

  AxesPerFactor factorCommonAxes = findCommonAxesHeuristic(
      shardingProjection, shardingRule, tensorSizes, meshOp);

  if (!shardingRule.getNeedReplicationFactors().empty()) {
    distributeAxisRefsToBatchingFactors(shardingRule, meshOp, factorCommonAxes);
  }

  return factorCommonAxes;
}

SmallVector<int64_t> getTensorSizes(Operation* op) {
  SmallVector<int64_t> tensorSizes;
  tensorSizes.reserve(op->getNumOperands() + op->getNumResults());
  for (Type type :
       llvm::concat<Type>(op->getOperandTypes(), op->getResultTypes())) {
    ShapedType shapedType = dynCastStaticShapedType(type);
    // Assign zero as the tensor size for dynamically shaped types.
    tensorSizes.push_back(shapedType ? shapedType.getNumElements() : 0);
  }
  return tensorSizes;
}

namespace {

// Returns reduction axes that are the union of all axes on reduction factors.
// The result axes are not necessarily canonicalized.
//
// If `onFullVersion` is true, assumes `commonAxesPerFactor` is not empty.
//
// If `onFullVersion` is false and op results do not have unreduced axes,
// returns empty axes.
//
// Hard fails if some reduction factors do not have compatible shardings.
SmallVector<AxisRefAttr> getReductionAxes(
    Operation* op, const ShardingProjection& shardingProjection,
    const AxesPerFactor& commonAxesPerFactor, OpShardingRuleAttr shardingRule,
    const bool onFullVersion) {
  if (onFullVersion) {
    SmallVector<AxisRefAttr> reductionAxes;
    for (int64_t reductionFactor : shardingRule.getReductionFactors()) {
      reductionAxes.append(commonAxesPerFactor[reductionFactor]);
    }
    return reductionAxes;
  }

  if (llvm::all_of(op->getResults(), [](Value result) {
        return getUnreducedAxes(result).empty();
      })) {
    return {};
  }

  SmallVector<AxisRefAttr> axesAlongAllReductionFactors;
  for (int64_t reductionFactor : shardingRule.getReductionFactors()) {
    std::optional<ArrayRef<AxisRefAttr>> factorSharding =
        getCompatibleFactorSharding(shardingProjection, reductionFactor);
    SDY_CHECK(factorSharding)
        << "For the operation " << op
        << ", the result has unreduced axes while the operand has "
           "incompatible sharding along reduction factors.";
    axesAlongAllReductionFactors.append(factorSharding->begin(),
                                        factorSharding->end());
  }
  return axesAlongAllReductionFactors;
}

bool isLocalEffectiveScalar(Value value, TensorShardingAttr sharding,
                            MeshAttr mesh) {
  ShapedType localType = dynCastStaticShapedType(
      sharding.getLocalType(value.getType(), mesh, /*allowNonDivisible=*/true));
  return localType && localType.getNumElements() == 1;
}
}  // namespace

MeshOp getMeshOpOrDefault(TensorShardingAttr sharding,
                          const SymbolTable& symbolTable, MeshOp defaultMesh) {
  if (!sharding) {
    return defaultMesh;
  }
  SDY_CHECK(!isa<MeshAttr>(sharding.getMeshOrRef()))
      << "unexpected inlined mesh in export; run -sdy-lift-inlined-meshes";
  if (MeshOp meshOp = getMeshOp(symbolTable, sharding.getMeshName())) {
    return meshOp;
  }
  return defaultMesh;
}

bool isCrossMeshTransition(TensorShardingAttr inSharding,
                           TensorShardingAttr outSharding,
                           const SymbolTable& symbolTable) {
  if (!inSharding || !outSharding ||
      inSharding.getMeshOrRef() == outSharding.getMeshOrRef()) {
    return false;
  }
  MeshAttr inMesh = inSharding.getMesh(symbolTable);
  MeshAttr outMesh = outSharding.getMesh(symbolTable);
  if (!inMesh || !outMesh || inMesh.isSingleDevice() ||
      outMesh.isSingleDevice()) {
    return false;
  }
  if (inMesh.empty() && outMesh.empty()) {
    return false;
  }
  // Distinct mesh symbols with identical axes and identical device_ids still
  // require pivoting through replicated, since collective_permute cannot
  // operate on identical device_ids.
  return !inMesh.equals(outMesh, /*ignoreDeviceOrder=*/true) ||
         inMesh.getDeviceIds() == outMesh.getDeviceIds();
}

Value insertCrossMeshReshardPivot(Value input, TensorShardingAttr inSharding,
                                  TensorShardingAttr targetSharding,
                                  const SymbolTable& symbolTable,
                                  IRRewriter& rewriter) {
  auto rankedType = dyn_cast<RankedTensorType>(input.getType());
  if (!rankedType ||
      !isCrossMeshTransition(inSharding, targetSharding, symbolTable)) {
    return ReshardOp::create(rewriter, input.getLoc(), input, targetSharding);
  }

  // Step 1: Tiled(MeshA) -> Replicated(MeshA)
  Value val = input;
  if (!isFullyReplicatedWithoutUnreducedAxes(inSharding)) {
    TensorShardingAttr replASharding = TensorShardingAttr::getFullyClosed(
        rewriter.getContext(), rankedType.getRank(), inSharding.getMeshOrRef());
    val = ReshardOp::create(rewriter, input.getLoc(), val, replASharding);
  }

  // Step 2: Replicated(MeshA) -> Replicated(MeshB)
  TensorShardingAttr replBSharding = TensorShardingAttr::getFullyClosed(
      rewriter.getContext(), rankedType.getRank(),
      targetSharding.getMeshOrRef());
  val = ReshardOp::create(rewriter, input.getLoc(), val, replBSharding);

  // Step 3: Replicated(MeshB) -> Tiled(MeshB)
  if (!isFullyReplicatedWithoutUnreducedAxes(targetSharding)) {
    val = ReshardOp::create(rewriter, input.getLoc(), val, targetSharding);
  }
  return val;
}

TensorShardingAttr insertAllReduceIfUnreducedToReplicated(
    OpOperand& use, TensorShardingAttr sourceSharding,
    TensorShardingAttr userSharding, const SymbolTable& symbolTable,
    IRRewriter& rewriter) {
  if (!sourceSharding || sourceSharding.getUnreducedAxes().empty()) {
    return sourceSharding;
  }
  MeshAttr mesh = sourceSharding.getMesh(symbolTable);
  ArrayRef<AxisRefAttr> sourceUnreducedAxes = sourceSharding.getUnreducedAxes();
  ArrayRef<AxisRefAttr> targetUnreducedAxes;
  if (userSharding && mesh.equals(userSharding.getMesh(symbolTable))) {
    targetUnreducedAxes = userSharding.getUnreducedAxes();
  }
  SmallVector<AxisRefAttr> allReduceAxes =
      getAxisSetDiff(sourceUnreducedAxes, targetUnreducedAxes, mesh);
  if (allReduceAxes.empty()) {
    return sourceSharding;
  }
  SDY_CHECK(
      llvm::is_sorted(allReduceAxes, AxisRefAttr::getMeshComparator(mesh)));
  TensorShardingAttr allReduceSharding = sourceSharding.replaceUnreducedAxes(
      getAxisSetDiff(sourceUnreducedAxes, allReduceAxes, mesh));
  auto allReduceOp = AllReduceOp::create(
      rewriter, use.get().getLoc(), use.get(), allReduceAxes,
      sourceSharding.getReductionOp(), allReduceSharding);
  use.set(allReduceOp);
  return allReduceSharding;
}

std::optional<ArrayRef<AxisRefAttr>> getFactorSharding(
    const TensorFactorShardings& factorShardings, int64_t factorIndex) {
  if (auto it = factorShardings.factorIndexToSharding.find(factorIndex);
      it != factorShardings.factorIndexToSharding.end()) {
    return it->second.axisRefs;
  }
  return std::nullopt;
}

ArrayRef<AxisRefAttr> getUnreducedAxes(TensorShardingAttr sharding) {
  return sharding ? sharding.getUnreducedAxes() : ArrayRef<AxisRefAttr>();
}

ArrayRef<AxisRefAttr> getUnreducedAxes(Value value) {
  return getUnreducedAxes(getSharding(value));
}

void insertAllReducesForReductionFactors(
    Operation* op, const ShardingProjection& shardingProjection,
    const AxesPerFactor& commonAxesPerFactor, OpShardingRuleAttr shardingRule,
    MeshOp meshOp, IRRewriter& rewriter, const bool onFullVersion,
    const bool markPartialResultWithUnreducedAxes,
    const bool shardyGeneratesDeviceCode) {
  if (op->getResults().empty()) {
    return;
  }
  SmallVector<AxisRefAttr> reductionAxes = getReductionAxes(
      op, shardingProjection, commonAxesPerFactor, shardingRule, onFullVersion);
  if (reductionAxes.empty()) {
    return;
  }

  MeshAttr mesh = meshOp.getMesh();
  std::optional<ReductionOp> reductionOp = getReductionType(op);
  if (!reductionOp) {
    return;
  }
  ReductionOp redOp = *reductionOp;

  // TODO(tomnatan): consider supporting multi-input all-reduce op.
  rewriter.setInsertionPointAfter(op);
  for (Value result : op->getResults()) {
    TensorShardingAttr resultSharding =
        getOrCreateSharding(result, meshOp.getName(),
                            /*closedIfMissing=*/true);
    SmallVector<AxisRefAttr> resultUnreducedAxes =
        llvm::to_vector(getUnreducedAxes(resultSharding));
    SmallVector<AxisRefAttr> allReduceAxes =
        getAxisSetDiff(reductionAxes, resultUnreducedAxes, mesh);
    if (allReduceAxes.empty()) {
      continue;
    }

    // A TensorShardingAttr stores a single ReductionOp for all unreduced axes.
    // If `result` already carries unreduced axes with a different op, keep its
    // sharding (and a single all-reduce) and preserve its op on step outputs.
    const bool canMarkPartialResultWithUnreducedAxes =
        markPartialResultWithUnreducedAxes &&
        (resultUnreducedAxes.empty() ||
         resultSharding.getReductionOp() == redOp);

    SmallVector<AxisRefAttr> unreducedAxes = allReduceAxes;
    llvm::append_range(unreducedAxes, resultUnreducedAxes);
    sortAndMergeAxes(unreducedAxes, mesh);
    sortAndMergeAxes(allReduceAxes, mesh);

    // When Shardy generates device code, split sub-mesh local-scalar reductions
    // per factor (minor-to-major) to run over smaller orthogonal subgroups.
    AxesPerFactor allReduceAxesPerFactor;
    if (onFullVersion && canMarkPartialResultWithUnreducedAxes &&
        shardyGeneratesDeviceCode &&
        AxisListRef(allReduceAxes).getShardingSize(mesh) <
            mesh.getTotalSize()) {
      for (int64_t reductionFactor :
           llvm::reverse(shardingRule.getReductionFactors())) {
        SmallVector<AxisRefAttr> stepAxes = getAxisSetDiff(
            commonAxesPerFactor[reductionFactor], resultUnreducedAxes, mesh);
        if (!stepAxes.empty()) {
          sortAndMergeAxes(stepAxes, mesh);
          allReduceAxesPerFactor.push_back(std::move(stepAxes));
        }
      }
    }

    if (canMarkPartialResultWithUnreducedAxes) {
      setSharding(result,
                  resultSharding.replaceUnreducedAxes(unreducedAxes, redOp));
    }
    ArrayRef<SmallVector<AxisRefAttr>> reductionSteps =
        allReduceAxesPerFactor.size() > 1 &&
                isLocalEffectiveScalar(result, resultSharding, mesh)
            ? ArrayRef<SmallVector<AxisRefAttr>>(allReduceAxesPerFactor)
            : ArrayRef<SmallVector<AxisRefAttr>>(allReduceAxes);
    Value curValue = result;
    Operation* firstAllReduceOp = nullptr;
    SmallVector<AxisRefAttr> curUnreducedAxes = unreducedAxes;
    for (const auto& stepAxes : reductionSteps) {
      curUnreducedAxes = getAxisSetDiff(curUnreducedAxes, stepAxes, mesh);
      TensorShardingAttr stepOutSharding = resultSharding.replaceUnreducedAxes(
          curUnreducedAxes,
          !curUnreducedAxes.empty() && resultUnreducedAxes.empty()
              ? std::optional<ReductionOp>(redOp)
              : std::nullopt);
      auto allReduceOp =
          AllReduceOp::create(rewriter, result.getLoc(), curValue, stepAxes,
                              redOp, stepOutSharding);
      if (!firstAllReduceOp) {
        firstAllReduceOp = allReduceOp;
      }
      curValue = allReduceOp;
    }
    rewriter.replaceAllUsesExcept(result, curValue, firstAllReduceOp);
  }
}

TensorShardingAttr insertUnreducedCollectives(OpOperand& use,
                                              TensorShardingAttr outSharding,
                                              const SymbolTable& symbolTable,
                                              IRRewriter& rewriter) {
  Value input = use.get();
  TensorShardingAttr inSharding = getSharding(input);
  if (!inSharding || !outSharding) {
    return nullptr;
  }

  ArrayRef<AxisRefAttr> inUnreducedAxes = inSharding.getUnreducedAxes();
  ArrayRef<AxisRefAttr> outUnreducedAxes = outSharding.getUnreducedAxes();
  if (outUnreducedAxes.empty()) {
    return nullptr;
  }

  MeshAttr inMesh = inSharding.getMesh(symbolTable);
  MeshAttr outMesh = outSharding.getMesh(symbolTable);
  SDY_CHECK(inMesh.equals(outMesh))
      << "Input and output shardings have different meshes. The result has "
         "non-empty unreduced axes.";

  // The relationship of the unreduced axes is "out = in + r2u + s2u", where
  // "r2u" is the replicated-to-unreduced axes and "s2u" is the
  // sharded-to-unreduced axes.
  SmallVector<AxisRefAttr> r2uAnds2uAxes =
      getAxisSetDiff(outUnreducedAxes, inUnreducedAxes, inMesh);
  if (r2uAnds2uAxes.empty()) {
    return nullptr;
  }

  SDY_CHECK(getAxisSetDiff(inUnreducedAxes, outUnreducedAxes, inMesh).empty())
      << "Both input and output have unreduced axes that does not appear in "
         "the other.";

  SmallVector<AxisRefAttr> s2uAxes;
  SmallVector<AxisRefListAttr> axesPerDim(
      inSharding.getRank(), AxisRefListAttr::get(rewriter.getContext(), {}));
  bool needReshard = false;
  SmallVector<DimensionShardingAttr> tmpDimShardings =
      llvm::to_vector(outSharding.getDimShardings());
  for (auto [inDimSharding, tmpDimSharding, outDimSharding, axes] :
       llvm::zip_equal(inSharding.getDimShardings(), tmpDimShardings,
                       outSharding.getDimShardings(), axesPerDim)) {
    ArrayRef<AxisRefAttr> inAxes = inDimSharding.getAxes();
    ArrayRef<AxisRefAttr> outAxes = outDimSharding.getAxes();
    PrefixStatus prefixStatus = isAxisListPrefixOf(outAxes, inAxes);
    if (prefixStatus == PrefixStatus::STRICT_PREFIX) {
      SmallVector<AxisRefAttr> diff;
      if (!outAxes.empty() && outAxes.back() != inAxes[outAxes.size() - 1]) {
        std::optional<AxisRefAttr> suffix =
            inAxes[outAxes.size() - 1].getSuffixWithoutOverlap(outAxes.back(),
                                                               inMesh);
        SDY_CHECK(suffix);
        diff.push_back(*suffix);
      }
      diff.append(inAxes.begin() + outAxes.size(), inAxes.end());
      if (getAxisSetDiff(diff, r2uAnds2uAxes, inMesh).empty()) {
        axes = AxisRefListAttr::get(rewriter.getContext(), diff);
        s2uAxes.append(diff);
        tmpDimSharding = inDimSharding;
      } else {
        needReshard = true;
      }
    } else if (prefixStatus == PrefixStatus::NOT_A_PREFIX) {
      needReshard = true;
    }
  }

  Value result = input;
  if (needReshard) {
    result = ReshardOp::create(rewriter, input.getLoc(), result,
                               inSharding.replaceDimShardings(tmpDimShardings));
  }

  TensorShardingAttr lastSharding = getSharding(result);
  SmallVector<AxisRefAttr> r2uAxes =
      getAxisSetDiff(r2uAnds2uAxes, s2uAxes, inMesh);
  if (!r2uAxes.empty()) {
    SmallVector<AxisRefAttr> inPlusR2uAxes = llvm::to_vector(inUnreducedAxes);
    inPlusR2uAxes.append(r2uAxes.begin(), r2uAxes.end());
    sortAndMergeAxes(inPlusR2uAxes, inMesh);
    lastSharding = TensorShardingAttr::get(
        rewriter.getContext(), inSharding.getMeshOrRef(), tmpDimShardings,
        outSharding.getReplicatedAxes(), inPlusR2uAxes,
        outSharding.getReductionOp());
    result = ReplicatedToUnreducedOp::create(rewriter, input.getLoc(), result,
                                             r2uAxes, lastSharding);
  }
  if (!s2uAxes.empty()) {
    result = ShardedToUnreducedOp::create(rewriter, input.getLoc(), result,
                                          axesPerDim, outSharding);
    lastSharding = outSharding;
  }

  if (result != input) {
    use.set(result);
    return lastSharding;
  }
  return nullptr;
}

bool convertReshardToUnreducedCollectives(Operation* op, IRRewriter& rewriter,
                                          const SymbolTable& symbolTable) {
  ReshardOp reshardOp = dyn_cast<ReshardOp>(op);
  if (!reshardOp) {
    return false;
  }

  OpOperand& input = reshardOp->getOpOperand(0);
  rewriter.setInsertionPoint(reshardOp);
  if (insertUnreducedCollectives(input, reshardOp.getSharding(), symbolTable,
                                 rewriter)) {
    rewriter.replaceOp(reshardOp, input.get());
    return true;
  }

  return false;
}

}  // namespace sdy
}  // namespace mlir
