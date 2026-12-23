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

#ifndef SHARDY_DIALECT_SDY_TRANSFORMS_PROPAGATION_UTILS_H_
#define SHARDY_DIALECT_SDY_TRANSFORMS_PROPAGATION_UTILS_H_

#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"

namespace mlir {
namespace sdy {

// Returns a vector with all indices that are set to true in `bitVector`.
SmallVector<int> toSetBitsVector(const BitVector& bitVector);

// Determines the union of two propagation directions.
// - (NONE, Any)         -> Any
// - (FORWARD, BACKWARD) -> BOTH
// - (BACKWARD, FORWARD) -> BOTH
// - (Any, BOTH)         -> BOTH
PropagationDirection unionOfPropagationDirections(PropagationDirection d1,
                                                  PropagationDirection d2);

// Determines the intersection of two propagation directions.
// - (NONE, Any)         -> NONE
// - (FORWARD, BACKWARD) -> NONE
// - (BACKWARD, FORWARD) -> NONE
// - (Any, BOTH)         -> Any
PropagationDirection intersectionOfPropagationDirections(
    PropagationDirection d1, PropagationDirection d2);

// Returns true if `sharding` is non-null and not a fully open placeholder
// sharding (i.e., empty replicated/unreduced axes and all dimension shardings
// are open, empty, and without priorities; rank-0 shardings are treated as
// non-placeholders).
bool isNonPlaceholderSharding(TensorShardingAttr sharding);

// Returns `value`'s sharding if it is a non-placeholder sharding (same as
// `isNonPlaceholderSharding`, except rank-0 shardings on results of
// multi-result ops are treated as placeholders), or null otherwise.
TensorShardingAttr getNonPlaceholderSharding(Value value);

// Returns true if `value` has a non-placeholder sharding (see
// `getNonPlaceholderSharding`).
bool hasNonPlaceholderSharding(Value value);

// Returns whether `sharding` and `anotherSharding` are equivalent.
bool isEquivalent(TensorShardingAttr sharding,
                  TensorShardingAttr anotherSharding);

// Adds data flow edges.
void addDataFlowEdges(ValueRange edgeOwners, IRRewriter& rewriter);

// Gets a vector of `TensorShardingAttr` for the given edge owner.
//
// Each value in `edgeOwners` is the owner of a data flow edge. If the data flow
// edge already has a sharding, we will copy the sharding. Otherwise, if one
// of the owners in `edgeOwners` has a sharding, we create a fully open sharding
// with the mesh name of the first such sharding for all the other values that
// don't have a sharding.
SmallVector<TensorShardingAttr> getShardingsFromDataFlowEdges(
    ValueRange edgeOwners);

}  // namespace sdy
}  // namespace mlir

#endif  // SHARDY_DIALECT_SDY_TRANSFORMS_PROPAGATION_UTILS_H_
