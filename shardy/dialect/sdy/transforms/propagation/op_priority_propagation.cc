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

#include "shardy/dialect/sdy/transforms/propagation/op_priority_propagation.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <memory>

#include "llvm/ADT/STLExtras.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/op_properties.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/propagation/aggressive_propagation.h"
#include "shardy/dialect/sdy/transforms/propagation/basic_propagation.h"
#include "shardy/dialect/sdy/transforms/propagation/sharding_group_map.h"
#include "shardy/dialect/sdy/transforms/propagation/utils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_OPPRIORITYPROPAGATIONPASS
#include "shardy/dialect/sdy/transforms/propagation/passes.h.inc"

namespace {

// A function that determines in which direction propagation should happen for a
// given op and factor index.
using GetDirectionToPropagateFnPtr = PropagationDirection (*)(Operation*,
                                                              int64_t);

// Returns the direction to propagate based on whether any of the op's operands
// has multiple uses.
//
// The rational is that if any of the operands has multiple uses:
// - We don't want to propagate forward, to avoid introducing a conflict for
//   each use of the operand.
// - We don't want to propagate backwards, since there could be a conflict with
//   another use of the operand.
//
// If `allowMultiUse` is true, returns `BOTH` regardless of the number of uses.
PropagationDirection getDirectionBasedOnUses(Operation* op,
                                             bool allowMultiUse) {
  if (allowMultiUse) {
    return PropagationDirection::BOTH;
  }

  bool anyOperandMultipleUses =
      llvm::any_of(op->getOperands(), [&](Value operand) {
        // We can ignore scalar operands, since they can't be sharded.
        return !operand.hasOneUse() && !isScalar(operand);
      });
  return anyOperandMultipleUses ? PropagationDirection::NONE
                                : PropagationDirection::BOTH;
}

bool isMemoryAnnotationCustomCallOp(Operation* op) {
  if (auto customCallOp = dyn_cast<stablehlo::CustomCallOp>(op)) {
    return customCallOp.getCallTargetName() == "MoveToDevice" ||
           customCallOp.getCallTargetName() == "MoveToHost" ||
           customCallOp.getCallTargetName() == "PinToDevice" ||
           customCallOp.getCallTargetName() == "PinToDeviceSram";
  }
  return false;
}

PropagationDirection isPassThroughOp(Operation* op, int64_t,
                                     bool allowMultiUse) {
  if (!allowMultiUse && getDirectionBasedOnUses(op, /*allowMultiUse=*/false) ==
                            PropagationDirection::NONE) {
    return PropagationDirection::NONE;
  }
  if (isElementwise(op) || isMemoryAnnotationCustomCallOp(op) ||
      isa<stablehlo::ReshapeOp, stablehlo::TransposeOp, DataFlowEdgeOp,
          FuncDataFlowEdgeOp>(op)) {
    return PropagationDirection::BOTH;
  }
  if (isa<stablehlo::DynamicSliceOp, stablehlo::DynamicUpdateSliceOp>(op)) {
    return PropagationDirection::FORWARD;
  }
  return PropagationDirection::NONE;
}

PropagationDirection isPassThroughOpSingleUse(Operation* op,
                                              int64_t factorIndex) {
  return isPassThroughOp(op, factorIndex, /*allowMultiUse=*/false);
}

PropagationDirection isPassThroughOpMultiUse(Operation* op,
                                             int64_t factorIndex) {
  return isPassThroughOp(op, factorIndex, /*allowMultiUse=*/true);
}

// NOTE: if the `op` has no sharding rule, then we will assume it uses an
// identity sharding rule. For example, `DataFlowEdgeOp`.
PropagationDirection onlyPassThroughFactorsBroadcastBackward(
    Operation* op, int64_t factorIndex) {
  if (auto shardingRule =
          op->getAttrOfType<OpShardingRuleAttr>(kShardingRuleAttr);
      shardingRule && !shardingRule.isPassThroughFactor(factorIndex)) {
    return PropagationDirection::NONE;
  }
  if (isa<stablehlo::BroadcastInDimOp>(op)) {
    return PropagationDirection::BACKWARD;
  }
  return PropagationDirection::BOTH;
}

PropagationDirection propagateAnyExceptBroadcastForward(Operation* op,
                                                        int64_t) {
  if (isa<stablehlo::BroadcastInDimOp>(op)) {
    return PropagationDirection::BACKWARD;
  }
  return PropagationDirection::BOTH;
}

PropagationDirection isPassThroughOpOrPassThroughFactor(Operation* op,
                                                        int64_t factorIndex) {
  PropagationDirection dir = isPassThroughOpMultiUse(op, factorIndex);
  return dir == PropagationDirection::BOTH
             ? dir
             : unionOfPropagationDirections(
                   dir,
                   onlyPassThroughFactorsBroadcastBackward(op, factorIndex));
}

// Cumulative union of per-priority direction predicates:
// p0 <= p1 <= p2 <= p3 <= p4 (since `BroadcastInDimOp` is not pass-through).
constexpr std::array<GetDirectionToPropagateFnPtr, 5> opPropagationSchedule = {
    isPassThroughOpSingleUse, isPassThroughOpMultiUse,
    isPassThroughOpOrPassThroughFactor, propagateAnyExceptBroadcastForward,
    propagateAny};

// Returns the direction in which the given operation should be propagated.
//
// This will also take into account any `getDirectionToPropagate` passed through
// a caller. It will return the intersection of the passed in
// `getDirectionToPropagate` and the op based direction.
GetDirectionToPropagateFn getOpBasedDirectionToPropagate(
    int64_t currentPriority, GetDirectionToPropagateFn getDirectionToPropagate,
    bool useDefaultDirection) {
  GetDirectionToPropagateFnPtr dirFn = opPropagationSchedule[currentPriority];
  if (useDefaultDirection) return dirFn;
  if (currentPriority + 1 == opPropagationSchedule.size()) {
    return getDirectionToPropagate;
  }
  return [dirFn, getDirectionToPropagate](Operation* op, int64_t factorIndex) {
    PropagationDirection dir = dirFn(op, factorIndex);
    return dir == PropagationDirection::NONE
               ? dir
               : intersectionOfPropagationDirections(
                     dir, getDirectionToPropagate(op, factorIndex));
  };
}

// The op-priority propagation pass that uses the default implementation of
// `OpPriorityPropagationPassImpl`.
struct OpPriorityPropagationPass
    : public impl::OpPriorityPropagationPassBase<OpPriorityPropagationPass> {
  using OpPriorityPropagationPassBase::OpPriorityPropagationPassBase;

  explicit OpPriorityPropagationPass(const PropagationOptions& options) {
    setPropagationOptions(options);
  }
};

}  // namespace

LogicalResult OpPriorityPropagationPassImpl::propagate(
    ModuleOp moduleOp, const SymbolTable& symbolTable,
    const SymbolUserMap& userMap, const ShardingGroupMap& shardingGroupMap,
    GetDirectionToPropagateFn getDirectionToPropagate) {
  if (!runOpPriorityPropagation) {
    return AggressivePropagationPassImpl::propagate(moduleOp, symbolTable,
                                                    userMap, shardingGroupMap,
                                                    getDirectionToPropagate);
  }
  bool useDefaultDirection = getArgument() == "sdy-op-priority-propagate" ||
                             getArgument() == "sdy-user-priority-propagate";
  // Reset currentPriority to 0. Before running the pass. This same instance
  // could have been run earlier already (e.g. with a different user priority).
  for (int64_t currentPriority = 0;
       currentPriority < opPropagationSchedule.size(); currentPriority++) {
    if (AggressivePropagationPassImpl::propagate(
            moduleOp, symbolTable, userMap, shardingGroupMap,
            getOpBasedDirectionToPropagate(
                currentPriority, getDirectionToPropagate, useDefaultDirection))
            .failed()) {
      return failure();
    }
  }
  return success();
}

std::unique_ptr<Pass> createOpPriorityPropagationPass(
    const PropagationOptions& options) {
  return std::make_unique<OpPriorityPropagationPass>(options);
}

}  // namespace sdy
}  // namespace mlir
