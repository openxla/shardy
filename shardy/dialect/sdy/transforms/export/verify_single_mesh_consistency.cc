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

#include <cstdint>
#include <memory>  // IWYU pragma: keep

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/enums.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "shardy/dialect/sdy/transforms/propagation/op_sharding_rule_registry.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_VERIFYSINGLEMESHCONSISTENCYPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {

LogicalResult verifyReshardOp(ReshardOp reshardOp,
                              const SymbolTable& symbolTable,
                              MeshOp globalMeshOp) {
  // InsertExplicitReshardsPass only inserts cross-mesh pivots on ranked
  // tensors, so non-ranked reshards (e.g., tokens) are exempted.
  if (!isa<RankedTensorType>(reshardOp.getType())) {
    return success();
  }
  TensorShardingAttr inSharding = getSharding(reshardOp.getInput());
  TensorShardingAttr outSharding = reshardOp.getSharding();
  if (!inSharding) {
    if (!outSharding.getUnreducedAxes().empty()) {
      return reshardOp.emitOpError(
          "has unannotated input but introduces unreduced axes in sdy.reshard");
    }
    return success();
  }
  if (inSharding.getMeshOrRef() == outSharding.getMeshOrRef()) {
    return success();
  }

  MeshAttr inMesh = inSharding.getMesh(symbolTable);
  MeshAttr outMesh = outSharding.getMesh(symbolTable);
  bool inSingleDev = inMesh && inMesh.isSingleDevice();
  bool outSingleDev = outMesh && outMesh.isSingleDevice();
  if (inSingleDev && outSingleDev) {
    return reshardOp.emitOpError(
               "performs a direct cross-single-device transition instead of "
               "bridging through a replicated multi-device mesh: ")
           << inSharding.getMeshOrRef() << " -> " << outSharding.getMeshOrRef();
  }

  if (inSingleDev || outSingleDev) {
    TensorShardingAttr otherSharding = inSingleDev ? outSharding : inSharding;
    if (globalMeshOp ? isReplicatedOnGlobalMesh(otherSharding, globalMeshOp)
                     : isFullyReplicatedWithoutUnreducedAxes(otherSharding)) {
      return success();
    }
    return reshardOp.emitOpError(
               "performs a cross-mesh transition between single-device and "
               "non-replicated or non-global mesh: ")
           << inSharding.getMeshOrRef() << " -> " << outSharding.getMeshOrRef();
  }

  if (isFullyReplicatedWithoutUnreducedAxes(inSharding) &&
      isFullyReplicatedWithoutUnreducedAxes(outSharding)) {
    return success();
  }

  if (isAllDeviceMesh(inMesh) && isAllDeviceMesh(outMesh) &&
      inMesh.equals(outMesh, /*ignoreDeviceOrder=*/true) &&
      inMesh.getDeviceIds() != outMesh.getDeviceIds() &&
      inSharding.getUnreducedAxes() == outSharding.getUnreducedAxes() &&
      inSharding.getReductionOp() == outSharding.getReductionOp()) {
    return success();
  }

  return reshardOp.emitOpError(
             "performs a cross-mesh transition that is neither fully "
             "replicated on both sides nor a same-axes device-order permute "
             "with matching unreduced axes: ")
         << inSharding.getMeshOrRef() << " -> " << outSharding.getMeshOrRef();
}

LogicalResult verifySingleMeshAcrossValues(Operation* op) {
  Attribute expectedMeshOrRef;
  SmallVector<Attribute, 2> distinctMeshes;
  SmallVector<Attribute, 2> distinctNonReplicatedMeshes;

  auto recordValue = [&](Value value) {
    if (!isa<RankedTensorType>(value.getType())) {
      return;
    }
    TensorShardingAttr sharding = getSharding(value);
    if (!sharding) {
      return;
    }
    Attribute meshOrRef = sharding.getMeshOrRef();
    if (!expectedMeshOrRef) {
      expectedMeshOrRef = meshOrRef;
    }
    if (!llvm::is_contained(distinctMeshes, meshOrRef)) {
      distinctMeshes.push_back(meshOrRef);
    }
    if (!isFullyReplicatedWithoutUnreducedAxes(sharding) &&
        !llvm::is_contained(distinctNonReplicatedMeshes, meshOrRef)) {
      distinctNonReplicatedMeshes.push_back(meshOrRef);
    }
  };
  for (Value operand : op->getOperands()) {
    recordValue(operand);
  }
  for (Value result : op->getResults()) {
    recordValue(result);
  }

  if (distinctMeshes.size() <= 1) {
    return success();
  }

  // Explicitly allow un-ruled or custom-rule ops when multiple distinct
  // non-replicated multi-device meshes conflict (TODO(b/434668939)), since
  // those are intentionally left untouched until explicit reshards support
  // custom sharding rules.
  if (!isa<CollectiveOpInterface>(op)) {
    OpShardingRuleAttr shardingRule = getOrCreateShardingRule(
        op, /*conservativePropagation=*/false, /*setShardingRuleOnOp=*/false);
    if ((!shardingRule || shardingRule.isCustom()) &&
        distinctNonReplicatedMeshes.size() >= 2 &&
        distinctMeshes.size() == distinctNonReplicatedMeshes.size()) {
      return success();
    }
  }

  return op->emitOpError(
             "uses multiple meshes on its tensor operands and "
             "results: expected single mesh matching ")
         << expectedMeshOrRef;
}

LogicalResult verifyCallOp(func::CallOp callOp,
                           const SymbolTable& symbolTable) {
  auto callee = symbolTable.lookup<func::FuncOp>(callOp.getCallee());
  if (!callee) {
    return success();
  }

  TensorShardingPerValueAttr funcArgShardings =
      getFuncArgShardings(callee, symbolTable);
  for (int64_t i = 0; i < callOp.getNumOperands(); ++i) {
    Value operand = callOp.getOperand(i);
    if (!isa<RankedTensorType>(operand.getType())) {
      continue;
    }
    TensorShardingAttr operandSharding = getSharding(operand);
    TensorShardingAttr targetSharding =
        funcArgShardings
            ? funcArgShardings.getSharding(i)
            : callee.getArgAttrOfType<TensorShardingAttr>(i, kShardingAttr);
    if (operandSharding && targetSharding &&
        operandSharding.getMeshOrRef() != targetSharding.getMeshOrRef()) {
      return callOp.emitOpError("operand ")
             << i << " uses mesh " << operandSharding.getMeshOrRef()
             << " which does not match callee argument mesh "
             << targetSharding.getMeshOrRef();
    }
  }

  TensorShardingPerValueAttr funcResultShardings =
      getFuncResultShardings(callee, symbolTable);
  for (int64_t i = 0; i < callOp.getNumResults(); ++i) {
    Value result = callOp.getResult(i);
    if (!isa<RankedTensorType>(result.getType())) {
      continue;
    }
    TensorShardingAttr callResultSharding = getSharding(result);
    TensorShardingAttr calleeResultSharding =
        funcResultShardings ? funcResultShardings.getSharding(i)
                            : getFuncResultSharding(callee, i);
    if (callResultSharding && calleeResultSharding &&
        callResultSharding.getMeshOrRef() !=
            calleeResultSharding.getMeshOrRef()) {
      return callOp.emitOpError("result ")
             << i << " uses mesh " << callResultSharding.getMeshOrRef()
             << " which does not match callee result mesh "
             << calleeResultSharding.getMeshOrRef();
    }
  }

  return success();
}

LogicalResult verifyFuncReturnOp(func::ReturnOp returnOp, func::FuncOp funcOp) {
  for (int64_t i = 0; i < returnOp.getNumOperands(); ++i) {
    Value operand = returnOp.getOperand(i);
    if (!isa<RankedTensorType>(operand.getType())) {
      continue;
    }
    TensorShardingAttr operandSharding = getSharding(operand);
    TensorShardingAttr targetSharding = getFuncResultSharding(funcOp, i);
    if (operandSharding && targetSharding &&
        operandSharding.getMeshOrRef() != targetSharding.getMeshOrRef()) {
      return returnOp.emitOpError("operand ")
             << i << " uses mesh " << operandSharding.getMeshOrRef()
             << " which does not match function result mesh "
             << targetSharding.getMeshOrRef();
    }
  }
  return success();
}

LogicalResult verifyDataFlowOp(ShardableDataFlowOpInterface dfOp) {
  for (Value owner : llvm::concat<Value>(dfOp.getOpResultEdgeOwners(),
                                         dfOp.getBlockArgumentEdgeOwners())) {
    TensorShardingAttr rawOwnerSharding = dfOp.getEdgeOwnerSharding(owner);
    if (!rawOwnerSharding) {
      continue;
    }
    TensorShardingAttr ownerSharding = dfOp.transformTargetSharding(
        owner, rawOwnerSharding,
        DataFlowShardingTransformType::kBeforeEdgePropagation);
    if (!ownerSharding) {
      continue;
    }
    for (OpOperand* sourceOpOperand : dfOp.getEdgeSources(owner)) {
      Value source = sourceOpOperand->get();
      if (!isa<RankedTensorType>(source.getType())) {
        continue;
      }
      TensorShardingAttr sourceSharding = getSharding(source);
      if (sourceSharding &&
          sourceSharding.getMeshOrRef() != ownerSharding.getMeshOrRef()) {
        return dfOp->emitOpError("has data-flow edge source using mesh ")
               << sourceSharding.getMeshOrRef()
               << " which does not match edge owner mesh "
               << ownerSharding.getMeshOrRef();
      }
    }
  }
  return success();
}

struct VerifySingleMeshConsistencyPass
    : public impl::VerifySingleMeshConsistencyPassBase<
          VerifySingleMeshConsistencyPass> {
  using VerifySingleMeshConsistencyPassBase::
      VerifySingleMeshConsistencyPassBase;

 protected:
  void runOnOperation() final {
    ModuleOp moduleOp = getOperation();
    SymbolTable symbolTable(moduleOp);
    MeshOp globalMeshOp = getGlobalMeshOp(moduleOp);

    for (func::FuncOp funcOp : moduleOp.getOps<func::FuncOp>()) {
      if (funcOp.isDeclaration()) {
        continue;
      }
      WalkResult walkResult = funcOp.walk([&](Operation* op) {
        if (isa<func::FuncOp>(op)) {
          return WalkResult::advance();
        }

        if (auto reshardOp = dyn_cast<ReshardOp>(op)) {
          return failed(verifyReshardOp(reshardOp, symbolTable, globalMeshOp))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }

        if (auto callOp = dyn_cast<func::CallOp>(op)) {
          return failed(verifyCallOp(callOp, symbolTable))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }

        if (auto returnOp = dyn_cast<func::ReturnOp>(op)) {
          return returnOp->getParentOp() == funcOp &&
                         failed(verifyFuncReturnOp(returnOp, funcOp))
                     ? WalkResult::interrupt()
                     : WalkResult::advance();
        }

        if (auto dfOp = dyn_cast<ShardableDataFlowOpInterface>(op)) {
          return failed(verifyDataFlowOp(dfOp)) ? WalkResult::interrupt()
                                                : WalkResult::advance();
        }

        if (op->hasTrait<OpTrait::IsTerminator>()) {
          return WalkResult::advance();
        }

        return failed(verifySingleMeshAcrossValues(op))
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      });

      if (walkResult.wasInterrupted()) {
        return signalPassFailure();
      }
    }
  }
};

}  // namespace

}  // namespace sdy
}  // namespace mlir
