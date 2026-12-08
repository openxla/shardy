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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "shardy/common/logging.h"
#include "shardy/dialect/sdy/ir/constants.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/export/passes.h"  // IWYU pragma: keep
#include "shardy/dialect/sdy/transforms/export/utils.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace mlir {
namespace sdy {

#define GEN_PASS_DEF_RESOLVESINGLEDEVICESHARDINGPASS
#include "shardy/dialect/sdy/transforms/export/passes.h.inc"

namespace {

// Returns the single device ID if sharding is placed on a single-device mesh.
std::optional<int64_t> getSingleDeviceId(TensorShardingAttr sharding,
                                         const SymbolTable& symbolTable) {
  MeshAttr mesh = sharding ? sharding.getMesh(symbolTable) : nullptr;
  if (!mesh || !mesh.isSingleDevice()) {
    return std::nullopt;
  }
  ArrayRef<int64_t> deviceIds = mesh.getDeviceIds();
  if (deviceIds.empty()) {
    return std::nullopt;
  }
  return deviceIds.front();
}

// Returns the single device ID for op if any of its result shardings (or the
// single rank-0 sharding on a zero-result func.call) specifies one. Emits an
// op error if single-device shardings disagree on device ID or coexist with
// non-replicated results.
FailureOr<std::optional<int64_t>> getSingleDeviceIdForOp(
    Operation* op, const SymbolTable& symbolTable) {
  std::optional<int64_t> targetDeviceId;
  bool hasNonReplicatedResult = false;
  for (Value result : op->getResults()) {
    TensorShardingAttr sharding = getSharding(result);
    if (!sharding) {
      continue;
    }
    std::optional<int64_t> deviceId = getSingleDeviceId(sharding, symbolTable);
    if (deviceId.has_value()) {
      if (targetDeviceId.has_value()) {
        if (*targetDeviceId != *deviceId) {
          return op->emitOpError(
              "has conflicting single-device result shardings");
        }
      } else {
        targetDeviceId = deviceId;
      }
    } else if (!isFullyReplicatedWithoutUnreducedAxes(sharding)) {
      hasNonReplicatedResult = true;
    }
  }

  if (op->getNumResults() == 0 && isa<func::CallOp>(op)) {
    ArrayRef<TensorShardingAttr> shardings = getShardings(op);
    if (shardings.size() == 1) {
      return getSingleDeviceId(shardings[0], symbolTable);
    }
  }

  if (targetDeviceId.has_value() && hasNonReplicatedResult) {
    return op->emitOpError(
        "cannot lower single-device op with non-replicated result sharding");
  }

  return targetDeviceId;
}

// Creates predicate: getDeviceId(...) == targetDeviceId
Value createDeviceGuard(Location loc, int64_t targetDeviceId,
                        int64_t replicaCount, int64_t partitionCount,
                        IRRewriter& rewriter) {
  Value currentDeviceId =
      getDeviceId(loc, replicaCount, partitionCount, rewriter);
  auto scalarUI32Type = RankedTensorType::get(
      {}, rewriter.getIntegerType(32, /*isSigned=*/false));
  SDY_CHECK_GE(targetDeviceId, 0);
  SDY_CHECK_LE(targetDeviceId, std::numeric_limits<uint32_t>::max());
  Value targetDeviceIdConst = stablehlo::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(scalarUI32Type,
                             static_cast<uint32_t>(targetDeviceId)));
  return stablehlo::CompareOp::create(rewriter, loc, currentDeviceId,
                                      targetDeviceIdConst,
                                      stablehlo::ComparisonDirection::EQ);
}

// Lowers a single-device operation into stablehlo.if guarded by target device
// ID, with an else-branch returning zeros or tokens. For stablehlo.send and
// stablehlo.recv, keeps the op at the top level with its single-device
// sharding attribute intact, and broadcasts any tensor results via
// stablehlo.select + sdy.all_reduce.
LogicalResult resolveSingleDeviceOp(Operation* op, int64_t targetDeviceId,
                                    const SymbolTable& symbolTable,
                                    MeshOp globalMeshOp, int64_t replicaCount,
                                    int64_t partitionCount,
                                    IRRewriter& rewriter) {
  if (!isa<stablehlo::SendOp, stablehlo::RecvOp>(op)) {
    for (Type type : op->getResultTypes()) {
      if (!isa<RankedTensorType, stablehlo::TokenType>(type)) {
        return op->emitOpError(
                   "cannot lower single-device op with unsupported result "
                   "type ")
               << type;
      }
    }
  }

  Location loc = op->getLoc();

  llvm::SmallSetVector<ReshardOp, 4> operandReshards;
  for (OpOperand& operand : op->getOpOperands()) {
    if (auto reshardOp = operand.get().getDefiningOp<ReshardOp>()) {
      if (isSingleDeviceSharding(reshardOp.getSharding(), symbolTable)) {
        operand.set(reshardOp.getInput());
        operandReshards.insert(reshardOp);
      }
    }
  }

  // Produce zero-masked results on non-target devices:
  // - For send/recv: keep op at the top level and mask tensor results with
  //   stablehlo.select.
  // - For other ops: wrap op in stablehlo.if with zeros in the false branch.
  SmallVector<Value> maskedResults;
  if (isa<stablehlo::SendOp, stablehlo::RecvOp>(op)) {
    rewriter.setInsertionPointAfter(op);
    Value isTargetDevice;
    for (Value result : op->getResults()) {
      auto rankedType = dyn_cast<RankedTensorType>(result.getType());
      if (!rankedType) {
        maskedResults.push_back(result);
        continue;
      }
      if (!isTargetDevice) {
        isTargetDevice = createDeviceGuard(loc, targetDeviceId, replicaCount,
                                           partitionCount, rewriter);
      }
      Value zeroConst = createZeroConstant(loc, rankedType, rewriter);
      maskedResults.push_back(stablehlo::SelectOp::create(
          rewriter, loc, rankedType, isTargetDevice, result, zeroConst));
    }
  } else {
    rewriter.setInsertionPoint(op);

    Value isTargetDevice = createDeviceGuard(loc, targetDeviceId, replicaCount,
                                             partitionCount, rewriter);

    SmallVector<Type> resultTypes(op->getResultTypes());
    auto ifOp =
        stablehlo::IfOp::create(rewriter, loc, resultTypes, isTargetDevice);

    // True branch: executes op
    Block* trueBlock = new Block();
    ifOp.getTrueBranch().push_back(trueBlock);
    rewriter.setInsertionPointToStart(trueBlock);
    Operation* clonedOp = rewriter.clone(*op);
    clonedOp->removeAttr(kShardingAttr);
    stablehlo::ReturnOp::create(rewriter, loc, clonedOp->getResults());

    // False branch: returns zero tensors or tokens
    Block* falseBlock = new Block();
    ifOp.getFalseBranch().push_back(falseBlock);
    rewriter.setInsertionPointToStart(falseBlock);
    SmallVector<Value> falseZeros;
    for (Type type : resultTypes) {
      if (auto rankedType = dyn_cast<RankedTensorType>(type)) {
        Value zeroConst = createZeroConstant(loc, rankedType, rewriter);
        falseZeros.push_back(zeroConst);
      } else if (isa<stablehlo::TokenType>(type)) {
        Value tokenConst = stablehlo::CreateTokenOp::create(rewriter, loc);
        falseZeros.push_back(tokenConst);
      }
    }
    stablehlo::ReturnOp::create(rewriter, loc, falseZeros);

    rewriter.setInsertionPointAfter(ifOp);
    maskedResults.assign(ifOp.result_begin(), ifOp.result_end());
  }

  // Broadcast ranked tensor results to all devices via all-reduce sum and
  // replace uses of the original results.
  SmallVector<AxisRefAttr> allReduceAxes;
  for (MeshAxisAttr axis : globalMeshOp.getMesh().getAxes()) {
    allReduceAxes.push_back(
        AxisRefAttr::get(rewriter.getContext(), axis.getName()));
  }

  for (auto [result, maskedResult] :
       llvm::zip(op->getResults(), maskedResults)) {
    auto rankedType = dyn_cast<RankedTensorType>(result.getType());
    if (!rankedType) {
      if (result != maskedResult) {
        result.replaceAllUsesWith(maskedResult);
      }
      continue;
    }
    TensorShardingAttr replicatedSharding =
        getGlobalReplicatedSharding(rankedType.getRank(), globalMeshOp);
    RankedTensorType reduceType = getZeroMaskedSumType(rankedType, rewriter);
    Value reduceInput = bitcastToType(loc, maskedResult, reduceType, rewriter);
    auto allReduceOp =
        AllReduceOp::create(rewriter, loc, reduceInput, allReduceAxes,
                            ReductionOp::SUM, replicatedSharding);
    Value broadcastResult = bitcastToType(
        loc, allReduceOp.getResult(), rankedType, rewriter, replicatedSharding);
    for (OpOperand& use : llvm::make_early_inc_range(result.getUses())) {
      if (use.getOwner() == maskedResult.getDefiningOp()) {
        continue;
      }
      if (auto reshardOp = dyn_cast<ReshardOp>(use.getOwner())) {
        if (reshardOp.getSharding() == replicatedSharding) {
          reshardOp.replaceAllUsesWith(broadcastResult);
          rewriter.eraseOp(reshardOp);
          continue;
        }
      }
      use.set(broadcastResult);
    }
  }

  if (!isa<stablehlo::SendOp, stablehlo::RecvOp>(op)) {
    rewriter.eraseOp(op);
  }

  for (ReshardOp reshardOp : operandReshards) {
    if (reshardOp->use_empty()) {
      rewriter.eraseOp(reshardOp);
    }
  }
  return success();
}

// Returns true if funcOp has at least one non-single-device sharding in its
// argument or result signature.
bool hasNonSingleDeviceSignatureSharding(func::FuncOp funcOp,
                                         const SymbolTable& symbolTable) {
  auto isNonSingleDevice = [&](TensorShardingAttr sharding) {
    return sharding && !isSingleDeviceSharding(sharding, symbolTable);
  };
  for (int64_t i = 0; i < funcOp.getNumArguments(); ++i) {
    if (isNonSingleDevice(getSharding(funcOp.getArgument(i)))) {
      return true;
    }
  }
  for (int64_t i = 0; i < funcOp.getNumResults(); ++i) {
    if (isNonSingleDevice(getFuncResultSharding(funcOp, i))) {
      return true;
    }
  }
  return false;
}

// Returns true if callOp targets a defined function with at least one
// non-single-device signature sharding. External declarations and unannotated
// callees are excluded so single-device calls to them stay device-guarded by
// resolveSingleDeviceOp instead of executing on every device.
bool isBoundaryCallOp(func::CallOp callOp, const SymbolTable& symbolTable) {
  auto callee = symbolTable.lookup<func::FuncOp>(callOp.getCallee());
  return callee && !callee.isDeclaration() &&
         hasNonSingleDeviceSignatureSharding(callee, symbolTable);
}

// Category 2 control-flow, call, and dataflow boundary ops propagate
// single-device shardings per slot rather than executing the whole operation
// on a single device (Category 1 leaf ops). Callers skip sdy dialect ops (such
// as sdy.manual_computation) beforehand.
bool isSingleDeviceBoundaryOp(Operation* op, const SymbolTable& symbolTable) {
  if (auto callOp = dyn_cast<func::CallOp>(op)) {
    return isBoundaryCallOp(callOp, symbolTable);
  }
  return isa<ShardableDataFlowOpInterface>(op);
}

// Computes the rank needed to attach a multi-device TensorShardingAttr to
// type on globalMeshOp, matching verifyTensorShardingAttr:
// - RankedTensorType -> rankedType.getRank()
// - size-1 TupleType -> unwraps its single element (RankedTensorType or
//   non-shaped rank 0)
// - non-shaped, non-tuple types (such as !stablehlo.token) -> 0
// Emits an op error on UnrankedTensorType (including inside a size-1 tuple)
// or TupleType of size != 1.
FailureOr<int64_t> getPromotedShardingRank(Operation* op, Type type) {
  auto shapedType = dyn_cast<ShapedType>(type);
  if (auto tupleType = dyn_cast<TupleType>(type)) {
    if (tupleType.size() != 1) {
      return op->emitOpError(
                 "cannot promote single-device sharding on tuple of size ")
             << tupleType.size() << " onto global mesh";
    }
    shapedType = dyn_cast<ShapedType>(tupleType.getType(0));
  }
  if (!shapedType) {
    return 0;
  }
  if (!shapedType.hasRank()) {
    return op->emitOpError(
               "cannot promote single-device sharding on unranked tensor type ")
           << type << " onto global mesh";
  }
  return shapedType.getRank();
}

// Returns updated shardings with any single-device entries promoted to closed
// fully-replicated shardings on globalMeshOp, or std::nullopt if unchanged.
//
// Zero-result boundary ops (such as void func.call) may still carry a single
// rank-0 sharding attribute (types.empty() && shardings.size() == 1), in which
// case the promoted sharding is also rank 0.
FailureOr<std::optional<SmallVector<TensorShardingAttr>>>
promoteSingleDeviceShardings(Operation* op,
                             ArrayRef<TensorShardingAttr> shardings,
                             TypeRange types, const SymbolTable& symbolTable,
                             MeshOp globalMeshOp) {
  if (shardings.empty() || (shardings.size() != types.size() &&
                            !(types.empty() && shardings.size() == 1))) {
    return std::optional<SmallVector<TensorShardingAttr>>(std::nullopt);
  }
  SmallVector<TensorShardingAttr> updated = llvm::to_vector(shardings);
  bool modified = false;
  for (size_t i = 0; i < updated.size(); ++i) {
    if (isSingleDeviceSharding(updated[i], symbolTable)) {
      int64_t rank = 0;
      if (!types.empty()) {
        FailureOr<int64_t> promotedRank = getPromotedShardingRank(op, types[i]);
        if (failed(promotedRank)) {
          return failure();
        }
        rank = *promotedRank;
      }
      updated[i] = getGlobalReplicatedSharding(rank, globalMeshOp);
      modified = true;
    }
  }
  if (!modified) {
    return std::optional<SmallVector<TensorShardingAttr>>(std::nullopt);
  }
  return std::optional<SmallVector<TensorShardingAttr>>(std::move(updated));
}

// Promotes single-device boundary slots on StableHLO
// ShardableDataFlowOpInterface and defined multi-device func.call ops to
// closed replicated shardings on globalMeshOp.
LogicalResult promoteBoundaryOpSingleDeviceShardings(
    Operation* op, const SymbolTable& symbolTable, MeshOp globalMeshOp) {
  if (auto dataFlowOp = dyn_cast<ShardableDataFlowOpInterface>(op)) {
    FailureOr<std::optional<SmallVector<TensorShardingAttr>>> argShardings =
        promoteSingleDeviceShardings(
            op, dataFlowOp.getBlockArgumentEdgeOwnerShardings(),
            TypeRange(dataFlowOp.getBlockArgumentEdgeOwners()), symbolTable,
            globalMeshOp);
    if (failed(argShardings)) {
      return failure();
    }
    if (*argShardings) {
      dataFlowOp.setBlockArgumentEdgeOwnerShardings(**argShardings);
    }
    FailureOr<std::optional<SmallVector<TensorShardingAttr>>> resultShardings =
        promoteSingleDeviceShardings(
            op, dataFlowOp.getOpResultEdgeOwnerShardings(),
            TypeRange(dataFlowOp.getOpResultEdgeOwners()), symbolTable,
            globalMeshOp);
    if (failed(resultShardings)) {
      return failure();
    }
    if (*resultShardings) {
      dataFlowOp.setOpResultEdgeOwnerShardings(**resultShardings);
    }
    return success();
  }

  if (auto callOp = dyn_cast<func::CallOp>(op)) {
    FailureOr<std::optional<SmallVector<TensorShardingAttr>>> callShardings =
        promoteSingleDeviceShardings(op, getShardings(callOp),
                                     callOp.getResultTypes(), symbolTable,
                                     globalMeshOp);
    if (failed(callShardings)) {
      return failure();
    }
    if (*callShardings) {
      setShardings(callOp, **callShardings);
    }
  }
  return success();
}

// Promotes remaining Category 2 boundary single-device slots to global
// replicated and removes or rewrites leftover single-device boundary reshards.
LogicalResult resolveBoundarySingleDeviceShardingsAndReshards(
    func::FuncOp funcOp, const SymbolTable& symbolTable, MeshOp globalMeshOp,
    IRRewriter& rewriter) {
  SmallVector<Operation*> boundaryOps;
  SmallVector<ReshardOp> reshardOps;
  funcOp.walk([&](Operation* op) {
    if (op->getName().getStringRef().starts_with("sdy.")) {
      auto reshardOp = dyn_cast<ReshardOp>(op);
      if (!reshardOp) {
        return;
      }
      reshardOps.push_back(reshardOp);

      // Check ranked-tensor reshards before promoting boundary ops so
      // getSharding still reflects the original single-device state of boundary
      // slots and upstream reshards. Non-ranked (e.g. token) reshards are
      // skipped from pivoting in InsertExplicitReshardsPass.
      if (isa<RankedTensorType>(reshardOp.getType())) {
        TensorShardingAttr inSharding = getSharding(reshardOp.getInput());
        TensorShardingAttr outSharding = reshardOp.getSharding();
        if (isSingleDeviceSharding(outSharding, symbolTable)) {
          // Surviving reshards into a single-device mesh must originate from
          // an unannotated, matching single-device, or multi-device fully
          // replicated (non-unreduced) input.
          SDY_CHECK(!inSharding ||
                    (isFullyReplicatedWithoutUnreducedAxes(inSharding) &&
                     (!isSingleDeviceSharding(inSharding, symbolTable) ||
                      inSharding.getMesh(symbolTable) ==
                          outSharding.getMesh(symbolTable))))
              << "Unexpected non-replicated, unreduced, or mismatched "
                 "single-device input reshard to single-device mesh.";
        }
        if (isSingleDeviceSharding(inSharding, symbolTable)) {
          // Surviving reshards out of a single-device boundary slot or reshard
          // must target a fully replicated (non-unreduced) sharding.
          SDY_CHECK(isFullyReplicatedWithoutUnreducedAxes(outSharding))
              << "Unexpected non-replicated or unreduced output reshard from "
                 "single-device value.";
        }
      }
      return;
    }
    if (isSingleDeviceBoundaryOp(op, symbolTable)) {
      boundaryOps.push_back(op);
    }
  });

  for (Operation* op : boundaryOps) {
    if (failed(promoteBoundaryOpSingleDeviceShardings(op, symbolTable,
                                                      globalMeshOp))) {
      return failure();
    }
  }

  for (ReshardOp reshardOp : reshardOps) {
    TensorShardingAttr outSharding = reshardOp.getSharding();
    bool outIsSingleDevice = isSingleDeviceSharding(outSharding, symbolTable);
    if (!outIsSingleDevice &&
        !isReplicatedOnGlobalMesh(outSharding, globalMeshOp)) {
      continue;
    }
    Value input = reshardOp.getInput();
    TensorShardingAttr inSharding = getSharding(input);
    if (isReplicatedOnGlobalMesh(inSharding, globalMeshOp)) {
      rewriter.replaceOp(reshardOp, input);
    } else if (outIsSingleDevice) {
      FailureOr<int64_t> rank =
          getPromotedShardingRank(reshardOp, reshardOp.getType());
      if (failed(rank)) {
        return failure();
      }
      reshardOp.setShardingAttr(
          getGlobalReplicatedSharding(*rank, globalMeshOp));
    }
  }
  return success();
}

struct ResolveSingleDeviceShardingPass
    : public impl::ResolveSingleDeviceShardingPassBase<
          ResolveSingleDeviceShardingPass> {
  using ResolveSingleDeviceShardingPassBase::
      ResolveSingleDeviceShardingPassBase;

 protected:
  void runOnOperation() final {
    func::FuncOp funcOp = getOperation();
    ModuleOp moduleOp = funcOp->getParentOfType<ModuleOp>();
    MeshOp globalMeshOp = getGlobalMeshOp(moduleOp);
    if (!globalMeshOp) {
      return;
    }

    SymbolTable symbolTable(moduleOp);
    SmallVector<std::pair<Operation*, int64_t>> singleDevOps;
    WalkResult walkResult = funcOp.walk([&](Operation* op) {
      if (op->getName().getStringRef().starts_with("sdy.") ||
          isSingleDeviceBoundaryOp(op, symbolTable)) {
        return WalkResult::advance();
      }
      FailureOr<std::optional<int64_t>> targetDeviceId =
          getSingleDeviceIdForOp(op, symbolTable);
      if (failed(targetDeviceId)) {
        return WalkResult::interrupt();
      }
      if (targetDeviceId->has_value()) {
        singleDevOps.emplace_back(op, **targetDeviceId);
      }
      return WalkResult::advance();
    });
    if (walkResult.wasInterrupted()) {
      return signalPassFailure();
    }

    IRRewriter rewriter(funcOp);
    for (auto [op, targetDeviceId] : singleDevOps) {
      if (failed(resolveSingleDeviceOp(op, targetDeviceId, symbolTable,
                                       globalMeshOp, replicaCount,
                                       partitionCount, rewriter))) {
        return signalPassFailure();
      }
    }
    if (failed(resolveBoundarySingleDeviceShardingsAndReshards(
            funcOp, symbolTable, globalMeshOp, rewriter))) {
      return signalPassFailure();
    }
  }
};

}  // namespace
}  // namespace sdy
}  // namespace mlir
