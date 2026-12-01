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

#include "shardy/dialect/sdy/transforms/propagation/basic_propagation.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Timer.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Action.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/PatternApplicator.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/TypeID.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "shardy/dialect/sdy/ir/testing_utils.h"
#include "shardy/dialect/sdy/ir/utils.h"
#include "shardy/dialect/sdy/transforms/common/propagation_options.h"
#include "shardy/dialect/sdy/transforms/import/passes.h"
#include "shardy/dialect/sdy/transforms/propagation/aggressive_propagation.h"
#include "shardy/dialect/sdy/transforms/propagation/op_priority_propagation.h"
#include "shardy/dialect/sdy/transforms/propagation/passes.h"
#include "shardy/dialect/sdy/transforms/propagation/user_priority_propagation.h"
#include <gtest/gtest.h>

namespace mlir {
namespace sdy {
namespace {

using BasicPropagationTest = ShardyTestBase;

TEST_F(BasicPropagationTest, ConcurrentNestedModulesNoActionHandlerRace) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      module @m0 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m1 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m2 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m3 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m4 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m5 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m6 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
      module @m7 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                        %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
          %1 = stablehlo.add %0, %arg1 : tensor<8x8xf32>
          %2 = stablehlo.add %1, %arg1 : tensor<8x8xf32>
          return %2 : tensor<8x8xf32>
        }
      }
    }
  )mlir";

  ASSERT_TRUE(context.isMultithreadingEnabled());
  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  OpPassManager& nestedPm = pm.nest<ModuleOp>();
  nestedPm.addPass(createApplyShardingConstraintsPass());
  nestedPm.addPass(createBasicPropagationPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  EXPECT_FALSE(context.hasActionHandler());
}

TEST_F(BasicPropagationTest,
       UnregistersActionHandlerWhenDebugShardingOriginsEnabled) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      sdy.mesh @mesh = <["a"=2, "b"=2]>
      func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                      %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
        %0 = stablehlo.add %arg0, %arg1 : tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  ASSERT_TRUE(module);

  PropagationOptions options;
  options.debugShardingOrigins = true;
  options.debugPropagationEdgeSharding = false;

  PassManager pm(&context);
  pm.addPass(createBasicPropagationPass(options));
  ASSERT_TRUE(succeeded(pm.run(*module)));
  EXPECT_FALSE(context.hasActionHandler());
}

TEST_F(BasicPropagationTest,
       UnregistersActionHandlerWhenDebugPropagationEdgeShardingEnabled) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      sdy.mesh @mesh = <["a"=2, "b"=2]>
      func.func @main(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
                      %arg1: tensor<8x8xf32>) -> tensor<8x8xf32> {
        %0 = stablehlo.add %arg0, %arg1 : tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  ASSERT_TRUE(module);

  PropagationOptions options;
  options.debugShardingOrigins = false;
  options.debugPropagationEdgeSharding = true;

  PassManager pm(&context);
  pm.addPass(createBasicPropagationPass(options));
  ASSERT_TRUE(succeeded(pm.run(*module)));
  EXPECT_FALSE(context.hasActionHandler());
}

TEST_F(BasicPropagationTest,
       DoesNotReenqueueParentOpsOnArgOrTerminatorShardingUpdate) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      sdy.mesh @mesh = <["a"=2, "b"=2]>
      func.func @main(
          %arg0: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
          %arg1: tensor<4x6xf32>,
          %arg2: tensor<6x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
          %arg3: tensor<6x8xf32>,
          %arg4: tensor<4x10xf32>,
          %arg5: tensor<4x10xf32>,
          %arg6: tensor<4x12xf32>,
          %arg7: tensor<4x12xf32>)
          -> (tensor<4x6xf32>, tensor<6x8xf32>, tensor<4x10xf32>, tensor<4x12xf32>) {
        %0 = stablehlo.add %arg0, %arg1 : tensor<4x6xf32>
        %1 = stablehlo.add %arg2, %arg3 : tensor<6x8xf32>
        %2:2 = sdy.manual_computation(%arg4, %arg5, %arg6, %arg7)
            in_shardings=[
              <@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {?}]>,
              <@mesh, [{"a"}, {"b"}]>, <@mesh, [{"a"}, {?}]>]
            out_shardings=[
              <@mesh, [{"a"}, {?}]>, <@mesh, [{"a"}, {?}]>]
            manual_axes={"a"} (
                %in0: tensor<2x10xf32>, %in1: tensor<2x10xf32>,
                %in2: tensor<2x12xf32>, %in3: tensor<2x12xf32>) {
          %m0 = stablehlo.add %in0, %in1 : tensor<2x10xf32>
          %m1 = stablehlo.add %in2, %in3 : tensor<2x12xf32>
          sdy.return %m0, %m1 : tensor<2x10xf32>, tensor<2x12xf32>
        } : (tensor<4x10xf32>, tensor<4x10xf32>, tensor<4x12xf32>, tensor<4x12xf32>)
            -> (tensor<4x10xf32>, tensor<4x12xf32>)
        return %0, %1, %2#0, %2#1
            : tensor<4x6xf32>, tensor<6x8xf32>, tensor<4x10xf32>, tensor<4x12xf32>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  ASSERT_TRUE(module);

  int funcOpPatternAttempts = 0;
  int manualOpPatternAttempts = 0;
  context.registerActionHandler([&](llvm::function_ref<void()> transform,
                                    const tracing::Action& action) {
    if (action.getTag() == ApplyPatternAction::tag &&
        !action.getContextIRUnits().empty()) {
      if (auto* op =
              llvm::dyn_cast<Operation*>(action.getContextIRUnits().front())) {
        if (llvm::isa<func::FuncOp>(op)) {
          ++funcOpPatternAttempts;
        } else if (llvm::isa<ManualComputationOp>(op)) {
          ++manualOpPatternAttempts;
        }
      }
    }
    transform();
  });

  PassManager pm(&context);
  pm.addPass(createBasicPropagationPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));
  context.registerActionHandler(nullptr);

  // 1 attempt per greedy iteration (1 in NDEBUG, 2 in debug builds).
  // Re-enqueuing parent ops via modifyOpInPlace would trigger O(K) attempts
  // and O(K * N) DeadnessCache region walks.
  EXPECT_GE(funcOpPatternAttempts, 1);
  EXPECT_LE(funcOpPatternAttempts, 2);
  EXPECT_GE(manualOpPatternAttempts, 1);
  EXPECT_LE(manualOpPatternAttempts, 2);

  func::FuncOp funcOp = *module->getOps<func::FuncOp>().begin();
  for (int argIdx : {1, 3}) {
    TensorShardingAttr sharding = getSharding(funcOp.getArgument(argIdx));
    ASSERT_NE(sharding, nullptr);
    EXPECT_EQ(strippedAttrString(sharding, /*stripMnemonic=*/true),
              "<@mesh, [{\"a\", ?}, {\"b\", ?}]>");
  }
  for (int resIdx : {0, 1}) {
    TensorShardingAttr sharding = getFuncResultSharding(funcOp, resIdx);
    ASSERT_NE(sharding, nullptr);
    EXPECT_EQ(strippedAttrString(sharding, /*stripMnemonic=*/true),
              "<@mesh, [{\"a\", ?}, {\"b\", ?}]>");
  }

  ManualComputationOp manualOp = *funcOp.getOps<ManualComputationOp>().begin();
  for (int inIdx : {1, 3}) {
    TensorShardingAttr sharding = manualOp.getInSharding(inIdx);
    ASSERT_NE(sharding, nullptr);
    EXPECT_EQ(strippedAttrString(sharding, /*stripMnemonic=*/true),
              "<@mesh, [{\"a\"}, {\"b\", ?}]>");
  }
  for (int outIdx : {0, 1}) {
    TensorShardingAttr innerSharding =
        getSharding(getBodyTerminatorOperand(manualOp, outIdx));
    ASSERT_NE(innerSharding, nullptr);
    EXPECT_EQ(strippedAttrString(innerSharding, /*stripMnemonic=*/true),
              "<@mesh, [{?}, {\"b\", ?}]>");
  }
}

std::string moduleToString(ModuleOp moduleOp) {
  std::string out;
  llvm::raw_string_ostream os(out);
  moduleOp.print(os);
  return out;
}

// Subclass passing a freshly constructed `SymbolUserMap` and `SymbolTable` into
// `AggressivePropagationPassImpl::propagate`, exercising both direct-caller
// fallbacks and giving a reference oracle for LIFO `func.call` order.
struct ExplicitUserMapAggressivePass
    : public PassWrapper<ExplicitUserMapAggressivePass,
                         AggressivePropagationPassImpl> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExplicitUserMapAggressivePass)

  StringRef getArgument() const final { return "test-explicit-user-map"; }

  LogicalResult propagate(
      ModuleOp moduleOp, const SymbolTable&, const SymbolUserMap&,
      const ShardingGroupMap& shardingGroupMap,
      GetDirectionToPropagateFn getDirectionToPropagate) final {
    SymbolTableCollection collection;
    SymbolUserMap explicitMap(collection, moduleOp);
    return AggressivePropagationPassImpl::propagate(
        moduleOp, collection.getSymbolTable(moduleOp), explicitMap,
        shardingGroupMap, getDirectionToPropagate);
  }
};

// Subclass forwarding a custom direction predicate through op-priority rounds
// 0..4, exercising non-default `getArgument()` handling including round 4.
struct ForwardOnlyOpPriorityPass
    : public PassWrapper<ForwardOnlyOpPriorityPass,
                         OpPriorityPropagationPassImpl> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ForwardOnlyOpPriorityPass)

  StringRef getArgument() const final { return "test-forward-only-op-prio"; }

  LogicalResult propagate(ModuleOp moduleOp, const SymbolTable& symbolTable,
                          const SymbolUserMap& userMap,
                          const ShardingGroupMap& shardingGroupMap,
                          GetDirectionToPropagateFn) final {
    return OpPriorityPropagationPassImpl::propagate(
        moduleOp, symbolTable, userMap, shardingGroupMap,
        [](Operation*, int64_t factorIndex) {
          return factorIndex == 0 ? PropagationDirection::FORWARD
                                  : PropagationDirection::NONE;
        });
  }
};

// Verifies that LIFO nested-region caller indexing matches `SymbolUserMap`
// verbatim, including when caller order breaks a sharding conflict tie between
// calls inside multi-region ops (`stablehlo.if`) and later top-level calls.
TEST_F(BasicPropagationTest,
       NestedRegionCallerOrderMatchesExplicitSymbolUserMap) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      sdy.mesh @mesh = <["a"=2, "b"=2]>
      func.func private @callee(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
        %0 = stablehlo.negate %arg0 : tensor<8x8xf32>
        return %0 : tensor<8x8xf32>
      }
      func.func @main(
          %pred: tensor<i1>,
          %x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>},
          %y: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {?}]>},
          %z: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {"a"}]>})
          -> (tensor<8x8xf32>, tensor<8x8xf32>) {
        %if_res = "stablehlo.if"(%pred) ({
          %c0 = func.call @callee(%x) : (tensor<8x8xf32>) -> tensor<8x8xf32>
          stablehlo.return %c0 : tensor<8x8xf32>
        }, {
          %c1 = func.call @callee(%y) : (tensor<8x8xf32>) -> tensor<8x8xf32>
          stablehlo.return %c1 : tensor<8x8xf32>
        }) : (tensor<i1>) -> tensor<8x8xf32>
        %top = func.call @callee(%z) : (tensor<8x8xf32>) -> tensor<8x8xf32>
        return %if_res, %top : tensor<8x8xf32>, tensor<8x8xf32>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> fastMod =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  OwningOpRef<ModuleOp> refMod =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  ASSERT_TRUE(fastMod && refMod);

  PassManager fastPm(&context);
  fastPm.addPass(createAddDataFlowEdgesPass());
  fastPm.addPass(createAggressivePropagationPass());
  ASSERT_TRUE(succeeded(fastPm.run(*fastMod)));

  PassManager refPm(&context);
  refPm.addPass(createAddDataFlowEdgesPass());
  refPm.addPass(std::make_unique<ExplicitUserMapAggressivePass>());
  ASSERT_TRUE(succeeded(refPm.run(*refMod)));

  EXPECT_EQ(moduleToString(*fastMod), moduleToString(*refMod));
}

TEST_F(BasicPropagationTest,
       ConcurrentDistinctMeshesAndMultiEmptySingleInlineMeshFallback) {
  // Concurrent nested modules with distinct `@mesh` definitions verify
  // thread-local and per-SymbolTable isolation of `ActiveRunState`.
  constexpr const char* kNestedStr = R"mlir(
    module {
      module @m0 {
        sdy.mesh @mesh = <["a"=2, "b"=2]>
        sdy.mesh @mesh2 = <["a"=2, "b"=2]>
        sdy.mesh @empty = <[]>
        sdy.mesh @single = <[], device_ids=[0]>
        func.func @main(
            %a: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>},
            %b: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@empty, [{?}, {?}]>},
            %c: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh2, [{?}, {"b"}]>},
            %d: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@single, []>},
            %e: tensor<8x8xf32>,
            %inl: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<mesh<["a"=2, "b"=2]>, [{"a"}, {?}]>})
            -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
          %0 = stablehlo.add %a, %b : tensor<8x8xf32>
          %1 = stablehlo.add %a, %c : tensor<8x8xf32>
          %2 = stablehlo.add %d, %e : tensor<8x8xf32>
          %3 = stablehlo.add %a, %inl : tensor<8x8xf32>
          return %0, %1, %2, %3
              : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
        }
      }
      module @m1 {
        sdy.mesh @mesh = <["a"=4, "b"=2]>
        func.func @main(
            %a: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
            %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = stablehlo.add %a, %b : tensor<8x8xf32>
          return %0 : tensor<8x8xf32>
        }
      }
      module @m2 {
        sdy.mesh @mesh = <["a"=2, "b"=4]>
        func.func @main(
            %a: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
            %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = stablehlo.add %a, %b : tensor<8x8xf32>
          return %0 : tensor<8x8xf32>
        }
      }
      module @m3 {
        sdy.mesh @mesh = <["a"=8, "b"=1]>
        func.func @main(
            %a: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>},
            %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
          %0 = stablehlo.add %a, %b : tensor<8x8xf32>
          return %0 : tensor<8x8xf32>
        }
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kNestedStr, &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  pm.nest<ModuleOp>().addPass(createUserPriorityPropagationPass());
  ASSERT_TRUE(succeeded(pm.run(*module)));

  ModuleOp m0 = *module->getOps<ModuleOp>().begin();
  func::FuncOp main0 = *m0.getOps<func::FuncOp>().begin();
  EXPECT_EQ(strippedAttrString(getFuncResultSharding(main0, 0), true),
            "<@mesh, [{\"a\", ?}, {\"b\", ?}]>");
  EXPECT_EQ(strippedAttrString(getFuncResultSharding(main0, 1), true),
            "<@mesh, [{\"a\", ?}, {\"b\", ?}]>");
  EXPECT_EQ(getFuncResultSharding(main0, 2), nullptr);
  EXPECT_EQ(getSharding(main0.getArgument(4)), nullptr);
  EXPECT_EQ(strippedAttrString(getFuncResultSharding(main0, 3), true),
            "<@mesh, [{\"a\", ?}, {\"b\", ?}]>");
}

// Verifies that attaching an action handler bypasses pre-getShardings and
// pre-projection skips while producing byte-identical propagated IR (covering
// all-NONE barriers, pure-FORWARD multi-operand sideways propagation, closed
// targets, uniform converged chains, sub-axes, scalar operands, and
// `keepShardingRules = true`).
TEST_F(BasicPropagationTest,
       PreProjectionSkipsMatchActionHandlerOracleAndKeepShardingRules) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      sdy.mesh @mesh = <["a"=4, "b"=2]>
      func.func @main(
          %a: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}p0, {"b"}p1]>},
          %b: tensor<8x8xf32>,
          %closed: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          %rep: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {?}], replicated={"b"}>},
          %idx: tensor<i32>)
          -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<4x8xf32>, tensor<8x8xf32>) {
        %none = sdy.propagation_barrier %a allowed_direction=NONE : tensor<8x8xf32>
        %fwd = sdy.propagation_barrier %a allowed_direction=FORWARD : tensor<8x8xf32>
        %bwd = sdy.propagation_barrier %b allowed_direction=BACKWARD : tensor<8x8xf32>
        %c0 = stablehlo.add %fwd, %b : tensor<8x8xf32>
        %c1 = stablehlo.multiply %c0, %c0 : tensor<8x8xf32>
        %c2 = stablehlo.tanh %c1 : tensor<8x8xf32>
        %side = stablehlo.add %a, %rep {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>} : tensor<8x8xf32>
        %ds = stablehlo.dynamic_slice %c2, %idx, %idx, sizes = [4, 8] : (tensor<8x8xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
        %v = stablehlo.slice %a [0:8, 0:1] : (tensor<8x8xf32>) -> tensor<8x1xf32>
        %v1 = stablehlo.reshape %v : (tensor<8x1xf32>) -> tensor<8xf32>
        %bc = stablehlo.broadcast_in_dim %v1, dims = [0] : (tensor<8xf32>) -> tensor<8x8xf32>
        %dot = stablehlo.dot_general %bc, %c2, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
        %mix = stablehlo.add %dot, %bwd : tensor<8x8xf32>
        %end = stablehlo.add %none, %closed : tensor<8x8xf32>
        %out = stablehlo.add %side, %end : tensor<8x8xf32>
        return %c2, %mix, %ds, %out
            : tensor<8x8xf32>, tensor<8x8xf32>, tensor<4x8xf32>, tensor<8x8xf32>
      }
    }
  )mlir";

  for (bool keepRules : {false, true}) {
    OwningOpRef<ModuleOp> fastMod =
        parseSourceString<ModuleOp>(kModuleStr, &context);
    OwningOpRef<ModuleOp> oracleMod =
        parseSourceString<ModuleOp>(kModuleStr, &context);
    ASSERT_TRUE(fastMod && oracleMod);

    PropagationOptions opts;
    opts.keepShardingRules = keepRules;

    PassManager fastPm(&context);
    fastPm.addPass(createUserPriorityPropagationPass(opts, /*dumpIndex=*/0));
    ASSERT_TRUE(succeeded(fastPm.run(*fastMod)));

    int sourceShardingActions = 0;
    context.registerActionHandler([&](llvm::function_ref<void()> transform,
                                      const tracing::Action& action) {
      if (action.getTag() != ApplyPatternAction::tag) {
        ++sourceShardingActions;
      }
      transform();
    });
    PassManager oraclePm(&context);
    oraclePm.addPass(createUserPriorityPropagationPass(opts, /*dumpIndex=*/0));
    ASSERT_TRUE(succeeded(oraclePm.run(*oracleMod)));
    context.registerActionHandler(nullptr);

    EXPECT_GT(sourceShardingActions, 20);
    EXPECT_EQ(moduleToString(*fastMod), moduleToString(*oracleMod));
  }
}

TEST_F(BasicPropagationTest,
       ForwardOnlyOpPrioritySubclassAndPureForwardSidewaysPropagation) {
  constexpr const char* kModuleStr = R"mlir(
    module {
      sdy.mesh @mesh = <["a"=2, "b"=2]>
      func.func @main(
          %x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>},
          %peer: tensor<8x8xf32>,
          %y: tensor<8x8xf32>)
          -> (tensor<8x8xf32>, tensor<8x8xf32>) {
        // Subclass allows only factor 0 in FORWARD across rounds 0..4 (round 4
        // returns the subclass predicate directly): factor 0 propagates to
        // `%fwd_sum`, while factor 1 and all backward propagation stay blocked.
        %fwd_sum = stablehlo.add %x, %peer : tensor<8x8xf32>
        %back_blocked = stablehlo.add %y, %y
            {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>}
            : tensor<8x8xf32>
        return %fwd_sum, %back_blocked : tensor<8x8xf32>, tensor<8x8xf32>
      }
    }
  )mlir";

  OwningOpRef<ModuleOp> module =
      parseSourceString<ModuleOp>(kModuleStr, &context);
  ASSERT_TRUE(module);

  PassManager pm(&context);
  pm.addPass(std::make_unique<ForwardOnlyOpPriorityPass>());
  ASSERT_TRUE(succeeded(pm.run(*module)));

  func::FuncOp mainFn = *module->getOps<func::FuncOp>().begin();
  ASSERT_NE(getFuncResultSharding(mainFn, 0), nullptr);
  EXPECT_EQ(strippedAttrString(getFuncResultSharding(mainFn, 0), true),
            "<@mesh, [{\"a\", ?}, {?}]>");
  ASSERT_NE(getSharding(mainFn.getArgument(1)), nullptr);
  EXPECT_EQ(strippedAttrString(getSharding(mainFn.getArgument(1)), true),
            "<@mesh, [{\"a\", ?}, {?}]>");
  EXPECT_EQ(getSharding(mainFn.getArgument(2)), nullptr);
}

TEST_F(BasicPropagationTest,
       LargeMixedUserPriorityModuleMatchesOracleAndRunsFast) {
  std::string mlir;
  llvm::raw_string_ostream os(mlir);
  os << "module {\n  sdy.mesh @mesh = <[\"a\"=4, \"b\"=2]>\n";
  for (int s = 0; s < 512; ++s) {
    os << "  func.func private @unused_" << s
       << "(%x: tensor<8x8xf32>) -> tensor<8x8xf32> { return %x : "
          "tensor<8x8xf32> }\n";
  }
  os << "  func.func private @helper(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {"
        "\n    %0 = stablehlo.tanh %x : tensor<8x8xf32>\n"
        "    return %0 : tensor<8x8xf32>\n  }\n"
        "  func.func @main("
        "%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, "
        "[{\"a\"}p0, {\"b\"}p1]>}, "
        "%arg1: tensor<8xf32>) -> tensor<8x8xf32> {\n"
        "    %v0 = stablehlo.negate %arg0 : tensor<8x8xf32>\n";
  constexpr int kSteps = 2000;
  for (int i = 1; i <= kSteps; ++i) {
    int prev = i - 1;
    switch (i % 5) {
      case 0:
        os << "    %v" << i << " = stablehlo.dot_general %v" << prev << ", %v"
           << (i - 2)
           << ", contracting_dims = [1] x [0] : (tensor<8x8xf32>, "
              "tensor<8x8xf32>) -> tensor<8x8xf32>\n";
        break;
      case 1:
        os << "    %b" << i
           << " = stablehlo.broadcast_in_dim %arg1, dims = [0] : "
              "(tensor<8xf32>) -> tensor<8x8xf32>\n"
           << "    %v" << i << " = stablehlo.add %v" << prev << ", %b" << i
           << " : tensor<8x8xf32>\n";
        break;
      case 2:
        os << "    %v" << i << " = stablehlo.transpose %v" << prev
           << ", dims = [0, 1] : (tensor<8x8xf32>) -> tensor<8x8xf32>\n";
        break;
      case 3:
        os << "    %v" << i << " = func.call @helper(%v" << prev
           << ") : (tensor<8x8xf32>) -> tensor<8x8xf32>\n";
        break;
      default:
        os << "    %v" << i << " = stablehlo.add %v" << prev << ", %v"
           << (prev > 0 ? prev - 1 : 0) << " : tensor<8x8xf32>\n";
        break;
    }
  }
  os << "    return %v" << kSteps << " : tensor<8x8xf32>\n  }\n}\n";
  os.flush();

  // Verify exact IR equivalence on the first run and measure 5-run median wall
  // time of `UserPriorityPropagationPass`.
  std::vector<int64_t> runMicros;
  runMicros.reserve(5);
  std::string finalIr;
  for (int run = 0; run < 5; ++run) {
    OwningOpRef<ModuleOp> module = parseSourceString<ModuleOp>(mlir, &context);
    ASSERT_TRUE(module);
    PassManager addEdges(&context);
    addEdges.addPass(createAddDataFlowEdgesPass());
    ASSERT_TRUE(succeeded(addEdges.run(*module)));

    PassManager propPm(&context);
    propPm.addPass(createUserPriorityPropagationPass());
    double t0 = llvm::TimeRecord::getCurrentTime(false).getWallTime();
    ASSERT_TRUE(succeeded(propPm.run(*module)));
    double t1 = llvm::TimeRecord::getCurrentTime(false).getWallTime();
    runMicros.push_back(static_cast<int64_t>((t1 - t0) * 1e6));
    if (run == 0) {
      finalIr = moduleToString(*module);
      func::FuncOp mainFn = module->lookupSymbol<func::FuncOp>("main");
      ASSERT_TRUE(mainFn);
      EXPECT_EQ(strippedAttrString(getFuncResultSharding(mainFn, 0), true),
                "<@mesh, [{\"a\", ?}, {\"b\", ?}]>");
    }
  }
  std::sort(runMicros.begin(), runMicros.end());
  llvm::outs() << "SHARDY_USER_PRIORITY_MEDIAN_US=" << runMicros[2] << "\n";

  // Also cross-check byte-for-byte identity against the unskipped action path.
  OwningOpRef<ModuleOp> oracle = parseSourceString<ModuleOp>(mlir, &context);
  ASSERT_TRUE(oracle);
  PassManager addEdges(&context);
  addEdges.addPass(createAddDataFlowEdgesPass());
  ASSERT_TRUE(succeeded(addEdges.run(*oracle)));
  context.registerActionHandler(
      [](llvm::function_ref<void()> fn, const tracing::Action&) { fn(); });
  PassManager oraclePm(&context);
  oraclePm.addPass(createUserPriorityPropagationPass());
  ASSERT_TRUE(succeeded(oraclePm.run(*oracle)));
  context.registerActionHandler(nullptr);
  EXPECT_EQ(finalIr, moduleToString(*oracle));
}

}  // namespace
}  // namespace sdy
}  // namespace mlir
