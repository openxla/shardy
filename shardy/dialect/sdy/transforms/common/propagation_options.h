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

#ifndef SHARDY_DIALECT_SDY_TRANSFORMS_COMMON_PROPAGATION_OPTIONS_H_
#define SHARDY_DIALECT_SDY_TRANSFORMS_COMMON_PROPAGATION_OPTIONS_H_

#include <cstdint>
#include <string>

#include "llvm/ADT/StringRef.h"
#include "shardy/dialect/sdy/transforms/common/partitioner_stage.h"

namespace mlir {
namespace sdy {

// Options to control the Shardy propagation passes.

struct PropagationOptions {
  // Number of data-parallel replicas (defaults to 1).
  int64_t replicaCount = 1;
  // Number of model-parallel partitions (defaults to 1).
  int64_t partitionCount = 1;

  // Whether to keep existing and created `sdy::OpShardingRuleAttr` on ops.
  bool keepShardingRules = false;
  // The system directory to dump various rewritten modules for debugging.
  llvm::StringRef dumpDirectory = "";
  // Whether to avoid shardings that may cause values to be non-divisible by its
  // dimension sharding.
  bool conservativePropagation = false;
  // Whether to save debug information about the sharding origins on the module.
  bool debugShardingOrigins = false;
  // Whether to save debug information about the edge shardings on the module.
  bool debugPropagationEdgeSharding = false;
  // Whether to avoid exporting the module for partitioning so that the module
  // will be compatible for another round of propagation.
  bool avoidExportForPartitioning = false;
  // Whether to enable inserting explicit collectives.
  bool enableInsertExplicitCollectives = false;
  // How far down the Shardy partitioner pipeline to run.
  PartitionerStage partitionerStage = PartitionerStage::kUnspecified;
  // Whether to remove all-gather and reduce-scatter ops for CMV1.
  // TODO(b/432019089): remove this option once CMV1 is completely deprecated.
  bool removeAllGatherReduceScatterForCMV1 = false;
  // Whether automatic partitioning is enabled. If true, an auto-partitioner
  // callback is expected to be registered in `AutoPartitionerRegistry`. The
  // auto-partitioner will be invoked after propagation of user-specified
  // shardings.
  bool enableAutoPartitioning = false;
  // Whether to avoid explicit reshards/collectives on named computations/calls.
  // TODO(enver): Deprecated. Remove avoidReshardsOnNamedComputations option.
  bool avoidReshardsOnNamedComputations = false;
  // Whether to dedup functions fully regardless of the input/output shardings
  // of the funcs.
  bool dedupFunctionsFully = false;
  // Whether to update axes with non-divisible input/output shardings.
  bool updateNonDivisibleInputOutputShardings = true;
  // Whether to propagate shardings directly on a non-flat graph without
  // flattening it. The default is false, meaning it will flatten the graph and
  // then propagate.
  bool enableNativeNonFlatSupport = false;
  // Whether to enable the explicit gather/scatter batching pass, which
  // converts implicit batch dimensions in gather/scatter ops to explicit
  // batching dimensions. This helps Shardy recognize batch dims and avoid
  // unnecessary collectives.
  bool enableExplicitGatherScatterBatching = false;

  // Whether to clear reverse op sharding on export.
  bool clearReverseOpSharding = false;
  // Whether to inline meshes.
  bool inlineMeshes = true;

  // Whether to enable per-instruction partitioning.
  bool enablePerInstructionPartitioning = false;

  // Filter specification for per-instruction partitioning:
  // - If empty (""): selects and partitions all instructions with sharding.
  // - If it contains "selectLow=<val>, selectHigh=<val>":
  //   filters operations within the specified sequential index range [low,
  //   high].
  // - If it contains "func=<name>": selects candidates inside the specified
  //   subroutine rather than @main.
  // - If it contains comma-separated substrings (e.g. "dot, pad"): matches and
  //   partitions any op whose name contains any of the substrings.
  // - Can also combine range, func, and op names (e.g. "selectLow=0,
  //   selectHigh=10, func=subroutine, dot").
  std::string perInstructionPartitioningFilter = "";

  // Whether to mark partial reduction results with unreduced axes.
  bool markPartialResultWithUnreducedAxes = false;

  // Whether to allow unsafe partitioning of stablehlo.rng_bit_generator. When
  // false, the output of stablehlo.rng_bit_generator is replicated and
  // sliced per device.
  bool rngBitGeneratorUnsafe = true;

  // Whether to verify single-mesh consistency after inserting explicit reshards
  // under full explicit resharding (enableInsertExplicitCollectives or
  // partitionerStage).
#ifndef NDEBUG
  bool verifySingleMeshConsistency = true;
#else
  bool verifySingleMeshConsistency = false;
#endif
};

}  // namespace sdy
}  // namespace mlir

#endif  // SHARDY_DIALECT_SDY_TRANSFORMS_COMMON_PROPAGATION_OPTIONS_H_
