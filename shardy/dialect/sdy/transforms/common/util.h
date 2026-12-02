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

#ifndef SHARDY_DIALECT_SDY_TRANSFORMS_COMMON_UTIL_H_
#define SHARDY_DIALECT_SDY_TRANSFORMS_COMMON_UTIL_H_

#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

namespace mlir {
namespace sdy {

// Copies all attributes from 'op' to 'newOp', except those specified in
// 'attributesToExclude'.
void copyAttributes(Operation* op, Operation* newOp,
                    ArrayRef<StringRef> attributesToExclude);

// Returns the (low, high) padding for 'dim' from an optional [N, 2] window
// padding attribute, defaulting to {0, 0} when absent or empty.
inline std::pair<int64_t, int64_t> getWindowPadding(
    std::optional<DenseIntElementsAttr> padding, int64_t dim) {
  if (!padding.has_value() || padding->empty()) {
    return {0, 0};
  }
  auto it = padding->getValues<int64_t>().begin() + 2 * dim;
  return {*it, *std::next(it)};
}

}  // namespace sdy
}  // namespace mlir

#endif  // SHARDY_DIALECT_SDY_TRANSFORMS_COMMON_UTIL_H_
