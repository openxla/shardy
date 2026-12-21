/* Copyright 2025 The MPMD Authors.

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

#ifndef MPMD_DIALECT
#define MPMD_DIALECT

include "mlir/IR/OpBase.td"

def Mpmd_Dialect : Dialect {
  let name = "mpmd";
  let summary = "The Shardy MPMD (Multiple Program, Multiple Data) dialect.";
  let description = [{
    The MPMD dialect represents and transforms computations partitioned across
    multiple SPMD device meshes within an MPMD topology (`#mpmd.topology`). It
    provides mesh-bound tensor types (`!mpmd.mesh_tensor`), named computations
    and tensors for user mesh assignment, mesh-local `mpmd.fragment` and
    `mpmd.fragment_call` operations, and explicit `mpmd.transfer` operations for
    inter-mesh and memory-space transfers.
  }];
  let cppNamespace = "::mlir::mpmd";

  let dependentDialects = [
      // We need to load the SDY dialect as it contains the sharding attributes
      // and interfaces.
      "sdy::SdyDialect"
  ];

  let useDefaultAttributePrinterParser = 1;
  let useDefaultTypePrinterParser = 1;
  let useDefaultOperationRegistration = 1;
  let hasInitializer = 1;
  let useStrictPropertiesInAssemblyFormat = 0;
}

#endif
