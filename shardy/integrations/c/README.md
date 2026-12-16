# Shardy C API

MLIR C API bindings for registering and using the `sdy` and `mpmd` dialects,
attributes, and pass pipelines from C, C++, or foreign-language bindings (such
as Python or Julia).

## Bazel targets

Each dialect provides three Bazel `cc_library` targets:

-   **SDY** (`shardy/integrations/c/BUILD`):
    -   `//shardy/integrations/c:sdy_capi`: full C API library (headers +
        implementation).
    -   `//shardy/integrations/c:sdy_capi_headers`: header-only target for
        consumers linking against a shared library.
    -   `//shardy/integrations/c:sdy_capi_objects`: `alwayslink` object target
        for exporting symbols from a shared library.
-   **MPMD** (`shardy/integrations/c/mpmd/BUILD`):
    -   `//shardy/integrations/c/mpmd:mpmd_capi`
    -   `//shardy/integrations/c/mpmd:mpmd_capi_headers`
    -   `//shardy/integrations/c/mpmd:mpmd_capi_objects`

## Headers

### SDY (`shardy/integrations/c/`)

-   `dialect.h`: dialect handle registration
    (`MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Sdy, sdy)` ->
    `mlirGetDialectHandle__sdy__()`).
-   `passes.h`: `mlirRegisterAllSdyPassesAndPipelines()`.
-   `attributes.h`: constructors, predicates, and getters for `MeshAxisAttr`,
    `MeshAttr`, `SubAxisInfoAttr`, `AxisRefAttr`, `DimensionShardingAttr`,
    `TensorShardingAttr` (including `unreduced` axes and `reductionOp`),
    `TensorShardingPerValueAttr`, `DimMappingAttr`, `TensorMappingAttr`,
    `OpShardingRuleAttr`, and `ManualAxesAttr`.

### MPMD (`shardy/integrations/c/mpmd/`)

-   `dialect.h`: dialect handle registration
    (`MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Mpmd, mpmd)` ->
    `mlirGetDialectHandle__mpmd__()`).
-   `passes.h`: `mlirRegisterAllMpmdPassesAndPipelines()`.
-   `attributes.h`: `mpmdAttributeIsAUserOriginAttr`, `mpmdUserOriginAttrGet`,
    `mpmdUserOriginAttrGetUserName`, and `mpmdUserOriginAttrGetTransposeCount`.

## Minimal example

```c
#include "mlir-c/IR.h"
#include "shardy/integrations/c/attributes.h"
#include "shardy/integrations/c/dialect.h"
#include "shardy/integrations/c/passes.h"

void init_sdy(MlirContext ctx) {
  mlirDialectHandleRegisterDialect(mlirGetDialectHandle__sdy__(), ctx);
  mlirDialectHandleLoadDialect(mlirGetDialectHandle__sdy__(), ctx);
  mlirRegisterAllSdyPassesAndPipelines();
}
```
