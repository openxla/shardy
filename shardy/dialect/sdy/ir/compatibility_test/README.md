# Compatibility test workflow

For each new change in the Shardy dialect (ops, attributes, or types), follow
this process:

1.  Bump the version of `SdyDialect` in
    [`SdyDialectVersion::getCurrentVersion()`](../dialect.h) (see
    [Version changes](#version-changes)) and record the change in the
    `Version log` inside [`dialect.td`](../dialect.td).
2.  Update bytecode serialization and deserialization in
    [`bytecode.td`](../bytecode.td) and [`bytecode.cc`](../bytecode.cc) (and
    update `downgradeModule` in [`compatibility.cc`](../compatibility.cc) or
    `SdyDialectBytecodeInterface::upgradeFromVersion` if needed).
3.  Copy the latest `compatibility_test.{Major}_{Minor}_{Patch}.mlir` file to a
    new file with the new version number in the filename.
4.  Update version references inside the new `.mlir` test file to the new
    version and append tests for the new functionality.
5.  Generate the `.mlir.bc` file for this test:

    ```sh
    bazel build //shardy/tools:sdy_translate

    # Replace 0_0_2 with the new version (pass --target-version=<M.m.p> when
    # regenerating an older version).
    ./bazel-bin/shardy/tools/sdy_translate --strip-debuginfo --serialize \
      shardy/dialect/sdy/ir/compatibility_test/compatibility_test.0_0_2.mlir \
      > shardy/dialect/sdy/ir/compatibility_test/compatibility_test.0_0_2.mlir.bc
    ```

6.  Register the new `:compatibility_test.{Major}_{Minor}_{Patch}.mlir.bc` file
    in the `test_data` `filegroup` in [`BUILD`](BUILD).
7.  Run the compatibility test suite to verify forward and backward
    compatibility:

    ```sh
    bazel test //shardy/dialect/sdy/ir/compatibility_test/...
    ```

Note: **forward compatibility** is verified by checking that the current
compiler can still serialize modules targeting older versions (using
`--target-version`) and match the checked-in `.bc` tests.

Note: **backward compatibility** is verified by checking that the current
compiler can deserialize older `.bc` files and upgrade them cleanly.

## Version changes

When a module is serialized to an older version, downgrade logic can be added in
`downgradeModule` ([`compatibility.cc`](../compatibility.cc)) and versioned
attribute/type writers in [`bytecode.cc`](../bytecode.cc).

When a module is deserialized from an older version, upgrade logic can be added
in `SdyDialectBytecodeInterface::upgradeFromVersion`
([`bytecode.cc`](../bytecode.cc)).

[`dialect.h`](../dialect.h) also defines:

-   `SdyDialectVersion::getMinimumVersion()`: the oldest supported dialect
    version.
-   `CompatibilityRequirement` (`NONE`, `WEEK_4`, `WEEK_12`, `MAX`) and
    `SdyDialectVersion::fromCompatibilityRequirement(...)`: maps compatibility
    windows to target dialect versions (keep the `WEEK_4 ANCHOR` /
    `WEEK_12 ANCHOR` comments in `dialect.h` intact when editing).
