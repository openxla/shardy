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

#ifndef SDY_ATTRS
#define SDY_ATTRS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "shardy/dialect/sdy/ir/dialect.td"
include "shardy/dialect/sdy/ir/enums.td"

// NOTE: we use `` in assemblyFormat to avoid whitespaces between literals and
// parameters.

// LINT.IfChange
def Sdy_MeshAxis : AttrDef<Sdy_Dialect, "MeshAxis"> {
  let mnemonic = "mesh_axis";
  let summary = "Named axis in a mesh";
  let description = [{
    A named axis with a positive size inside a `MeshAttr`.

    **Constraints:**
    - `size` must be at least 1.
  }];
  let parameters = (ins
      StringRefParameter<"name">:$name,
      AttrOrTypeParameter<"int64_t", "size of this axis">:$size
  );
  let assemblyFormat = "`` $name `` `=` `` $size";
  let genVerifyDecl = 1;
}

def Sdy_Mesh : AttrDef<Sdy_Dialect, "Mesh"> {
  let mnemonic = "mesh";
  let summary = "Mesh of axes and a list of devices";
  let description = [{
    A mesh is a list of axes and an optional list of device IDs specifying the
    device ordering.

    If the list of axes is empty
      - If the `device_ids` is not provided, it is an empty mesh.
      - If the `device_ids` is provided, it must be a single non-negative
        integer, we call it a **single-device mesh**.

    If the list of axes is provided
      - If a device ID list is specified, the product of the axis sizes should
        match the number of devices.
      - If a device ID list is not specified, the implicit device ID list is
        iota(product(axes)). For simplicity, we also disallow specifying a
        device ID list that is the same as iota(product(axes)); in this case, a
        device ID list shouldn't be specified.
      - It is not a single-device mesh even if the total size of axes is 1.

    Here are some examples of meshes:

    - An empty mesh represents a placeholder mesh that can be replaced during
      propagation: <[]>
    - A mesh without axes list and a single non-negative device ID, which is a
      single-device mesh: <[], device_ids=[3]>
    - A mesh with two axes and implicit device IDs iota(6): <["a"=2, "b"=3]>
    - A mesh with two axes and explicit device IDs specifying the device
      ordering: <["a"=3, "b"=2], device_ids=[0, 2, 4, 1, 3, 5]>

    **Constraints:**
    - Elements in `device_ids` should be non-negative.
    - If `axes` is empty, the size of `device_ids` can be 0 (empty mesh) or 1
      (single-device mesh).
    - If `axes` is not empty,
        - Elements in `axes` must not have duplicate names.
        - If `device_ids` is specified, the original `device_ids` is not
          `iota(product(axis_sizes))` and the sorted `device_ids` is
          `iota(product(axis_sizes))`.
  }];
  let parameters = (ins
      OptionalArrayRefParameter<"MeshAxisAttr", "mesh axes">:$axes,
      OptionalArrayRefParameter<"int64_t",
          "explicit device ordering or single device id">:$device_ids
  );

  let assemblyFormat = [{
    `<` `[` (`]`):($axes^ `]`)?
      (`,` `device_ids` `` `=` `` `[` $device_ids^ `]` )? `>`
  }];

  let genVerifyDecl = 1;
  let skipDefaultBuilders = 1;

  let builders = [
    // We override the default builder to discard `device_ids` if they are iota.
    AttrBuilder<(ins "mlir::ArrayRef<MeshAxisAttr>":$axes,
                     "mlir::ArrayRef<int64_t>":$device_ids), [{
      bool isIota = false;
      if (!axes.empty() && !device_ids.empty()) {
        int64_t totalAxesSize = 1;
        bool overflow = false;
        for (MeshAxisAttr axis : axes) {
          if (axis.getSize() <= 0 ||
              llvm::MulOverflow(totalAxesSize, axis.getSize(), totalAxesSize)) {
            overflow = true;
            break;
          }
        }
        isIota = !overflow &&
                 totalAxesSize == static_cast<int64_t>(device_ids.size()) &&
                 llvm::equal(device_ids, llvm::seq<int64_t>(0, totalAxesSize));
      }
      return $_get($_ctxt, axes, isIota ? ArrayRef<int64_t>() : device_ids);
    }]>,
    AttrBuilder<(ins "mlir::ArrayRef<MeshAxisAttr>":$axes), [{
      return $_get($_ctxt, axes, /*device_ids=*/ArrayRef<int64_t>());
    }]>,
  ];

  let extraClassDeclaration = [{
    // Returns true if this mesh has no axes or device ids.
    bool empty() const;

    // Returns true if this mesh has an axis with the given `axisName`.
    bool hasAxis(StringRef axisName) const;

    // Returns the size of the axis with the given `axisName`.
    //
    // Assumes the axis is present in the mesh.
    int64_t getAxisSize(StringRef axisName) const;

    // Returns the total size of the mesh across all axes, as in the total
    // number of devices.
    int64_t getTotalSize() const;

    // Returns whether this mesh is a single-device mesh.
    //
    // A single-device mesh is a mesh with an empty axis list and a single
    // device ID.
    bool isSingleDevice() const;

    // Returns whether this mesh is a single-device mesh with `deviceId`.
    //
    // A single-device mesh is a mesh with an empty axis list and a single
    // device ID.
    bool isSingleDevice(int64_t deviceId) const;

    // Creates a single-device mesh with the given `deviceId`.
    static MeshAttr getSingleDevice(MLIRContext* ctx, int64_t deviceId);

    // If this mesh is a single-device mesh, returns the single device ID,
    // otherwise, returns std::nullopt.
    //
    // A single-device mesh is a mesh with an empty axis list and a single
    // device ID.
    std::optional<int64_t> getSingleDeviceId() const;

    // TODO(b/391545244): Deprecated aliases for backwards compatibility. Remove once all callers are migrated.
    bool isMaximal() const { return isSingleDevice(); }
    bool isMaximal(int64_t deviceId) const { return isSingleDevice(deviceId); }
    static MeshAttr getMaximal(MLIRContext* ctx, int64_t deviceId) {
      return getSingleDevice(ctx, deviceId);
    }
    std::optional<int64_t> getMaximalDeviceId() const {
      return getSingleDeviceId();
    }

    // Returns a comparator that orders axis names w.r.t. their order in this
    // mesh.
    std::function<bool(StringRef lhs, StringRef rhs)> getAxisNameComparator()
    const;

    // Returns a map from axis name to axis size.
    llvm::SmallDenseMap<StringRef, int64_t> getAxisNameToSize() const;

    // Returns true if this mesh is equal to `other` ignoring the device ids
    // depending on `ignoreDeviceIds`.
    bool equals(MeshAttr other, bool ignoreDeviceIds = false) const;
  }];
}

def Sdy_SubAxisInfo : AttrDef<Sdy_Dialect, "SubAxisInfo"> {
  let mnemonic = "sub_axis_info";
  let summary = "Info about how this sub-axis is derived from the full axis";
  let description = [{
    When splitting a full axis into n sub-axes, the axis is reshaped into
    [k_1,...,k_n], and the ith sub-axis can be expressed by the product of all
    axis sizes to its left `m=prod(k_1,...,k_(i-1))` (aka pre-size) and size
    k_i. Therefore, the sub-axis-info attribute holds those two numbers and is
    denoted as follows: `(m)k` for pre-size m and size k.

    **Constraints:**
    - `pre-size` is at least 1.
    - `size` is greater than 1.
    - `next pre-size` (`pre-size * size`) must divide the size of the full axis,
      so both `pre-size` and `size` divide the size of the full axis and the
      sub-axis does not go beyond the full axis.
    - The size of the sub-axis isn't equal to the size of the corresponding full
      axis, in which case the full axis should be used instead.
  }];
  let parameters = (ins
      AttrOrTypeParameter<"int64_t",
          "product of sub-axis sizes to the left of this sub-axis">:$pre_size,
      AttrOrTypeParameter<"int64_t", "size of this sub-axis">:$size
  );
  let assemblyFormat = "`(` $pre_size `)` `` $size";

  let extraClassDeclaration = [{
    // Sub-axes of the same full axis are ordered by their pre-size, and then by
    // their size (overlap is only possible for two sub-axes that shard
    // different tensors), e.g. [1(2), 4(2), 4(4)].
    bool operator<(const SubAxisInfoAttr &rhs) const;

    // Returns the pre-size of the next sub-axis (that is minor to this
    // sub-axis), or the size of the full axis if this is the minor-most
    // sub-axis.
    //
    // The next pre-size is equal to `pre-size * size` of this sub-axis.
    int64_t getNextPreSize() const {
      return getPreSize() * getSize();
    }
  }];
}

def Sdy_AxisRef : AttrDef<Sdy_Dialect, "AxisRef"> {
  let mnemonic = "axis_ref";
  let summary = "Reference to either a full axis or a split sub-axis";
  let description = [{
    **Constraints:**
    - `name` must be present in the bound `MeshAttr`.
    - If `sub_axis_info` is present, it must satisfy the constraints of
      `SubAxisInfoAttr`.
  }];
  let parameters = (ins
      StringRefParameter<"name of this axis">:$name,
      OptionalParameter<"SubAxisInfoAttr",
          "additional info if this is a sub axis">:$sub_axis_info
  );
  let assemblyFormat = "`` $name (`` `:` `` $sub_axis_info^)?";

  let builders = [
    AttrBuilder<(ins "StringRef":$name), [{
      return $_get($_ctxt, name, /*sub_axis_info=*/nullptr);
    }]>,
    AttrBuilder<(ins "StringRef":$name, "int64_t":$pre_size, "int64_t":$size), [{
      return $_get($_ctxt, name, SubAxisInfoAttr::get($_ctxt, pre_size, size));
    }]>
  ];

  let extraClassDeclaration = [{
    // Returns a comparator that orders axis names w.r.t. their order in the
    // given `mesh`.
    static std::function<bool(AxisRefAttr lhs, AxisRefAttr rhs)>
    getMeshComparator(MeshAttr mesh);

    // Returns a comparator that order axis names lexicographically.
    // 1. Compare the axis names lexicographically.
    // 2. For a full-axis and sub-axis with the same name "a" -
    //    "a":(1)x < "a" < "a":(y)z, where y > 1.
    // 3. Sort two sub-axes based on comparator of SubAxisInfoAttr.
    bool operator<(const AxisRefAttr &rhs) const;

    std::string toString() const;

    // Returns the size of this axis or sub-axis.
    int64_t getSize(MeshAttr mesh) const;

    // If this is a sub-axis, returns its pre-size, otherwise returns 1.
    int64_t getSubAxisPreSize() const;

    // If this is a sub-axis, returns its next pre-size (see
    // SubAxisInfoAttr::getNextPreSize), otherwise returns its full size.
    int64_t getNextPreSizeOrFullSize(MeshAttr) const;

    // TODO(b/391138813): consider checking `canCoexist` in `contains`,
    // `prefixOf`, and `suffixOf`, instead of in using methods.

    // Returns whether this axis or sub-axis contains `other`, i.e., this axis
    // or sub-axis is equal to `other` or can be split into multiple sub-axes
    // such that one of them is `other`.
    //
    // For example:
    //  "a", "a":(2)2       -> true
    //  "a":(1)8, "a":(1)4  -> true
    //  "a":(2)16, "a":(4)2 -> true
    //  "a", "a"            -> true
    //  "a":(2)2, "a":(2)2  -> true
    //  "a":(1)4, "a":(2)4  -> false
    //  "a":(2)4, "a":(1)2  -> false
    //  "a", "b":(1)2       -> false
    bool contains(AxisRefAttr other) const;

    // Returns whether this axis or sub-axis strictly contains `other`.
    // "a.strictlyContains(b)" is equivalent to "a.contains(b) && a != b".
    //
    // For example:
    //  "a", "a":(2)2       -> true
    //  "a":(1)8, "a":(1)4  -> true
    //  "a":(2)16, "a":(4)2 -> true
    //  "a", "a"            -> false
    //  "a":(2)2, "a":(2)2  -> false
    //  "a":(1)4, "a":(2)4  -> false
    //  "a":(2)4, "a":(1)2  -> false
    //  "a", "b":(1)2       -> false
    bool strictlyContains(AxisRefAttr other) const;

    // Returns whether this axis or sub-axis is a prefix of `other`, i.e.,
    // `other` is equal to this axis ref or can be split into two sub-axes such
    // that the major one is this sub-axis.
    //
    // For example:
    //  "a":(1)2, "a"      -> true
    //  "a":(2)2, "a":(2)4 -> true
    //  "a", "a"           -> true
    //  "a":(2)4, "a":(2)4 -> true
    //  "a":(1)4, "a":(1)2 -> false
    //  "a":(1)4, "a":(2)8 -> false
    //  "a":(1)2, "b"      -> false
    bool prefixOf(AxisRefAttr other) const;

    // Returns whether this axis or sub-axis is a strict prefix of `other`.
    // "a.strictPrefixOf(b)" is equivalent to "a.prefixOf(b) && a != b".
    //
    // For example:
    //  "a":(1)2, "a"      -> true
    //  "a":(2)2, "a":(2)4 -> true
    //  "a", "a"           -> false
    //  "a":(2)4, "a":(2)4 -> false
    //  "a":(1)4, "a":(1)2 -> false
    //  "a":(1)4, "a":(2)8 -> false
    //  "a":(1)2, "b"      -> false
    bool strictPrefixOf(AxisRefAttr other) const;

    // Returns whether this axis or sub-axis is a suffix of `other`, i.e.,
    // `other` is equal to this axis ref or can be split into two sub-axes such
    // that the minor one is this sub-axis.
    //
    // For example:
    //  "a", "a"           -> true
    //  "a":(2)4, "a"      -> true (size("a") == 8)
    //  "a":(2)4, "a":(1)8 -> true
    //  "a", "b"           -> false
    //  "a", "a":(2)4      -> false
    //  "a":(1)8, "a":(2)4 -> false
    //  "a":(1)2, "a":(2)4 -> false
    //  "a":(1)4, "a"      -> false
    bool suffixOf(AxisRefAttr other, MeshAttr mesh) const;

    // Returns whether this axis or sub-axis is a strict suffix of `other`.
    // "a.strictSuffixOf(b)" is equivalent to "a.suffixOf(b) && a != b".
    //
    // For example:
    //  "a":(2)4, "a"      -> true (size("a") == 8)
    //  "a":(2)4, "a":(1)8 -> true
    //  "a", "a"           -> false
    //  "a", "b"           -> false
    //  "a", "a":(2)4      -> false
    //  "a":(1)8, "a":(2)4 -> false
    //  "a":(1)2, "a":(2)4 -> false
    //  "a":(1)4, "a"      -> false
    bool strictSuffixOf(AxisRefAttr other, MeshAttr mesh) const;

    // Returns whether this axis or sub-axis overlaps with `other`, i.e., they
    // are equal or there is a sub-axis that is contained in both axis refs.
    //
    // For example:
    //  "a", "a":(2)2      -> true
    //  "a":(2)2, "a":(2)2 -> true
    //  "a":(1)4, "a":(2)4 -> true
    //  "a":(2)4, "a":(1)4 -> true
    //  "a":(1)4, "a":(1)2 -> true
    //  "a":(2)8, "a":(4)2 -> true
    //  "a":(1)4, "a":(4)2 -> false
    //  "a":(1)2, "a":(4)2 -> false
    //  "a":(1)4, "b":(2)4 -> false
    bool overlaps(AxisRefAttr other) const;

    // Returns whether `a` and `b` can coexist in the same mesh:
    // * If they overlap, then both overlapping and non-overlapping parts must
    //   be valid axes or sub-axes.
    // * Otherwise, both axes can be used to shard the same tensor.
    //
    // For example:
    //  "a", "b"           -> true
    //  "a", "b":(2)2      -> true
    //  "a", "a"           -> true
    //  "a", "a":(2)2      -> true
    //  "a":(1)2, "a":(4)2 -> true
    //  "a":(1)4, "a":(2)4 -> true
    //  "a":(1)2, "a":(1)3 -> false
    //  "a":(1)2, "a":(3)2 -> false
    //  "a":(1)3, "a":(2)3 -> false
    bool canCoexist(AxisRefAttr other) const;

    // If this axis or sub-axis overlaps with `other`, returns that overlapping
    // axis or sub-axis, otherwise returns `std::nullopt`.
    //
    // If this axis and `other` can't coexist, returns `std::nullopt` (see
    // AxisRefAttr::canCoexist).
    //
    // For example:
    //  "a", "a":(2)2      -> "a":(2)2
    //  "a":(2)2, "a":(2)2 -> "a":(2)2
    //  "a":(1)4, "a":(2)4 -> "a":(2)2
    //  "a":(2)4, "a":(1)4 -> "a":(2)2
    //  "a":(1)4, "a":(1)2 -> "a":(1)2
    //  "a":(2)8, "a":(4)2 -> "a":(4)2
    //  "a":(1)4, "a":(4)2 -> std::nullopt
    //  "a":(1)2, "a":(4)2 -> std::nullopt
    //  "a":(1)4, "b":(2)4 -> std::nullopt
    //  "a":(1)2, "a":(1)3 -> std::nullopt
    //  "a":(3)2, "a":(2)3 -> std::nullopt
    std::optional<AxisRefAttr> getOverlap(AxisRefAttr other) const;

    // If there is no overlap between this axis and `other`, return this axis.
    // Otherwise, return the largest prefix of this axis by removing the
    // overlapping suffix with `other`. Return `std::nullopt` if the prefix does
    // not exist.
    //
    // If this axis and `other` can't coexist, returns `std::nullopt` (see
    // AxisRefAttr::canCoexist).
    //
    // For example:
    //  "a", "a":(2)2      -> "a":(1)2
    //  "a":(1)4, "a":(2)4 -> "a":(1)2
    //  "a":(2)8, "a":(4)2 -> "a":(2)2
    //  "a":(1)4, "a":(4)2 -> "a":(1)4
    //  "a":(1)2, "a":(4)2 -> "a":(1)2
    //  "a":(1)4, "b":(2)4 -> "a":(1)4
    //  "a":(2)2, "a":(2)2 -> std::nullopt
    //  "a":(2)4, "a":(1)4 -> std::nullopt
    //  "a":(1)4, "a":(1)2 -> std::nullopt
    //  "a":(1)2, "a":(3)2 -> std::nullopt
    //  "a":(1)3, "a":(2)3 -> std::nullopt
    std::optional<AxisRefAttr> getPrefixWithoutOverlap(AxisRefAttr other) const;

    // If there is no overlap between this axis and `other`, return this axis.
    // Otherwise, return the largest suffix of this axis by removing the
    // overlapping prefix with `other`. Return `std::nullopt` if the suffix does
    // not exist.
    //
    // If this axis and `other` can't coexist, returns `std::nullopt` (see
    // AxisRefAttr::canCoexist).
    //
    // For example:
    //  "a", "a":(2)2      -> "a":(4)2 (size("a") == 8)
    //  "a":(1)4, "a":(1)2 -> "a":(2)2
    //  "a":(2)8, "a":(4)2 -> "a":(8)2
    //  "a":(1)4, "a":(4)2 -> "a":(1)4
    //  "a":(1)2, "a":(4)2 -> "a":(1)2
    //  "a":(1)4, "b":(2)4 -> "a":(1)4
    //  "a":(2)2, "a":(2)2 -> std::nullopt
    //  "a":(1)4, "a":(2)4 -> std::nullopt
    //  "a":(2)2, "a":(1)4 -> std::nullopt
    //  "a":(2)3, "a":(1)3 -> std::nullopt
    //  "a":(3)2, "a":(1)2 -> std::nullopt
    std::optional<AxisRefAttr> getSuffixWithoutOverlap(
        AxisRefAttr other, MeshAttr mesh) const;

    // Returns the greatest common prefix of this axis and `other`. If the two
    // axes do not have common prefix, return `std::nullopt`.
    //
    // If this axis and `other` can't coexist, returns `std::nullopt` (see
    // AxisRefAttr::canCoexist).
    //
    // For example:
    //  "a", "a"           -> "a"
    //  "a":(1)4, "a"      -> "a":(1)4
    //  "a", "a":(1)4      -> "a":(1)4
    //  "a":(1)2, "a":(1)4 -> "a":(1)2
    //  "a":(2)8, "a":(2)4 -> "a":(2)4
    //  "a", "b"           -> std::nullopt
    //  "a":(1)2, "a":(2)4 -> std::nullopt
    std::optional<AxisRefAttr> getGreatestCommonPrefix(AxisRefAttr other) const;

    // Returns an iterator to the first axis in `orderedAxes` that overlaps with
    // this axis, or `orderedAxes.end()` if there is no such axis.
    //
    // Assumes no two axes in `orderedAxes` overlap.
    ArrayRef<AxisRefAttr>::iterator getFirstOverlapping(
        ArrayRef<AxisRefAttr> orderedAxes) const;

    // Returns whether this axis-ref can be merged with `other`, i.e., they are
    // consecutive sub-axes of the same full axis and this sub-axis is major to
    // `other`.
    //
    // For example:
    //  "a":(2)4, "a":(8)2 -> true
    //  "b":(1)2, "b":(2)4 -> true
    //  "c":(1)2, "c":(4)2 -> false
    //  "d":(2)4, "d":(1)2 -> false
    bool canMerge(AxisRefAttr other) const;

    // Merges this axis-ref with the `other`, assuming `canMerge(other)` is
    // true, i.e., they are consecutive sub-axes of the same full axis and this
    // sub-axis is major to `other`.
    //
    // The mesh is needed for the size of the full axis (see 2nd example below).
    //
    // For example:
    //  "a":(2)4, "a":(8)2 ~> "a":(2)8
    //  "b":(1)2, "b":(2)4 ~> "b"
    AxisRefAttr merge(AxisRefAttr other, MeshAttr mesh) const;
  }];
}

def Sdy_AxisRefs : OptionalArrayRefParameter<"AxisRefAttr", "axis refs">;
// LINT.ThenChange(https://github.com/openxla/xla/blob/main/xla/hlo/ir/mesh_and_axis.h)

// LINT.IfChange
def Sdy_DimensionSharding : AttrDef<Sdy_Dialect, "DimensionSharding"> {
  let mnemonic = "dimension_sharding";
  let summary = "Dimension sharding";
  let description = [{
    List of axis names to shard a tensor dimension on from major to minor, a
    boolean indicating whether the dimension can be further sharded, and an
    optional integer denoting the priority of this dimension sharding, which
    will be respected during sharding propagation. Priorities originate from user
    sharding annotations and a lower value denotes a higher priority. The
    highest priority is assumed when the priority is missing in the annotation.

    **Constraints:**
    - Elements in `axes` must satisfy the constraints listed in `AxisRefListAttr`.
    - If a dimension sharding has a priority:
      * The priority is greater than or equal to 0.
      * The dimension has at least one axis if it is closed.
  }];

  let parameters = (ins
    Sdy_AxisRefs:$axes,
    AttrOrTypeParameter<"bool",
        "whether this dimension can't be further sharded">:$is_closed,
    OptionalParameter<"std::optional<int64_t>",
        "the priority used during user priority based propagation">:$priority
  );

  let builders = [
    AttrBuilder<(ins "ArrayRef<AxisRefAttr>":$axes,
                     "bool":$is_closed), [{
      return $_get($_ctxt, axes, is_closed, /*priority=*/std::nullopt);
    }]>
  ];

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    ArrayRef<AxisRefAttr>::iterator axis_begin() const {
      return getAxes().begin();
    }
    ArrayRef<AxisRefAttr>::iterator axis_end() const {
      return getAxes().end();
    }

    // Returns true if this dimension sharding has no axes.
    bool emptyAxes() const { return getAxes().empty(); }

    // Shards this dimension further along `axisName`.
    //
    // Assumes it is it not closed or already sharded on `axisName`.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    DimensionShardingAttr getSharded(StringRef axisName) const;

    // Returns the sharded size of this dimension,
    // i.e., the product of sharding axis sizes.
    int64_t getShardedSize(MeshAttr mesh) const;

    // Drops the first `N` sharding axes, and keeps `M` sharding axes.
    DimensionShardingAttr sliceShardingAxes(size_t N, size_t M) const;

    // Drops the first `N` sharding axes.
    DimensionShardingAttr dropFrontShardingAxes(size_t N) const;

    // Takes the first `N` sharding axes.
    DimensionShardingAttr takeFrontShardingAxes(size_t N) const;

    // Drops the priority of this dimension sharding, if present.
    DimensionShardingAttr dropPriority() const;

    // Returns the priority of this dimension sharding, if present, or the
    // default priority otherwise.
    int64_t getPriorityOrDefault() const;

    // Builds a closed `DimensionShardingAttr` matching `dimSharding` in axes and priority.
    static DimensionShardingAttr getClosedLike(DimensionShardingAttr sharding);

    // Builds an open `DimensionShardingAttr` matching `dimSharding` in axes and priority.
    static DimensionShardingAttr getOpenLike(DimensionShardingAttr sharding);
  }];
}

// Either a `MeshAttr` or a symbol name, referencing a corresponding `MeshOp`
// symbol.
def Sdy_MeshOrRef : AnyAttrOf<[Sdy_Mesh, FlatSymbolRefAttr],
                              "mesh attr or flat mesh symbol reference attr"> {
  string cppType = "::mlir::Attribute";
}

def Sdy_TensorSharding : AttrDef<Sdy_Dialect, "TensorSharding"> {
  let mnemonic = "sharding";
  let summary = "Tensor sharding";
  let description = [{
    A tensor sharding is bound to a specific mesh, and can only reference axis
    names from that mesh. The dimension shardings tell us for each dimension of
    the tensor, along which axes (or sub-axes) it is sharded from major to
    minor. All other axes that don't shard a dimension are either implicitly or
    explicitly (if they appear in the list of replicated axes) replicated.

    Note that no sharding attribute on a tensor is equivalent to a fully open
    tensor sharding.

    The mesh this sharding is bound to can either be specified by a symbol
    name, referencing a corresponding `MeshOp` symbol, or an inlined `MeshAttr`.

    A sharding can have unreduced axes (specified by `unreduced_axes`), meaning
    the tensor is unreduced along these axes. For example, if the contracting
    dimension of a matmul is sharded along axis `x` in both the lhs and rhs, the
    result is unreduced along `x`. Applying an all-reduce on the tensor along
    the unreduced axes will make the tensor replicated along those axes.
    However, a tensor with unreduced axes doesn't have to be all-reduced
    immediately, it can remain unreduced when passed to linear operations like
    `stablehlo.add` (as long as both lhs and rhs are unreduced) and all-reduced
    afterwards. The reduction type (`reduction_op`) defaults to `sum` (printed
    as `unreduced={...}`), and also supports `max` and `min` (printed as
    `unreduced=max{...}` and `unreduced=min{...}`). The unreduced_axes field is
    for internal use by the partitioner only; frontends must not set it,
    because it is populated during export to mark partial results of
    reductions.

    **Constraints:**
    - Elements in `dim_shardings` must satisfy the constraints listed in
      `DimensionShardingAttr`.
    - Elements in `replicated_axes` must satisfy the constraints listed in
      `AxisRefListAttr`.
    - Elements in `unreduced_axes` must satisfy the constraints listed in
      `AxisRefListAttr`.
    - If `mesh_or_ref` is a single-device mesh, or if the corresponding type
      isn't a `ShapedType`, the sharding must have rank 0 and no replicated or
      unreduced axes.
    - Otherwise, if the corresponding type is a `ShapedType`:
      - The tensor must be ranked.
      - The number of dimension shardings is equal to the rank of the tensor.
    - There are no duplicate axis-refs or sub-axes that overlap with one another
      across `dim_shardings`, `replicated_axes`, and `unreduced_axes`.
    - Items in `replicated_axes` and `unreduced_axes` are ordered w.r.t.
      `mesh_or_ref` (see `AxisRefAttr::getMeshComparator`).
  }];
  let parameters = (ins
      Sdy_MeshOrRef:$mesh_or_ref,
      OptionalArrayRefParameter<"DimensionShardingAttr",
          "dimension shardings">:$dim_shardings,
      Sdy_AxisRefs:$replicated_axes,
      Sdy_AxisRefs:$unreduced_axes,
      EnumParameter<Sdy_ReductionOp>:$reduction_op
  );
  let assemblyFormat = [{
    `<` custom<MeshOrRef>($mesh_or_ref) `,` `[` (`]`):($dim_shardings^ `]`)? ``
        custom<ReplicatedAndUnreducedAxes>($replicated_axes, $unreduced_axes, $reduction_op)
    `>`
  }];

  let builders = [
    AttrBuilder<(ins "Attribute":$mesh_or_ref,
                     "ArrayRef<DimensionShardingAttr>":$dim_shardings,
                     "ArrayRef<AxisRefAttr>":$replicated_axes,
                     "ArrayRef<AxisRefAttr>":$unreduced_axes), [{
      return $_get($_ctxt, mesh_or_ref, dim_shardings, replicated_axes,
                   unreduced_axes, ReductionOp::SUM);
    }]>,
    AttrBuilder<(ins "StringAttr":$mesh_name,
                     "ArrayRef<DimensionShardingAttr>":$dim_shardings,
                     "ArrayRef<AxisRefAttr>":$replicated_axes,
                     "ArrayRef<AxisRefAttr>":$unreduced_axes,
                     "ReductionOp":$reduction_op), [{
      return $_get($_ctxt, FlatSymbolRefAttr::get(mesh_name),
                   dim_shardings, replicated_axes, unreduced_axes, reduction_op);
    }]>,
    AttrBuilder<(ins "StringAttr":$mesh_name,
                     "ArrayRef<DimensionShardingAttr>":$dim_shardings,
                     "ArrayRef<AxisRefAttr>":$replicated_axes,
                     "ArrayRef<AxisRefAttr>":$unreduced_axes), [{
      return $_get($_ctxt, FlatSymbolRefAttr::get(mesh_name),
                   dim_shardings, replicated_axes, unreduced_axes, ReductionOp::SUM);
    }]>,
    AttrBuilder<(ins "StringRef":$mesh_name,
                     "ArrayRef<DimensionShardingAttr>":$dim_shardings,
                     "ArrayRef<AxisRefAttr>":$replicated_axes,
                     "ArrayRef<AxisRefAttr>":$unreduced_axes,
                     "ReductionOp":$reduction_op), [{
      return $_get($_ctxt, FlatSymbolRefAttr::get($_ctxt, mesh_name),
                   dim_shardings, replicated_axes, unreduced_axes, reduction_op);
    }]>,
    AttrBuilder<(ins "StringRef":$mesh_name,
                     "ArrayRef<DimensionShardingAttr>":$dim_shardings,
                     "ArrayRef<AxisRefAttr>":$replicated_axes,
                     "ArrayRef<AxisRefAttr>":$unreduced_axes), [{
      return $_get($_ctxt, FlatSymbolRefAttr::get($_ctxt, mesh_name),
                   dim_shardings, replicated_axes, unreduced_axes, ReductionOp::SUM);
    }]>,
  ];



  let extraClassDeclaration = [{
    int64_t getRank() const {
      return getDimShardings().size();
    }

    DimensionShardingAttr getDimSharding(int64_t dim) const {
      return getDimShardings()[dim];
    }

    bool isClosed(int64_t dim) const {
      return getDimSharding(dim).getIsClosed();
    }

    bool isFullyClosed() const {
      return llvm::all_of(getDimShardings(),
                      [](const DimensionShardingAttr dimSharding) {
                         return dimSharding.getIsClosed();
                      });
    }

    bool isFullyReplicated() const {
      return llvm::all_of(getDimShardings(),
                      [](const DimensionShardingAttr dimSharding) {
                         return dimSharding.emptyAxes();
                      });
    }

    // Returns true if all dimensions are empty and open, with no replicated or
    // unreduced axes.
    bool isFullyReplicatedAndOpen() const {
      return getReplicatedAxes().empty() && getUnreducedAxes().empty() &&
             llvm::all_of(
                 getDimShardings(), [](const DimensionShardingAttr dimSharding) {
                   return dimSharding.emptyAxes() && !dimSharding.getIsClosed();
                 });
    }

    // Returns the mesh `FlatSymbolRefAttr` this sharding references, assuming
    // it doesn't have an inlined `MeshAttr`.
    FlatSymbolRefAttr getMeshSymName() const {
      return mlir::cast<FlatSymbolRefAttr>(getMeshOrRef());
    }

    // Returns the mesh name this sharding references, assuming it doesn't have
    // an inlined `MeshAttr`.
    StringRef getMeshName() const {
      return getMeshSymName().getValue();
    }

    // If this sharding has an inlined `MeshAttr`, returns it, otherwise looks
    // up the mesh symbol with the referenced name in `symbolTable`, and returns
    // its `MeshAttr` if it exists in the table, or nullptr otherwise.
    MeshAttr getMesh(const SymbolTable& symbolTable) const;

    // If this sharding has an inlined `MeshAttr`, returns it, otherwise looks
    // up the mesh symbol with the referenced name in the symbol table of the
    // enclosing module of `op`, and returns its `MeshAttr` if it exists in the
    // table, or nullptr otherwise.
    MeshAttr getMesh(Operation* op) const;

    // Returns true if all dimension shardings are empty and there are no
    // replicated/unreduced axes.
    bool emptyAxes() const;

    // Like `llvm::any_of` but checks the predicate against all dimension
    // sharding and replicated/unreduced `AxisRefAttr`s.
    bool anyOfAxisRef(std::function<bool(AxisRefAttr)> predicate) const;

    // Like `llvm::any_of` but checks the predicate against all dimension
    // sharding and replicated `AxisRefAttr`s.
    bool anyOfDimShardingOrReplicatedAxis(
        std::function<bool(AxisRefAttr)> predicate) const;

    // Like `llvm::for_each` but applies the `callback` against all dimension
    // sharding and replicated/unreduced `AxisRefAttr`s.
    void forEachAxisRef(std::function<void(AxisRefAttr)> callback) const;

    // Returns true if `axisName` or a sub-axis of it is used to shard any
    // dimension or is replicated/unreduced.
    bool isBound(StringRef axisName) const;

    // Returns true if dimension `dim` can be further sharded on the full
    // `axisName`.
    bool canShard(int64_t dim, StringRef axisName) const;

    // Returns true if the tensor can be replicated on the full `axisName`.
    bool canReplicate(StringRef axisName) const;

    // Closes sharding dimensions at the specified dimension indices.
    TensorShardingAttr closeShardingDims(ArrayRef<int64_t> dimIndices) const;

    // Opens sharding dimensions at the specified dimension indices.
    TensorShardingAttr openShardingDims(ArrayRef<int64_t> dimIndices) const;

    // Sets the sharding of dimension `dim`.
    //
    // Assumes `dim < getRank()`.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingAttr replaceDimSharding(
        int64_t dim, DimensionShardingAttr sharding) const;

    // Sets the sharding of dimensions in `dimShardings`.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingAttr replaceDimShardings(
        ArrayRef<DimensionShardingAttr> dimShardings) const;

    // Sets the replicated axes to `replicatedAxes`.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingAttr replaceReplicatedAxes(
        ArrayRef<AxisRefAttr> replicatedAxes) const;

    // Sets the unreduced axes to `unreducedAxes`, updating `reductionOp` if
    // specified (or resetting it to `SUM` when `unreducedAxes` is empty).
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingAttr replaceUnreducedAxes(
        ArrayRef<AxisRefAttr> unreducedAxes,
        std::optional<ReductionOp> reductionOp = std::nullopt) const;

    // Shards dimension `dim` further along `axisName`.
    //
    // Assumes `canShard(dim, axisName)` is true.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingAttr getSharded(int64_t dim, StringRef axisName) const;

    // Replicates the tensor along `axisName`.
    //
    // Assumes `canReplicate(axisName)` is true. The `mesh` is needed to keep
    // the replicated axes sorted.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingAttr getReplicated(StringRef axisName, MeshAttr mesh) const;


    // Verifies that this `TensorShardingAttr` is valid w.r.t the given
    // tensor type and mesh.
    //
    // If `type` isn't a `ShapedType`, the sharding must have rank 0
    // and no replicated axes. Otherwise, the `ShapedType` must have a static
    // shape.

    //
    // If `checkDivisibility` is true, verifies that each dimension size
    // is divisible by its sharded size.
    mlir::LogicalResult verifyForType(
        Type type, MeshAttr mesh,
        std::function<InFlightDiagnostic(StringRef)> emitError,
        bool checkDivisibility = true);

    // Builds a `TensorShardingAttr` with all dim shardings being empty and
    // closed (cannot be further replicated/sharded).
    static TensorShardingAttr getFullyClosed(
        MLIRContext* context, int64_t rank, Attribute meshOrRef);

    // Builds a `TensorShardingAttr` with all dim shardings being empty and
    // closed (cannot be further replicated/sharded).
    static TensorShardingAttr getFullyClosed(
        MLIRContext* context, int64_t rank, StringRef meshName);

    // Builds a fully closed and replicated `TensorShardingAttr` matching
    // `sharding` in `mesh_or_ref` and rank.
    static TensorShardingAttr getFullyClosedLike(TensorShardingAttr sharding);

    // Builds a `TensorShardingAttr` with all dim shardings being marked closed
    // and matching `sharding` in dim sharding axes, `mesh_or_ref` and rank.
    static TensorShardingAttr getClosedLike(TensorShardingAttr sharding);

    // Builds a `TensorShardingAttr` with all dim shardings being marked open
    // and matching `sharding` in dim sharding axes, `mesh_or_ref` and rank.
    static TensorShardingAttr getOpenLike(TensorShardingAttr sharding);

    // Builds a `TensorShardingAttr` with a closed dim sharding for each axis
    // list in `axesPerDim`.
    static TensorShardingAttr getClosed(
        MLIRContext* context, Attribute meshOrRef,
        ArrayRef<SmallVector<AxisRefAttr>> axesPerDim,
        ArrayRef<AxisRefAttr> unreducedAxes);

    // Builds a `TensorShardingAttr` with all dim shardings being empty and open
    // (can be further sharded).
    static TensorShardingAttr getFullyOpen(
        MLIRContext* context, int64_t rank, Attribute meshOrRef);

    // Builds a `TensorShardingAttr` with all dim shardings being empty and open
    // (can be further sharded).
    static TensorShardingAttr getFullyOpen(
        MLIRContext* context, int64_t rank, StringRef meshName);

    // Builds a fully open and replicated `TensorShardingAttr` matching
    // `sharding` in `mesh_or_ref` and rank.
    static TensorShardingAttr getFullyOpenLike(TensorShardingAttr sharding);

    // Builds a `TensorShardingAttr` with all dim shardings being empty and open/closed.
    static TensorShardingAttr getFullyReplicated(
        MLIRContext* context, int64_t rank, Attribute meshOrRef, bool isClosed);

    // Builds a `TensorShardingAttr` with all dim shardings being empty and openclosed.
    static TensorShardingAttr getFullyReplicated(
        MLIRContext* context, int64_t rank, StringRef meshName, bool isClosed);

    // Gets the local mlir::Type from a global mlir::Type w.r.t. the given mesh
    // and sharding. Assumes that the sharding is valid w.r.t. the mesh and
    // global type. Returns the global mlir::Type if it is not a
    // mlir::ShapedType with a rank.
    //
    // If `allowNonDivisible` is false, returns nullptr if a dimension sharding
    // doesn't divide the corresponding size.
    Type getLocalType(Type globalType, MeshAttr mesh,
                      bool allowNonDivisible = true) const;

    // Gets the local tensor type from a global RankedTensorType w.r.t. the
    // given mesh and sharding. Assumes that the sharding is valid w.r.t. the
    // mesh and tensor type.
    //
    // If `allowNonDivisible` is false, returns nullptr if a dimension sharding
    // doesn't divide the corresponding size.
    RankedTensorType getLocalTensorType(RankedTensorType globalTensorType,
                                        MeshAttr mesh,
                                        bool allowNonDivisible = true) const;

    // Gets the global tensor type from a local RankedTensorType w.r.t. the
    // given mesh and sharding. Assumes that the sharding is valid w.r.t. the
    // mesh and tensor type.
    //
    // NOTE: this doesn't take into account padding. Each dimension of
    // `localTensorType` will be a multiple of the global tensor type returned.
    RankedTensorType getGlobalTensorType(RankedTensorType localTensorType,
                                         MeshAttr mesh) const;

    // Returns true if all dimensions are sharded in the same way and with
    // equal meshes.
    bool isEquivalent(TensorShardingAttr otherSharding, bool ignoreUnreducedAxes = false) const;
    }];
}
// LINT.ThenChange(https://github.com/openxla/xla/blob/main/xla/hlo/ir/named_sharding.h)

def Sdy_TensorShardingPerValue : AttrDef<Sdy_Dialect, "TensorShardingPerValue"> {
  let mnemonic = "sharding_per_value";
  let summary = "Tensor sharding per operand/result of an op";
  let description = [{
    A list of `TensorShardingAttr`s, one for each operand/result of an op.

    **Constraints:**
    - Elements in `shardings` must satisfy the constraints of `TensorShardingAttr`.
  }];
  let parameters = (ins
      OptionalArrayRefParameter<"TensorShardingAttr",
          "sharding per value">:$shardings
  );
  let assemblyFormat = "`<` `[` (`]`):($shardings^ `]`)? `>`";

  let extraClassDeclaration = [{
    // Builds a `TensorSharding` for each type in `types`, with all dimension
    // shardings empty and open (can be further sharded).
    static TensorShardingPerValueAttr getFullyOpen(
        MLIRContext* context, TypeRange types, StringRef meshName);

    // Builds a `TensorSharding` for each type in `types`, with all dimension
    // shardings marked empty and closed (cannot be further sharded).
    static TensorShardingPerValueAttr getFullyClosed(
        MLIRContext* context, TypeRange types, StringRef meshName);

    // Builds an open `TensorSharding` for each type in `types`, but
    // with the sharding at `index` replaced with `sharding`.
    static TensorShardingPerValueAttr getOpenWithShardingAtIndex(
        MLIRContext* context, TypeRange types, int64_t index,
        TensorShardingAttr sharding);

    // Returns whether there are no values.
    bool empty() const { return getShardings().empty(); }

    // Returns the number of values.
    int64_t size() const { return getShardings().size(); }

    bool anyShardingHasUnreducedAxes() const {
      return llvm::any_of(getShardings(), [](TensorShardingAttr sharding) {
        return !sharding.getUnreducedAxes().empty();
      });
    }

    // Returns the sharding of a value at `operandIndex`.
    //
    // Assumes `operandIndex < size()`.
    TensorShardingAttr getSharding(int64_t operandIndex) const {
      assert(operandIndex < size());
      return getShardings()[operandIndex];
    }

    // Sets the sharding of a value at `index`.
    //
    // Assumes `index < size()`.
    //
    // Attributes are immutable, so we can't update the sharding in place and
    // must return a new instance.
    TensorShardingPerValueAttr replaceValueSharding(
        int64_t index, TensorShardingAttr sharding) const;
    }];
}

def Sdy_DimMapping : AttrDef<Sdy_Dialect, "DimMapping"> {
  let mnemonic = "dim_mapping";
  let summary = "List of factor indices for a dimension";
  let description = [{
    Maps a single tensor dimension to an ordered list of factor indices from
    major to minor.

    **Constraints:**
    - There is at least one factor index.
    - Factor indices must be in range `[0, $factor_sizes.size())`.
    - If there are multiple factors, none of them can have size 1.
    - No duplicate factor indices.
   }];
  let parameters = (ins
    OptionalArrayRefParameter<"int64_t",
        "factors this dimension is mapped to">:$factor_indices
  );

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    // Returns whether the given `factorIndex` is the minor-most factor.
    bool isMinorMost(int64_t factorIndex) const {
      return !getFactorIndices().empty() &&
              getFactorIndices().back() == factorIndex;
    }
  }];
}

def Sdy_TensorMapping : AttrDef<Sdy_Dialect, "TensorMapping"> {
  let mnemonic = "tensor_mapping";
  let summary = "Factor mappings for each dimension of a tensor.";
  let description = [{
      **Constraints:**
      - Elements in `dim_mappings` must satisfy the constraints in `DimMappingAttr`.
      - No duplicate factor indices across dimensions.
  }];
  let parameters = (ins
      OptionalArrayRefParameter<"DimMappingAttr",
          "dimension mappings">:$dim_mappings
  );

  let assemblyFormat = "`` `[` (`]`):($dim_mappings^ `]`)? ``";

  let extraClassDeclaration = [{
    int64_t getRank() const { return getDimMappings().size(); }
    bool empty() const { return getDimMappings().empty(); }

    // Returns true if any of the dimension mappings contains the `factorIndex`.
    bool containsFactor(int64_t factorIndex) const;
  }];
}

def Sdy_OpShardingRule : AttrDef<Sdy_Dialect, "OpShardingRule"> {
  let mnemonic = "op_sharding_rule";
  let summary = "Specifies how an operation can be partitioned.";
  let description = [{
    A sharding rule specifies how an operation can be partitioned according to
    various properties on the op - any attributes, the shape of operands,
    the shape of the results, etc. For example:

    ```mlir
    %0 = stablehlo.add %arg0, %arg1 {
        sdy.sharding_rule = #sdy.op_sharding_rule<
            ([i, j],[i, j])->([i, j])
            {i=8, j=8}>
    } : tensor<8x8xf32>
    ```

    ```mlir
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] {
      sdy.sharding_rule = #sdy.op_sharding_rule<
          ([i, k],[k, j])->([i, j])
          {i=8, j=16, k=8} reduction={k}>
    } : (tensor<8x8xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
    ```

    Note that we allow factors with size 1 even though they cannot be sharded,
    this is mainly for completeness as many ops such as pointwise ops have size
    one dimensions that correspond across operands and results.

    **Factor types:**
    - `reduction_factors` contains the indices of factors requiring reduction,
      such as the contracting dimensions in a dot operation. These factors can
      be in operands but not in results.
    - `need_replication_factors` contains the indices of factors requiring full
      replication, such as the sorted dimension in a sort operation.
    - `permutation_factors` contains the indices of factors requiring
      collective-permute if they are sharded, such as the padding dimensions in
      a pad operation.
    - All other factors are considered as pass-through factors, i.e., factors
      that don't require any communication if sharded in the same way across all
      tensors that are mapped to them.

    `blocked_propagation_factors` contains the factors along which shardings are
    not allowed to be propagated. It is orthogonal to the factor types. Namely,
    a blocked-propagation factor can be any of the factor types.

    `is_custom_rule` describes whether this is a rule defined by a user. Users
    can define sharding rules for their custom calls or overwrite the
    pre-defined sharding rules for the standard operations. A custom rule is
    always preserved/never removed.

    **Constraints:**
    - Number of operand/result mappings must match the number of
      operands/results of the op.
    - There is at least one mapping (can't have a rule for an op with no
      operands/results).
    - Rank of each `TensorMappingAttr` matches the rank of the corresponding
      tensor type.
    - Every declared factor in `factor_sizes` must be used in at least one
      operand or result mapping.
    - Factors in `reduction_factors` cannot appear in result mappings.
    - For each factor list (`reduction_factors`, `need_replication_factors`,
      `permutation_factors`, `blocked_propagation_factors`):
      * Elements must be in range `[0, $factor_sizes.size())` and sorted in
        strictly ascending order.
    - No duplicate factor indices across `reduction_factors`,
      `need_replication_factors`, and `permutation_factors`.
  }];

  let parameters = (ins
      OptionalArrayRefParameter<"int64_t",
          "sizes of all factors in this rule">:$factor_sizes,
      OptionalArrayRefParameter<"TensorMappingAttr",
          "operand mappings">:$operand_mappings,
      OptionalArrayRefParameter<"TensorMappingAttr",
          "result mappings">:$result_mappings,
      OptionalArrayRefParameter<"int64_t",
          "factors requiring reduction">:$reduction_factors,
      OptionalArrayRefParameter<"int64_t",
          "factors requiring full replication">:$need_replication_factors,
      OptionalArrayRefParameter<"int64_t",
          "factors requiring collective-permute">:$permutation_factors,
      OptionalArrayRefParameter<"int64_t",
          "factors along which shardings are not propagated">:$blocked_propagation_factors,
      DefaultValuedParameter<"bool", "false",
          "whether the rule is user-defined (preserved across passes)">:$is_custom_rule
  );

  let assemblyFormat = [{
    `<`
    `(`$operand_mappings`)`
    `` `->` ``
    `(`$result_mappings`)` ``
    custom<FactorSizes>($factor_sizes) ``
    custom<FactorsWithType>($reduction_factors, "\"reduction\"") ``
    custom<FactorsWithType>($need_replication_factors, "\"need_replication\"") ``
    custom<FactorsWithType>($permutation_factors, "\"permutation\"") ``
    custom<FactorsWithType>($blocked_propagation_factors, "\"blocked_propagation\"") ``
    custom<IsCustomRule>($is_custom_rule)
    `>`
  }];

  let builders = [
    AttrBuilder<(ins "ArrayRef<int64_t>":$factor_sizes,
                     "ArrayRef<TensorMappingAttr>":$operand_mappings,
                     "ArrayRef<TensorMappingAttr>":$result_mappings,
                     "ArrayRef<int64_t>":$reduction_factors,
                     "ArrayRef<int64_t>":$need_replication_factors,
                     "ArrayRef<int64_t>":$permutation_factors,
                     "ArrayRef<int64_t>":$blocked_propagation_factors), [{
      return $_get($_ctxt, factor_sizes, operand_mappings, result_mappings,
                   reduction_factors, need_replication_factors,
                   permutation_factors, blocked_propagation_factors, /*is_custom_rule=*/false);
    }]>
  ];

  let extraClassDeclaration = [{
    int64_t getNumFactors() const { return getFactorSizes().size(); }
    int64_t getNumOperands() const { return getOperandMappings().size(); }
    int64_t getNumResults() const { return getResultMappings().size(); }

    int64_t getFactorSize(int64_t factorIndex) const {
      return getFactorSizes()[factorIndex];
    }
    TensorMappingAttr getOperandMapping(int64_t operandNum) const {
      return getOperandMappings()[operandNum];
    }
    TensorMappingAttr getResultMapping(int64_t resultNum) const {
      return getResultMappings()[resultNum];
    }

    bool isCustom() const { return getIsCustomRule(); }

    // Returns the type of the given `factorIndex`.
    FactorType getFactorType(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is a pass-through factor.
    bool isPassThroughFactor(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is a reduction factor.
    bool isReductionFactor(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is a factor requiring full replication.
    bool isNeedReplicationFactor(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is a permutation factor.
    bool isPermutationFactor(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is in `blocked_propagation_factors`. If
    // yes, then shardings are not allowed to be propagated along this factor.
    bool isBlockedPropagationFactor(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is a factor in all non-scalar tensors.
    bool isFactorInAllNonScalarTensors(int64_t factorIndex) const;

    // Returns true if the `factorIndex` is a batching factor, which satisfies:
    // 1. It is a pass-through factor.
    // 2. It is used in all non-scalar tensors.
    bool isBatchingFactor(int64_t factorIndex) const;

    // Returns a vector of tensor indices that are non-scalar, of all operand
    // and result tensors, the operands come before the results.
    SmallVector<int64_t> getNonScalarTensorIndices() const;

    // Returns a vector of batching factor indices.
    SmallVector<int64_t> getBatchingFactors() const;

    bool hasDimensionsWithMultipleFactors() const;
  }];
}

def Sdy_AxisRefList : ArrayOfAttr<Sdy_Dialect, "AxisRefList",
                                 "axis_ref_list", "AxisRefAttr"> {
  let assemblyFormat = "`{` (`}`) : ($value^ `` `}`)?";
  let summary = "List of axis refs";
  let description = [{
    **Constraints:**
    - Elements in `value` must satisfy the constraints of `AxisRefAttr`.
    - There are no duplicate axis-refs or sub-axes that overlap with one another.
    - No two adjacent axis-refs are consecutive sub-axes of the same full axis,
      i.e., they can be merged into one sub-axis or the full axis.
  }];
}

// A list of axes that a ManualComputationOp is manual on.
def Sdy_ManualAxes : ArrayOfAttr<Sdy_Dialect, "ManualAxes",
                                 "manual_axes", "AxisRefAttr"> {
  let summary = "A list of axes that a ManualComputationOp is manual on";
  let description = [{
    An ordered list of full axes or sub-axes that a `ManualComputationOp`
    treats as manual.

    **Constraints:**
    - Elements must satisfy the constraints of `AxisRefListAttr` (valid axes in
      the common mesh, no overlaps, and no mergeable sub-axes, even if
      non-adjacent).
  }];
  let assemblyFormat = "`{` (`}`) : ($value^ `` `}`)?";
  let extraClassDeclaration = [{
    using iterator = const AxisRefAttr*;
    iterator begin() const { return getValue().begin(); }
    iterator end() const { return getValue().end(); }
    size_t size() const { return getValue().size(); }
    bool empty() const { return getValue().empty(); }
    const AxisRefAttr& operator[](size_t index) const {
      return getValue()[index];
    }
    operator ArrayRef<AxisRefAttr>() const { return getValue(); }

    template <typename RangeT,
              typename = std::enable_if_t<
                  std::is_convertible_v<RangeT, ArrayRef<StringAttr>>>>
    static ManualAxesAttr get(MLIRContext* context, RangeT&& axes) {
      return getFromStringAttrs(context, axes);
    }

    template <typename T,
              typename = std::enable_if_t<std::is_same_v<T, StringAttr>>>
    static ManualAxesAttr get(MLIRContext* context,
                              std::initializer_list<T> axes) {
      return getFromStringAttrs(context, axes);
    }

    static ManualAxesAttr getFromStringAttrs(MLIRContext* context,
                                             ArrayRef<StringAttr> axes);

    SmallVector<StringAttr> getStringValue() const;
  }];
}

def Sdy_EmptyAxisList: AttrConstraint<
    CPred<"mlir::isa<AxisRefListAttr>($_self) && "
          "mlir::cast<AxisRefListAttr>($_self).empty()">,
    "axis list is empty">;

def Sdy_ListOfAxisRefLists : ArrayOfAttr<Sdy_Dialect, "ListOfAxisRefLists",
                                 "list_of_axis_ref_lists", "AxisRefListAttr"> {
  let summary = "List of axis ref lists";
}

def Sdy_EmptyAxesPerDim : AttrConstraint<
    CPred<"mlir::isa<ListOfAxisRefListsAttr>($_self) && "
          "llvm::all_of(mlir::cast<ListOfAxisRefListsAttr>($_self),"
          "               [](const AxisRefListAttr& al) { return al.size() == 0; })">,
    "is empty axes-per-dim">;

def Sdy_AllToAllParamAttr : AttrDef<Sdy_Dialect, "AllToAllParam"> {
  let mnemonic = "all_to_all_param";
  let summary = "all-to-all parameter";
  let description = [{
    A tuple containing the axes and source/target dimensions to perform
    all-to-all on.
  }];

  let parameters = (ins
    ArrayRefParameter<"AxisRefAttr", "the axes to perform all-to-all on">:$axes,
    AttrOrTypeParameter<"int64_t", "the source dimension index">:$src_dim,
    AttrOrTypeParameter<"int64_t", "the target dimension index">:$tgt_dim
  );

  let assemblyFormat = "`` `{` $axes `}` `` `:` $src_dim `` `->` `` $tgt_dim";
}

def Sdy_AllToAllParamList : ArrayOfAttr<Sdy_Dialect, "AllToAllParamList",
                                 "all_to_all_param_list", "AllToAllParamAttr"> {
  let summary = "List of all-to-all parameters";

  let extraClassDeclaration = [{
    bool empty() const { return getValue().empty(); }

    size_t size() const { return getValue().size(); }

    ArrayRef<AllToAllParamAttr>::iterator begin() const { return getValue().begin(); }

    ArrayRef<AllToAllParamAttr>::iterator end() const { return getValue().end(); }

    // Returns true if this parameter list's dimensions overlap with 'other'.
    bool overlaps(AllToAllParamListAttr other) const;

    // Returns a list of parameters that combines this list and `other`, sorted
    // by source dimension. This function assumes that this list and `other`
    // do not have overlapping dimensions, and should only be called after
    // checking `overlaps` is false.
    AllToAllParamListAttr combineAndSort(AllToAllParamListAttr other) const;
  }];
}

def Sdy_EdgeValueRef : AttrDef<Sdy_Dialect, "EdgeValueRef"> {
  let mnemonic = "edge_value_ref";
  let summary = "Reference to a particular index of a value edge of type `type`.";
  let parameters = (ins
    EnumParameter<Sdy_EdgeNodeType>:$type,
    AttrOrTypeParameter<"int64_t", "The integer index (0, 1, 2, etc.)">:$index
  );
  let assemblyFormat = [{
    ``$type``custom<Minus>("\"\"")``$index
  }];
}

def Sdy_AxisToPropagationDetails : AttrDef<Sdy_Dialect, "AxisToPropagationDetails"> {
  let mnemonic = "axis_to_propagation_details";
  let summary = "Propagation edge flow details for a specific axis and source.";
  let description = [{
    Maps a source value reference to a list of target value references along a particular axis.
  }];
  let parameters = (ins
    Sdy_AxisRef:$axis_name,
    Sdy_EdgeValueRef:$source,
    ArrayRefParameter<"EdgeValueRefAttr", "list of edge target values">:$targets
  );
  let assemblyFormat = "`{` $axis_name `=` $source`->` `[```$targets`]` `}`";
}

def Sdy_PropagationOneStep : AttrDef<Sdy_Dialect, "PropagationOneStep"> {
  let mnemonic = "propagation_one_step";
  let summary = "Per-step propagation metadata.";
  let description = [{
    Propagation details for all axes for a single propagation step.
  }];
  let parameters = (ins
    AttrOrTypeParameter<"int64_t", "step index">:$step_index,
    ArrayRefParameter<"AxisToPropagationDetailsAttr",
        "Axis propagation details per propagation decision">:$axis_entries
  );
  let assemblyFormat = [{
     `{`
     `step` `` custom<Minus>("\"\"") ``
     $step_index `=` `[`$axis_entries`]`
     `}`
  }];
}

def Sdy_PropagationEdges : ArrayOfAttr<Sdy_Dialect, "PropagationEdges",
                                 "propagation_edges", "PropagationOneStepAttr"> {
  let summary = "Propagation edge metadata for all propagation steps.";
  let description = [{
    A list of per-axis propagation details for a value, grouped by step index.

    **Constraints:**
    - Each `step_index` must be non-negative and unique.
    - Within each step, each axis entry must have `source != target` and unique
      targets.
  }];
  let assemblyFormat = "`<` `[`$value`]` `>`";
  let genVerifyDecl = 1;
}

#endif  // SDY_ATTRS
