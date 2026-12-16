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

#ifndef SDY_OPS
#define SDY_OPS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "shardy/dialect/sdy/ir/attrs.td"
include "shardy/dialect/sdy/ir/dialect.td"
include "shardy/dialect/sdy/ir/enums.td"
include "shardy/dialect/sdy/ir/op_interface.td"

class Sdy_Op<string mnemonic, list<Trait> traits = []> :
   Op<Sdy_Dialect, mnemonic, traits>;

def Sdy_MeshOp : Sdy_Op<"mesh", [
    SymbolName, Symbol, HasParent<"ModuleOp">
]> {
  let summary = "Named mesh";
  let description = [{
    Defines a new named mesh. The mesh is a `Symbol` operation that appears in
    the module's `SymbolTable` and can be referenced by its `name`.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Sdy_Mesh:$mesh
  );

  let assemblyFormat = "$sym_name `=` $mesh attr-dict";
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    ::mlir::SymbolTable::Visibility getVisibility() {
      auto visibility = (*this)->getAttrOfType<::mlir::StringAttr>(
          ::mlir::SymbolOpInterface::getDefaultVisibilityAttrName());
      if (!visibility || visibility.getValue() == "public")
        return ::mlir::SymbolTable::Visibility::Public;
      if (visibility.getValue() == "private")
        return ::mlir::SymbolTable::Visibility::Private;
      return ::mlir::SymbolTable::Visibility::Nested;
    }
    void setVisibility(::mlir::SymbolTable::Visibility visibility) {
      if (visibility == ::mlir::SymbolTable::Visibility::Public) {
        (*this)->removeAttr(
            ::mlir::SymbolOpInterface::getDefaultVisibilityAttrName());
        return;
      }
      ::llvm::StringRef value =
          visibility == ::mlir::SymbolTable::Visibility::Private ? "private"
                                                                 : "nested";
      (*this)->setAttr(
          ::mlir::SymbolOpInterface::getDefaultVisibilityAttrName(),
          ::mlir::StringAttr::get((*this)->getContext(), value));
    }
  }];
}

def Sdy_ShardingConstraintOp : Sdy_Op<"sharding_constraint",
  [SameOperandsAndResultType, InferTypeOpInterface,
   DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Constrains a tensor to the specified sharding";
  let description = [{
    Attaches a sharding to an intermediate tensor (e.g. the result of a matmul)
    to indicate that this is how that tensor, or a subset of its uses, should be
    sharded.

    If the sharding has open dimensions and unconstrained axes, it means the
    tensor can be further sharded along the open dimensions.

    This op can either:
    - Have no uses (dangling) - which means the attached sharding is how the
      input tensor itself should be sharded.
    - Have uses - which means the attached sharding is how the uses of the
      sharding constraint op should be sharded, while other uses of the input
      tensor might have a different sharding (if the input tensor has no other
      uses then the behavior is the same as the no uses case).
  }];

  let arguments = (ins
    AnyType:$input,
    Sdy_TensorSharding:$sharding);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$input $sharding attr-dict `:` type($result)";
}

def Sdy_ReshardOp : Sdy_Op<"reshard",
  [Pure, SameOperandsAndResultType, InferTypeOpInterface,
   DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Reshards a tensor to a different sharding";
  let description = [{
    Reshards the input tensor with the specified sharding, which is different
    from the input tensor's existing sharding.

    Both ShardingConstraintOp and ReshardOp attach a sharding to a tensor. Their
    lifespan is:
    1. Before sharding propagation, ShardingConstraintOp is added by users.
    2. Sharding propagation consumes ShardingConstraintOp. There is no
       ShardingConstraintOp in the results of sharding propagation. Instead,
       ReshardOp may be added if needed.
    3. A partitioner converts a ReshardOp into a collective op (or an identity
       op). There should be no ReshardOp in the results of the partitioner.
  }];

  let arguments = (ins
    AnyType:$input,
    Sdy_TensorSharding:$sharding);

  let results = (outs AnyType:$result);

  let assemblyFormat = "$input $sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

def Sdy_ReturnOp : Sdy_Op<"return", [Pure, ReturnLike, Terminator]> {
  let summary = "Terminates regions attached to Shardy region-based ops.";
  let description = [{
    The `sdy.return` operation terminates the regions attached to `sdy`
    region-based ops and any other Shardy region-based ops. It is variadic and
    takes a list of values of any type, so it can be reused at various levels
    of the Shardy IR stack.
  }];

  let arguments = (ins Variadic<AnyType>:$results);
  let assemblyFormat = "attr-dict ($results^ `:` type($results))?";
}

def Sdy_ManualComputationOp : Sdy_Op<"manual_computation",
  [RecursiveMemoryEffects, SingleBlockImplicitTerminator<"ReturnOp">,
   IsolatedFromAbove, DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    DeclareOpInterfaceMethods<
       Sdy_ShardableDataFlowOpInterface,
       /*methodOverrides=*/["getOpResultEdgeOwnerSharding",
                            "getOpResultEdgeOwnerShardings",
                            "setOpResultEdgeOwnerShardings",
                            "transformTargetSharding",
                            "getBlockArgumentEdgeOwners",
                            "setBlockArgumentEdgeOwnerShardings",
                            "getBlockArgumentEdgeOwnerSharding",
                            "getBlockArgumentEdgeOwnerShardings",
                            "shouldKeepEdgeOwnerShardingsDivisible"]>]> {
  let summary = "Multi-device parallelism operation with manual collectives";
  let description = [{
    Jump into a region written in terms of per-device local code with explicit
    collectives, where logical shapes match local per-device physical buffer
    shapes and collectives correspond exactly to physical cross-device
    communication.

    The body is local w.r.t. the `manual_axes`. Propagation will occur through
    the body on any free axes (those not in `manual_axes`).

    Non-shaped types use a rank-0 sharding.

    **Constraints:**
    - Elements in `in_shardings` and `out_shardings` must satisfy the constraints listed in `TensorShardingAttr`.
    - The number of global and local tensor inputs/outputs of the op region must match.
    - All non-empty meshes in `in_shardings` and `out_shardings` must refer to the same mesh, and `manual_axes` must refer to valid, non-overlapping, non-mergeable axes (or sub-axes) in that mesh that coexist with all axes in `in_shardings` and `out_shardings`.
    - `manual_axes` cannot overlap with `manual_axes` of an enclosing `ManualComputationOp`.
    - The manual axes must come before any free axes in each dim sharding.
    - The manual axes cannot introduce padding. Namely, each global dimension size must be divisible by the product of sizes of its manual axes.
    - Each local region argument/result dimension size must equal the corresponding global dimension size divided by the product of sizes of its manual axes.
  }];

  let arguments = (ins
    Variadic<AnyType>:$tensors,
    Sdy_TensorShardingPerValue:$in_shardings,
    Sdy_TensorShardingPerValue:$out_shardings,
    Sdy_ManualAxes:$manual_axes
  );
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    `(`operands`)`
    `in_shardings````=```custom<StrippedTensorShardingPerValueAttr>($in_shardings)
    `out_shardings````=```custom<StrippedTensorShardingPerValueAttr>($out_shardings)
    `manual_axes````=```$manual_axes
    custom<SingleBlockRegionNoBlockId>($body)
    attr-dict
    `:`
    functional-type(operands, results)
  }];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;

  let builders = [
    OpBuilder<(ins "TypeRange":$results, "ValueRange":$tensors,
                   "ArrayRef<TensorShardingAttr>":$in_shardings,
                   "ArrayRef<TensorShardingAttr>":$out_shardings,
                   CArg<"ArrayRef<AxisRefAttr>", "{}">:$manual_axes), [{
      MLIRContext* ctx = $_builder.getContext();
      return build($_builder, $_state, results, tensors,
                   TensorShardingPerValueAttr::get(ctx, in_shardings),
                   TensorShardingPerValueAttr::get(ctx, out_shardings),
                   manual_axes);
    }]>,
  ];

  let extraClassDeclaration = [{
    template <typename RangeT,
              typename = std::enable_if_t<
                  std::is_convertible_v<RangeT, ArrayRef<StringAttr>>>>
    static void build(OpBuilder& odsBuilder, OperationState& odsState,
                      TypeRange results, ValueRange tensors,
                      TensorShardingPerValueAttr in_shardings,
                      TensorShardingPerValueAttr out_shardings,
                      RangeT&& manual_axes) {
      build(odsBuilder, odsState, results, tensors, in_shardings, out_shardings,
            ManualAxesAttr::get(odsBuilder.getContext(),
                                ArrayRef<StringAttr>(manual_axes)));
    }

    template <typename RangeT,
              typename = std::enable_if_t<
                  std::is_convertible_v<RangeT, ArrayRef<StringAttr>>>>
    static ManualComputationOp create(OpBuilder& builder, Location location,
                                      TypeRange results, ValueRange tensors,
                                      TensorShardingPerValueAttr in_shardings,
                                      TensorShardingPerValueAttr out_shardings,
                                      RangeT&& manual_axes) {
      return create(builder, location, results, tensors, in_shardings,
                    out_shardings,
                    ManualAxesAttr::get(builder.getContext(),
                                        ArrayRef<StringAttr>(manual_axes)));
    }

    template <typename RangeT,
              typename = std::enable_if_t<
                  std::is_convertible_v<RangeT, ArrayRef<StringAttr>>>>
    static void build(OpBuilder& odsBuilder, OperationState& odsState,
                      TypeRange results, ValueRange tensors,
                      ArrayRef<TensorShardingAttr> in_shardings,
                      ArrayRef<TensorShardingAttr> out_shardings,
                      RangeT&& manual_axes) {
      MLIRContext* ctx = odsBuilder.getContext();
      build(odsBuilder, odsState, results, tensors,
            TensorShardingPerValueAttr::get(ctx, in_shardings),
            TensorShardingPerValueAttr::get(ctx, out_shardings),
            ManualAxesAttr::get(ctx, ArrayRef<StringAttr>(manual_axes)));
    }

    template <typename RangeT,
              typename = std::enable_if_t<
                  std::is_convertible_v<RangeT, ArrayRef<StringAttr>>>>
    static ManualComputationOp create(
        OpBuilder& builder, Location location, TypeRange results,
        ValueRange tensors, ArrayRef<TensorShardingAttr> in_shardings,
        ArrayRef<TensorShardingAttr> out_shardings, RangeT&& manual_axes) {
      MLIRContext* ctx = builder.getContext();
      return create(
          builder, location, results, tensors,
          TensorShardingPerValueAttr::get(ctx, in_shardings),
          TensorShardingPerValueAttr::get(ctx, out_shardings),
          ManualAxesAttr::get(ctx, ArrayRef<StringAttr>(manual_axes)));
    }

    template <typename RangeT,
              typename = std::enable_if_t<
                  std::is_convertible_v<RangeT, ArrayRef<StringAttr>>>>
    void setManualAxes(RangeT&& manual_axes) {
      setManualAxesAttr(
          ManualAxesAttr::get(getContext(), ArrayRef<StringAttr>(manual_axes)));
    }

    TensorShardingAttr getInSharding(int64_t operandIndex) {
      return getInShardings().getSharding(operandIndex);
    }
    TensorShardingAttr getOutSharding(int64_t resultIndex) {
      return getOutShardings().getSharding(resultIndex);
    }

    void setInShardings(ArrayRef<TensorShardingAttr> shardings);
    void setOutShardings(ArrayRef<TensorShardingAttr> shardings);

    void setInSharding(int64_t operandIndex, TensorShardingAttr sharding);
    void setOutSharding(int64_t resultIndex, TensorShardingAttr sharding);
  }];
}

def Sdy_ShardingGroupOp : Sdy_Op<"sharding_group",
  // Op is non-pure since it modifies the internal representation of the
  // sharding group.
  [DeclareOpInterfaceMethods<InferTypeOpInterface>]>{
  let summary = "Constrains tensors in the group to have the same sharding.";
  let description = [{
    This op provides an interface to assign tensors to sharding groups (groups
    of tensors that will be enforced to have identical shardings). During
    propagation, as soon as one group element is sharded, all other members will
    be sharded in exactly the same way. This operation takes the argument group
    ID and returns no result, but instead modifies the internal sharding group
    representation to add the input tensor to the group with the given ID.
  }];

  let arguments = (ins
    AnyRankedTensor:$input,
    I64Attr:$group_id);

  // Dangling op has no results.
  let results = (outs);

  let assemblyFormat = "$input `group_id````=```$group_id attr-dict `:` type($input)";
}

def Sdy_ConstantOp : Sdy_Op<"constant",
  [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Constant operation";
  let description = [{
    Produces an `output` tensor from a constant `value`.

    See:
    https://github.com/openxla/stablehlo/blob/main/docs/spec.md#constant

    NOTE: SDY defines its own constant op that isn't ConstantLike and doesn't
    have a folder, so that we'll be able to duplicate constants without any
    greedy pattern rewriter folding them back into a single constant. In this
    way, constants can be sharded differently for every use, and no propagation
    is done between constants (or constant expressions).

    Example:
    ```mlir
    %output = sdy.constant dense<[[0.0, 1.0], [2.0, 3.0]]> : tensor<2x2xf32>
    ```
  }];
  let arguments = (ins
    ElementsAttr:$value
  );

  let results = (outs
    AnyStaticShapeTensor:$output
  );

  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    static bool isCompatibleReturnTypes(TypeRange l, TypeRange r);
  }];
}

//===----------------------------------------------------------------------===//
// DataFlowEdgeOp
//===----------------------------------------------------------------------===//

// TODO(tomnatan): consider moving this to an sdy_internal dialect
// TODO((b/330339693): update doc based on the interface we define with dialects
// like stablehlo.
def Sdy_DataFlowEdgeOp : Sdy_Op<"data_flow_edge",
  [SameOperandsAndResultType,
   DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "data flow edge op.";

  let description = [{
    A data flow edge of some op X defines a bridge between a set of sources
    (each is either an operand of X or an operand of X's block terminator) and
    a set of targets (each is either a result of X or a block argument of X),
    such that all sources and targets should be sharded in the same way.

    An op can have multiple data flow edges that are orthogonal to one another.

    For example:

    ```mlir
      y_0, ..., y_n = while (x_0, ..., x_n)
                      ((pred_arg_0,... , pred_arg_n) { ... })
                      ((body_arg_0,..., body_arg_n) {
                        ...
                        return return_value_0, ..., return_value_n
                      })
    ```

    This while op has n+1 data flow edges; the i-th data flow edge is between
    sources `x_i`, `return_value_i` and targets `y_i`, `pred_arg_i`,
    `body_arg_i`.

    An `sdy.data_flow_edge` takes as input the owner of an edge (can be
    any of the targets, but preferably an op result rather than a block
    argument), which shouldn't have any other uses. This op isn't pure because
    it can take an input that originally didn't have any uses.

    The `sdy.data_flow_edge` also holds an optional sharding for all targets of
    the edge, and that sharding should be updated instead of the targets'
    sharding (if can be attached) during propagation. This is useful when an op
    has many edges, as it's much more efficient to:
    - propagate through each edge separately.
    - update the sharding of each edge separately instead of all targets at once
      (e.g. an op has a single immutable `TensorShardingPerValueAttr` for result
      shardings).
    - add each edge to the worklist separately when the sharding of a source has
      changed.

    Propagation will propagate shardings between all sources and targets of a
    `sdy.data_flow_edge` as if it was a regular op with the sources as operands
    and targets as results, and an identity `sdy.op_sharding_rule`. That means
    that forward propagation is from sources to targets and backwards
    propagation is from targets to sources.

    The input of an `sdy.data_flow_edge` cannot be defined by an `SdyDialect`
    op unless that op implements `ShardableDataFlowOpInterface` (such as
    `sdy.named_computation` or `sdy.manual_computation`).

    NOTE: it's NOT the responsibility of the `sdy.data_flow_edge` to link
    between sources and targets, it's simply attached to the owner of the edge.
    The op that this edge is bound to (while in the example above) is
    responsible for providing this information.
  }];

  let arguments = (ins
    AnyShaped:$input,
    OptionalAttr<Sdy_TensorSharding>:$sharding);

  let results = (outs AnyShaped:$result);

  let assemblyFormat = "$input (`sharding````=``` $sharding^)? attr-dict `:` type($result)";

  let builders = [
    OpBuilder<(ins "Value":$input),
    [{ build($_builder, $_state, input, /*sharding=*/nullptr); }]>
  ];

  let extraClassDeclaration = [{
    // If `target` is a target of a data-flow edge, returns the corresponding
    // `DataFlowEdgeOp`, otherwise returns `nullptr`.
    static DataFlowEdgeOp lookup(Value target);

    // If `source` is a source of a data-flow edge, returns the corresponding
    // `DataFlowEdgeOp`, otherwise returns `nullptr`.
    static DataFlowEdgeOp lookup(OpOperand& source);

    // Transforms the `sharding` of a target depending on `transformType`.
    //
    // See `DataFlowShardingTransformType` for more information.
    TensorShardingAttr transformTargetSharding(
        TensorShardingAttr sharding,
        DataFlowShardingTransformType transformType);

    // Returns all sources of this `DataFlowEdgeOp`.
    SmallVector<Value> getSources();

    // Returns all non-edge-owner targets of this `DataFlowEdgeOp`.
    SmallVector<Value> getNonOwnerTargets();
  }];
}

//===----------------------------------------------------------------------===//
// PropagationBarrierOp
//===----------------------------------------------------------------------===//

def Sdy_PropagationBarrierOp : Sdy_Op<"propagation_barrier",
  [Pure, SameOperandsAndResultType,
   DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Propagation barrier operation";

  let description = [{
    This op operates like an identity op, outputting the same value it took as
    input. But in terms of propagation, this will only allow propagation to flow
    through it in a certain direction.

    This prevents shardings from being propagated between the uses of the result
    of the barrier op and its operand.

    - `FORWARD` means shardings can only flow from the operand to the result.
    - `BACKWARD` means shardings can only flow from the result to the operand.
    - `NONE` means no sharding can propagate through this op.
    - Cannot specify `BOTH`, as this op would be redundant.
  }];

  let arguments = (ins
    AnyRankedTensor:$input,
    Sdy_PropagationDirection:$allowed_direction
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `allowed_direction````=```$allowed_direction attr-dict `:` type($input)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// NamedComputationOp
//===----------------------------------------------------------------------===//

def Sdy_NamedComputationOp : Sdy_Op<"named_computation",
    [RecursiveMemoryEffects, SingleBlockImplicitTerminator<"ReturnOp">,
     RecursivelySpeculatable, IsolatedFromAbove,
     DeclareOpInterfaceMethods<InferTypeOpInterface>,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     DeclareOpInterfaceMethods<
         Sdy_ShardableDataFlowOpInterface,
         /*methodOverrides=*/["getOpResultEdgeOwnerSharding",
                              "getOpResultEdgeOwnerShardings",
                              "setOpResultEdgeOwnerShardings",
                              "getBlockArgumentEdgeOwners",
                              "setBlockArgumentEdgeOwnerShardings",
                              "getBlockArgumentEdgeOwnerSharding",
                              "getBlockArgumentEdgeOwnerShardings"]>]> {
  let summary = "named computation operation";
  let description = [{
    Groups a computation, i.e. a block of operations, and gives it a name.
    Propagation flows in and out of the region as if everything were inlined.
    Optional `in_shardings` and `out_shardings` constrain the inputs and
    results of the computation.

    Note that `sdy-propagation-pipeline` natively supports propagating through
    `func.call` ops; `sdy.named_computation` is intended for inline named
    regions or custom call-like abstractions.

    The type of each block argument and returned value in the region must match
    the corresponding operand and result type of the op.

    Example:

    ```mlir
    %1 = sdy.named_computation<"foo">(%0) (%arg1: tensor<16x32xf32>) {
      sdy.return %arg1 : tensor<16x32xf32>
    } : (tensor<16x32xf32>) -> tensor<16x32xf32>
    ```
  }];

  let arguments = (ins
    StrAttr:$name,
    Variadic<AnyType>:$operands,
    OptionalAttr<Sdy_TensorShardingPerValue>:$in_shardings,
    OptionalAttr<Sdy_TensorShardingPerValue>:$out_shardings
  );
  let results = (outs Variadic<AnyType>);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    `<`$name`>` `` `(` $operands `)`
    (`in_shardings````=```custom<StrippedTensorShardingPerValueAttr>($in_shardings)^)?
    (`out_shardings````=```custom<StrippedTensorShardingPerValueAttr>($out_shardings)^)?
    custom<SingleBlockRegionNoBlockId>($body)
    attr-dict
    `:` functional-type($operands, results)
  }];
}

def Sdy_AllGatherOp : Sdy_Op<"all_gather",
    [SameOperandsAndResultType, InferTypeOpInterface,
     Sdy_CollectiveOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Performs an all-gather communication along axes";
  let description = [{
    Gathers chunks of a tensor along axes specified in `gathering_axes`.

    The `gathering_axes` is a list of lists of axes. The outer list is over the
    dimensions of the tensor. Each inner list specifies the axes along which a
    separate gather should be performed on the respective dimension. It will be
    applied to the sharding of the operand (`tensor`) to obtain the sharding of
    the result (`out_sharding`).

    Note that `out_sharding` is not used to determine the sharding of the
    result. Instead, the sharding of the result is determined by the sharding of
    the operand and the `gathering_axes`, and `out_sharding` must match this
    inferred sharding.

    Example:
    ```mlir
    %1 = stablehlo.tanh(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", "c"}, {}, {"d"}] # "}]" # [{>]>} : tensor<8x8x8xf32>
    %2 = sdy.all_gather [{"b", "c"}, {}, {"d"}] # "}]" # [{ %1 out_sharding=<@mesh, [{"a"}, {}, {}] # "}]" # [{> : tensor<8x8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - Elements in `gathering_axes` must satisfy the constraints listed in
      `AxisRefListAttr`.
    - Applying `gathering_axes` to the operand sharding gets `out_sharding`.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_ListOfAxisRefLists:$gathering_axes,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$gathering_axes $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

def Sdy_AllSliceOp : Sdy_Op<"all_slice",
    [SameOperandsAndResultType, InferTypeOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     DeclareOpInterfaceMethods<Sdy_CollectiveOpInterface,
         /*methodOverrides=*/["allowMissingInputSharding",
                              "allowDifferentMeshes"]>]> {
  let summary = "Performs a dynamic-slice operation along axes";
  let description = [{
    Slices chunks of a tensor along axes specified in `slicing_axes`. There is
    an algebraic duality between `sdy.all_slice` and `sdy.all_gather`.

    The `slicing_axes` is a list of lists of axes. The outer list is over the
    dimensions of the tensor. Each inner list specifies the axes along which a
    slice should be performed on the respective dimension. It will be applied to
    the sharding of the operand (`tensor`) to obtain the sharding of the result
    (`out_sharding`).

    Note that `out_sharding` is not used to determine the sharding of the
    result. Instead, the sharding of the result is determined by the sharding of
    the operand and the `slicing_axes`, and `out_sharding` must match this
    inferred sharding.

    Example:
    ```mlir
    %1 = stablehlo.tanh(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {}, {}] # "}]" # [{>]>} : tensor<8x8x8xf32>
    %2 = sdy.all_slice [{"b", "c"}, {}, {"d"}] # "}]" # [{ %1 out_sharding=<@mesh, [{"a", "b", "c"}, {}, {"d"}] # "}]" # [{> : tensor<8x8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - Elements in `slicing_axes` must satisfy the constraints listed in
      `AxisRefListAttr`.
    - Applying `slicing_axes` to the operand sharding gets `out_sharding`.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_ListOfAxisRefLists:$slicing_axes,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$slicing_axes $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

def Sdy_AllToAllOp : Sdy_Op<"all_to_all",
    [SameOperandsAndResultType, InferTypeOpInterface,
     Sdy_CollectiveOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Performs an all-to-all communication along axes";
  let description = [{
    For each (axes, src_dim, tgt_dim) tuple in the parameter list, this
    operation slices chunks of a tensor along dimension `tgt_dim` and axes
    specified in `axes`, scatters those chunks along the axes, and concatenates
    them along dimension `src_dim`.

    This operation is essentially a combination of an all-gather along `src_dim`
    and `axes`, followed by an all-slice along `tgt_dim` and `axes`, i.e., a
    suffix of the axes sharding dimension `src_dim` on the input tensor is
    appended to the axes sharding dimension `tgt_dim` on the output tensor.

    The all-to-all will be applied to the sharding of the operand (`tensor`) to
    obtain the sharding of the result (`out_sharding`).

    Note that `out_sharding` is not used to determine the sharding of the
    result. Instead, the sharding of the result is determined by the sharding of
    the operand, `src_dim`, `tgt_dim`, and `axes`, and `out_sharding` must match
    this inferred sharding.

    Example:
    ```mlir
    %1 = stablehlo.tanh(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b"}, {"c"}, {}, {}] # "}]" # [{>]>} : tensor<8x8x4x4xf32>
    %2 = sdy.all_to_all [{"b"}: 0->2, {"c"}: 1->3] %1 out_sharding=<@mesh, [{"a"}, {}, {"b"}, {"c"}] # "}]" # [{> : tensor<8x8x4x4xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - The parameter list must not be empty.
    - For each parameter in `params`:
      - Elements in `axes` must satisfy the constraints of `AxisRefAttr`.
      - `src_dim` and `tgt_dim` must be valid dimensions (non-negative and less
      than rank of tensor).
      - Any `src_dim` or `tgt_dim` must be unique across all parameters.
      - `src_dim` must be sorted in ascending order across all parameters.
    - Moving `axes` from `src_dim` to `tgt_dim` in the operand sharding gets
      `out_sharding`.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_AllToAllParamList:$params,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$params $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

// TODO(b/392797233): Support using `sdy.collective_permute` to change the
// device order between the mesh of the input and output of a reshard.

def Sdy_CollectivePermuteOp : Sdy_Op<"collective_permute",
    [SameOperandsAndResultType, InferTypeOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     DeclareOpInterfaceMethods<Sdy_CollectiveOpInterface,
         /*methodOverrides=*/["allowDifferentMeshes"]>]> {
  let summary = "Performs a collective-permute communication to replace axes";
  let description = [{
    Sends a chunk of the input tensor from each device to another to
    reorder/replace the axes that shard the tensor.

    A collective permute can transform the input sharding such that each
    dimension must be as sharded as it was before, i.e., it must be sharded
    along axes whose product of sizes matches that of the axes that previously
    sharded the tensor.

    This is useful for reordering axes in a single dimension or across different
    dimensions, and swapping sharded axes with replicated ones.

    In the below example, the sharded tensor size is `tensor<1x4x2xf32>`, and
    that is preserved by the collective permute.

    Example:
    ```mlir
    sdy.mesh @mesh = <["a"=2, "b"=2, "c"=4, "d"=2, "e"=2, "f"=2]>
    %1 = stablehlo.tanh(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "c"}, {"f"}, {"d", "e"}] # "}]" # [{>]>} : tensor<8x8x8xf32>
    %2 = sdy.collective_permute %1 out_sharding=<@mesh, [{"c":(1)2, "b", "f"}, {"a"}, {"e", "d"}] # "}]" # [{> : tensor<8x8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - If input and output sharding have different meshes, then those meshes must
      have exactly the same axes and different order of device ids.
    - For each dimension, the product of sharding axis sizes in `out_sharding`
      must match that of the corresponding operand dimension sharding.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

def Sdy_AllReduceOp: Sdy_Op<"all_reduce",
    [SameOperandsAndResultType, InferTypeOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     DeclareOpInterfaceMethods<Sdy_CollectiveOpInterface,
         /*methodOverrides=*/["allowMissingInputSharding"]>]> {
  let summary = "Performs an all-reduce communication along axes";
  let description = [{
    Reduces chunks of a tensor along axes specified in `reduction_axes` using
    `reduction_op` (`sum` by default, or `max` / `min`). The order of
    `reduction_axes` is not important for the result, but can affect the order
    of the corresponding replica groups.

    Example:
    ```mlir
    %1 = sdy.all_reduce {"a", "b"} %0 out_sharding=<@mesh, [{}, {}] # "}]" # [{> : tensor<8x8xf32>
    %2 = sdy.all_reduce max {"a"} %0 out_sharding=<@mesh, [{}, {}] # "}]" # [{> : tensor<8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - `reduction_axes` must satisfy the constraints listed in `AxisRefListAttr`.
    - `reduction_axes` must be sorted w.r.t. the mesh.
    - The operand sharding and `out_sharding` must have equivalent dimension
      shardings.
    - `reduction_axes` must not overlap with the operand dimension sharding and
      replicated axes (it can overlap with unreduced axes).
    - `reduction_axes` must not overlap with the unreduced axes of
      `out_sharding`. In other words, `out_sharding` must be replicated along
      `reduction_axes` (implicitly or explicitly).
    - `out_sharding` cannot introduce new unreduced axes, any unreduced axes
      removed between the operand and `out_sharding` must match `reduction_op`,
      and any kept unreduced axes must preserve their reduction op.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_AxisRefList:$reduction_axes,
    DefaultValuedAttr<Sdy_ReductionOp, "::mlir::sdy::ReductionOp::SUM">:$reduction_op,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "($reduction_op^)? $reduction_axes $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

def Sdy_ReduceScatterOp: Sdy_Op<"reduce_scatter",
    [SameOperandsAndResultType, InferTypeOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>,
     DeclareOpInterfaceMethods<Sdy_CollectiveOpInterface,
        /*methodOverrides=*/["allowMissingInputSharding"]>]> {
  let summary = "Performs a reduce-scatter communication along axes";
  let description = [{
    Reduces chunks of a tensor along axes specified in `reduce_scatter_axes`
    using `reduction_op` (`sum` by default, or `max` / `min`), and then scatters
    the result along the same axes. This operation is essentially a combination
    of an `sdy.all_reduce` followed by an `sdy.all_slice` along the same
    `reduce_scatter_axes`.

    Example:
    ```mlir
    %1 = sdy.reduce_scatter [{"a"}, {}] # "}]" # [{ %0 out_sharding=<@mesh, [{"a"}, {}] # "}]" # [{> : tensor<8x8xf32>
    %2 = sdy.reduce_scatter max [{"a"}, {}] # "}]" # [{ %0 out_sharding=<@mesh, [{"a"}, {}] # "}]" # [{> : tensor<8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - Elements in `reduce_scatter_axes` must satisfy the constraints listed in
      `AxisRefListAttr`.
    - Applying `reduce_scatter_axes` to the operand sharding gets
      `out_sharding` (including consistent unreduced axes and `reduction_op`
      transitions).
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_ListOfAxisRefLists:$reduce_scatter_axes,
    DefaultValuedAttr<Sdy_ReductionOp, "::mlir::sdy::ReductionOp::SUM">:$reduction_op,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "($reduction_op^)? $reduce_scatter_axes $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
  let hasCanonicalizer = 1;
}

def Sdy_ShardedToUnreducedOp : Sdy_Op<"sharded_to_unreduced",
    [SameOperandsAndResultType, InferTypeOpInterface,
     Sdy_CollectiveOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Move some sharded axes of the operand to unreduced axes of the result.";
  let description = [{
    The `axes` should be used to shard the operand. This operation makes them
    unreduced in the result. We have the following relationship:

    all-gather(x, axes) = all-reduce(sharded-to-unreduced(x, axes), axes), where
    all-gather, sharded-to-unreduced, all-reduce are applied on the same axes.

    Example:
    ```mlir
    %1 = stablehlo.tanh(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", "c"}, {}, {"d"}] # "}]" # [{, unreduced={"e"}>]>} : tensor<8x8x8xf32>
    %2 = sdy.sharded_to_unreduced [{"b", "c"}, {}, {"d"}] # "}]" # [{ %1 out_sharding=<@mesh, [{"a"}, {}, {}] # "}]" # [{, unreduced={"b", "c", "d", "e"}> : tensor<8x8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - Elements in `axes` must satisfy the constraints listed in `AxisRefListAttr`.
    - Applying `axes` to the operand sharding gets `out_sharding`.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_ListOfAxisRefLists:$axes,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$axes $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
}

def Sdy_ReplicatedToUnreducedOp : Sdy_Op<"replicated_to_unreduced",
    [SameOperandsAndResultType, InferTypeOpInterface,
     Sdy_CollectiveOpInterface,
     DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Move implicitly or explicitly replicated axes to unreduced axes.";
  let description = [{
    The `axes` should be implicitly or explicitly replicated in the operand.
    This operation makes them unreduced in the result. We have the following
    relationship:

    all-reduce(replicated-to-unreduced(x, axes), axes) = x

    Example:
    ```mlir
    %1 = stablehlo.tanh(%0) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b"}, {}, {}] # "}]" # [{, replicated={"c", "d"}, unreduced={"e"}>]>} : tensor<8x8x8xf32>
    %2 = sdy.replicated_to_unreduced {"a", "c", "f"} %1 out_sharding=<@mesh, [{"b"}, {}, {}] # "}]" # [{, replicated={"d"}, unreduced={"a", "c", "e", "f"}> : tensor<8x8x8xf32>
    ```

    **Constraints:**
    - Must satisfy the constraints listed in `CollectiveOpInterface`.
    - `axes` must satisfy the constraints listed in `AxisRefListAttr`.
    - `axes` must be sorted w.r.t. the mesh.
    - `axes` are not empty.
    - The input and output sharding must have the same dimension shardings.
    - `axes` must be implicitly or explicitly replicated in the operand sharding.
    - inUnreducedAxes + axes = outUnreducedAxes.
  }];

  let arguments = (ins
    AnyShaped:$tensor,
    Sdy_AxisRefList:$axes,
    Sdy_TensorSharding:$out_sharding
  );
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$axes $tensor `out_sharding````=```$out_sharding attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// FuncDataFlowEdgeOp
//===----------------------------------------------------------------------===//
def Sdy_FuncDataFlowEdgeOp : Sdy_Op<"func_data_flow_edge", [SameOperandsAndResultType,
   DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "func input/output data flow edge op.";

  let description = [{
    A data flow edge op for func arguments or call results.

    When its operand is a `BlockArgument`, it is a bridge from the caller
    `func.call` argument to the users of the func argument (one edge per
    static-shaped non-main func argument). When its operand is an `OpResult`, it
    is a bridge from the called `func.func` return value to the users of the
    call result (one edge per static-shaped call result).
  }];

  let arguments = (ins AnyShaped:$operand);
  let results = (outs AnyShaped:$result);
  let assemblyFormat = "$operand attr-dict `:` type($result)";
}

#endif  // SDY_OPS
