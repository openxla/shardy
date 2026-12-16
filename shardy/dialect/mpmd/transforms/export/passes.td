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

include "mlir/Pass/PassBase.td"

def LowerToFragmentCallsPass : Pass<"mpmd-lower-to-fragment-calls", "ModuleOp"> {
  let summary = "Lowers MPMD fragments to fragment calls and functions.";
  let description = [{
    Replaces all `mpmd.fragment` ops with `mpmd.fragment_call` ops and outlines
    their bodies into callee `func.func` definitions.

    Fragments are deduplicated into groups that share the same mesh name,
    `arg_attrs`, `res_attrs`, and equivalent body. Each group lowers to one
    callee function named `p<group_id>_<call_sites_summary>.<module_name>`
    (with any leading `jit_` stripped from `<module_name>` and the prefix
    truncated to 200 characters).

    The lowered function copies `arg_attrs`, `res_attrs`, and the maximum
    `reserved_hbm_bytes` across the group, attaches `sdy.sharding` attributes
    derived from the `MeshTensorType` operands and results, and rewrites nested
    `sdy.manual_computation` shardings to reference the fragment mesh.
  }];
  let dependentDialects = ["mlir::mpmd::MpmdDialect", "mlir::sdy::SdyDialect"];

  let options = [
    Option<"verboseLogging", "verbose-logging", "bool", /*default=*/"false",
           "Whether to enable verbose logging">,
  ];
}

def MarkAliasingAndDonationPass :
        PassBase<"mpmd-mark-aliasing-and-donation", "DistributedFunctionPass"> {
  let summary = "Marks each fragment with aliasing or donation information.";
  let description = [{
    Sets an `arg_attrs` attribute to Fragment ops when any of their inputs
    can be aliased with an output or donated. Each input that can be aliased
    will have a `tf.aliasing_output` attribute. Otherwise, a
    `jax.buffer_donor = true` attribute. For example, `{arg_attrs =
    [{tf.aliasing_output = 0 : i32}, {jax.buffer_donor = true}, {}] # "}]" # [{}` shows
    the first input can be aliased with output 0, the second input can be
    donated so that XLA will find an aliased output, and the third input can't
    be aliased or donated.
  }];
}

def MarkFragmentReservedMemoryPass :
        PassBase<"mpmd-mark-fragment-reserved-memory", "DistributedFunctionPass"> {
  let summary = "Mark each fragment with the amount of memory that needs to be "
                "reserved for compilation.";
  let description = [{
    Assigns a `reserved_hbm_bytes` attribute to each fragment which will tell
    XLA how many bytes to keep around while compiling each fragment. By keeping
    track of live tensors on a mesh, XLA will know of actual minimum memory
    usage at the time of execution, and we can prevent it from applying
    optimizations in the executable that would increase memory usage beyond the
    device capacity.
    NOTE: this pass assumes that fragments are executed in program order.
  }];
}

def MarkInputOutputWithLayoutsPass :
        PassBase<"mpmd-mark-input-output-with-layouts", "DistributedFunctionPass"> {
  let summary = "Propagates layouts from func args/results to fragment "
                "args/results.";
  let description = [{
    Propagates `mhlo.layout_mode` attributes from program inputs to fragments
    that are consumers of program input, and propagates `mhlo.layout_mode`
    attributes from program outputs to fragments that are output producers.
    If a program argument is returned then `mhlo.layout_mode` is propagated
    to/from program results. Inputs, outputs and fragment arguments/results
    that are connected with a transfer op are overwritten with the DEFAULT
    layout if the destination device platform is "cpu".

    If a program argument is set to AUTO layout and is used in multiple
    fragments, then we set it to be the DEFAULT layout to set up consistent
    layout across fragments.

    If program output, and also is a fragment result, is set to AUTO layout
    and used in other fragments as an input, we also set it to be the DEFAULT
    layout to set up consistent layout across fragments.
  }];
}

// TODO: b/374994155 - Consider using memory-kind field of mesh types instead.
def MarkOffloadedInputOutputPass :
        PassBase<"mpmd-mark-offloaded-input-output", "DistributedFunctionPass"> {
  let summary = "Marks offloaded input and output values so the compiler knows "
                "they are in host memory.";
  let description = [{
    Marks fragment args and results with attributes to identify which values
    live in host memory, so that this information can be used by XLA. Also marks
    the entrypoint func args and results so that the runtime can use this
    information.
  }];
}

def DelayInferredFragmentsPass :
        PassBase<"mpmd-delay-inferred-fragments", "DistributedFunctionPass"> {
  let summary = "Delays inferred fragments to be executed as late as possible.";
  let description = [{
     Moves inferred fragments on entry-point functions to be executed as late
     as possible, i.e., right before their first consumer.
  }];
}

def DelayTransfersFromCpuPass :
        PassBase<"mpmd-delay-transfers-from-cpu", "DistributedFunctionPass"> {
  let summary = "Delays transfers from CPU to be executed as late as possible.";
  let description = [{
    Moves CPU-to-device and `pinned_host`-to-device transfer ops on entry-point
    functions right before their first consumer. This postpones allocating
    device memory for the transferred buffers, which can reduce peak HBM usage.
  }];
}

def ValidateNoReshardsPass :
        PassBase<"mpmd-validate-no-reshards", "DistributedFunctionPass"> {
  let summary = "Validates that no reshard-only fragments exist.";
  let description = [{
    Runs after `-mpmd-lower-to-fragment-calls` and inspects `mpmd.fragment_call`
    ops for reshard-only fragments: a fragment call whose callee `func.func`
    contains only a `func.return` returning block arguments. These fragments
    usually indicate an unexpected reshard.

    By default, this pass emits a warning for each inferred reshard-only
    fragment call. If `fail-on-reshard-only-fragments` is set, or if the
    reshard-only fragment call has a non-empty `origin` (user-defined), it emits
    an error and fails.
  }];

  let options = [
    Option<"failOnReshardOnlyFragments", "fail-on-reshard-only-fragments",
           "bool", /*default=*/"false",
           "Whether to emit an error (and fail) instead of a warning.">,
  ];
}

def ValidateNoBackwardDepsPass :
        PassBase<"mpmd-validate-no-backward-deps", "DistributedFunctionPass"> {
  let summary = "Validates no backward dependencies exist in forward-only programs.";
  let description = [{
    Checks that every data dependency between fragment calls goes from an
    earlier mesh to a later mesh according to numeric-suffix-first mesh name
    ordering (for example, `"mesh2"` comes before `"mesh10"`, falling back to
    lexicographic order when numeric suffixes are absent). A backward dependency
    creates pipeline bubbles.

    By default, this pass emits a warning for each backward dependency. If
    `fail-on-backward-deps` is set, it emits an error and fails.

    This pass expects forward-only programs (where all fragments have a
    transpose count of 0). Programs containing backward fragments (transpose
    count != 0) are skipped when `fail-on-backward-deps` is false, and emit an
    error and fail when `fail-on-backward-deps` is true.
  }];
  let options = [
    Option<"failOnBackwardDeps", "fail-on-backward-deps", "bool",
           /*default=*/"false",
           "Whether to emit an error (and fail) instead of a warning.">
  ];
}

def SinkCreateTokenIntoFragmentsPass :
    Pass<"mpmd-sink-create-token-into-fragments", "func::FuncOp"> {
  let summary = "Sinks stablehlo.create_token ops into fragment bodies.";
  let description = [{
    The MPMD dialect doesn't support cross-fragment token passing yet. So
    instead, this pass duplicates the tokens and sinks them into each fragment,
    severing the token-mediated sequencing between fragments.

    After this pass, no token ever crosses a fragment boundary.
  }];
  let dependentDialects = [
    "mlir::mpmd::MpmdDialect",
    "mlir::stablehlo::StablehloDialect",
  ];
}

def ValidateNoInferredFragmentsPass :
        PassBase<"mpmd-validate-no-inferred-fragments", "DistributedFunctionPass"> {
  let summary = "Validates that no inferred fragments exist.";
  let description = [{
    Checks that all inferred fragments (identified via `mpmd.inferred_by`) have
    been merged.

    By default (`fail-on-inferred-fragments=true`), this pass emits an error if
    any inferred fragment remains, except for a small set of compiler-inferred
    origins (`uniquify`, `infer_mesh_wrap_meshless_ops`, `extract_reshards`,
    `infer_mesh_wrap_resultless_ops`, `infer_mesh_convert_reduce_ops`, and
    `introduce_transfers`) that currently emit warnings only. If
    `fail-on-inferred-fragments` is set to false, all remaining inferred
    fragments emit warnings instead.
  }];
  let options = [
    Option<"failOnInferredFragments", "fail-on-inferred-fragments", "bool",
           /*default=*/"true",
           "Whether to emit an error (and fail) instead of a warning.">
  ];
}

def ValidateNoParamTransfersPass :
        PassBase<"mpmd-validate-no-param-transfers", "DistributedFunctionPass"> {
  let summary = "Validates that no parameter tensors are transferred across meshes.";
  let description = [{
    Checks that `TransferOp`s do not transfer tensors whose JAX location info
    contains a configurable substring (default: `"params['transformer"`). Such
    transfers typically indicate that model parameters are being erroneously
    moved across meshes.

    By default, this pass emits a warning. Set
    `fail-on-param-transfers=true` to emit an error and fail instead.
  }];
  let options = [
    Option<"failOnParamTransfers", "fail-on-param-transfers", "bool",
           /*default=*/"false",
           "Whether to emit an error (and fail) instead of a warning (default: false).">,
    Option<"paramPattern", "param-pattern", "std::string",
           /*default=*/"\"params['transformer\"",
           "Substring pattern to match against the location info of "
           "transferred tensors.">,
  ];
}

def ValidateSingleMeshConstArgsPass :
        PassBase<"mpmd-validate-single-mesh-const-args", "DistributedFunctionPass"> {
  let summary = "Validates that closed-over constant arguments are not transferred across meshes.";
  let description = [{
    Checks that entry-point function arguments marked with `{jax.const = true}`
    have no inter-mesh `mpmd.transfer` users (and emits a warning if an
    entry-point constant argument is unused). Closed-over constants cannot be
    shared across multiple meshes in MPMD.
  }];
}
