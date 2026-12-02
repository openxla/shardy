// RUN: sdy_opt %s -split-input-file -sdy-add-data-flow-edges -sdy-apply-sharding-constraints=debug-sharding-origins=true -sdy-aggressive-propagate=debug-sharding-origins=true -sdy-sink-data-flow-edges="sink-debug-sharding-origins=true" | FileCheck %s

sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: input_output_source_sharding
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"c", ?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self", c = "input: 1"}}
// CHECK-SAME:    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"c", ?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "input: 0", c = "self"}}
// CHECK-SAME:    %arg2: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c", ?}, {"b", ?}]>,
// CHECK-SAME:                             sdy.sharding_origins = {b = "output: 0", c = "input: 1"}}
// CHECK-SAME:    -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                          sdy.sharding_origins = {a = "input: 0", b = "self"}}) {
func.func @input_output_source_sharding(
  %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>},
  %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"c", ?}]>},
  %arg2: tensor<8x16xf32>
  ) -> (tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>}) {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"c", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0", c = "input: 1"}]}
  // CHECK-NEXT: %[[DOT:.*]] = stablehlo.dot_general %[[ADD]], %arg2, contracting_dims = [1] x [0] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0", b = "output: 0"}]}
  // CHECK-NEXT: return %[[DOT]]
  %0 = stablehlo.add %arg0, %arg1 : tensor<8x8xf32>
  %1 = stablehlo.dot_general %0, %arg2, contracting_dims = [1] x [0] :
    (tensor<8x8xf32>, tensor<8x16xf32>) -> tensor<8x16xf32>
  return %1 : tensor<8x16xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: partial_axes_match
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self", b = "self"}},
// CHECK-SAME:    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "input: 0", b = "self"}}
// CHECK-SAME:  ) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "input: 0", b = "input: 0"}}) {
func.func @partial_axes_match(
  %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>},
  %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>}
  ) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0", b = "input: 0"}]}
  // CHECK-NEXT: return %[[ADD]]
  %0 = stablehlo.add %arg0, %arg1 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: larger_prefix_match
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self"}},
// CHECK-SAME:    %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self", b = "self"}}
// CHECK-SAME:  ) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "input: 1", b = "input: 1"}}) {
func.func @larger_prefix_match(
  %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>},
  %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>}
  ) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 1", b = "input: 1"}]}
  // CHECK-NEXT: return %[[ADD]]
  %0 = stablehlo.add %arg0, %arg1 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// TODO(b/379627411): This should say the output sharding on axis `a` came from
// self.
// CHECK-LABEL: direct_returned_arg_new_axis_input
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self", b = "self"}}
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "input: 0", b = "input: 0"}}) {
func.func @direct_returned_arg_new_axis_input(
  %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>})
  -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>}) {
  return %arg0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// TODO(b/379627411): This should say the output sharding on axis `a` came from
// self.
// CHECK-LABEL: direct_returned_arg_new_axis_output
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self", b = "output: 0"}}
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "input: 0", b = "self"}}) {
func.func @direct_returned_arg_new_axis_output(
  %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>})
  -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>}) {
  return %arg0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: single_sharding_constraint
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "constraint_0"}}
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "constraint_0"}}) {
func.func @single_sharding_constraint(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[SC:.*]] = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {?}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %[[SC]], %[[SC]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "constraint_0"}]}
  // CHECK-NEXT: return %[[ADD]]
  %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {?}]> : tensor<8x8xf32>
  %1 = stablehlo.add %0, %0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: multiple_axes
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "self", b = "self"}}
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "self", b = "input: 0"}}) {
func.func @multiple_axes(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>}) {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "output: 0", b = "input: 0"}]}
  // CHECK-NEXT: return %[[ADD]]
  %0 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// TODO(b/381870366): pick something smarter for merging sub axis. Below we are
// saving intermediate shardings for the output, when it starts with c:(1)2 and
// then c:(1)4, but this may not be the best way to do it.
// CHECK-LABEL: sub_axis_update
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"c":(1)4, ?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {"c:(1)4" = "self"}}
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"c":(1)4, ?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {"c:(1)2" = "self", "c:(1)4" = "input: 0"}}) {
func.func @sub_axis_update(%arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"c":(1)4, ?}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"c":(1)2, ?}]>}) {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"c":(1)4, ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{"c:(1)2" = "output: 0", "c:(1)4" = "input: 0"}]}
  %1 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: two_sharding_constraint
// CHECK-SAME:    {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:     sdy.sharding_origins = {a = "constraint_0", b = "constraint_1"}})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "constraint_0", b = "constraint_1"}}) {
func.func @two_sharding_constraint(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[SC_1:.*]] = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {"b", ?}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self", b = "constraint_1"}} : tensor<8x8xf32>
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %[[SC_1]], %[[SC_1]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "constraint_0", b = "constraint_1"}]}
  // CHECK-NEXT: %[[SC_2:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{"a", ?}, {"b"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_1",
  // CHECK-SAME:   sdy.sharding_origins = {a = "constraint_0", b = "self"}}
  // CHECK-NEXT: return %[[SC_2]]
  %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {?}]> : tensor<8x8xf32>
  %1 = stablehlo.add %0, %0 : tensor<8x8xf32>
  %2 = sdy.sharding_constraint %1 <@mesh, [{?}, {"b"}]> : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: manual_computation_no_manual_axes
// CHECK-SAME:    %arg0: tensor<32x32x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}, {?}]>,
// CHECK-SAME:                                 sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_output: 0"}})
// CHECK-SAME:    -> (tensor<32x32x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}, {?}]>,
// CHECK-SAME:                              sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_output: 0"}}) {
func.func @manual_computation_no_manual_axes(%arg0: tensor<32x32x32xf32>) -> tensor<32x32x32xf32> {
  // CHECK-NEXT: %[[SUB:.*]] = stablehlo.subtract %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]>,
  // CHECK-SAME:                                                sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_output: 0"}]}
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[SUB]])
  // CHECK-SAME:   in_shardings=[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]
  // CHECK-SAME:   out_shardings=[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]
  // CHECK-SAME:   manual_axes={} (%arg1: tensor<32x32x32xf32>) {
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg1 {
  // CHECK-SAME:     sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]>,
  // CHECK-SAME:     sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_output: 0"}]}
  // CHECK-NEXT:   sdy.return %[[ADD]]
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "self", b = "mc_0_output: 0"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "mc_0_input: 0", b = "self"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<32x32x32xf32>) -> tensor<32x32x32xf32>
  // CHECK-NEXT: %[[SUB_2:.*]] = stablehlo.subtract %[[MC]], %[[MC]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_output: 0"}]}
  // CHECK-NEXT: return %[[SUB_2]]
  %0 = stablehlo.subtract %arg0, %arg0 : tensor<32x32x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{"a", ?}, {?}, {?}]>] out_shardings=[<@mesh, [{?}, {"b", ?}, {?}]>] manual_axes={} (%arg1: tensor<32x32x32xf32>) {
    %3 = stablehlo.add %arg1, %arg1 : tensor<32x32x32xf32>
    sdy.return %3 : tensor<32x32x32xf32>
  } : (tensor<32x32x32xf32>) -> tensor<32x32x32xf32>
  %2 = stablehlo.subtract %1, %1 : tensor<32x32x32xf32>
  return %2: tensor<32x32x32xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: manual_computation_manual_axes
// CHECK-SAME:    %arg0: tensor<32x32x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}, {?}]>,
// CHECK-SAME:                                 sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_input: 0"}}
// CHECK-SAME:    -> (tensor<32x32x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}, {?}]>,
// CHECK-SAME:                              sdy.sharding_origins = {a = "mc_0_output: 0", b = "mc_0_input: 0"}}) {
func.func @manual_computation_manual_axes(%arg0: tensor<32x32x32xf32>) -> tensor<32x32x32xf32> {
  // CHECK-NEXT: %[[SUB:.*]] = stablehlo.subtract %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]>,
  // CHECK-SAME:                                                sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_input: 0"}]}
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[SUB]])
  // CHECK-SAME:   in_shardings=[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]
  // CHECK-SAME:   out_shardings=[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]
  // CHECK-SAME:   manual_axes={"a"} (%arg1: tensor<16x32x32xf32>) {
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg1 {
  // CHECK-SAME:     sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"b", ?}, {?}]>]>,
  // CHECK-SAME:     sdy.sharding_origins = [{b = "mc_0_input: 0"}]}
  // CHECK-NEXT:   sdy.return %[[ADD]]
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "self", b = "self"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "self", b = "mc_0_input: 0"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<32x32x32xf32>) -> tensor<32x32x32xf32>
  // CHECK-NEXT: %[[SUB_2:.*]] = stablehlo.subtract %[[MC]], %[[MC]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "mc_0_output: 0", b = "mc_0_input: 0"}]}
  // CHECK-NEXT: return %[[SUB_2]]
  %0 = stablehlo.subtract %arg0, %arg0 : tensor<32x32x32xf32>
  %1 = sdy.manual_computation(%0) in_shardings=[<@mesh, [{"a", ?}, {"b", ?}, {?}]>] out_shardings=[<@mesh, [{"a", ?}, {?}, {?}]>] manual_axes={"a"} (%arg1: tensor<16x32x32xf32>) {
    %3 = stablehlo.add %arg1, %arg1 : tensor<16x32x32xf32>
    sdy.return %3 : tensor<16x32x32xf32>
  } : (tensor<32x32x32xf32>) -> tensor<32x32x32xf32>
  %2 = stablehlo.subtract %1, %1 : tensor<32x32x32xf32>
  return %2: tensor<32x32x32xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: manual_computation_multiple_results
// CHECK-SAME:    %arg0: tensor<32x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b", ?}, {"a", ?}]>,
// CHECK-SAME:                              sdy.sharding_origins = {a = "mc_0_output: 1", b = "mc_0_input: 0"}})
// CHECK-SAME:    -> (tensor<16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"a", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "mc_0_output: 1"}},
// CHECK-SAME:        tensor<32x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b", ?}, {"a", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "mc_0_output: 1", b = "mc_0_output: 1"}}) {
func.func @manual_computation_multiple_results(%arg0: tensor<32x32xf32>) -> (tensor<16x32xf32>, tensor<32x32xf32>) {
  // CHECK-NEXT: %[[MC:.*]]:2 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"b", ?}, {"a", ?}]>] out_shardings=[<@mesh, [{?}, {"a", ?}], replicated={"b"}>, <@mesh, [{"b", ?}, {"a", ?}]>] manual_axes={"b"} (%arg1: tensor<16x32xf32>) {
  // CHECK-NEXT:   %[[ADD:.*]] = stablehlo.add %arg1, %arg1 {
  // CHECK-SAME:     sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"a", ?}]>]>,
  // CHECK-SAME:     sdy.sharding_origins = [{a = "mc_0_output: 1"}]} : tensor<16x32xf32>
  // CHECK-NEXT:   sdy.return %[[ADD]], %[[ADD]] : tensor<16x32xf32>, tensor<16x32xf32>
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "mc_0_output: 1", b = "self"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "mc_0_output: 1"}, {a = "self", b = "self"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<32x32xf32>) -> (tensor<16x32xf32>, tensor<32x32xf32>)
  // CHECK-NEXT: return %[[MC]]#0, %[[MC]]#1 : tensor<16x32xf32>, tensor<32x32xf32>
  %0:2 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"b", ?}, {?}]>] out_shardings=[<@mesh, [{?}, {?}], replicated={"b"}>, <@mesh, [{"b", ?}, {"a", ?}]>] manual_axes={"b"} (%arg1: tensor<16x32xf32>) {
    %1 = stablehlo.add %arg1, %arg1 : tensor<16x32xf32>
    sdy.return %1, %1 : tensor<16x32xf32>, tensor<16x32xf32>
  } : (tensor<32x32xf32>) -> (tensor<16x32xf32>, tensor<32x32xf32>)
  return %0#0, %0#1 : tensor<16x32xf32>, tensor<32x32xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>


// Show that when an axis came from multiple sources, we just use the first we
// see left to right, from operands to results.
// CHECK-LABEL: tie_across_operands_results
// CHECK-SAME:    %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>,
// CHECK-SAME:                          sdy.sharding_origins = {a = "self"}},
// CHECK-SAME:    %arg1: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>,
// CHECK-SAME:                          sdy.sharding_origins = {a = "self"}}
// CHECK-SAME:    -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}]>,
// CHECK-SAME:                       sdy.sharding_origins = {a = "constraint_0"}}) {
func.func @tie_across_operands_results(
  %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>},
  %arg1: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}
  ) -> (tensor<8xf32>) {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "constraint_0"}]} : tensor<8xf32>
  // CHECK-NEXT: %[[SC:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{"a"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}}
  // CHECK-NEXT: return %[[SC]]
  %0 = stablehlo.add %arg0, %arg1 : tensor<8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{"a"}]> : tensor<8xf32>
  return %1 :tensor<8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: push_sharding_constraints_to_func_results
// CHECK-SAME:   %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "constraint_0"}},
// CHECK-SAME:   %arg1: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "constraint_1"}})
// CHECK-SAME:   -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}]>,
// CHECK-SAME:                      sdy.sharding_origins = {a = "constraint_0"}},
// CHECK-SAME:       tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}]>,
// CHECK-SAME:                      sdy.sharding_origins = {a = "constraint_1"}}) {
func.func @push_sharding_constraints_to_func_results(
  %arg0: tensor<8xf32>, %arg1: tensor<8xf32>
  ) -> (tensor<8xf32>, tensor<8xf32>) {
  // CHECK-NEXT: %[[SC_1:.*]] = sdy.sharding_constraint %arg0 <@mesh, [{"a"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}}
  // CHECK-NEXT: %[[SC_2:.*]] = sdy.sharding_constraint %arg1 <@mesh, [{"a"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_1",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}}
  // CHECK-NEXT: return %[[SC_1]], %[[SC_2]] : tensor<8xf32>, tensor<8xf32>
  %1 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}]> : tensor<8xf32>
  %2 = sdy.sharding_constraint %arg1 <@mesh, [{"a"}]> : tensor<8xf32>
  return %1, %2 : tensor<8xf32>, tensor<8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: real_conflict_across_factors_diff_tensors_size
func.func @real_conflict_across_factors_diff_tensors_size(
    %arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b"}, {?}]>},
    %arg1: tensor<4x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"a", "c"}]>})
    -> tensor<8x16xf32> {
  // CHECK-NEXT: stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"a", "c", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 1", c = "input: 1"}]} : (tensor<8x4xf32>, tensor<4x16xf32>) -> tensor<8x16xf32>
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
    (tensor<8x4xf32>, tensor<4x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: while_loop_with_multiple_results
// CHECK-SAME:      %arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                              sdy.sharding_origins = {a = "self"}},
// CHECK-SAME:      %arg1: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                              sdy.sharding_origins = {b = "output: 1"}})
// CHECK-SAME:      -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "input: 0"}},
// CHECK-SAME           tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {b = "self"}}) {
func.func @while_loop_with_multiple_results(
    %arg0: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>},
    %arg1: tensor<8x4xf32>)
    -> (tensor<8x4xf32>, tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>}) {
  // CHECK-NEXT: %[[C:.*]] = stablehlo.constant dense<0> : tensor<i32>
  // CHECK-NEXT: %[[C_0:.*]] = stablehlo.constant dense<1> : tensor<i32>
  // CHECK-NEXT: %[[C_1:.*]] = stablehlo.constant dense<32> : tensor<i32>
  // CHECK-NEXT: %[[WHILE:.*]]:3 = stablehlo.while(%iterArg = %arg0, %iterArg_2 = %arg1, %iterArg_3 = %c)
  // CHECK-SAME:     : tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32> attributes {
  // CHECK-SAME:     sdy.result_sharding_origins = [{a = "input: 0"}, {b = "output: 1"}, {}],
  // CHECK-SAME:     sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>, <@mesh, [{?}, {"b", ?}]>, <@mesh, []>]>}
  // CHECK-NEXT: cond {
  // CHECK-NEXT:   %1 = stablehlo.compare  LT, %iterArg_3, %c_1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
  // CHECK-NEXT:   stablehlo.return %1 : tensor<i1>
  // CHECK-NEXT: } do {
  // CHECK-NEXT:   %1 = stablehlo.add %iterArg_3, %c_0 : tensor<i32>
  // CHECK-NEXT:   %2 = stablehlo.add %iterArg, %iterArg {
  // CHECK-SAME:       sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:       sdy.sharding_origins = [{a = "input: 0"}]} : tensor<8x4xf32>
  // CHECK-NEXT:   %3 = stablehlo.add %iterArg_2, %iterArg_2 {
  // CHECK-SAME:       sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"b", ?}]>]>,
  // CHECK-SAME:       sdy.sharding_origins = [{b = "output: 1"}]} : tensor<8x4xf32>
  // CHECK-NEXT:   stablehlo.return %2, %3, %1 : tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>
  // CHECK-NEXT: }
  // CHECK-NEXT: return %[[WHILE]]#0, %[[WHILE]]#1 : tensor<8x4xf32>, tensor<8x4xf32>
  %c = stablehlo.constant dense<0> : tensor<i32>
  %c_0 = stablehlo.constant dense<1> : tensor<i32>
  %c_1 = stablehlo.constant dense<32> : tensor<i32>
  %0:3 = stablehlo.while(%iterArg = %arg0, %iterArg_2 = %arg1, %iterArg_3 = %c) : tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>
    cond {
    %1 = stablehlo.compare  LT, %iterArg_3, %c_1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %1 : tensor<i1>
  } do {
    %1 = stablehlo.add %iterArg_3, %c_0 : tensor<i32>
    %2 = stablehlo.add %iterArg, %iterArg : tensor<8x4xf32>
    %3 = stablehlo.add %iterArg_2, %iterArg_2 : tensor<8x4xf32>
    stablehlo.return %2, %3, %1 : tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>
  }
  return %0#0, %0#1 : tensor<8x4xf32>, tensor<8x4xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: sub_axes_splitting_reshape
// CHECK-SAME:    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {c = "self"}}
// CHECK-SAME:  ) -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)4, ?}, {"c":(4)2, ?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {"c:(1)4" = "input: 0", "c:(4)2" = "input: 0"}}) {
func.func @sub_axes_splitting_reshape(
  %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c", ?}]>})
  -> tensor<4x4xf32> {
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"c":(1)4, ?}, {"c":(4)2, ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{"c:(1)4" = "input: 0", "c:(4)2" = "input: 0"}]
  // CHECK-SAME: } : (tensor<16xf32>) -> tensor<4x4xf32>
  // CHECK-NEXT: return %[[RESHAPE]]
  %0 = stablehlo.reshape %arg0 : (tensor<16xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: sub_axes_merging_reshape
// CHECK-SAME:    %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)4, ?}, {"c":(4)2, ?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {"c:(1)4" = "self", "c:(4)2" = "self"}}
// CHECK-SAME:  ) -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c", ?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {c = "input: 0"}}) {
func.func @sub_axes_merging_reshape(
  %arg0: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)4, ?}, {"c":(4)2, ?}]>})
  -> tensor<16xf32> {
  // CHECK-NEXT: stablehlo.reshape %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"c", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{c = "input: 0"}]
  // CHECK-SAME: } : (tensor<4x4xf32>) -> tensor<16xf32>
  %0 = stablehlo.reshape %arg0 : (tensor<4x4xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// Here the func result axis `"c":(1)4` gets pushed onto the add first, and then
// the func arg `"c":(1)4` which ends up getting merged.
//
// CHECK-LABEL: sub_axes_merge_after_propagation_step
// CHECK-SAME:    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)4, ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {"c:(1)4" = "self"}}
// CHECK-SAME:  ) -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)4, ?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {"c:(1)2" = "self", "c:(1)4" = "input: 0"}}) {
func.func @sub_axes_merge_after_propagation_step(
  %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)4, ?}]>})
  -> (tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"c":(1)2, ?}]>}) {
  // CHECK-NEXT: stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"c":(1)4, ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{"c:(1)2" = "output: 0", "c:(1)4" = "input: 0"}]} : tensor<16xf32>
  %0 = stablehlo.add %arg0, %arg0 : tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: already_split_sub_axis_result_reshape
// CHECK-SAME:    %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "c", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "self", c = "self"}}
// CHECK-SAME:  ) -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "c":(1)2, ?}, {"c":(2)4, ?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "input: 0",
// CHECK-SAME:                                                 "c:(1)2" = "input: 0",
// CHECK-SAME:                                                 "c:(2)2" = "self",
// CHECK-SAME:                                                 "c:(2)4" = "input: 0"}})
func.func @already_split_sub_axis_result_reshape(
  %arg0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "c", ?}]>})
  -> (tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"c":(2)2, ?}]>}) {
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "c":(1)2, ?}, {"c":(2)4, ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "input: 0", "c:(1)2" = "input: 0",
  // CHECK-SAME:                            "c:(2)2" = "output: 0", "c:(2)4" = "input: 0"}]
  // CHECK-SAME: } : (tensor<16xf32>) -> tensor<4x4xf32>
  %0 = stablehlo.reshape %arg0 : (tensor<16xf32>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: apply_sharding_constraints_on_operands
// CHECK-SAME:   %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {b = "constraint_0"}})
// CHECK-SAME:   -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {b = "constraint_0"}}) {
func.func @apply_sharding_constraints_on_operands(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[SC:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}, {"b"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  // CHECK-NEXT: return %[[SC]]
  %0 = stablehlo.add %arg0, %arg0 :  tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{}, {"b"}]> :  tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: apply_multiple_sharding_constraints_on_operands
// CHECK-SAME:   %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                          sdy.sharding_origins = {a = "constraint_1", b = "constraint_0"}})
// CHECK-SAME:   -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {a = "constraint_1"}}) {
func.func @apply_multiple_sharding_constraints_on_operands(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "constraint_1", b = "constraint_0"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[SC_0:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}, {"b"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  // CHECK-NEXT: %[[SC_1:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{"a"}, {}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_1",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}} : tensor<8x8xf32>
  // CHECK-NEXT: return %[[SC_1]]
  %0 = stablehlo.add %arg0, %arg0 :  tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{}, {"b"}]> :  tensor<8x8xf32>
  %2 = sdy.sharding_constraint %0 <@mesh, [{"a"}, {}]> :  tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: open_sharding_constraint
// CHECK-SAME:   %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {b = "constraint_0"}})
// CHECK-SAME:   -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {b = "constraint_0"}}) {
func.func @open_sharding_constraint(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ADD:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[SC:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}, {"b", ?}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  // CHECK-NEXT: return %[[SC]]
  %0 = stablehlo.add %arg0, %arg0 :  tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{}, {"b", ?}]> :  tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: apply_sharding_constraints_manual_computation
// CHECK-SAME:   %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_input: 0"}},
// CHECK-SAME:   %arg1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b", "a", ?}, {?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "mc_0_input: 1", b = "mc_0_input: 1"}})
// CHECK-SAME:   -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {a = "mc_0_output: 0", b = "mc_0_output: 0"}}) {
func.func @apply_sharding_constraints_manual_computation(%arg0: tensor<8x8xf32>, %arg1: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[ADD_0:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_input: 0"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[ADD_1:.*]] = stablehlo.add %arg1, %arg1 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b", "a"}, {}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "mc_0_input: 1", b = "mc_0_input: 1"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ADD_0]], %[[ADD_1]])
  // CHECK-SAME:   in_shardings=[<@mesh, [{"a", "b"}, {?}]>, <@mesh, [{"b", "a"}, {}]>]
  // CHECK-SAME:   out_shardings=[<@mesh, [{"a", "b"}, {}]>]
  // CHECK-SAME:   manual_axes={"a", "b"} (%arg2: tensor<2x8xf32>, %arg3: tensor<2x8xf32>) {
  // CHECK-NEXT:   %[[ADD_2:.*]] = stablehlo.add %arg2, %arg3
  // CHECK-NEXT:   sdy.return %[[ADD_2:.*]]
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "self", b = "self"}, {a = "self", b = "self"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "self", b = "self"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[ADD_0:.*]] %[[MC:.*]]
  %0 = stablehlo.add %arg0, %arg0 :  tensor<8x8xf32>
  %1 = stablehlo.add %arg1, %arg1 :  tensor<8x8xf32>
  %2 = sdy.manual_computation(%0, %1) in_shardings=[<@mesh, [{"a", "b"}, {?}]>, <@mesh, [{"b", "a"}, {}]>] out_shardings=[<@mesh, [{"a", "b"}, {}]>]
      manual_axes={"a", "b"} (%arg2: tensor<2x8xf32>, %arg3: tensor<2x8xf32>) {
    %3 = stablehlo.add %arg2, %arg3 : tensor<2x8xf32>
    sdy.return %3 : tensor<2x8xf32>
  } : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  func.return %0, %2: tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: manual_computation_inconsistent_source_sharding
// CHECK-SAME:   %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_input: 0"}})
// CHECK-SAME:   -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", "b", ?}, {?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {a = "mc_0_output: 0", b = "mc_0_output: 0"}}) {
func.func @manual_computation_inconsistent_source_sharding(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[ADD_0:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", "b", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_input: 0"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ADD_0]], %[[ADD_0]])
  // CHECK-SAME:   in_shardings=[<@mesh, [{"a", "b"}, {}]>, <@mesh, [{"b", "a"}, {}]>]
  // CHECK-SAME:   out_shardings=[<@mesh, [{"a", "b"}, {}]>]
  // CHECK-SAME:   manual_axes={"a", "b"} (%arg1: tensor<2x8xf32>, %arg2: tensor<2x8xf32>) {
  // CHECK-NEXT:   %[[ADD_1:.*]] = stablehlo.add %arg1, %arg2
  // CHECK-NEXT:   sdy.return %[[ADD_1:.*]]
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "self", b = "self"}, {a = "self", b = "self"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "self", b = "self"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[ADD:.*]] %[[MC:.*]]
  %0 = stablehlo.add %arg0, %arg0 :  tensor<8x8xf32>
  %1 = sdy.manual_computation(%0, %0) in_shardings=[<@mesh, [{"a", "b"}, {}]>, <@mesh, [{"b", "a"}, {}]>] out_shardings=[<@mesh, [{"a", "b"}, {}]>]
      manual_axes={"a", "b"} (%arg1: tensor<2x8xf32>, %arg2: tensor<2x8xf32>) {
    %2 = stablehlo.add %arg1, %arg2 : tensor<2x8xf32>
    sdy.return %2 : tensor<2x8xf32>
  } : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  func.return %0, %1: tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: manual_computation_open_sharding
// CHECK-SAME:   %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_input: 1"}})
// CHECK-SAME:   -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_input: 1"}},
// CHECK-SAME:      tensor<8x8xf32>  {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                        sdy.sharding_origins = {a = "mc_0_input: 0", b = "mc_0_input: 1"}}) {
func.func @manual_computation_open_sharding(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK-NEXT: %[[ADD_0:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_input: 1"}]} : tensor<8x8xf32>
  // CHECK-NEXT: %[[MC:.*]] = sdy.manual_computation(%[[ADD_0]], %[[ADD_0]])
  // CHECK-SAME:   in_shardings=[<@mesh, [{"a", ?}, {"b", ?}]>, <@mesh, [{"a", ?}, {"b", ?}]>]
  // CHECK-SAME:   out_shardings=[<@mesh, [{"a", ?}, {"b", ?}]>]
  // CHECK-SAME:   manual_axes={} (%arg1: tensor<8x8xf32>, %arg2: tensor<8x8xf32>) {
  // CHECK-NEXT:   %[[ADD_1:.*]] = stablehlo.add %arg1, %arg2
  // CHECK-NEXT:   sdy.return %[[ADD_:.*]]
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "self", b = "mc_0_input: 1"}, {a = "mc_0_input: 0", b = "self"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "mc_0_input: 0", b = "mc_0_input: 1"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  // CHECK-NEXT: return %[[ADD:.*]] %[[MC:.*]]
  %0 = stablehlo.add %arg0, %arg0 :  tensor<8x8xf32>
  %1 = sdy.manual_computation(%0, %0) in_shardings=[<@mesh, [{"a", ?}, {?}]>, <@mesh, [{?}, {"b", ?}]>] out_shardings=[<@mesh, [{?}, {?}]>]
      manual_axes={} (%arg1: tensor<8x8xf32>, %arg2: tensor<8x8xf32>) {
    %2 = stablehlo.add %arg1, %arg2 : tensor<8x8xf32>
    sdy.return %2 : tensor<8x8xf32>
  } : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  func.return %0, %1: tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK: func.func @has_other_identical_sharding_constraint_user(%arg0: tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {b = "constraint_0"}}) -> (tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {b = "constraint_0"}}, tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {b = "constraint_0"}}, tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {b = "constraint_1"}}) {
func.func @has_other_identical_sharding_constraint_user(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK: %[[ADD:.*]] = stablehlo.add %arg0, %arg0
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]} : tensor<8x8xf32>
  %0 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
  // CHECK: %[[SC1:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}, {"b"}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK: %[[SC2:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}, {"b"}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_1",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  %2 = sdy.sharding_constraint %0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  return %0, %1, %2 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK: func.func @has_different_sharding_constraint_user(%arg0: tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {a = "constraint_1", b = "constraint_0"}}) -> (tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {a = "constraint_1", b = "constraint_0"}}, tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:   sdy.sharding_origins = {b = "constraint_0"}}, tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:   sdy.sharding_origins = {a = "constraint_1"}}) {
func.func @has_different_sharding_constraint_user(%arg0: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK: %[[ADD:.*]] = stablehlo.add %arg0, %arg0
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "constraint_1", b = "constraint_0"}]} : tensor<8x8xf32>
  %0 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
  // CHECK: %[[SC1:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}, {"b"}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  %1 = sdy.sharding_constraint %0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK: %[[SC2:.*]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{"a"}, {}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_1",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}} : tensor<8x8xf32>
  %2 = sdy.sharding_constraint %0 <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  return %0, %1, %2 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK: func.func @chain_on_block_arg_after_other_user(%arg0: tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>,
// CHECK-SAME:   sdy.sharding_origins = {a = "constraint_0"}}, %arg1: tensor<8x8xf32>) -> (tensor<8x8xf32>
// CHECK-SAME:   {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:   sdy.sharding_origins = {a = "constraint_0"}}, tensor<8x8xf32>, tensor<8x8xf32>) {
func.func @chain_on_block_arg_after_other_user(%arg0: tensor<8x8xf32>, %arg1: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  // CHECK: %[[SC0:.*]] = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {a = "self"}} : tensor<8x8xf32>
  %0 = sdy.sharding_constraint %arg0 <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  // CHECK: %[[ADD:.*]] = stablehlo.add %arg0, %arg0
  // CHECK-SAME:   {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "constraint_0"}]} : tensor<8x8xf32>
  %1 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
  // CHECK: %[[SC1:.*]] = sdy.sharding_constraint %[[SC0]] <@mesh, [{}, {"b"}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_1",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  %2 = sdy.sharding_constraint %0 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK: %[[SC2:.*]] = sdy.sharding_constraint %[[SC1]] <@mesh, [{}, {}]>
  // CHECK-SAME:   {sdy.sharding_origin_name = "constraint_2"} : tensor<8x8xf32>
  %3 = sdy.sharding_constraint %2 <@mesh, [{}, {}]> : tensor<8x8xf32>
  // CHECK: %[[MUL:.*]] = stablehlo.multiply %[[SC2]], %[[SC2]] : tensor<8x8xf32>
  %4 = stablehlo.multiply %3, %3 : tensor<8x8xf32>
  return %1, %3, %4 : tensor<8x8xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func.func @manual_computation_token(
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {a = "mc_0_input: 0"}},
// CHECK-SAME:    %arg1: !stablehlo.token {sdy.sharding = #sdy.sharding<@mesh, []>})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {a = "mc_0_output: 0"}},
// CHECK-SAME:        !stablehlo.token) {
func.func @manual_computation_token(%arg0: tensor<8x8xf32>, %arg1: !stablehlo.token) -> (tensor<8x8xf32>, !stablehlo.token) {
  // CHECK-NEXT: %[[MC:.*]]:2 = sdy.manual_computation(%arg0, %arg1)
  // CHECK-SAME:   in_shardings=[<@mesh, [{"a", ?}, {?}]>, <@mesh, []>]
  // CHECK-SAME:   out_shardings=[<@mesh, [{"a", ?}, {?}]>, <@mesh, []>]
  // CHECK-SAME:   manual_axes={} (%arg2: tensor<8x8xf32>, %arg3: !stablehlo.token) {
  // CHECK-NEXT:   sdy.return %arg2, %arg3 : tensor<8x8xf32>, !stablehlo.token
  // CHECK-NEXT: } {
  // CHECK-SAME:   sdy.block_arg_sharding_origins = [{a = "self"}],
  // CHECK-SAME:   sdy.result_sharding_origins = [{a = "self"}],
  // CHECK-SAME:   sdy.sharding_origin_name = "mc_0"
  // CHECK-SAME: } : (tensor<8x8xf32>, !stablehlo.token) -> (tensor<8x8xf32>, !stablehlo.token)
  // CHECK-NEXT: return %[[MC]]#0, %[[MC]]#1 : tensor<8x8xf32>, !stablehlo.token
  %0:2 = sdy.manual_computation(%arg0, %arg1) in_shardings=[<@mesh, [{"a", ?}, {?}]>, <@mesh, []>] out_shardings=[<@mesh, [{"a", ?}, {?}]>, <@mesh, []>] manual_axes={} (%arg2: tensor<8x8xf32>, %arg3: !stablehlo.token) {
    sdy.return %arg2, %arg3 : tensor<8x8xf32>, !stablehlo.token
  } : (tensor<8x8xf32>, !stablehlo.token) -> (tensor<8x8xf32>, !stablehlo.token)
  return %0#0, %0#1 : tensor<8x8xf32>, !stablehlo.token
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=8]>

// CHECK-LABEL: func.func @input_already_has_sharding(
// CHECK-SAME:    %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b", ?}]>,
// CHECK-SAME:                            sdy.sharding_origins = {b = "constraint_0"}})
// CHECK-SAME:    -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"b", ?}]>,
// CHECK-SAME:                         sdy.sharding_origins = {b = "constraint_0"}}) {
func.func @input_already_has_sharding(%arg0: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // CHECK-NEXT: %[[ADD0:.*]] = stablehlo.add %arg0, %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {"b", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]} : tensor<8x8xf32>
  %0 = stablehlo.add %arg0, %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a", ?}, {?}]>]>} : tensor<8x8xf32>
  // CHECK-NEXT: %[[ADD1:.*]] = stablehlo.add %[[ADD0]], %[[ADD0]] {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"b"}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{b = "constraint_0"}]} : tensor<8x8xf32>
  %1 = stablehlo.add %0, %0 : tensor<8x8xf32>
  // CHECK-NEXT: %[[SC:.*]] = sdy.sharding_constraint %[[ADD1]] <@mesh, [{}, {"b"}]> {
  // CHECK-SAME:   sdy.sharding_origin_name = "constraint_0",
  // CHECK-SAME:   sdy.sharding_origins = {b = "self"}} : tensor<8x8xf32>
  %2 = sdy.sharding_constraint %1 <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  // CHECK-NEXT: return %[[SC]] : tensor<8x8xf32>
  return %2 : tensor<8x8xf32>
}

// -----
sdy.mesh @mesh = <["a"=2, "b"=2]>

// CHECK-LABEL: func.func @reshape_three_factors_with_overflow_axes(
// CHECK-SAME:    %arg0: tensor<2x3x5x7xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {?}, {?}, {?}]>,
// CHECK-SAME:                                sdy.sharding_origins = {b = "self"}})
// CHECK-SAME:    -> (tensor<2x105xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b", ?}, {"a"}]>,
// CHECK-SAME:                           sdy.sharding_origins = {a = "self", b = "input: 0"}}) {
func.func @reshape_three_factors_with_overflow_axes(
    %arg0: tensor<2x3x5x7xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}, {?}, {?}, {?}]>})
    -> (tensor<2x105xf32> {sdy.sharding = #sdy.sharding<@mesh, [{?}, {"a"}]>}) {
  // CHECK-NEXT: %[[RESHAPE:.*]] = stablehlo.reshape %arg0 {
  // CHECK-SAME:   sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"b", ?}, {"a", ?}]>]>,
  // CHECK-SAME:   sdy.sharding_origins = [{a = "output: 0", b = "input: 0"}]} : (tensor<2x3x5x7xf32>) -> tensor<2x105xf32>
  // CHECK-NEXT: return %[[RESHAPE]] : tensor<2x105xf32>
  %0 = stablehlo.reshape %arg0 : (tensor<2x3x5x7xf32>) -> tensor<2x105xf32>
  return %0 : tensor<2x105xf32>
}

