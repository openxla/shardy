// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_4 = <["x"=4]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Test 1: stablehlo.all_reduce inside sdy.manual_computation on a 1D mesh,
// reducing sharded [{"x"}, {}] inputs to replicated [{}, {}].
func.func @parallel_manual_all_reduce(
    %arg0: tensor<12x6xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>})
    -> (tensor<3x6xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{}, {}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_4, [{"x"}, {}]>]
      out_shardings=[<@mesh_4, [{}, {}]>]
      manual_axes={"x"} (%arg1: tensor<3x6xi32>) {
    %1 = "stablehlo.all_reduce"(%arg1) ({
      ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<i32>
        stablehlo.return %sum : tensor<i32>
    }) {
      replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
      use_global_device_ids
    } : (tensor<3x6xi32>) -> tensor<3x6xi32>
    sdy.return %1 : tensor<3x6xi32>
  } : (tensor<12x6xi32>) -> tensor<3x6xi32>
  return %0 : tensor<3x6xi32>
}

func.func @sequential_manual_all_reduce(%arg0: tensor<12x6xi32>) -> tensor<3x6xi32> {
  %reshaped = stablehlo.reshape %arg0 : (tensor<12x6xi32>) -> tensor<4x3x6xi32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %reduced = stablehlo.reduce(%reshaped init: %c0) applies stablehlo.add across dimensions = [0]
    : (tensor<4x3x6xi32>, tensor<i32>) -> tensor<3x6xi32>
  return %reduced : tensor<3x6xi32>
}

// Test 2: stablehlo.all_gather inside sdy.manual_computation with boundary
// resharding on both entry ([{}, {"x"}] -> [{"x"}, {}]) and exit
// ([{}, {}] -> [{"x"}, {}]).
func.func @parallel_manual_all_gather_boundary_reshard(
    %arg0: tensor<8x12xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{}, {"x"}]>})
    -> (tensor<8x12xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_4, [{"x"}, {}]>]
      out_shardings=[<@mesh_4, [{}, {}]>]
      manual_axes={"x"} (%arg1: tensor<2x12xi32>) {
    %neg = stablehlo.negate %arg1 : tensor<2x12xi32>
    %1 = "stablehlo.all_gather"(%neg) {
      all_gather_dim = 0 : i64,
      replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>,
      use_global_device_ids
    } : (tensor<2x12xi32>) -> tensor<8x12xi32>
    sdy.return %1 : tensor<8x12xi32>
  } : (tensor<8x12xi32>) -> tensor<8x12xi32>
  return %0 : tensor<8x12xi32>
}

func.func @sequential_manual_all_gather_boundary_reshard(
    %arg0: tensor<8x12xi32>) -> tensor<8x12xi32> {
  %neg = stablehlo.negate %arg0 : tensor<8x12xi32>
  return %neg : tensor<8x12xi32>
}

// Test 3: stablehlo.all_to_all inside sdy.manual_computation transitioning
// [{"x"}, {}] -> [{}, {"x"}].
func.func @parallel_manual_all_to_all(
    %arg0: tensor<8x12xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>})
    -> (tensor<8x12xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{}, {"x"}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_4, [{"x"}, {}]>]
      out_shardings=[<@mesh_4, [{}, {"x"}]>]
      manual_axes={"x"} (%arg1: tensor<2x12xi32>) {
    %1 = "stablehlo.all_to_all"(%arg1) {
      split_dimension = 1 : i64,
      concat_dimension = 0 : i64,
      split_count = 4 : i64,
      replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>,
      use_global_device_ids
    } : (tensor<2x12xi32>) -> tensor<8x3xi32>
    %neg = stablehlo.negate %1 : tensor<8x3xi32>
    sdy.return %neg : tensor<8x3xi32>
  } : (tensor<8x12xi32>) -> tensor<8x12xi32>
  return %0 : tensor<8x12xi32>
}

func.func @sequential_manual_all_to_all(
    %arg0: tensor<8x12xi32>) -> tensor<8x12xi32> {
  %neg = stablehlo.negate %arg0 : tensor<8x12xi32>
  return %neg : tensor<8x12xi32>
}

// Test 4: stablehlo.reduce_scatter inside sdy.manual_computation from
// replicated [{}, {}] to sharded [{"x"}, {}]. Devices receive distinct inputs.
func.func @manual_reduce_scatter(
    %arg0: tensor<12x5xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{}, {}]>})
    -> (tensor<12x5xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_4, [{}, {}]>]
      out_shardings=[<@mesh_4, [{"x"}, {}]>]
      manual_axes={"x"} (%arg1: tensor<12x5xi32>) {
    %1 = "stablehlo.reduce_scatter"(%arg1) ({
      ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
        %sum = stablehlo.add %lhs, %rhs : tensor<i32>
        stablehlo.return %sum : tensor<i32>
    }) {
      scatter_dimension = 0 : i64,
      replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>,
      use_global_device_ids
    } : (tensor<12x5xi32>) -> tensor<3x5xi32>
    sdy.return %1 : tensor<3x5xi32>
  } : (tensor<12x5xi32>) -> tensor<12x5xi32>
  return %0 : tensor<12x5xi32>
}

// Test 5: stablehlo.collective_permute inside sdy.manual_computation with
// cyclic shift 0->1, 1->2, 2->3, 3->0.
func.func @parallel_manual_collective_permute(
    %arg0: tensor<8x5xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>})
    -> (tensor<8x5xi32> {sdy.sharding = #sdy.sharding<@mesh_4, [{"x"}, {}]>}) {
  %0 = sdy.manual_computation(%arg0)
      in_shardings=[<@mesh_4, [{"x"}, {}]>]
      out_shardings=[<@mesh_4, [{"x"}, {}]>]
      manual_axes={"x"} (%arg1: tensor<2x5xi32>) {
    %1 = "stablehlo.collective_permute"(%arg1) {
      source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 5, type = 0>
    } : (tensor<2x5xi32>) -> tensor<2x5xi32>
    sdy.return %1 : tensor<2x5xi32>
  } : (tensor<8x5xi32>) -> tensor<8x5xi32>
  return %0 : tensor<8x5xi32>
}

func.func @sequential_manual_collective_permute(
    %arg0: tensor<8x5xi32>) -> tensor<8x5xi32> {
  %tail = stablehlo.slice %arg0 [6:8, 0:5] : (tensor<8x5xi32>) -> tensor<2x5xi32>
  %head = stablehlo.slice %arg0 [0:6, 0:5] : (tensor<8x5xi32>) -> tensor<6x5xi32>
  %res = "stablehlo.concatenate"(%tail, %head) {dimension = 0 : i64}
    : (tensor<2x5xi32>, tensor<6x5xi32>) -> tensor<8x5xi32>
  return %res : tensor<8x5xi32>
}

// Test 6: Partial manual axes ({"y"} only on @mesh_2_2) with an indivisible
// free axis ("x"=2 on dim 0 = 5) and outer slices before and after
// sdy.manual_computation.
func.func @parallel_manual_partial_axes_indivisible(
    %arg0: tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>})
    -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2_2, [{"x"}, {"y"}]>}) {
  %s = stablehlo.slice %arg0 [0:5, 0:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>}
    : (tensor<6x4xi32>) -> tensor<5x4xi32>
  %mc = sdy.manual_computation(%s)
      in_shardings=[<@mesh_2_2, [{"x"}, {"y"}]>]
      out_shardings=[<@mesh_2_2, [{"x"}, {}]>]
      manual_axes={"y"} (%arg1: tensor<5x2xi32>) {
    %ag = "stablehlo.all_gather"(%arg1) {
      all_gather_dim = 1 : i64,
      replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>,
      channel_handle = #stablehlo.channel_handle<handle = 6, type = 0>,
      use_global_device_ids,
      sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {}]>]>
    } : (tensor<5x2xi32>) -> tensor<5x4xi32>
    sdy.return %ag : tensor<5x4xi32>
  } : (tensor<5x4xi32>) -> tensor<5x4xi32>
  %out = stablehlo.slice %mc [0:4, 0:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2_2, [{"x"}, {"y"}]>]>}
    : (tensor<5x4xi32>) -> tensor<4x4xi32>
  return %out : tensor<4x4xi32>
}

func.func @sequential_manual_partial_axes_indivisible(
    %arg0: tensor<6x4xi32>) -> tensor<4x4xi32> {
  %s = stablehlo.slice %arg0 [0:5, 0:4] : (tensor<6x4xi32>) -> tensor<5x4xi32>
  %out = stablehlo.slice %s [0:4, 0:4] : (tensor<5x4xi32>) -> tensor<4x4xi32>
  return %out : tensor<4x4xi32>
}

//--- part2.mlir

func.func @main() {
  // === Test 1: stablehlo.all_reduce ===
  %i0_1 = stablehlo.iota dim = 0 : tensor<12x6xi32>
  %i1_1 = stablehlo.iota dim = 1 : tensor<12x6xi32>
  %c7_1 = stablehlo.constant dense<7> : tensor<12x6xi32>
  %c3_1 = stablehlo.constant dense<3> : tensor<12x6xi32>
  %c5_1 = stablehlo.constant dense<5> : tensor<12x6xi32>
  %t0_1 = stablehlo.multiply %i0_1, %c7_1 : tensor<12x6xi32>
  %t1_1 = stablehlo.multiply %i1_1, %c3_1 : tensor<12x6xi32>
  %t2_1 = stablehlo.subtract %t0_1, %t1_1 : tensor<12x6xi32>
  %in1 = stablehlo.add %t2_1, %c5_1 : tensor<12x6xi32>

  %s1_0 = stablehlo.slice %in1 [0:3, 0:6] : (tensor<12x6xi32>) -> tensor<3x6xi32>
  %s1_1 = stablehlo.slice %in1 [3:6, 0:6] : (tensor<12x6xi32>) -> tensor<3x6xi32>
  %s1_2 = stablehlo.slice %in1 [6:9, 0:6] : (tensor<12x6xi32>) -> tensor<3x6xi32>
  %s1_3 = stablehlo.slice %in1 [9:12, 0:6] : (tensor<12x6xi32>) -> tensor<3x6xi32>

  %seq1 = func.call @sequential_manual_all_reduce(%in1)
    : (tensor<12x6xi32>) -> tensor<3x6xi32>
  %par1:4 = "interpreter.run_parallel"(%s1_0, %s1_1, %s1_2, %s1_3) {
    programs = [[@parallel_manual_all_reduce, @parallel_manual_all_reduce,
                 @parallel_manual_all_reduce, @parallel_manual_all_reduce]]
  } : (tensor<3x6xi32>, tensor<3x6xi32>, tensor<3x6xi32>, tensor<3x6xi32>)
    -> (tensor<3x6xi32>, tensor<3x6xi32>, tensor<3x6xi32>, tensor<3x6xi32>)
  check.expect_eq %seq1, %par1#0 : tensor<3x6xi32>
  check.expect_eq %seq1, %par1#1 : tensor<3x6xi32>
  check.expect_eq %seq1, %par1#2 : tensor<3x6xi32>
  check.expect_eq %seq1, %par1#3 : tensor<3x6xi32>

  // === Test 2: stablehlo.all_gather with boundary resharding ===
  %i0_2 = stablehlo.iota dim = 0 : tensor<8x12xi32>
  %i1_2 = stablehlo.iota dim = 1 : tensor<8x12xi32>
  %c13_2 = stablehlo.constant dense<13> : tensor<8x12xi32>
  %c1_2 = stablehlo.constant dense<1> : tensor<8x12xi32>
  %t0_2 = stablehlo.multiply %i0_2, %c13_2 : tensor<8x12xi32>
  %t1_2 = stablehlo.add %t0_2, %i1_2 : tensor<8x12xi32>
  %in2 = stablehlo.add %t1_2, %c1_2 : tensor<8x12xi32>

  // Input sharded [{}, {"x"}]: slice dim 1 into 4 chunks of 8x3.
  %s2_0 = stablehlo.slice %in2 [0:8, 0:3] : (tensor<8x12xi32>) -> tensor<8x3xi32>
  %s2_1 = stablehlo.slice %in2 [0:8, 3:6] : (tensor<8x12xi32>) -> tensor<8x3xi32>
  %s2_2 = stablehlo.slice %in2 [0:8, 6:9] : (tensor<8x12xi32>) -> tensor<8x3xi32>
  %s2_3 = stablehlo.slice %in2 [0:8, 9:12] : (tensor<8x12xi32>) -> tensor<8x3xi32>

  %seq2 = func.call @sequential_manual_all_gather_boundary_reshard(%in2)
    : (tensor<8x12xi32>) -> tensor<8x12xi32>
  %pars2:4 = "interpreter.run_parallel"(%s2_0, %s2_1, %s2_2, %s2_3) {
    programs = [[@parallel_manual_all_gather_boundary_reshard,
                 @parallel_manual_all_gather_boundary_reshard,
                 @parallel_manual_all_gather_boundary_reshard,
                 @parallel_manual_all_gather_boundary_reshard]]
  } : (tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>)
    -> (tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>)
  %par2 = "stablehlo.concatenate"(%pars2#0, %pars2#1, %pars2#2, %pars2#3) {
    dimension = 0 : i64
  } : (tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>)
    -> tensor<8x12xi32>
  check.expect_eq %seq2, %par2 : tensor<8x12xi32>

  // === Test 3: stablehlo.all_to_all ===
  // Reuse %in2 (tensor<8x12xi32>), sharded [{"x"}, {}] on entry (2x12 per device).
  %s3_0 = stablehlo.slice %in2 [0:2, 0:12] : (tensor<8x12xi32>) -> tensor<2x12xi32>
  %s3_1 = stablehlo.slice %in2 [2:4, 0:12] : (tensor<8x12xi32>) -> tensor<2x12xi32>
  %s3_2 = stablehlo.slice %in2 [4:6, 0:12] : (tensor<8x12xi32>) -> tensor<2x12xi32>
  %s3_3 = stablehlo.slice %in2 [6:8, 0:12] : (tensor<8x12xi32>) -> tensor<2x12xi32>

  %seq3 = func.call @sequential_manual_all_to_all(%in2)
    : (tensor<8x12xi32>) -> tensor<8x12xi32>
  %pars3:4 = "interpreter.run_parallel"(%s3_0, %s3_1, %s3_2, %s3_3) {
    programs = [[@parallel_manual_all_to_all, @parallel_manual_all_to_all,
                 @parallel_manual_all_to_all, @parallel_manual_all_to_all]]
  } : (tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>)
    -> (tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>)
  %par3 = "stablehlo.concatenate"(%pars3#0, %pars3#1, %pars3#2, %pars3#3) {
    dimension = 1 : i64
  } : (tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>)
    -> tensor<8x12xi32>
  check.expect_eq %seq3, %par3 : tensor<8x12xi32>

  // === Test 4: stablehlo.reduce_scatter ===
  %i0_4 = stablehlo.iota dim = 0 : tensor<12x5xi32>
  %i1_4 = stablehlo.iota dim = 1 : tensor<12x5xi32>
  %c10_4 = stablehlo.constant dense<10> : tensor<12x5xi32>
  %t0_4 = stablehlo.multiply %i0_4, %c10_4 : tensor<12x5xi32>
  %base4 = stablehlo.add %t0_4, %i1_4 : tensor<12x5xi32>
  %k1_4 = stablehlo.constant dense<1> : tensor<12x5xi32>
  %k10_4 = stablehlo.constant dense<10> : tensor<12x5xi32>
  %k100_4 = stablehlo.constant dense<100> : tensor<12x5xi32>
  %k1000_4 = stablehlo.constant dense<1000> : tensor<12x5xi32>
  %in4_0 = stablehlo.add %base4, %k1_4 : tensor<12x5xi32>
  %in4_1 = stablehlo.add %base4, %k10_4 : tensor<12x5xi32>
  %in4_2 = stablehlo.add %base4, %k100_4 : tensor<12x5xi32>
  %in4_3 = stablehlo.add %base4, %k1000_4 : tensor<12x5xi32>

  %c4_4 = stablehlo.constant dense<4> : tensor<12x5xi32>
  %c1111_4 = stablehlo.constant dense<1111> : tensor<12x5xi32>
  %sum4_0 = stablehlo.multiply %base4, %c4_4 : tensor<12x5xi32>
  %sum4 = stablehlo.add %sum4_0, %c1111_4 : tensor<12x5xi32>
  %exp4_0 = stablehlo.slice %sum4 [0:3, 0:5] : (tensor<12x5xi32>) -> tensor<3x5xi32>
  %exp4_1 = stablehlo.slice %sum4 [3:6, 0:5] : (tensor<12x5xi32>) -> tensor<3x5xi32>
  %exp4_2 = stablehlo.slice %sum4 [6:9, 0:5] : (tensor<12x5xi32>) -> tensor<3x5xi32>
  %exp4_3 = stablehlo.slice %sum4 [9:12, 0:5] : (tensor<12x5xi32>) -> tensor<3x5xi32>

  %res4:4 = "interpreter.run_parallel"(%in4_0, %in4_1, %in4_2, %in4_3) {
    programs = [[@manual_reduce_scatter, @manual_reduce_scatter,
                 @manual_reduce_scatter, @manual_reduce_scatter]]
  } : (tensor<12x5xi32>, tensor<12x5xi32>, tensor<12x5xi32>, tensor<12x5xi32>)
    -> (tensor<3x5xi32>, tensor<3x5xi32>, tensor<3x5xi32>, tensor<3x5xi32>)
  check.expect_eq %res4#0, %exp4_0 : tensor<3x5xi32>
  check.expect_eq %res4#1, %exp4_1 : tensor<3x5xi32>
  check.expect_eq %res4#2, %exp4_2 : tensor<3x5xi32>
  check.expect_eq %res4#3, %exp4_3 : tensor<3x5xi32>

  // === Test 5: stablehlo.collective_permute ===
  %i0_5 = stablehlo.iota dim = 0 : tensor<8x5xi32>
  %i1_5 = stablehlo.iota dim = 1 : tensor<8x5xi32>
  %c10_5 = stablehlo.constant dense<10> : tensor<8x5xi32>
  %c1_5 = stablehlo.constant dense<1> : tensor<8x5xi32>
  %t0_5 = stablehlo.multiply %i0_5, %c10_5 : tensor<8x5xi32>
  %t1_5 = stablehlo.add %t0_5, %i1_5 : tensor<8x5xi32>
  %in5 = stablehlo.add %t1_5, %c1_5 : tensor<8x5xi32>

  %s5_0 = stablehlo.slice %in5 [0:2, 0:5] : (tensor<8x5xi32>) -> tensor<2x5xi32>
  %s5_1 = stablehlo.slice %in5 [2:4, 0:5] : (tensor<8x5xi32>) -> tensor<2x5xi32>
  %s5_2 = stablehlo.slice %in5 [4:6, 0:5] : (tensor<8x5xi32>) -> tensor<2x5xi32>
  %s5_3 = stablehlo.slice %in5 [6:8, 0:5] : (tensor<8x5xi32>) -> tensor<2x5xi32>

  %seq5 = func.call @sequential_manual_collective_permute(%in5)
    : (tensor<8x5xi32>) -> tensor<8x5xi32>
  %pars5:4 = "interpreter.run_parallel"(%s5_0, %s5_1, %s5_2, %s5_3) {
    programs = [[@parallel_manual_collective_permute,
                 @parallel_manual_collective_permute,
                 @parallel_manual_collective_permute,
                 @parallel_manual_collective_permute]]
  } : (tensor<2x5xi32>, tensor<2x5xi32>, tensor<2x5xi32>, tensor<2x5xi32>)
    -> (tensor<2x5xi32>, tensor<2x5xi32>, tensor<2x5xi32>, tensor<2x5xi32>)
  %par5 = "stablehlo.concatenate"(%pars5#0, %pars5#1, %pars5#2, %pars5#3) {
    dimension = 0 : i64
  } : (tensor<2x5xi32>, tensor<2x5xi32>, tensor<2x5xi32>, tensor<2x5xi32>)
    -> tensor<8x5xi32>
  check.expect_eq %seq5, %par5 : tensor<8x5xi32>

  // === Test 6: Partial manual axes + indivisible free-axis padding + outer slice ===
  %i0_6 = stablehlo.iota dim = 0 : tensor<6x4xi32>
  %i1_6 = stablehlo.iota dim = 1 : tensor<6x4xi32>
  %c10_6 = stablehlo.constant dense<10> : tensor<6x4xi32>
  %c1_6 = stablehlo.constant dense<1> : tensor<6x4xi32>
  %t0_6 = stablehlo.multiply %i0_6, %c10_6 : tensor<6x4xi32>
  %t1_6 = stablehlo.add %t0_6, %i1_6 : tensor<6x4xi32>
  %in6 = stablehlo.add %t1_6, %c1_6 : tensor<6x4xi32>

  %s6_00 = stablehlo.slice %in6 [0:3, 0:2] : (tensor<6x4xi32>) -> tensor<3x2xi32>
  %s6_01 = stablehlo.slice %in6 [0:3, 2:4] : (tensor<6x4xi32>) -> tensor<3x2xi32>
  %s6_10 = stablehlo.slice %in6 [3:6, 0:2] : (tensor<6x4xi32>) -> tensor<3x2xi32>
  %s6_11 = stablehlo.slice %in6 [3:6, 2:4] : (tensor<6x4xi32>) -> tensor<3x2xi32>

  %seq6 = func.call @sequential_manual_partial_axes_indivisible(%in6)
    : (tensor<6x4xi32>) -> tensor<4x4xi32>
  %pars6:4 = "interpreter.run_parallel"(%s6_00, %s6_01, %s6_10, %s6_11) {
    programs = [[@parallel_manual_partial_axes_indivisible,
                 @parallel_manual_partial_axes_indivisible,
                 @parallel_manual_partial_axes_indivisible,
                 @parallel_manual_partial_axes_indivisible]]
  } : (tensor<3x2xi32>, tensor<3x2xi32>, tensor<3x2xi32>, tensor<3x2xi32>)
    -> (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>)
  %par6_r0 = "stablehlo.concatenate"(%pars6#0, %pars6#1) {dimension = 1 : i64}
    : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x4xi32>
  %par6_r1 = "stablehlo.concatenate"(%pars6#2, %pars6#3) {dimension = 1 : i64}
    : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x4xi32>
  %par6 = "stablehlo.concatenate"(%par6_r0, %par6_r1) {dimension = 0 : i64}
    : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<4x4xi32>
  check.expect_eq %seq6, %par6 : tensor<4x4xi32>

  return
}
