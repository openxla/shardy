// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh_4 = <["x"=4]>
sdy.mesh @mesh_2_2 = <["x"=2, "y"=2]>

// Test 1: stablehlo.all_gather inside sdy.manual_computation with boundary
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
      channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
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

// Test 2: Partial manual axes ({"y"} only on @mesh_2_2) with an indivisible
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
      channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>,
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
  // === Test 1: stablehlo.all_gather with boundary resharding ===
  %i0_1 = stablehlo.iota dim = 0 : tensor<8x12xi32>
  %i1_1 = stablehlo.iota dim = 1 : tensor<8x12xi32>
  %c13_1 = stablehlo.constant dense<13> : tensor<8x12xi32>
  %c1_1 = stablehlo.constant dense<1> : tensor<8x12xi32>
  %t0_1 = stablehlo.multiply %i0_1, %c13_1 : tensor<8x12xi32>
  %t1_1 = stablehlo.add %t0_1, %i1_1 : tensor<8x12xi32>
  %in1 = stablehlo.add %t1_1, %c1_1 : tensor<8x12xi32>

  // Input sharded [{}, {"x"}]: slice dim 1 into 4 chunks of 8x3.
  %s1_0 = stablehlo.slice %in1 [0:8, 0:3] : (tensor<8x12xi32>) -> tensor<8x3xi32>
  %s1_1 = stablehlo.slice %in1 [0:8, 3:6] : (tensor<8x12xi32>) -> tensor<8x3xi32>
  %s1_2 = stablehlo.slice %in1 [0:8, 6:9] : (tensor<8x12xi32>) -> tensor<8x3xi32>
  %s1_3 = stablehlo.slice %in1 [0:8, 9:12] : (tensor<8x12xi32>) -> tensor<8x3xi32>

  %seq1 = func.call @sequential_manual_all_gather_boundary_reshard(%in1)
    : (tensor<8x12xi32>) -> tensor<8x12xi32>
  %pars1:4 = "interpreter.run_parallel"(%s1_0, %s1_1, %s1_2, %s1_3) {
    programs = [[@parallel_manual_all_gather_boundary_reshard,
                 @parallel_manual_all_gather_boundary_reshard,
                 @parallel_manual_all_gather_boundary_reshard,
                 @parallel_manual_all_gather_boundary_reshard]]
  } : (tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>, tensor<8x3xi32>)
    -> (tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>)
  %par1 = "stablehlo.concatenate"(%pars1#0, %pars1#1, %pars1#2, %pars1#3) {
    dimension = 0 : i64
  } : (tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>, tensor<2x12xi32>)
    -> tensor<8x12xi32>
  check.expect_eq %seq1, %par1 : tensor<8x12xi32>

  // === Test 2: Partial manual axes + indivisible free-axis padding + outer slice ===
  %i0_2 = stablehlo.iota dim = 0 : tensor<6x4xi32>
  %i1_2 = stablehlo.iota dim = 1 : tensor<6x4xi32>
  %c10_2 = stablehlo.constant dense<10> : tensor<6x4xi32>
  %c1_2 = stablehlo.constant dense<1> : tensor<6x4xi32>
  %t0_2 = stablehlo.multiply %i0_2, %c10_2 : tensor<6x4xi32>
  %t1_2 = stablehlo.add %t0_2, %i1_2 : tensor<6x4xi32>
  %in2 = stablehlo.add %t1_2, %c1_2 : tensor<6x4xi32>

  %s2_00 = stablehlo.slice %in2 [0:3, 0:2] : (tensor<6x4xi32>) -> tensor<3x2xi32>
  %s2_01 = stablehlo.slice %in2 [0:3, 2:4] : (tensor<6x4xi32>) -> tensor<3x2xi32>
  %s2_10 = stablehlo.slice %in2 [3:6, 0:2] : (tensor<6x4xi32>) -> tensor<3x2xi32>
  %s2_11 = stablehlo.slice %in2 [3:6, 2:4] : (tensor<6x4xi32>) -> tensor<3x2xi32>

  %seq2 = func.call @sequential_manual_partial_axes_indivisible(%in2)
    : (tensor<6x4xi32>) -> tensor<4x4xi32>
  %pars2:4 = "interpreter.run_parallel"(%s2_00, %s2_01, %s2_10, %s2_11) {
    programs = [[@parallel_manual_partial_axes_indivisible,
                 @parallel_manual_partial_axes_indivisible,
                 @parallel_manual_partial_axes_indivisible,
                 @parallel_manual_partial_axes_indivisible]]
  } : (tensor<3x2xi32>, tensor<3x2xi32>, tensor<3x2xi32>, tensor<3x2xi32>)
    -> (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>)
  %par2_r0 = "stablehlo.concatenate"(%pars2#0, %pars2#1) {dimension = 1 : i64}
    : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x4xi32>
  %par2_r1 = "stablehlo.concatenate"(%pars2#2, %pars2#3) {dimension = 1 : i64}
    : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x4xi32>
  %par2 = "stablehlo.concatenate"(%par2_r0, %par2_r1) {dimension = 0 : i64}
    : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<4x4xi32>
  check.expect_eq %seq2, %par2 : tensor<4x4xi32>

  return
}
