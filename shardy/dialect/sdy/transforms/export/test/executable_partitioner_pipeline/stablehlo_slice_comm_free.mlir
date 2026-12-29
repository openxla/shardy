// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @mesh_x3 = <["x"=3]>
sdy.mesh @mesh_x4 = <["x"=4]>
sdy.mesh @mesh_2d = <["a"=2, "b"=2]>

func.func @parallel_slice_comm_free(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = stablehlo.slice %arg0 [0:4, 0:2]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>} : (tensor<4x4xi32>) -> tensor<4x2xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<4x2xi32>
  return %1 : tensor<4x2xi32>
}

func.func @sequential_slice_comm_free(%arg0: tensor<4x4xi32>) -> tensor<4x2xi32> {
  %0 = stablehlo.slice %arg0 [0:4, 0:2] : (tensor<4x4xi32>) -> tensor<4x2xi32>
  return %0 : tensor<4x2xi32>
}

// Communication-free strided indivisible [1:7:2] and single-element large
// stride [1:2:3] on 4 shards (sIn=2, sOut=1).
func.func @parallel_slice_comm_free_4shards(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh_x4, [{"x"}]>})
  -> (tensor<3xi32> {sdy.sharding = #sdy.sharding<@mesh_x4, [{}]>},
      tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh_x4, [{}]>}) {
  %0 = stablehlo.slice %arg0 [1:7:2]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_x4, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<3xi32>
  %1 = sdy.reshard %0 <@mesh_x4, [{}]> : tensor<3xi32>
  %2 = stablehlo.slice %arg0 [1:2:3]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_x4, [{"x"}]>]>} : (tensor<8xi32>) -> tensor<1xi32>
  %3 = sdy.reshard %2 <@mesh_x4, [{}]> : tensor<1xi32>
  return %1, %3 : tensor<3xi32>, tensor<1xi32>
}

func.func @sequential_slice_comm_free_4shards(%arg0: tensor<8xi32>) -> (tensor<3xi32>, tensor<1xi32>) {
  %0 = stablehlo.slice %arg0 [1:7:2] : (tensor<8xi32>) -> tensor<3xi32>
  %1 = stablehlo.slice %arg0 [1:2:3] : (tensor<8xi32>) -> tensor<1xi32>
  return %0, %1 : tensor<3xi32>, tensor<1xi32>
}

// Non-uniform communication-free slice [1:7, 0:4] (delta < 0) and non-uniform
// strided slice [0:10:3] (delta > 0) on 2 shards.
func.func @parallel_slice_comm_free_non_uniform(
  %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
  %arg1: tensor<10xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
  -> (tensor<6x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
      tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %0 = stablehlo.slice %arg0 [1:7, 0:4]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}, {}]>]>} : (tensor<8x4xi32>) -> tensor<6x4xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<6x4xi32>
  %2 = stablehlo.slice %arg1 [0:10:3]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"x"}]>]>} : (tensor<10xi32>) -> tensor<4xi32>
  %3 = sdy.reshard %2 <@mesh, [{}]> : tensor<4xi32>
  return %1, %3 : tensor<6x4xi32>, tensor<4xi32>
}

func.func @sequential_slice_comm_free_non_uniform(
  %arg0: tensor<8x4xi32>, %arg1: tensor<10xi32>) -> (tensor<6x4xi32>, tensor<4xi32>) {
  %0 = stablehlo.slice %arg0 [1:7, 0:4] : (tensor<8x4xi32>) -> tensor<6x4xi32>
  %1 = stablehlo.slice %arg1 [0:10:3] : (tensor<10xi32>) -> tensor<4xi32>
  return %0, %1 : tensor<6x4xi32>, tensor<4xi32>
}

// Indivisible non-uniform communication-free slice [2:6] on 3 shards (sIn=4,
// sOut=2): shard 0 reads [2:4], shard 1 reads [0:2], shard 2 is inactive.
func.func @parallel_slice_comm_free_inactive_shard(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_x3, [{"x"}]>})
  -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh_x3, [{}]>}) {
  %0 = stablehlo.slice %arg0 [2:6]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_x3, [{"x"}]>]>} : (tensor<12xi32>) -> tensor<4xi32>
  %1 = sdy.reshard %0 <@mesh_x3, [{}]> : tensor<4xi32>
  return %1 : tensor<4xi32>
}

func.func @sequential_slice_comm_free_inactive_shard(%arg0: tensor<12xi32>) -> tensor<4xi32> {
  %0 = stablehlo.slice %arg0 [2:6] : (tensor<12xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Mixed 2D slice: dim 0 is non-uniform comm-free [1:7] while dim 1 requires
// HALO exchange [1:4], plus nonzero-start static local slice [1:2, 1:4].
func.func @parallel_slice_comm_free_mixed_2d(
  %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2d, [{"a"}, {"b"}]>})
  -> (tensor<6x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2d, [{}, {}]>},
      tensor<1x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2d, [{}, {}]>}) {
  %0 = stablehlo.slice %arg0 [1:7, 1:4]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2d, [{"a"}, {"b"}]>]>} : (tensor<8x4xi32>) -> tensor<6x3xi32>
  %1 = sdy.reshard %0 <@mesh_2d, [{}, {}]> : tensor<6x3xi32>
  %2 = stablehlo.slice %arg0 [1:2, 1:4]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh_2d, [{"a"}, {"b"}]>]>} : (tensor<8x4xi32>) -> tensor<1x3xi32>
  %3 = sdy.reshard %2 <@mesh_2d, [{}, {}]> : tensor<1x3xi32>
  return %1, %3 : tensor<6x3xi32>, tensor<1x3xi32>
}

func.func @sequential_slice_comm_free_mixed_2d(%arg0: tensor<8x4xi32>) -> (tensor<6x3xi32>, tensor<1x3xi32>) {
  %0 = stablehlo.slice %arg0 [1:7, 1:4] : (tensor<8x4xi32>) -> tensor<6x3xi32>
  %1 = stablehlo.slice %arg0 [1:2, 1:4] : (tensor<8x4xi32>) -> tensor<1x3xi32>
  return %0, %1 : tensor<6x3xi32>, tensor<1x3xi32>
}

//--- part2.mlir

func.func @main() {
  %input_seq = stablehlo.iota dim = 0 : tensor<16xi32>
  %input = stablehlo.reshape %input_seq : (tensor<16xi32>) -> tensor<4x4xi32>

  %seq = func.call @sequential_slice_comm_free(%input) : (tensor<4x4xi32>) -> tensor<4x2xi32>

  // Slice input into 2 shards of size 2x4.
  %s0 = "stablehlo.slice"(%input) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<2x4xi32>
  %s1 = "stablehlo.slice"(%input) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<2x4xi32>

  %res:2 = "interpreter.run_parallel"(%s0, %s1) {
    programs = [[@parallel_slice_comm_free, @parallel_slice_comm_free]]
  } : (tensor<2x4xi32>, tensor<2x4xi32>) -> (tensor<4x2xi32>, tensor<4x2xi32>)

  "check.expect_eq"(%res#0, %seq) : (tensor<4x2xi32>, tensor<4x2xi32>) -> ()
  "check.expect_eq"(%res#1, %seq) : (tensor<4x2xi32>, tensor<4x2xi32>) -> ()

  // Test 4-shard strided indivisible and single-element large stride.
  %in8 = stablehlo.iota dim = 0 : tensor<8xi32>
  %seq4:2 = func.call @sequential_slice_comm_free_4shards(%in8) : (tensor<8xi32>) -> (tensor<3xi32>, tensor<1xi32>)
  %a0 = "stablehlo.slice"(%in8) {start_indices = array<i64: 0>, limit_indices = array<i64: 2>, strides = array<i64: 1>} : (tensor<8xi32>) -> tensor<2xi32>
  %a1 = "stablehlo.slice"(%in8) {start_indices = array<i64: 2>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<8xi32>) -> tensor<2xi32>
  %a2 = "stablehlo.slice"(%in8) {start_indices = array<i64: 4>, limit_indices = array<i64: 6>, strides = array<i64: 1>} : (tensor<8xi32>) -> tensor<2xi32>
  %a3 = "stablehlo.slice"(%in8) {start_indices = array<i64: 6>, limit_indices = array<i64: 8>, strides = array<i64: 1>} : (tensor<8xi32>) -> tensor<2xi32>
  %res4:8 = "interpreter.run_parallel"(%a0, %a1, %a2, %a3) {
    programs = [[@parallel_slice_comm_free_4shards, @parallel_slice_comm_free_4shards, @parallel_slice_comm_free_4shards, @parallel_slice_comm_free_4shards]]
  } : (tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) -> (tensor<3xi32>, tensor<1xi32>, tensor<3xi32>, tensor<1xi32>, tensor<3xi32>, tensor<1xi32>, tensor<3xi32>, tensor<1xi32>)
  "check.expect_eq"(%res4#0, %seq4#0) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res4#1, %seq4#1) : (tensor<1xi32>, tensor<1xi32>) -> ()
  "check.expect_eq"(%res4#2, %seq4#0) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res4#3, %seq4#1) : (tensor<1xi32>, tensor<1xi32>) -> ()
  "check.expect_eq"(%res4#4, %seq4#0) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res4#5, %seq4#1) : (tensor<1xi32>, tensor<1xi32>) -> ()
  "check.expect_eq"(%res4#6, %seq4#0) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res4#7, %seq4#1) : (tensor<1xi32>, tensor<1xi32>) -> ()

  // Test 2-shard non-uniform (delta < 0 and delta > 0 with stride > 1).
  %in32 = stablehlo.iota dim = 0 : tensor<32xi32>
  %in8x4 = stablehlo.reshape %in32 : (tensor<32xi32>) -> tensor<8x4xi32>
  %in10 = stablehlo.iota dim = 0 : tensor<10xi32>
  %seq_nu:2 = func.call @sequential_slice_comm_free_non_uniform(%in8x4, %in10) : (tensor<8x4xi32>, tensor<10xi32>) -> (tensor<6x4xi32>, tensor<4xi32>)
  %b0 = "stablehlo.slice"(%in8x4) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x4xi32>
  %b1 = "stablehlo.slice"(%in8x4) {start_indices = array<i64: 4, 0>, limit_indices = array<i64: 8, 4>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x4xi32>
  %c0 = "stablehlo.slice"(%in10) {start_indices = array<i64: 0>, limit_indices = array<i64: 5>, strides = array<i64: 1>} : (tensor<10xi32>) -> tensor<5xi32>
  %c1 = "stablehlo.slice"(%in10) {start_indices = array<i64: 5>, limit_indices = array<i64: 10>, strides = array<i64: 1>} : (tensor<10xi32>) -> tensor<5xi32>
  %res_nu:4 = "interpreter.run_parallel"(%b0, %c0, %b1, %c1) {
    programs = [[@parallel_slice_comm_free_non_uniform, @parallel_slice_comm_free_non_uniform]]
  } : (tensor<4x4xi32>, tensor<5xi32>, tensor<4x4xi32>, tensor<5xi32>) -> (tensor<6x4xi32>, tensor<4xi32>, tensor<6x4xi32>, tensor<4xi32>)
  "check.expect_eq"(%res_nu#0, %seq_nu#0) : (tensor<6x4xi32>, tensor<6x4xi32>) -> ()
  "check.expect_eq"(%res_nu#1, %seq_nu#1) : (tensor<4xi32>, tensor<4xi32>) -> ()
  "check.expect_eq"(%res_nu#2, %seq_nu#0) : (tensor<6x4xi32>, tensor<6x4xi32>) -> ()
  "check.expect_eq"(%res_nu#3, %seq_nu#1) : (tensor<4xi32>, tensor<4xi32>) -> ()

  // Test 3-shard indivisible non-uniform with inactive shard 2.
  %in12 = stablehlo.iota dim = 0 : tensor<12xi32>
  %seq3 = func.call @sequential_slice_comm_free_inactive_shard(%in12) : (tensor<12xi32>) -> tensor<4xi32>
  %d0 = "stablehlo.slice"(%in12) {start_indices = array<i64: 0>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<4xi32>
  %d1 = "stablehlo.slice"(%in12) {start_indices = array<i64: 4>, limit_indices = array<i64: 8>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<4xi32>
  %d2 = "stablehlo.slice"(%in12) {start_indices = array<i64: 8>, limit_indices = array<i64: 12>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<4xi32>
  %res3:3 = "interpreter.run_parallel"(%d0, %d1, %d2) {
    programs = [[@parallel_slice_comm_free_inactive_shard, @parallel_slice_comm_free_inactive_shard, @parallel_slice_comm_free_inactive_shard]]
  } : (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>)
  "check.expect_eq"(%res3#0, %seq3) : (tensor<4xi32>, tensor<4xi32>) -> ()
  "check.expect_eq"(%res3#1, %seq3) : (tensor<4xi32>, tensor<4xi32>) -> ()
  "check.expect_eq"(%res3#2, %seq3) : (tensor<4xi32>, tensor<4xi32>) -> ()

  // Test 2D mixed comm-free dim 0 + HALO dim 1.
  %seq2d:2 = func.call @sequential_slice_comm_free_mixed_2d(%in8x4) : (tensor<8x4xi32>) -> (tensor<6x3xi32>, tensor<1x3xi32>)
  %e0 = "stablehlo.slice"(%in8x4) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 4, 2>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x2xi32>
  %e1 = "stablehlo.slice"(%in8x4) {start_indices = array<i64: 0, 2>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x2xi32>
  %e2 = "stablehlo.slice"(%in8x4) {start_indices = array<i64: 4, 0>, limit_indices = array<i64: 8, 2>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x2xi32>
  %e3 = "stablehlo.slice"(%in8x4) {start_indices = array<i64: 4, 2>, limit_indices = array<i64: 8, 4>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x2xi32>
  %res2d:8 = "interpreter.run_parallel"(%e0, %e1, %e2, %e3) {
    programs = [[@parallel_slice_comm_free_mixed_2d, @parallel_slice_comm_free_mixed_2d, @parallel_slice_comm_free_mixed_2d, @parallel_slice_comm_free_mixed_2d]]
  } : (tensor<4x2xi32>, tensor<4x2xi32>, tensor<4x2xi32>, tensor<4x2xi32>) -> (tensor<6x3xi32>, tensor<1x3xi32>, tensor<6x3xi32>, tensor<1x3xi32>, tensor<6x3xi32>, tensor<1x3xi32>, tensor<6x3xi32>, tensor<1x3xi32>)
  "check.expect_eq"(%res2d#0, %seq2d#0) : (tensor<6x3xi32>, tensor<6x3xi32>) -> ()
  "check.expect_eq"(%res2d#1, %seq2d#1) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()
  "check.expect_eq"(%res2d#2, %seq2d#0) : (tensor<6x3xi32>, tensor<6x3xi32>) -> ()
  "check.expect_eq"(%res2d#3, %seq2d#1) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()
  "check.expect_eq"(%res2d#4, %seq2d#0) : (tensor<6x3xi32>, tensor<6x3xi32>) -> ()
  "check.expect_eq"(%res2d#5, %seq2d#1) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()
  "check.expect_eq"(%res2d#6, %seq2d#0) : (tensor<6x3xi32>, tensor<6x3xi32>) -> ()
  "check.expect_eq"(%res2d#7, %seq2d#1) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()

  return
}
