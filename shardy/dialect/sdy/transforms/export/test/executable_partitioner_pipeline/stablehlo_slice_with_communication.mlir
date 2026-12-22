// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @mesh_2d = <["a"=2, "b"=2]>

func.func @parallel_slice_with_communication(
  %arg0: tensor<8x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
  -> (tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = stablehlo.slice %arg0 [1:5, 0:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<8x4xi32>) -> tensor<4x4xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<4x4xi32>
  return %1 : tensor<4x4xi32>
}

func.func @sequential_slice_with_communication(%arg0: tensor<8x4xi32>) -> tensor<4x4xi32> {
  %0 = stablehlo.slice %arg0 [1:5, 0:4] : (tensor<8x4xi32>) -> tensor<4x4xi32>
  return %0 : tensor<4x4xi32>
}

func.func @parallel_slice_comm_free_to_one_and_comm(
  %arg0: tensor<4x4xi32> {sdy.sharding = #sdy.sharding<@mesh_2d, [{"a"}, {"b"}]>})
  -> (tensor<1x3xi32> {sdy.sharding = #sdy.sharding<@mesh_2d, [{}, {}]>}) {
  %0 = stablehlo.slice %arg0 [0:1, 1:4]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_2d, [{"a"}, {"b"}]>]>} : (tensor<4x4xi32>) -> tensor<1x3xi32>
  %1 = sdy.reshard %0 <@mesh_2d, [{}, {}]> : tensor<1x3xi32>
  return %1 : tensor<1x3xi32>
}

func.func @sequential_slice_comm_free_to_one_and_comm(%arg0: tensor<4x4xi32>) -> tensor<1x3xi32> {
  %0 = stablehlo.slice %arg0 [0:1, 1:4] : (tensor<4x4xi32>) -> tensor<1x3xi32>
  return %0 : tensor<1x3xi32>
}

// Use sdy.all_gather (not sdy.reshard) so single-source 1-hop slices stay on
// single-source lowering instead of all-reduce replication: source_zero [0:2],
// nonzero_source [62:64], no_remote_targets [1:2], all_targets_remote [63:64].
func.func @parallel_slice_single_source_one_hop(
  %arg0: tensor<64xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
  -> (tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
      tensor<2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
      tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
      tensor<1xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %0 = stablehlo.slice %arg0 [0:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<64xi32>) -> tensor<2xi32>
  %1 = sdy.all_gather [{"x"}] %0 out_sharding=<@mesh, [{}]> : tensor<2xi32>
  %2 = stablehlo.slice %arg0 [62:64] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<64xi32>) -> tensor<2xi32>
  %3 = sdy.all_gather [{"x"}] %2 out_sharding=<@mesh, [{}]> : tensor<2xi32>
  %4 = stablehlo.slice %arg0 [1:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<64xi32>) -> tensor<1xi32>
  %5 = sdy.all_gather [{"x"}] %4 out_sharding=<@mesh, [{}]> : tensor<1xi32>
  %6 = stablehlo.slice %arg0 [63:64] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<64xi32>) -> tensor<1xi32>
  %7 = sdy.all_gather [{"x"}] %6 out_sharding=<@mesh, [{}]> : tensor<1xi32>
  return %1, %3, %5, %7 : tensor<2xi32>, tensor<2xi32>, tensor<1xi32>, tensor<1xi32>
}

func.func @sequential_slice_single_source_one_hop(%arg0: tensor<64xi32>) -> (tensor<2xi32>, tensor<2xi32>, tensor<1xi32>, tensor<1xi32>) {
  %0 = stablehlo.slice %arg0 [0:2] : (tensor<64xi32>) -> tensor<2xi32>
  %1 = stablehlo.slice %arg0 [62:64] : (tensor<64xi32>) -> tensor<2xi32>
  %2 = stablehlo.slice %arg0 [1:2] : (tensor<64xi32>) -> tensor<1xi32>
  %3 = stablehlo.slice %arg0 [63:64] : (tensor<64xi32>) -> tensor<1xi32>
  return %0, %1, %2, %3 : tensor<2xi32>, tensor<2xi32>, tensor<1xi32>, tensor<1xi32>
}

//--- part2.mlir

func.func @main() {
  %input_seq = stablehlo.iota dim = 0 : tensor<32xi32>
  %input = stablehlo.reshape %input_seq : (tensor<32xi32>) -> tensor<8x4xi32>

  %seq = func.call @sequential_slice_with_communication(%input) : (tensor<8x4xi32>) -> tensor<4x4xi32>

  // The input is sharded into 2 sub-tensors of size 4x4.
  %s0 = "stablehlo.slice"(%input) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x4xi32>
  %s1 = "stablehlo.slice"(%input) {start_indices = array<i64: 4, 0>, limit_indices = array<i64: 8, 4>, strides = array<i64: 1, 1>} : (tensor<8x4xi32>) -> tensor<4x4xi32>

  %res:2 = "interpreter.run_parallel"(%s0, %s1) {
    programs = [[@parallel_slice_with_communication, @parallel_slice_with_communication]]
  } : (tensor<4x4xi32>, tensor<4x4xi32>) -> (tensor<4x4xi32>, tensor<4x4xi32>)

  "check.expect_eq"(%res#0, %seq) : (tensor<4x4xi32>, tensor<4x4xi32>) -> ()
  "check.expect_eq"(%res#1, %seq) : (tensor<4x4xi32>, tensor<4x4xi32>) -> ()

  %input2_seq = stablehlo.iota dim = 0 : tensor<16xi32>
  %input2 = stablehlo.reshape %input2_seq : (tensor<16xi32>) -> tensor<4x4xi32>
  %seq2 = func.call @sequential_slice_comm_free_to_one_and_comm(%input2) : (tensor<4x4xi32>) -> tensor<1x3xi32>

  %s2_0 = "stablehlo.slice"(%input2) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 2>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<2x2xi32>
  %s2_1 = "stablehlo.slice"(%input2) {start_indices = array<i64: 0, 2>, limit_indices = array<i64: 2, 4>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<2x2xi32>
  %s2_2 = "stablehlo.slice"(%input2) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 4, 2>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<2x2xi32>
  %s2_3 = "stablehlo.slice"(%input2) {start_indices = array<i64: 2, 2>, limit_indices = array<i64: 4, 4>, strides = array<i64: 1, 1>} : (tensor<4x4xi32>) -> tensor<2x2xi32>

  %res2:4 = "interpreter.run_parallel"(%s2_0, %s2_1, %s2_2, %s2_3) {
    programs = [[@parallel_slice_comm_free_to_one_and_comm, @parallel_slice_comm_free_to_one_and_comm, @parallel_slice_comm_free_to_one_and_comm, @parallel_slice_comm_free_to_one_and_comm]]
  } : (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>) -> (tensor<1x3xi32>, tensor<1x3xi32>, tensor<1x3xi32>, tensor<1x3xi32>)

  "check.expect_eq"(%res2#0, %seq2) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()
  "check.expect_eq"(%res2#1, %seq2) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()
  "check.expect_eq"(%res2#2, %seq2) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()
  "check.expect_eq"(%res2#3, %seq2) : (tensor<1x3xi32>, tensor<1x3xi32>) -> ()

  %input3 = stablehlo.iota dim = 0 : tensor<64xi32>
  %p0 = "stablehlo.slice"(%input3) {start_indices = array<i64: 0>, limit_indices = array<i64: 32>, strides = array<i64: 1>} : (tensor<64xi32>) -> tensor<32xi32>
  %p1 = "stablehlo.slice"(%input3) {start_indices = array<i64: 32>, limit_indices = array<i64: 64>, strides = array<i64: 1>} : (tensor<64xi32>) -> tensor<32xi32>

  %seq3:4 = func.call @sequential_slice_single_source_one_hop(%input3) : (tensor<64xi32>) -> (tensor<2xi32>, tensor<2xi32>, tensor<1xi32>, tensor<1xi32>)
  %res3:8 = "interpreter.run_parallel"(%p0, %p1) {
    programs = [[@parallel_slice_single_source_one_hop, @parallel_slice_single_source_one_hop]]
  } : (tensor<32xi32>, tensor<32xi32>) -> (tensor<2xi32>, tensor<2xi32>, tensor<1xi32>, tensor<1xi32>, tensor<2xi32>, tensor<2xi32>, tensor<1xi32>, tensor<1xi32>)
  "check.expect_eq"(%res3#0, %seq3#0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res3#1, %seq3#1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res3#2, %seq3#2) : (tensor<1xi32>, tensor<1xi32>) -> ()
  "check.expect_eq"(%res3#3, %seq3#3) : (tensor<1xi32>, tensor<1xi32>) -> ()
  "check.expect_eq"(%res3#4, %seq3#0) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res3#5, %seq3#1) : (tensor<2xi32>, tensor<2xi32>) -> ()
  "check.expect_eq"(%res3#6, %seq3#2) : (tensor<1xi32>, tensor<1xi32>) -> ()
  "check.expect_eq"(%res3#7, %seq3#3) : (tensor<1xi32>, tensor<1xi32>) -> ()

  return
}
