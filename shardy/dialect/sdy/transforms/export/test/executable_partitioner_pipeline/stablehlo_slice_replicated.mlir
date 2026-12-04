// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh = <["a"=2, "b"=2]>

func.func @parallel_slice_replicated(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}]>})
  -> (tensor<3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %0 = stablehlo.slice %arg0 [0:3]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"b"}]>]>} : (tensor<8xi32>) -> tensor<3xi32>
  %1 = sdy.all_gather [{"b"}] %0 out_sharding=<@mesh, [{}]> : tensor<3xi32>
  return %1 : tensor<3xi32>
}

func.func @sequential_slice_replicated(%arg0: tensor<8xi32>) -> tensor<3xi32> {
  %0 = stablehlo.slice %arg0 [0:3] : (tensor<8xi32>) -> tensor<3xi32>
  return %0 : tensor<3xi32>
}

func.func @parallel_slice_replicated_single_shard(
  %arg0: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}]>})
  -> (tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %0 = stablehlo.slice %arg0 [4:8]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"b"}]>]>} : (tensor<8xi32>) -> tensor<4xi32>
  %1 = sdy.reshard %0 <@mesh, [{}]> : tensor<4xi32>
  return %1 : tensor<4xi32>
}

func.func @sequential_slice_replicated_single_shard(%arg0: tensor<8xi32>) -> tensor<4xi32> {
  %0 = stablehlo.slice %arg0 [4:8] : (tensor<8xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Dim 0 reads all of shard 1 and dim 1 reads part of shard 1.
func.func @parallel_slice_replicated_both_dims(
  %arg0: tensor<4x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>})
  -> (tensor<2x2xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
  %0 = stablehlo.slice %arg0 [2:4, 4:6]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"a"}, {"b"}]>]>} : (tensor<4x6xi32>) -> tensor<2x2xi32>
  %1 = sdy.reshard %0 <@mesh, [{}, {}]> : tensor<2x2xi32>
  return %1 : tensor<2x2xi32>
}

func.func @sequential_slice_replicated_both_dims(%arg0: tensor<4x6xi32>) -> tensor<2x2xi32> {
  %0 = stablehlo.slice %arg0 [2:4, 4:6] : (tensor<4x6xi32>) -> tensor<2x2xi32>
  return %0 : tensor<2x2xi32>
}

func.func @parallel_slice_replicated_complex(
  %arg0: tensor<8xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{"b"}]>})
  -> (tensor<4xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %0 = stablehlo.slice %arg0 [4:8]
    {sdy.sharding = #sdy.sharding_per_value<[#sdy.sharding<@mesh, [{"b"}]>]>} : (tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %1 = sdy.reshard %0 <@mesh, [{}]> : tensor<4xcomplex<f32>>
  return %1 : tensor<4xcomplex<f32>>
}

func.func @sequential_slice_replicated_complex(%arg0: tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
  %0 = stablehlo.slice %arg0 [4:8] : (tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  return %0 : tensor<4xcomplex<f32>>
}

//--- part2.mlir

func.func @main() {
  %input = stablehlo.constant dense<[1, 2, 3, 4, 5, 6, 7, 8]> : tensor<8xi32>

  %seq = func.call @sequential_slice_replicated(%input) : (tensor<8xi32>) -> tensor<3xi32>

  // Slice input into 2 shards of size 4.
  %s0 = "stablehlo.slice"(%input) {start_indices = array<i64: 0>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<8xi32>) -> tensor<4xi32>
  %s1 = "stablehlo.slice"(%input) {start_indices = array<i64: 4>, limit_indices = array<i64: 8>, strides = array<i64: 1>} : (tensor<8xi32>) -> tensor<4xi32>

  %res:4 = "interpreter.run_parallel"(%s0, %s1, %s0, %s1) {
    programs = [[@parallel_slice_replicated, @parallel_slice_replicated, @parallel_slice_replicated, @parallel_slice_replicated]]
  } : (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) -> (tensor<3xi32>, tensor<3xi32>, tensor<3xi32>, tensor<3xi32>)

  "check.expect_eq"(%res#0, %seq) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res#1, %seq) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res#2, %seq) : (tensor<3xi32>, tensor<3xi32>) -> ()
  "check.expect_eq"(%res#3, %seq) : (tensor<3xi32>, tensor<3xi32>) -> ()

  %seq_full = func.call @sequential_slice_replicated_single_shard(%input) : (tensor<8xi32>) -> tensor<4xi32>
  %res_full:4 = "interpreter.run_parallel"(%s0, %s1, %s0, %s1) {
    programs = [[@parallel_slice_replicated_single_shard, @parallel_slice_replicated_single_shard, @parallel_slice_replicated_single_shard, @parallel_slice_replicated_single_shard]]
  } : (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>)

  "check.expect_eq"(%res_full#0, %seq_full) : (tensor<4xi32>, tensor<4xi32>) -> ()
  "check.expect_eq"(%res_full#1, %seq_full) : (tensor<4xi32>, tensor<4xi32>) -> ()
  "check.expect_eq"(%res_full#2, %seq_full) : (tensor<4xi32>, tensor<4xi32>) -> ()
  "check.expect_eq"(%res_full#3, %seq_full) : (tensor<4xi32>, tensor<4xi32>) -> ()

  %input_2d_seq = stablehlo.iota dim = 0 : tensor<24xi32>
  %input_2d = stablehlo.reshape %input_2d_seq : (tensor<24xi32>) -> tensor<4x6xi32>
  %seq_2d = func.call @sequential_slice_replicated_both_dims(%input_2d) : (tensor<4x6xi32>) -> tensor<2x2xi32>

  // Slice input into 2x2 shards of size 2x3.
  %q0 = "stablehlo.slice"(%input_2d) {start_indices = array<i64: 0, 0>, limit_indices = array<i64: 2, 3>, strides = array<i64: 1, 1>} : (tensor<4x6xi32>) -> tensor<2x3xi32>
  %q1 = "stablehlo.slice"(%input_2d) {start_indices = array<i64: 0, 3>, limit_indices = array<i64: 2, 6>, strides = array<i64: 1, 1>} : (tensor<4x6xi32>) -> tensor<2x3xi32>
  %q2 = "stablehlo.slice"(%input_2d) {start_indices = array<i64: 2, 0>, limit_indices = array<i64: 4, 3>, strides = array<i64: 1, 1>} : (tensor<4x6xi32>) -> tensor<2x3xi32>
  %q3 = "stablehlo.slice"(%input_2d) {start_indices = array<i64: 2, 3>, limit_indices = array<i64: 4, 6>, strides = array<i64: 1, 1>} : (tensor<4x6xi32>) -> tensor<2x3xi32>

  %res_2d:4 = "interpreter.run_parallel"(%q0, %q1, %q2, %q3) {
    programs = [[@parallel_slice_replicated_both_dims, @parallel_slice_replicated_both_dims, @parallel_slice_replicated_both_dims, @parallel_slice_replicated_both_dims]]
  } : (tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>, tensor<2x3xi32>) -> (tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2x2xi32>)

  "check.expect_eq"(%res_2d#0, %seq_2d) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res_2d#1, %seq_2d) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res_2d#2, %seq_2d) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()
  "check.expect_eq"(%res_2d#3, %seq_2d) : (tensor<2x2xi32>, tensor<2x2xi32>) -> ()

  %input_re = stablehlo.convert %input : (tensor<8xi32>) -> tensor<8xf32>
  %input_im = stablehlo.negate %input_re : tensor<8xf32>
  %input_c = stablehlo.complex %input_re, %input_im : tensor<8xcomplex<f32>>
  %seq_c = func.call @sequential_slice_replicated_complex(%input_c) : (tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %c0 = "stablehlo.slice"(%input_c) {start_indices = array<i64: 0>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>>
  %c1 = "stablehlo.slice"(%input_c) {start_indices = array<i64: 4>, limit_indices = array<i64: 8>, strides = array<i64: 1>} : (tensor<8xcomplex<f32>>) -> tensor<4xcomplex<f32>>

  %res_c:4 = "interpreter.run_parallel"(%c0, %c1, %c0, %c1) {
    programs = [[@parallel_slice_replicated_complex, @parallel_slice_replicated_complex, @parallel_slice_replicated_complex, @parallel_slice_replicated_complex]]
  } : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>)

  "check.expect_eq"(%res_c#0, %seq_c) : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> ()
  "check.expect_eq"(%res_c#1, %seq_c) : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> ()
  "check.expect_eq"(%res_c#2, %seq_c) : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> ()
  "check.expect_eq"(%res_c#3, %seq_c) : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> ()

  return
}
