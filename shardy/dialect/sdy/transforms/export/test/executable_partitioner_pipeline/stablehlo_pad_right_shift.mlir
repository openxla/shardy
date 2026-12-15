// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=true
// RUN: %S/run_sdy_interpreter_test.sh %s %t --enable_halo_exchange=false

//--- part1.mlir

sdy.mesh @mesh = <["x"=2]>
sdy.mesh @mesh_x4 = <["x"=4]>
sdy.mesh @mesh_x6 = <["x"=6]>

func.func @parallel_pad_right_shift(
  %arg0: tensor<4xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
  -> (tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
  %c = stablehlo.constant dense<0> : tensor<i32>
  %0 = stablehlo.pad %arg0, %c, low = [3], high = [1], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xi32>, tensor<i32>) -> tensor<8xi32>
  %1 = sdy.reshard %0 <@mesh, [{}]> : tensor<8xi32>
  return %1 : tensor<8xi32>
}

func.func @sequential_pad_right_shift(%arg0: tensor<4xi32>, %arg1: tensor<i32>) -> tensor<8xi32> {
  %0 = stablehlo.pad %arg0, %arg1, low = [3], high = [1], interior = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<8xi32>
  return %0 : tensor<8xi32>
}

// Multi-hop non-zero padding with trimmed first and last segments (leftHops=2,
// trimStart=1, lastSegSize=1).
func.func @parallel_pad_nonzero_multihop_trimmed(
  %arg0: tensor<16xi32> {sdy.sharding = #sdy.sharding<@mesh_x4, [{"x"}]>})
  -> (tensor<20xi32> {sdy.sharding = #sdy.sharding<@mesh_x4, [{}]>}) {
  %c = stablehlo.constant dense<7> : tensor<i32>
  %0 = stablehlo.pad %arg0, %c, low = [7], high = [-3], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x4, [{"x"}]>]>} : (tensor<16xi32>, tensor<i32>) -> tensor<20xi32>
  %1 = sdy.reshard %0 <@mesh_x4, [{}]> : tensor<20xi32>
  return %1 : tensor<20xi32>
}

func.func @sequential_pad_nonzero_multihop_trimmed(%arg0: tensor<16xi32>, %arg1: tensor<i32>) -> tensor<20xi32> {
  %0 = stablehlo.pad %arg0, %arg1, low = [7], high = [-3], interior = [0] : (tensor<16xi32>, tensor<i32>) -> tensor<20xi32>
  return %0 : tensor<20xi32>
}

// Multi-hop non-zero padding with both left and right non-target masking
// (leftHops=1, rightHops=3).
func.func @parallel_pad_nonzero_multihop_both_sides(
  %arg0: tensor<12xi32> {sdy.sharding = #sdy.sharding<@mesh_x6, [{"x"}]>})
  -> (tensor<36xi32> {sdy.sharding = #sdy.sharding<@mesh_x6, [{}]>}) {
  %c = stablehlo.constant dense<7> : tensor<i32>
  %0 = stablehlo.pad %arg0, %c, low = [7], high = [17], interior = [0]
    {sdy.sharding = #sdy.sharding_per_value<[<@mesh_x6, [{"x"}]>]>} : (tensor<12xi32>, tensor<i32>) -> tensor<36xi32>
  %1 = sdy.reshard %0 <@mesh_x6, [{}]> : tensor<36xi32>
  return %1 : tensor<36xi32>
}

func.func @sequential_pad_nonzero_multihop_both_sides(%arg0: tensor<12xi32>, %arg1: tensor<i32>) -> tensor<36xi32> {
  %0 = stablehlo.pad %arg0, %arg1, low = [7], high = [17], interior = [0] : (tensor<12xi32>, tensor<i32>) -> tensor<36xi32>
  return %0 : tensor<36xi32>
}

//--- part2.mlir

func.func @main() {
  %c = stablehlo.constant dense<0> : tensor<i32>
  %input = stablehlo.constant dense<[1, 2, 3, 4]> : tensor<4xi32>

  %seq = func.call @sequential_pad_right_shift(%input, %c) : (tensor<4xi32>, tensor<i32>) -> tensor<8xi32>

  // Slice input into 2 shards of size 2.
  %s0 = "stablehlo.slice"(%input) {start_indices = array<i64: 0>, limit_indices = array<i64: 2>, strides = array<i64: 1>} : (tensor<4xi32>) -> tensor<2xi32>
  %s1 = "stablehlo.slice"(%input) {start_indices = array<i64: 2>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<4xi32>) -> tensor<2xi32>

  %res:2 = "interpreter.run_parallel"(%s0, %s1) {
    programs = [[@parallel_pad_right_shift, @parallel_pad_right_shift]]
  } : (tensor<2xi32>, tensor<2xi32>) -> (tensor<8xi32>, tensor<8xi32>)

  "check.expect_eq"(%res#0, %seq) : (tensor<8xi32>, tensor<8xi32>) -> ()
  "check.expect_eq"(%res#1, %seq) : (tensor<8xi32>, tensor<8xi32>) -> ()

  %c7 = stablehlo.constant dense<7> : tensor<i32>
  %in16 = stablehlo.constant dense<[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]> : tensor<16xi32>
  %seq16 = func.call @sequential_pad_nonzero_multihop_trimmed(%in16, %c7) : (tensor<16xi32>, tensor<i32>) -> tensor<20xi32>
  %t0 = "stablehlo.slice"(%in16) {start_indices = array<i64: 0>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<16xi32>) -> tensor<4xi32>
  %t1 = "stablehlo.slice"(%in16) {start_indices = array<i64: 4>, limit_indices = array<i64: 8>, strides = array<i64: 1>} : (tensor<16xi32>) -> tensor<4xi32>
  %t2 = "stablehlo.slice"(%in16) {start_indices = array<i64: 8>, limit_indices = array<i64: 12>, strides = array<i64: 1>} : (tensor<16xi32>) -> tensor<4xi32>
  %t3 = "stablehlo.slice"(%in16) {start_indices = array<i64: 12>, limit_indices = array<i64: 16>, strides = array<i64: 1>} : (tensor<16xi32>) -> tensor<4xi32>
  %res16:4 = "interpreter.run_parallel"(%t0, %t1, %t2, %t3) {
    programs = [[@parallel_pad_nonzero_multihop_trimmed, @parallel_pad_nonzero_multihop_trimmed, @parallel_pad_nonzero_multihop_trimmed, @parallel_pad_nonzero_multihop_trimmed]]
  } : (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) -> (tensor<20xi32>, tensor<20xi32>, tensor<20xi32>, tensor<20xi32>)
  "check.expect_eq"(%res16#0, %seq16) : (tensor<20xi32>, tensor<20xi32>) -> ()
  "check.expect_eq"(%res16#1, %seq16) : (tensor<20xi32>, tensor<20xi32>) -> ()
  "check.expect_eq"(%res16#2, %seq16) : (tensor<20xi32>, tensor<20xi32>) -> ()
  "check.expect_eq"(%res16#3, %seq16) : (tensor<20xi32>, tensor<20xi32>) -> ()

  %in12 = stablehlo.constant dense<[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]> : tensor<12xi32>
  %seq12 = func.call @sequential_pad_nonzero_multihop_both_sides(%in12, %c7) : (tensor<12xi32>, tensor<i32>) -> tensor<36xi32>
  %b0 = "stablehlo.slice"(%in12) {start_indices = array<i64: 0>, limit_indices = array<i64: 2>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<2xi32>
  %b1 = "stablehlo.slice"(%in12) {start_indices = array<i64: 2>, limit_indices = array<i64: 4>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<2xi32>
  %b2 = "stablehlo.slice"(%in12) {start_indices = array<i64: 4>, limit_indices = array<i64: 6>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<2xi32>
  %b3 = "stablehlo.slice"(%in12) {start_indices = array<i64: 6>, limit_indices = array<i64: 8>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<2xi32>
  %b4 = "stablehlo.slice"(%in12) {start_indices = array<i64: 8>, limit_indices = array<i64: 10>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<2xi32>
  %b5 = "stablehlo.slice"(%in12) {start_indices = array<i64: 10>, limit_indices = array<i64: 12>, strides = array<i64: 1>} : (tensor<12xi32>) -> tensor<2xi32>
  %res12:6 = "interpreter.run_parallel"(%b0, %b1, %b2, %b3, %b4, %b5) {
    programs = [[@parallel_pad_nonzero_multihop_both_sides, @parallel_pad_nonzero_multihop_both_sides, @parallel_pad_nonzero_multihop_both_sides, @parallel_pad_nonzero_multihop_both_sides, @parallel_pad_nonzero_multihop_both_sides, @parallel_pad_nonzero_multihop_both_sides]]
  } : (tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) -> (tensor<36xi32>, tensor<36xi32>, tensor<36xi32>, tensor<36xi32>, tensor<36xi32>, tensor<36xi32>)
  "check.expect_eq"(%res12#0, %seq12) : (tensor<36xi32>, tensor<36xi32>) -> ()
  "check.expect_eq"(%res12#1, %seq12) : (tensor<36xi32>, tensor<36xi32>) -> ()
  "check.expect_eq"(%res12#2, %seq12) : (tensor<36xi32>, tensor<36xi32>) -> ()
  "check.expect_eq"(%res12#3, %seq12) : (tensor<36xi32>, tensor<36xi32>) -> ()
  "check.expect_eq"(%res12#4, %seq12) : (tensor<36xi32>, tensor<36xi32>) -> ()
  "check.expect_eq"(%res12#5, %seq12) : (tensor<36xi32>, tensor<36xi32>) -> ()

  return
}
