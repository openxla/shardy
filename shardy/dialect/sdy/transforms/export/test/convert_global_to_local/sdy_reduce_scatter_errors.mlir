// RUN: sdy_opt %s -sdy-convert-global-to-local='combine-multi-dimension-reduce-scatter=true' -split-input-file -verify-diagnostics

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

func.func @dynamic_non_scattered_dim(
    %arg0: tensor<6x?x28xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}]>})
    -> (tensor<6x?x28xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y"}]>}) {
  // expected-error @+2 {{'sdy.reduce_scatter' op dynamic shape not supported}}
  // expected-error @+1 {{failed to legalize operation 'sdy.reduce_scatter' that was explicitly marked illegal}}
  %0 = sdy.reduce_scatter [{"x"}, {}, {"y"}] %arg0 out_sharding=<@mesh_2_4, [{"x"}, {}, {"y"}]> : tensor<6x?x28xf32>
  return %0 : tensor<6x?x28xf32>
}

// -----

sdy.mesh @mesh_2_4 = <["x"=2, "y"=4]>

func.func @dynamic_scattered_dim(
    %arg0: tensor<?x5x28xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{}, {}, {}]>})
    -> (tensor<?x5x28xf32> {sdy.sharding = #sdy.sharding<@mesh_2_4, [{"x"}, {}, {"y"}]>}) {
  // expected-error @+2 {{'sdy.reduce_scatter' op dynamic shape not supported}}
  // expected-error @+1 {{failed to legalize operation 'sdy.reduce_scatter' that was explicitly marked illegal}}
  %0 = sdy.reduce_scatter [{"x"}, {}, {"y"}] %arg0 out_sharding=<@mesh_2_4, [{"x"}, {}, {"y"}]> : tensor<?x5x28xf32>
  return %0 : tensor<?x5x28xf32>
}
