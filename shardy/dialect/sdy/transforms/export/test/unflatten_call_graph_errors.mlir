// RUN: sdy_opt %s -sdy-unflatten-call-graph='dedup-functions-fully=true verify-body-equivalence=true' -verify-diagnostics

// expected-error@+1 {{`dedup-functions-fully` and `verify-body-equivalence` cannot both be true}}
module {
  func.func @main(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    return %arg0 : tensor<8xf32>
  }
}
