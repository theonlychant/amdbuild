# Rust Samples

These short examples use only the Rust standard library:

- `vector_math.rs` computes a dot product and mean, with input checks.
- `gradient_descent.rs` minimizes a one-dimensional quadratic.
- `neural_network_calculus.rs` checks two-layer backpropagation, softmax cross-entropy, VJPs, residual gradients, and finite differences.

Compile and run one directly:

```sh
rustc --edition=2021 rust_samples/gradient_descent.rs -o /tmp/gradient_descent
/tmp/gradient_descent
```

The quick test suite runs these automatically when `rustc` is installed. No Cargo project or third-party crates are required.