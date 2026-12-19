# AI/ML Math Samples

This repository contains small AI/ML math examples in C++17, Python, and Rust. The beginner samples need no external libraries.

Run the quick checks, which compile just two small C++ programs:

```sh
sh cpp_samples/run_tests.sh
```

Run the full numerical suite when you need the advanced examples too:

```sh
sh cpp_samples/run_tests.sh --all
```

Rust examples are under `rust_samples/`; the test runner checks them when `rustc` is installed.

## Week 6

Week 6 examples cover a two-layer tanh network, reverse-mode backpropagation, softmax cross-entropy, VJPs, residual-block gradients, and finite-difference checks. See `cpp_samples/neural_network_calculus.cpp`, `rust_samples/neural_network_calculus.rs`, and `python_samples/neural_network_calculus.py`. The optional `python_samples/pytorch_autograd.py` also checks PyTorch graph semantics and compares float32 with float64 on CPU; it runs when PyTorch is installed.

The supplied correction for Problem 5 gives the gradient `(-0.2444221753, 1.1527388068)`. The Week 6 PDF and the Problem 5 expression were not present in the workspace, so this is recorded as a reference rather than recomputed by the examples.

The C++ samples below turn selected computational checks from the provided weeks 1-6 notes into runnable programs. Each program checks a mathematical property and exits nonzero if that check fails.

| Sample | Notes topic | Checks |
| --- | --- | --- |
| `ridge_regression_qr.cpp` | Week 1: least squares and conditioning | Householder QR solve, ridge stationarity, central-difference gradient |
| `antithetic_monte_carlo.cpp` | Week 2: Monte Carlo and variance reduction | Gaussian exponential expectation and antithetic variance reduction |
| `simplex_projection.cpp` | Week 4: constraints and KKT conditions | Nonnegativity, unit sum, known projection, and idempotence |
| `quadratic_optimizers.cpp` | Week 5: SGD, momentum, and Adam | Convergence on an ill-conditioned quadratic |
| `conjugate_gradient.cpp` | Week 1: numerical linear algebra | SPD validation, known solution, relative residual |
| `kalman_filter_2d.cpp` | Week 2: Gaussian conditioning | State tracking, symmetric positive covariance, uncertainty reduction |
| `../logistic_regression.cpp` | Weeks 3-5: logistic loss and AdamW | Stable cross-entropy, finite-difference gradient, validation run |
| `neural_network_calculus.cpp` | Week 6: neural-network calculus | Two-layer backprop, softmax, residual VJP, finite differences |

Matching standard-library-only Python references and checks live in `../python_samples/`.

The default test-runner mode is quick. The full compile-and-check suite is:

```sh
sh cpp_samples/run_tests.sh --all
```

Set `CXX` to select another C++17 compiler or `PYTHON` to select a Python 3 interpreter.

This is a portable CPU reference and educational test suite, not a production library or a HIP/ROCm implementation. For larger workloads, use a tested linear-algebra backend, define data and precision requirements, and benchmark a GPU implementation against these small reference checks.