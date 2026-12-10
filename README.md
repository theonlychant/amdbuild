# C++ AI/ML Math Samples

These dependency-free C++17 samples turn selected computational checks from the provided weeks 1-5 notes into runnable programs. Each program checks a mathematical property and exits nonzero if that check fails.

| Sample | Notes topic | Checks |
| --- | --- | --- |
| `ridge_regression_qr.cpp` | Week 1: least squares and conditioning | Householder QR solve, ridge stationarity, central-difference gradient |
| `antithetic_monte_carlo.cpp` | Week 2: Monte Carlo and variance reduction | Gaussian exponential expectation and antithetic variance reduction |
| `simplex_projection.cpp` | Week 4: constraints and KKT conditions | Nonnegativity, unit sum, known projection, and idempotence |
| `quadratic_optimizers.cpp` | Week 5: SGD, momentum, and Adam | Convergence on an ill-conditioned quadratic |
| `conjugate_gradient.cpp` | Week 1: numerical linear algebra | SPD validation, known solution, relative residual |
| `kalman_filter_2d.cpp` | Week 2: Gaussian conditioning | State tracking, symmetric positive covariance, uncertainty reduction |
| `../logistic_regression.cpp` | Weeks 3-5: logistic loss and AdamW | Stable cross-entropy, finite-difference gradient, validation run |

Matching standard-library-only Python references and checks live in `../python_samples/`.

Run the complete compile-and-check suite from the repository root:

```sh
sh cpp_samples/run_tests.sh
```

The runner checks both languages. Set `CXX` to select another C++17 compiler or `PYTHON` to select a Python 3 interpreter, for example `CXX=clang++ PYTHON=python3 sh cpp_samples/run_tests.sh`.

This is a portable CPU reference and educational test suite, not a production library or a HIP/ROCm implementation. For larger workloads, use a tested linear-algebra backend, define data and precision requirements, and benchmark a GPU implementation against these small reference checks.