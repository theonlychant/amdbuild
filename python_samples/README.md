# Python AI/ML Math Samples

These standard-library-only Python 3 examples complement the C++17 samples and cover selected topics from the five-week mathematics notes.

| Sample | Notes topic | Checks |
| --- | --- | --- |
| `conjugate_gradient.py` | Numerical linear algebra | SPD solve, known solution, relative residual |
| `kalman_filter_2d.py` | Gaussian conditioning | Constant-velocity prediction, Joseph covariance update |
| `gaussian_mixture_discriminant.py` | Multivariate probability | Shared-covariance discriminant and posterior probability |
| `softmax_cross_entropy.py` | Information theory and classification | Stable softmax, cross-entropy, central-difference gradient |
| `simplex_projected_gradient.py` | Convex constraints | Simplex projection, feasibility, and projected gradient |
| `stochastic_optimizers.py` | Stochastic optimization | SGD, momentum, and Adam on an ill-conditioned quadratic |
| `basics.py` | Vectors | Dot product and arithmetic mean |
| `gradient_descent.py` | Optimization | Minimize a one-dimensional quadratic |
| `neural_network_calculus.py` | Week 6: neural-network calculus | Two-layer backpropagation, VJPs, residual gradients, finite differences |
| `pytorch_autograd.py` | Week 6: automatic differentiation | Optional CPU autograd graph, VJP, and float precision comparison |

Run one script directly:

```sh
python3 python_samples/softmax_cross_entropy.py
```

Run the short beginner checks:

```sh
sh cpp_samples/run_tests.sh
```

Run every C++ and Python numerical check with `sh cpp_samples/run_tests.sh --all`.
