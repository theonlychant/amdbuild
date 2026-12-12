#!/usr/bin/env sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sample_dir="$repo_root/cpp_samples"
python_dir="$repo_root/python_samples"
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT HUP INT TERM
cxx=${CXX:-g++}
python=${PYTHON:-python3}
flags='-std=c++17 -O2 -Wall -Wextra -Wpedantic'

"$cxx" $flags "$repo_root/logistic_regression.cpp" -o "$build_dir/logistic_regression"
"$cxx" $flags "$sample_dir/ridge_regression_qr.cpp" -o "$build_dir/ridge_regression_qr"
"$cxx" $flags "$sample_dir/antithetic_monte_carlo.cpp" -o "$build_dir/antithetic_monte_carlo"
"$cxx" $flags "$sample_dir/simplex_projection.cpp" -o "$build_dir/simplex_projection"
"$cxx" $flags "$sample_dir/quadratic_optimizers.cpp" -o "$build_dir/quadratic_optimizers"
"$cxx" $flags "$sample_dir/conjugate_gradient.cpp" -o "$build_dir/conjugate_gradient"
"$cxx" $flags "$sample_dir/kalman_filter_2d.cpp" -o "$build_dir/kalman_filter_2d"

"$build_dir/logistic_regression"
"$build_dir/ridge_regression_qr"
"$build_dir/antithetic_monte_carlo"
"$build_dir/simplex_projection"
"$build_dir/quadratic_optimizers"
"$build_dir/conjugate_gradient"
"$build_dir/kalman_filter_2d"
"$python" "$python_dir/conjugate_gradient.py"
"$python" "$python_dir/kalman_filter_2d.py"
"$python" "$python_dir/gaussian_mixture_discriminant.py"
"$python" "$python_dir/softmax_cross_entropy.py"
"$python" "$python_dir/simplex_projected_gradient.py"
"$python" "$python_dir/stochastic_optimizers.py"
printf '%s\n' 'All C++ and Python math checks passed.'