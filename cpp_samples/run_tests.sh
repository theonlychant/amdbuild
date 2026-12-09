#!/usr/bin/env sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sample_dir="$repo_root/cpp_samples"
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT HUP INT TERM
cxx=${CXX:-g++}
flags='-std=c++17 -O2 -Wall -Wextra -Wpedantic'

"$cxx" $flags "$repo_root/logistic_regression.cpp" -o "$build_dir/logistic_regression"
"$cxx" $flags "$sample_dir/ridge_regression_qr.cpp" -o "$build_dir/ridge_regression_qr"
"$cxx" $flags "$sample_dir/antithetic_monte_carlo.cpp" -o "$build_dir/antithetic_monte_carlo"
"$cxx" $flags "$sample_dir/simplex_projection.cpp" -o "$build_dir/simplex_projection"
"$cxx" $flags "$sample_dir/quadratic_optimizers.cpp" -o "$build_dir/quadratic_optimizers"

"$build_dir/logistic_regression"
"$build_dir/ridge_regression_qr"
"$build_dir/antithetic_monte_carlo"
"$build_dir/simplex_projection"
"$build_dir/quadratic_optimizers"
printf '%s\n' 'All C++ math checks passed.'