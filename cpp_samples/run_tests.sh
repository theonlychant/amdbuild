#!/usr/bin/env sh
set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sample_dir="$repo_root/cpp_samples"
python_dir="$repo_root/python_samples"
rust_dir="$repo_root/rust_samples"
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT HUP INT TERM
cxx=${CXX:-g++}
python=${PYTHON:-python3}
mode=${1:-quick}
quick_flags='-std=c++17 -O0 -Wall -Wextra -Wpedantic'
full_flags='-std=c++17 -O2 -Wall -Wextra -Wpedantic'

"$cxx" $quick_flags "$sample_dir/vector_math.cpp" -o "$build_dir/vector_math"
"$cxx" $quick_flags "$sample_dir/gradient_descent.cpp" -o "$build_dir/gradient_descent"
"$build_dir/vector_math"
"$build_dir/gradient_descent"
"$python" "$python_dir/basics.py"
"$python" "$python_dir/gradient_descent.py"

if command -v rustc >/dev/null 2>&1; then
	rustc --edition=2021 "$rust_dir/vector_math.rs" -o "$build_dir/rust_vector_math"
	rustc --edition=2021 "$rust_dir/gradient_descent.rs" -o "$build_dir/rust_gradient_descent"
	"$build_dir/rust_vector_math"
	"$build_dir/rust_gradient_descent"
else
	printf '%s\n' 'Rust checks skipped: rustc is not installed.'
fi

case "$mode" in
	quick|--quick)
		printf '%s\n' 'Quick checks passed.'
		;;
	all|--all)
		"$cxx" $full_flags "$repo_root/logistic_regression.cpp" -o "$build_dir/logistic_regression"
		"$cxx" $full_flags "$sample_dir/ridge_regression_qr.cpp" -o "$build_dir/ridge_regression_qr"
		"$cxx" $full_flags "$sample_dir/antithetic_monte_carlo.cpp" -o "$build_dir/antithetic_monte_carlo"
		"$cxx" $full_flags "$sample_dir/simplex_projection.cpp" -o "$build_dir/simplex_projection"
		"$cxx" $full_flags "$sample_dir/quadratic_optimizers.cpp" -o "$build_dir/quadratic_optimizers"
		"$cxx" $full_flags "$sample_dir/conjugate_gradient.cpp" -o "$build_dir/conjugate_gradient"
		"$cxx" $full_flags "$sample_dir/kalman_filter_2d.cpp" -o "$build_dir/kalman_filter_2d"
		"$cxx" $full_flags "$sample_dir/neural_network_calculus.cpp" -o "$build_dir/neural_network_calculus"

		"$build_dir/logistic_regression"
		"$build_dir/ridge_regression_qr"
		"$build_dir/antithetic_monte_carlo"
		"$build_dir/simplex_projection"
		"$build_dir/quadratic_optimizers"
		"$build_dir/conjugate_gradient"
		"$build_dir/kalman_filter_2d"
		"$build_dir/neural_network_calculus"
		"$python" "$python_dir/conjugate_gradient.py"
		"$python" "$python_dir/kalman_filter_2d.py"
		"$python" "$python_dir/gaussian_mixture_discriminant.py"
		"$python" "$python_dir/softmax_cross_entropy.py"
		"$python" "$python_dir/simplex_projected_gradient.py"
		"$python" "$python_dir/stochastic_optimizers.py"
		"$python" "$python_dir/neural_network_calculus.py"
		if command -v rustc >/dev/null 2>&1; then
			rustc --edition=2021 "$rust_dir/neural_network_calculus.rs" -o "$build_dir/rust_neural_network_calculus"
			"$build_dir/rust_neural_network_calculus"
		fi
		if "$python" -c 'import torch' >/dev/null 2>&1; then
			"$python" "$python_dir/pytorch_autograd.py"
		else
			printf '%s\n' 'PyTorch check skipped: install CPU PyTorch to run python_samples/pytorch_autograd.py.'
		fi
		printf '%s\n' 'Full C++, Python, and available Rust checks passed.'
		;;
	*)
		printf 'Usage: %s [quick|all]\n' "$0" >&2
		exit 2
		;;
esac