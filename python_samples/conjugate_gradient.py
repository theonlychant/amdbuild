"""Conjugate gradient for small, dense symmetric positive-definite examples."""

import math


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def matvec(matrix, vector):
    return [sum(value * vector[j] for j, value in enumerate(row)) for row in matrix]


def conjugate_gradient(matrix, rhs, tolerance=1e-10, max_iterations=1000):
    size = len(matrix)
    if size == 0 or len(rhs) != size or tolerance <= 0 or max_iterations <= 0:
        raise ValueError("invalid conjugate-gradient dimensions or options")
    if any(len(row) != size for row in matrix):
        raise ValueError("matrix must be square")
    if not all(math.isfinite(value) for row in matrix for value in row) or not all(
        math.isfinite(value) for value in rhs
    ):
        raise ValueError("input values must be finite")
    for i in range(size):
        for j in range(size):
            scale = max(1.0, abs(matrix[i][j]), abs(matrix[j][i]))
            if abs(matrix[i][j] - matrix[j][i]) > 1e-12 * scale:
                raise ValueError("conjugate gradient requires a symmetric matrix")

    solution = [0.0] * size
    residual = list(rhs)
    direction = list(residual)
    residual_squared = dot(residual, residual)
    rhs_norm = math.sqrt(residual_squared)
    if rhs_norm == 0:
        return solution, 0, 0.0

    for iteration in range(1, max_iterations + 1):
        product = matvec(matrix, direction)
        curvature = dot(direction, product)
        if not math.isfinite(curvature) or curvature <= 0:
            raise ValueError("matrix is not positive definite along the search direction")
        step = residual_squared / curvature
        solution = [x + step * p for x, p in zip(solution, direction)]
        residual = [r - step * value for r, value in zip(residual, product)]
        next_residual_squared = dot(residual, residual)
        relative_residual = math.sqrt(next_residual_squared) / rhs_norm
        if relative_residual <= tolerance:
            return solution, iteration, relative_residual
        direction_scale = next_residual_squared / residual_squared
        direction = [r + direction_scale * p for r, p in zip(residual, direction)]
        residual_squared = next_residual_squared

    raise RuntimeError("conjugate gradient did not converge within max_iterations")


def main():
    matrix = [
        [4.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 1.0, 0.0],
        [0.0, 1.0, 2.0, 0.5],
        [0.0, 0.0, 0.5, 2.0],
    ]
    expected = [1.0, -2.0, 0.5, 3.0]
    rhs = matvec(matrix, expected)
    solution, iterations, relative_residual = conjugate_gradient(matrix, rhs)
    assert max(abs(x - y) for x, y in zip(solution, expected)) < 1e-9
    assert relative_residual < 1e-10
    zero_solution, zero_iterations, zero_residual = conjugate_gradient(matrix, [0.0] * 4)
    assert zero_solution == [0.0] * 4 and zero_iterations == 0 and zero_residual == 0.0
    print(
        f"Python conjugate gradient checks passed in {iterations} iterations; "
        f"relative residual {relative_residual:.3e}"
    )


if __name__ == "__main__":
    main()