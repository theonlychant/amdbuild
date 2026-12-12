"""Shared-covariance Gaussian classifier and log-likelihood checks."""

import math


def matvec(matrix, vector):
    return [sum(value * vector[j] for j, value in enumerate(row)) for row in matrix]


def solve(matrix, rhs):
    """Solve a small dense system with pivoted Gaussian elimination."""
    n = len(rhs)
    if n == 0 or any(len(row) != n for row in matrix) or len(matrix) != n:
        raise ValueError("matrix must be non-empty and square")
    augmented = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ValueError("covariance solve is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        for row in range(column + 1, n):
            factor = augmented[row][column] / augmented[column][column]
            for j in range(column, n + 1):
                augmented[row][j] -= factor * augmented[column][j]
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        result[i] = (augmented[i][n] - sum(augmented[i][j] * result[j]
                     for j in range(i + 1, n))) / augmented[i][i]
    return result


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def log_gaussian(x, mean, covariance):
    if len(x) != len(mean):
        raise ValueError("feature and mean dimensions differ")
    delta = [x[i] - mean[i] for i in range(len(x))]
    solved = solve(covariance, delta)
    exponent = -0.5 * dot(delta, solved)

    a = [row[:] for row in covariance]
    n = len(a)
    determinant = 1.0
    sign = 1.0
    for i in range(n):
        pivot = max(range(i, n), key=lambda row: abs(a[row][i]))
        if abs(a[pivot][i]) < 1e-14:
            raise ValueError("singular covariance")
        if pivot != i:
            a[i], a[pivot] = a[pivot], a[i]
            sign *= -1.0
        determinant *= a[i][i]
        for row in range(i + 1, n):
            factor = a[row][i] / a[i][i]
            for j in range(i, n):
                a[row][j] -= factor * a[i][j]
    determinant *= sign
    if determinant <= 0:
        raise ValueError("covariance is not positive definite")
    normalization = len(x) * math.log(2.0 * math.pi) + math.log(determinant)
    return exponent - 0.5 * normalization


def posterior_class_one(point, prior_one, mean0, mean1, covariance):
    log0 = math.log(1.0 - prior_one) + log_gaussian(point, mean0, covariance)
    log1 = math.log(prior_one) + log_gaussian(point, mean1, covariance)
    maximum = max(log0, log1)
    probability = 1.0 / (1.0 + math.exp(log0 - maximum) / math.exp(log1 - maximum))
    return probability


def main():
    covariance = [[1.0, 0.25], [0.25, 0.8]]
    mean0 = [-1.0, 0.0]
    mean1 = [1.0, 0.5]
    point = [0.0, 0.25]
    probability = posterior_class_one(point, 0.5, mean0, mean1, covariance)
    assert 0.0 <= probability <= 1.0
    log0 = log_gaussian(point, mean0, covariance)
    log1 = log_gaussian(point, mean1, covariance)
    expected = 1.0 / (1.0 + math.exp(log0 - log1))
    assert abs(probability - expected) < 1e-12

    covariance_inverse_times_delta = solve(covariance, [0.5, -0.25])
    assert len(covariance_inverse_times_delta) == 2
    print(f"Python Gaussian discriminant checks passed; posterior {probability:.6f}")


if __name__ == "__main__":
    main()
