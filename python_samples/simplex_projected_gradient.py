"""Projected gradient descent onto the probability simplex."""

import math


def project_simplex(values):
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("simplex input must be a non-empty finite sequence")
    descending = sorted(values, reverse=True)
    cumulative = 0.0
    rho = -1
    threshold = 0.0
    for i, value in enumerate(descending):
        cumulative += value
        candidate = (cumulative - 1.0) / (i + 1)
        if value > candidate:
            rho = i
            threshold = candidate
    if rho < 0:
        raise RuntimeError("failed to find simplex threshold")
    return [max(value - threshold, 0.0) for value in values]


def projected_gradient(objective_matrix, right_hand_side, initial, learning_rate=0.1, iterations=100):
    if len(initial) != len(right_hand_side) or learning_rate <= 0:
        raise ValueError("invalid projected-gradient dimensions or learning rate")
    point = list(initial)
    n = len(point)
    if any(len(row) != n for row in objective_matrix) or len(objective_matrix) != n:
        raise ValueError("objective matrix must match the simplex dimension")
    for _ in range(iterations):
        gradient = [sum(objective_matrix[i][j] * point[j] for j in range(n)) - right_hand_side[i]
                    for i in range(n)]
        step = [point[i] - learning_rate * gradient[i] for i in range(n)]
        point = project_simplex(step)
    return point


def main():
    matrix = [[3.0, 0.5], [0.5, 2.0]]
    rhs = [1.0, 1.5]
    initial = [0.5, 0.5]
    result = projected_gradient(matrix, rhs, initial, learning_rate=0.1, iterations=500)
    assert all(value >= 0.0 for value in result)
    assert abs(sum(result) - 1.0) < 1e-12

    projected = project_simplex([0.2, -0.1, 0.4, 1.3, 2.0])
    assert abs(sum(projected) - 1.0) < 1e-12
    reprojected = project_simplex(projected)
    assert max(abs(x - y) for x, y in zip(projected, reprojected)) < 1e-12
    print(f"Python simplex projected-gradient checks passed; solution {result}")


if __name__ == "__main__":
    main()
