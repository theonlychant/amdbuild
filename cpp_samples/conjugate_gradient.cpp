#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using Matrix = std::vector<std::vector<double>>;
using Vector = std::vector<double>;

struct SolveResult {
    Vector solution;
    std::size_t iterations;
    double relative_residual;
    bool converged;
};

double dot(const Vector& left, const Vector& right) {
    double result = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        result += left[i] * right[i];
    }
    return result;
}

Vector multiply(const Matrix& matrix, const Vector& vector) {
    Vector result(matrix.size(), 0.0);
    for (std::size_t row = 0; row < matrix.size(); ++row) {
        for (std::size_t column = 0; column < vector.size(); ++column) {
            result[row] += matrix[row][column] * vector[column];
        }
    }
    return result;
}

void validate_spd_input(const Matrix& matrix, const Vector& right_hand_side,
                        double tolerance, std::size_t max_iterations) {
    const std::size_t size = matrix.size();
    if (size == 0 || right_hand_side.size() != size || tolerance <= 0.0 ||
        !std::isfinite(tolerance) || max_iterations == 0) {
        throw std::invalid_argument("invalid conjugate-gradient dimensions or options");
    }
    for (std::size_t row = 0; row < size; ++row) {
        if (matrix[row].size() != size || !std::isfinite(right_hand_side[row])) {
            throw std::invalid_argument("matrix must be square and input values finite");
        }
    }
    for (std::size_t row = 0; row < size; ++row) {
        for (std::size_t column = 0; column < size; ++column) {
            if (!std::isfinite(matrix[row][column])) {
                throw std::invalid_argument("matrix values must be finite");
            }
            const double scale = std::max({1.0, std::abs(matrix[row][column]),
                                           std::abs(matrix[column][row])});
            if (std::abs(matrix[row][column] - matrix[column][row]) > 1e-12 * scale) {
                throw std::invalid_argument("conjugate gradient requires a symmetric matrix");
            }
        }
    }
}

SolveResult conjugate_gradient(const Matrix& matrix, const Vector& right_hand_side,
                               double tolerance = 1e-10,
                               std::size_t max_iterations = 1000) {
    validate_spd_input(matrix, right_hand_side, tolerance, max_iterations);
    const std::size_t size = matrix.size();
    Vector solution(size, 0.0);
    Vector residual = right_hand_side;
    Vector direction = residual;
    double residual_squared = dot(residual, residual);
    const double rhs_norm = std::sqrt(residual_squared);
    if (rhs_norm == 0.0) {
        return {solution, 0, 0.0, true};
    }

    double relative_residual = 1.0;
    for (std::size_t iteration = 1; iteration <= max_iterations; ++iteration) {
        const Vector product = multiply(matrix, direction);
        const double curvature = dot(direction, product);
        if (!(curvature > 0.0) || !std::isfinite(curvature)) {
            throw std::domain_error("matrix is not positive definite along the search direction");
        }

        const double step = residual_squared / curvature;
        for (std::size_t i = 0; i < size; ++i) {
            solution[i] += step * direction[i];
            residual[i] -= step * product[i];
        }

        const double next_residual_squared = dot(residual, residual);
        relative_residual = std::sqrt(next_residual_squared) / rhs_norm;
        if (relative_residual <= tolerance) {
            return {solution, iteration, relative_residual, true};
        }

        const double direction_scale = next_residual_squared / residual_squared;
        for (std::size_t i = 0; i < size; ++i) {
            direction[i] = residual[i] + direction_scale * direction[i];
        }
        residual_squared = next_residual_squared;
    }
    return {solution, max_iterations, relative_residual, false};
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        const Matrix matrix{{4.0, 1.0, 0.0, 0.0},
                            {1.0, 3.0, 1.0, 0.0},
                            {0.0, 1.0, 2.0, 0.5},
                            {0.0, 0.0, 0.5, 2.0}};
        const Vector expected{1.0, -2.0, 0.5, 3.0};
        const Vector right_hand_side = multiply(matrix, expected);
        const SolveResult result = conjugate_gradient(matrix, right_hand_side);

        require(result.converged, "conjugate gradient did not converge");
        require(result.relative_residual < 1e-10, "relative residual is too large");
        for (std::size_t i = 0; i < expected.size(); ++i) {
            require(std::abs(result.solution[i] - expected[i]) < 1e-9,
                    "conjugate-gradient solution differs from the known solution");
        }
        const SolveResult zero_result = conjugate_gradient(matrix, Vector(4, 0.0));
        require(zero_result.converged && zero_result.iterations == 0,
                "zero right-hand side should return immediately");
        bool rejected_ragged_matrix = false;
        try {
            conjugate_gradient({{1.0, 0.0}, {1.0}}, {1.0, 1.0});
        } catch (const std::invalid_argument&) {
            rejected_ragged_matrix = true;
        }
        require(rejected_ragged_matrix, "ragged matrix should be rejected safely");

        std::cout << "conjugate gradient checks passed in " << result.iterations
                  << " iterations; relative residual " << result.relative_residual << '\n';
    } catch (const std::exception& error) {
        std::cerr << "conjugate-gradient test failed: " << error.what() << '\n';
        return 1;
    }
}