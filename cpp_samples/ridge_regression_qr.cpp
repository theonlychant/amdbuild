#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

std::vector<double> solve_qr(Matrix matrix, std::vector<double> target) {
    const std::size_t rows = matrix.size();
    if (rows == 0 || target.size() != rows || matrix.front().empty()) {
        throw std::invalid_argument("invalid least-squares dimensions");
    }
    const std::size_t cols = matrix.front().size();
    if (rows < cols) {
        throw std::invalid_argument("QR least-squares solve requires rows >= columns");
    }
    for (const auto& row : matrix) {
        if (row.size() != cols) {
            throw std::invalid_argument("matrix rows must have equal length");
        }
    }

    for (std::size_t column = 0; column < cols; ++column) {
        double norm = 0.0;
        for (std::size_t row = column; row < rows; ++row) {
            norm = std::hypot(norm, matrix[row][column]);
        }
        if (norm <= std::numeric_limits<double>::epsilon()) {
            throw std::runtime_error("design matrix is rank deficient");
        }

        const double alpha = -std::copysign(norm, matrix[column][column]);
        std::vector<double> reflector(rows - column);
        reflector[0] = matrix[column][column] - alpha;
        for (std::size_t row = column + 1; row < rows; ++row) {
            reflector[row - column] = matrix[row][column];
        }
        double reflector_norm_squared = 0.0;
        for (const double value : reflector) {
            reflector_norm_squared += value * value;
        }
        if (reflector_norm_squared == 0.0) {
            throw std::runtime_error("degenerate Householder reflector");
        }
        const double scale = 2.0 / reflector_norm_squared;

        for (std::size_t next_column = column; next_column < cols; ++next_column) {
            double projection = 0.0;
            for (std::size_t row = column; row < rows; ++row) {
                projection += reflector[row - column] * matrix[row][next_column];
            }
            projection *= scale;
            for (std::size_t row = column; row < rows; ++row) {
                matrix[row][next_column] -= projection * reflector[row - column];
            }
        }

        double target_projection = 0.0;
        for (std::size_t row = column; row < rows; ++row) {
            target_projection += reflector[row - column] * target[row];
        }
        target_projection *= scale;
        for (std::size_t row = column; row < rows; ++row) {
            target[row] -= target_projection * reflector[row - column];
        }
    }

    std::vector<double> solution(cols, 0.0);
    for (std::size_t reverse = 0; reverse < cols; ++reverse) {
        const std::size_t row = cols - 1 - reverse;
        double value = target[row];
        for (std::size_t column = row + 1; column < cols; ++column) {
            value -= matrix[row][column] * solution[column];
        }
        if (std::abs(matrix[row][row]) <= std::numeric_limits<double>::epsilon()) {
            throw std::runtime_error("singular triangular factor");
        }
        solution[row] = value / matrix[row][row];
    }
    return solution;
}

double objective(const Matrix& design, const std::vector<double>& target,
                 const std::vector<double>& weights, double lambda) {
    double result = 0.0;
    for (std::size_t i = 0; i < design.size(); ++i) {
        double residual = -target[i];
        for (std::size_t j = 0; j < weights.size(); ++j) {
            residual += design[i][j] * weights[j];
        }
        result += 0.5 * residual * residual;
    }
    for (std::size_t j = 1; j < weights.size(); ++j) {
        result += 0.5 * lambda * weights[j] * weights[j];
    }
    return result;
}

std::vector<double> gradient(const Matrix& design, const std::vector<double>& target,
                             const std::vector<double>& weights, double lambda) {
    std::vector<double> result(weights.size(), 0.0);
    for (std::size_t i = 0; i < design.size(); ++i) {
        double residual = -target[i];
        for (std::size_t j = 0; j < weights.size(); ++j) {
            residual += design[i][j] * weights[j];
        }
        for (std::size_t j = 0; j < weights.size(); ++j) {
            result[j] += design[i][j] * residual;
        }
    }
    for (std::size_t j = 1; j < weights.size(); ++j) {
        result[j] += lambda * weights[j];
    }
    return result;
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        Matrix design;
        std::vector<double> target;
        for (int i = -5; i <= 5; ++i) {
            const double x = static_cast<double>(i);
            design.push_back({1.0, x, x * x / 10.0});
            target.push_back(1.5 + 0.8 * x - 0.35 * x * x / 10.0 + 0.03 * (i % 2));
        }
        constexpr double lambda = 0.2;

        Matrix augmented = design;
        std::vector<double> augmented_target = target;
        for (std::size_t j = 1; j < design.front().size(); ++j) {
            std::vector<double> row(design.front().size(), 0.0);
            row[j] = std::sqrt(lambda);
            augmented.push_back(std::move(row));
            augmented_target.push_back(0.0);
        }
        const std::vector<double> weights = solve_qr(augmented, augmented_target);

        const std::vector<double> probe{0.4, -0.2, 0.7};
        const std::vector<double> analytic = gradient(design, target, probe, lambda);
        for (std::size_t j = 0; j < probe.size(); ++j) {
            std::vector<double> plus = probe;
            std::vector<double> minus = probe;
            constexpr double step = 1e-5;
            plus[j] += step;
            minus[j] -= step;
            const double numeric = (objective(design, target, plus, lambda) -
                                    objective(design, target, minus, lambda)) / (2.0 * step);
            require(std::abs(numeric - analytic[j]) < 1e-7,
                    "ridge objective gradient check failed");
        }

        const std::vector<double> fitted_gradient = gradient(design, target, weights, lambda);
        for (const double value : fitted_gradient) {
            require(std::abs(value) < 1e-9, "QR solution failed the ridge stationarity check");
        }
        std::cout << "QR ridge regression checks passed; objective "
                  << objective(design, target, weights, lambda) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "ridge regression test failed: " << error.what() << '\n';
        return 1;
    }
}