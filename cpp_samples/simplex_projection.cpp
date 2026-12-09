#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

std::vector<double> project_onto_simplex(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("cannot project an empty vector");
    }
    for (const double value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("simplex projection requires finite values");
        }
    }

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    double prefix_sum = 0.0;
    std::size_t support_size = 0;
    double threshold = 0.0;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        prefix_sum += sorted[i];
        const double candidate = (prefix_sum - 1.0) / static_cast<double>(i + 1);
        if (sorted[i] > candidate) {
            support_size = i + 1;
            threshold = candidate;
        }
    }
    if (support_size == 0) {
        throw std::runtime_error("failed to find a simplex projection threshold");
    }

    std::vector<double> projected(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        projected[i] = std::max(values[i] - threshold, 0.0);
    }
    return projected;
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        const std::vector<double> input{0.2, -0.1, 0.4, 1.3, 2.0};
        const std::vector<double> projected = project_onto_simplex(input);
        double sum = 0.0;
        for (const double value : projected) {
            require(value >= 0.0, "projection produced a negative coordinate");
            sum += value;
        }
        require(std::abs(sum - 1.0) < 1e-12, "projected coordinates do not sum to one");
        require(std::abs(projected[3] - 0.15) < 1e-12 &&
                    std::abs(projected[4] - 0.85) < 1e-12,
                "projection does not match the known example");

        const std::vector<double> projected_again = project_onto_simplex(projected);
        for (std::size_t i = 0; i < projected.size(); ++i) {
            require(std::abs(projected[i] - projected_again[i]) < 1e-12,
                    "projection is not idempotent on a feasible vector");
        }

        std::cout << "simplex projection checks passed: [";
        for (std::size_t i = 0; i < projected.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ") << projected[i];
        }
        std::cout << "]\n";
    } catch (const std::exception& error) {
        std::cerr << "simplex projection test failed: " << error.what() << '\n';
        return 1;
    }
}