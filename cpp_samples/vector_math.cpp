#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

double dot_product(const std::vector<double>& left, const std::vector<double>& right) {
    if (left.size() != right.size() || left.empty()) {
        throw std::invalid_argument("vectors must have the same nonzero length");
    }
    double result = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        result += left[i] * right[i];
    }
    return result;
}

double mean(const std::vector<double>& values) {
    if (values.empty()) {
        throw std::invalid_argument("mean requires at least one value");
    }
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total / static_cast<double>(values.size());
}

int main() {
    const std::vector<double> left{1.0, 2.0, 3.0};
    const std::vector<double> right{4.0, 5.0, 6.0};
    if (std::abs(dot_product(left, right) - 32.0) > 1e-12 ||
        std::abs(mean(left) - 2.0) > 1e-12) {
        throw std::runtime_error("vector math check failed");
    }
    std::cout << "C++ vector math passed: dot=32, mean=2\n";
}