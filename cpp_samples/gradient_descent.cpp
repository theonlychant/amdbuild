#include <cmath>
#include <iostream>
#include <stdexcept>

double minimize_quadratic(double initial, double target, double learning_rate,
                          unsigned int steps) {
    if (!(learning_rate > 0.0 && learning_rate < 1.0) || !std::isfinite(initial) ||
        !std::isfinite(target)) {
        throw std::invalid_argument("use finite values and a learning rate in (0, 1)");
    }
    double value = initial;
    for (unsigned int step = 0; step < steps; ++step) {
        value -= learning_rate * 2.0 * (value - target);
    }
    return value;
}

int main() {
    const double result = minimize_quadratic(-5.0, 3.0, 0.1, 100);
    if (std::abs(result - 3.0) > 1e-8) {
        throw std::runtime_error("gradient descent did not reach the minimum");
    }
    std::cout << "C++ gradient descent passed: minimum x=" << result << '\n';
}