#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using Vector = std::array<double, 2>;
constexpr Vector curvature{100.0, 1.0};

double loss(const Vector& point) {
    return 0.5 * (curvature[0] * point[0] * point[0] +
                  curvature[1] * point[1] * point[1]);
}

Vector gradient(const Vector& point) {
    return {curvature[0] * point[0], curvature[1] * point[1]};
}

Vector run_sgd(double learning_rate, std::size_t steps) {
    Vector point{2.0, 2.0};
    for (std::size_t step = 0; step < steps; ++step) {
        const Vector grad = gradient(point);
        for (std::size_t j = 0; j < point.size(); ++j) {
            point[j] -= learning_rate * grad[j];
        }
    }
    return point;
}

Vector run_momentum(double learning_rate, double beta, std::size_t steps) {
    Vector point{2.0, 2.0};
    Vector velocity{0.0, 0.0};
    for (std::size_t step = 0; step < steps; ++step) {
        const Vector grad = gradient(point);
        for (std::size_t j = 0; j < point.size(); ++j) {
            velocity[j] = beta * velocity[j] + grad[j];
            point[j] -= learning_rate * velocity[j];
        }
    }
    return point;
}

Vector run_adam(double learning_rate, std::size_t steps) {
    constexpr double beta1 = 0.9;
    constexpr double beta2 = 0.999;
    constexpr double epsilon = 1e-8;
    Vector point{2.0, 2.0};
    Vector first_moment{0.0, 0.0};
    Vector second_moment{0.0, 0.0};
    for (std::size_t step = 1; step <= steps; ++step) {
        const Vector grad = gradient(point);
        const double correction1 = 1.0 - std::pow(beta1, static_cast<double>(step));
        const double correction2 = 1.0 - std::pow(beta2, static_cast<double>(step));
        for (std::size_t j = 0; j < point.size(); ++j) {
            first_moment[j] = beta1 * first_moment[j] + (1.0 - beta1) * grad[j];
            second_moment[j] = beta2 * second_moment[j] + (1.0 - beta2) * grad[j] * grad[j];
            const double corrected_first = first_moment[j] / correction1;
            const double corrected_second = second_moment[j] / correction2;
            point[j] -= learning_rate * corrected_first /
                        (std::sqrt(corrected_second) + epsilon);
        }
    }
    return point;
}

void check_result(const std::string& name, const Vector& point, double initial_loss) {
    const double final_loss = loss(point);
    if (!std::isfinite(final_loss) || final_loss > initial_loss * 1e-8) {
        throw std::runtime_error(name + " did not converge on the test quadratic");
    }
    std::cout << name << " final loss: " << final_loss << '\n';
}

int main() {
    try {
        const double initial_loss = loss({2.0, 2.0});
        check_result("SGD", run_sgd(0.019, 2500), initial_loss);
        check_result("momentum", run_momentum(0.01, 0.9, 2500), initial_loss);
        check_result("Adam", run_adam(0.05, 5000), initial_loss);
        std::cout << "optimizer checks passed on a 100:1 conditioned quadratic\n";
    } catch (const std::exception& error) {
        std::cerr << "optimizer test failed: " << error.what() << '\n';
        return 1;
    }
}