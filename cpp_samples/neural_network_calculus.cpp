#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using Parameters = std::array<double, 12>;
using Input = std::array<double, 2>;
using Vector = std::array<double, 2>;

struct ForwardPass {
    Vector hidden;
    Vector probabilities;
    double loss;
};

ForwardPass forward(const Parameters& parameters, const Input& input, std::size_t label) {
    if (label >= 2) {
        throw std::invalid_argument("class label must be 0 or 1");
    }
    Vector hidden{};
    for (std::size_t i = 0; i < 2; ++i) {
        hidden[i] = std::tanh(parameters[4 + i] +
                              parameters[2 * i] * input[0] +
                              parameters[2 * i + 1] * input[1]);
    }

    Vector logits{};
    for (std::size_t c = 0; c < 2; ++c) {
        logits[c] = parameters[10 + c];
        for (std::size_t i = 0; i < 2; ++i) {
            logits[c] += parameters[6 + 2 * i + c] * hidden[i];
        }
    }
    const double maximum = std::max(logits[0], logits[1]);
    const double first = std::exp(logits[0] - maximum);
    const double second = std::exp(logits[1] - maximum);
    const double normalizer = first + second;
    const Vector probabilities{first / normalizer, second / normalizer};
    const double log_partition = maximum + std::log(normalizer);
    return {hidden, probabilities, log_partition - logits[label]};
}

Parameters backward(const Parameters& parameters, const Input& input, std::size_t label) {
    const ForwardPass result = forward(parameters, input, label);
    Vector logits_gradient = result.probabilities;
    logits_gradient[label] -= 1.0;

    Parameters gradient{};
    Vector hidden_gradient{};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t c = 0; c < 2; ++c) {
            gradient[6 + 2 * i + c] = result.hidden[i] * logits_gradient[c];
            hidden_gradient[i] += parameters[6 + 2 * i + c] * logits_gradient[c];
        }
    }
    for (std::size_t c = 0; c < 2; ++c) {
        gradient[10 + c] = logits_gradient[c];
    }
    for (std::size_t i = 0; i < 2; ++i) {
        const double preactivation_gradient =
            hidden_gradient[i] * (1.0 - result.hidden[i] * result.hidden[i]);
        gradient[4 + i] = preactivation_gradient;
        gradient[2 * i] = preactivation_gradient * input[0];
        gradient[2 * i + 1] = preactivation_gradient * input[1];
    }
    return gradient;
}

Vector residual_block(const Vector& input) {
    return {input[0] + 0.2 * input[0] - 0.1 * input[1],
            input[1] + 0.4 * input[0] + 0.3 * input[1]};
}

double residual_vjp_objective(const Vector& input, const Vector& cotangent) {
    const Vector output = residual_block(input);
    return output[0] * cotangent[0] + output[1] * cotangent[1];
}

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    try {
        Parameters parameters{0.15, -0.25, 0.35, 0.2, 0.05, -0.1,
                              0.4, -0.3, -0.2, 0.25, 0.1, -0.05};
        const Input input{0.6, -1.2};
        constexpr std::size_t label = 1;
        const Parameters analytic = backward(parameters, input, label);
        constexpr double step = 1e-6;
        for (std::size_t i = 0; i < parameters.size(); ++i) {
            Parameters plus = parameters;
            Parameters minus = parameters;
            plus[i] += step;
            minus[i] -= step;
            const double numeric = (forward(plus, input, label).loss -
                                    forward(minus, input, label).loss) / (2.0 * step);
            require(std::abs(numeric - analytic[i]) < 2e-7,
                    "two-layer network gradient differs from finite differences");
        }

        const std::array<double, 3> logits{0.2, -0.4, 0.7};
        const std::array<double, 3> tangent{0.3, 1.1, -0.2};
        const double maximum = *std::max_element(logits.begin(), logits.end());
        std::array<double, 3> probabilities{};
        double normalizer = 0.0;
        double tangent_normalizer = 0.0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            probabilities[i] = std::exp(logits[i] - maximum);
            normalizer += probabilities[i];
            tangent_normalizer += probabilities[i] * tangent[i];
        }
        const double forward_directional = tangent_normalizer / normalizer;
        double reverse_vjp = 0.0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            probabilities[i] /= normalizer;
            reverse_vjp += probabilities[i] * tangent[i];
        }
        require(std::abs(forward_directional - reverse_vjp) < 1e-14,
                "forward and reverse directional derivatives disagree");

        const Vector residual_input{0.3, -0.4};
        const Vector cotangent{1.2, -0.7};
        const Vector vjp{1.2 * cotangent[0] + 0.4 * cotangent[1],
                         -0.1 * cotangent[0] + 1.3 * cotangent[1]};
        for (std::size_t i = 0; i < 2; ++i) {
            Vector plus = residual_input;
            Vector minus = residual_input;
            plus[i] += step;
            minus[i] -= step;
            const double numeric = (residual_vjp_objective(plus, cotangent) -
                                    residual_vjp_objective(minus, cotangent)) / (2.0 * step);
            require(std::abs(numeric - vjp[i]) < 1e-8,
                    "residual-block VJP differs from finite differences");
        }

        std::cout << "Week 6 C++ checks passed; loss " << forward(parameters, input, label).loss
                  << ", all 12 network parameters gradient-checked\n";
    } catch (const std::exception& error) {
        std::cerr << "Week 6 C++ test failed: " << error.what() << '\n';
        return 1;
    }
}