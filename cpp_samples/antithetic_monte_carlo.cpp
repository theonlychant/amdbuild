#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

struct Estimate {
    double mean;
    double variance;
};

Estimate summarize(const std::vector<double>& samples) {
    if (samples.size() < 2) {
        throw std::invalid_argument("at least two samples are required");
    }
    double mean = 0.0;
    double sum_squared_deviations = 0.0;
    std::size_t count = 0;
    for (const double sample : samples) {
        ++count;
        const double delta = sample - mean;
        mean += delta / static_cast<double>(count);
        sum_squared_deviations += delta * (sample - mean);
    }
    return {mean, sum_squared_deviations / static_cast<double>(samples.size() - 1)};
}

int main() {
    try {
        constexpr std::size_t pair_count = 100000;
        std::mt19937 random(42);
        std::normal_distribution<double> standard_normal(0.0, 1.0);
        std::vector<double> ordinary;
        std::vector<double> antithetic;
        ordinary.reserve(2 * pair_count);
        antithetic.reserve(pair_count);

        for (std::size_t i = 0; i < pair_count; ++i) {
            const double z = standard_normal(random);
            const double positive = std::exp(z);
            const double negative = std::exp(-z);
            ordinary.push_back(positive);
            ordinary.push_back(negative);
            antithetic.push_back(0.5 * (positive + negative));
        }

        const Estimate plain = summarize(ordinary);
        const Estimate paired = summarize(antithetic);
        const double exact = std::exp(0.5);
        const double plain_standard_error = std::sqrt(plain.variance / ordinary.size());
        const double paired_standard_error = std::sqrt(paired.variance / antithetic.size());

        if (paired.variance >= plain.variance) {
            throw std::runtime_error("antithetic pairing did not reduce per-sample variance");
        }
        if (std::abs(paired.mean - exact) > 6.0 * paired_standard_error) {
            throw std::runtime_error("antithetic estimate is outside the six-standard-error bound");
        }

        std::cout << "E[exp(Z)] exact:       " << exact << '\n'
                  << "ordinary estimate:     " << plain.mean << " (SE "
                  << plain_standard_error << ")\n"
                  << "antithetic estimate:   " << paired.mean << " (SE "
                  << paired_standard_error << ")\n"
                  << "antithetic variance ratio: " << paired.variance / plain.variance << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Monte Carlo test failed: " << error.what() << '\n';
        return 1;
    }
}