#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ml {

struct Dataset {
    std::size_t rows;
    std::size_t cols;
    std::vector<double> features;
    std::vector<double> labels;

    Dataset(std::size_t row_count, std::size_t feature_count)
        : rows(row_count), cols(feature_count), features(row_count * feature_count),
          labels(row_count) {
        if (rows == 0 || cols == 0) {
            throw std::invalid_argument("dataset dimensions must be nonzero");
        }
    }

    const double* row(std::size_t index) const {
        return features.data() + index * cols;
    }
};

struct Model {
    std::vector<double> weights;
    double bias = 0.0;

    explicit Model(std::size_t feature_count) : weights(feature_count, 0.0) {}
};

struct AdamWOptions {
    std::size_t epochs = 100;
    std::size_t batch_size = 64;
    double learning_rate = 0.01;
    double weight_decay = 1e-4;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
};

double sigmoid(double value) {
    if (value >= 0.0) {
        return 1.0 / (1.0 + std::exp(-value));
    }
    const double exp_value = std::exp(value);
    return exp_value / (1.0 + exp_value);
}

double logit(const Model& model, const double* features) {
    double value = model.bias;
    for (std::size_t j = 0; j < model.weights.size(); ++j) {
        value += model.weights[j] * features[j];
    }
    return value;
}

// Stable binary cross-entropy: max(z, 0) - y*z + log1p(exp(-abs(z))).
double binary_cross_entropy(double score, double label) {
    return std::max(score, 0.0) - label * score + std::log1p(std::exp(-std::abs(score)));
}

double mean_loss(const Dataset& data, const Model& model,
                 const std::vector<std::size_t>& indices) {
    if (indices.empty()) {
        throw std::invalid_argument("cannot evaluate an empty data split");
    }

    double total = 0.0;
    for (const std::size_t index : indices) {
        total += binary_cross_entropy(logit(model, data.row(index)), data.labels[index]);
    }
    return total / static_cast<double>(indices.size());
}

double accuracy(const Dataset& data, const Model& model,
                const std::vector<std::size_t>& indices) {
    if (indices.empty()) {
        throw std::invalid_argument("cannot evaluate an empty data split");
    }

    std::size_t correct = 0;
    for (const std::size_t index : indices) {
        const double probability = sigmoid(logit(model, data.row(index)));
        if ((probability >= 0.5) == (data.labels[index] >= 0.5)) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(indices.size());
}

Model train_adamw(const Dataset& data, const std::vector<std::size_t>& train_indices,
                  const std::vector<std::size_t>& validation_indices,
                  const AdamWOptions& options, std::mt19937& random) {
    if (train_indices.empty() || validation_indices.empty()) {
        throw std::invalid_argument("training and validation splits must be nonempty");
    }
    if (options.epochs == 0 || options.batch_size == 0 || options.learning_rate <= 0.0 ||
        options.weight_decay < 0.0 || options.beta1 < 0.0 || options.beta1 >= 1.0 ||
        options.beta2 < 0.0 || options.beta2 >= 1.0 || options.epsilon <= 0.0) {
        throw std::invalid_argument("invalid AdamW options");
    }
    if (options.learning_rate * options.weight_decay > 1.0) {
        throw std::invalid_argument("learning_rate * weight_decay must not exceed 1");
    }
    for (const std::size_t index : train_indices) {
        if (index >= data.rows) {
            throw std::out_of_range("training index is outside the dataset");
        }
    }
    for (const std::size_t index : validation_indices) {
        if (index >= data.rows) {
            throw std::out_of_range("validation index is outside the dataset");
        }
    }

    Model model(data.cols);
    std::vector<double> first_moment(data.cols, 0.0);
    std::vector<double> second_moment(data.cols, 0.0);
    double bias_first_moment = 0.0;
    double bias_second_moment = 0.0;
    std::vector<double> gradient(data.cols);
    std::vector<std::size_t> order = train_indices;
    std::size_t step = 0;

    for (std::size_t epoch = 0; epoch < options.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), random);

        for (std::size_t start = 0; start < order.size(); start += options.batch_size) {
            const std::size_t end = std::min(start + options.batch_size, order.size());
            const std::size_t batch_count = end - start;
            std::fill(gradient.begin(), gradient.end(), 0.0);
            double bias_gradient = 0.0;

            for (std::size_t position = start; position < end; ++position) {
                const std::size_t index = order[position];
                const double* features = data.row(index);
                const double error = sigmoid(logit(model, features)) - data.labels[index];
                bias_gradient += error;
                for (std::size_t j = 0; j < data.cols; ++j) {
                    gradient[j] += error * features[j];
                }
            }

            const double inverse_batch = 1.0 / static_cast<double>(batch_count);
            bias_gradient *= inverse_batch;
            for (double& value : gradient) {
                value *= inverse_batch;
            }

            ++step;
            const double first_correction = 1.0 - std::pow(options.beta1, static_cast<double>(step));
            const double second_correction = 1.0 - std::pow(options.beta2, static_cast<double>(step));
            bias_first_moment = options.beta1 * bias_first_moment +
                                (1.0 - options.beta1) * bias_gradient;
            bias_second_moment = options.beta2 * bias_second_moment +
                                 (1.0 - options.beta2) * bias_gradient * bias_gradient;
            model.bias -= options.learning_rate * (bias_first_moment / first_correction) /
                          (std::sqrt(bias_second_moment / second_correction) + options.epsilon);

            const double decay = 1.0 - options.learning_rate * options.weight_decay;
            for (std::size_t j = 0; j < data.cols; ++j) {
                first_moment[j] = options.beta1 * first_moment[j] +
                                  (1.0 - options.beta1) * gradient[j];
                second_moment[j] = options.beta2 * second_moment[j] +
                                   (1.0 - options.beta2) * gradient[j] * gradient[j];
                const double corrected_first = first_moment[j] / first_correction;
                const double corrected_second = second_moment[j] / second_correction;
                model.weights[j] = decay * model.weights[j] -
                                   options.learning_rate * corrected_first /
                                       (std::sqrt(corrected_second) + options.epsilon);
            }
        }

        if ((epoch + 1) % 20 == 0 || epoch + 1 == options.epochs) {
            std::cout << "epoch " << std::setw(3) << epoch + 1
                      << "  validation loss " << std::fixed << std::setprecision(4)
                      << mean_loss(data, model, validation_indices)
                      << "  accuracy " << accuracy(data, model, validation_indices) << '\n';
        }
    }

    return model;
}

void check_gradient() {
    Dataset data(3, 2);
    data.features = {1.0, -2.0, 0.5, 1.5, -1.0, 0.25};
    data.labels = {1.0, 0.0, 1.0};
    const std::vector<std::size_t> all{0, 1, 2};
    Model model(2);
    model.weights = {0.3, -0.7};
    model.bias = 0.2;

    std::vector<double> analytic(3, 0.0);
    for (const std::size_t index : all) {
        const double* features = data.row(index);
        const double error = sigmoid(logit(model, features)) - data.labels[index];
        analytic[0] += error * features[0] / 3.0;
        analytic[1] += error * features[1] / 3.0;
        analytic[2] += error / 3.0;
    }

    const double step = 1e-5;
    for (std::size_t parameter = 0; parameter < 3; ++parameter) {
        double* value = parameter < 2 ? &model.weights[parameter] : &model.bias;
        const double original = *value;
        *value = original + step;
        const double positive = mean_loss(data, model, all);
        *value = original - step;
        const double negative = mean_loss(data, model, all);
        *value = original;
        const double numeric = (positive - negative) / (2.0 * step);
        if (std::abs(numeric - analytic[parameter]) > 1e-7) {
            throw std::runtime_error("central finite-difference gradient check failed");
        }
    }
    std::cout << "gradient check passed (central finite differences)\n";
}

Dataset make_synthetic_data(std::size_t rows, std::mt19937& random) {
    Dataset data(rows, 4);
    std::normal_distribution<double> noise(0.0, 1.0);
    std::bernoulli_distribution label_distribution;
    const std::vector<double> target_weights{1.4, -1.1, 0.8, 1.7};
    for (std::size_t i = 0; i < rows; ++i) {
        double score = -0.2;
        for (std::size_t j = 0; j < data.cols; ++j) {
            const double value = noise(random);
            data.features[i * data.cols + j] = value;
            score += target_weights[j] * value;
        }
        label_distribution = std::bernoulli_distribution(sigmoid(score));
        data.labels[i] = label_distribution(random) ? 1.0 : 0.0;
    }
    return data;
}

}  // namespace ml

int main() {
    try {
        constexpr unsigned int seed = 42;
        std::mt19937 random(seed);
        ml::check_gradient();

        const ml::Dataset data = ml::make_synthetic_data(12000, random);
        std::vector<std::size_t> indices(data.rows);
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), random);

        const std::size_t train_count = data.rows * 4 / 5;
        const std::vector<std::size_t> train_indices(indices.begin(), indices.begin() + train_count);
        const std::vector<std::size_t> validation_indices(indices.begin() + train_count, indices.end());

        ml::AdamWOptions options;
        options.epochs = 100;
        options.batch_size = 128;
        options.learning_rate = 0.01;
        options.weight_decay = 1e-4;

        const ml::Model model = ml::train_adamw(data, train_indices, validation_indices, options, random);
        std::cout << "final validation accuracy: " << std::fixed << std::setprecision(4)
                  << ml::accuracy(data, model, validation_indices) << '\n';
        std::cout << "learned weights:";
        for (const double weight : model.weights) {
            std::cout << ' ' << std::setprecision(3) << weight;
        }
        std::cout << "\nlearned bias: " << model.bias << '\n';
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}