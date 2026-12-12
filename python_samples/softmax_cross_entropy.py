"""Softmax probabilities, stable cross-entropy, and central-difference gradients."""

import math


def stable_softmax(logits):
    if not logits or not all(math.isfinite(value) for value in logits):
        raise ValueError("softmax logits must be a non-empty finite sequence")
    maximum = max(logits)
    weights = [math.exp(value - maximum) for value in logits]
    denominator = sum(weights)
    return [weight / denominator for weight in weights]


def cross_entropy(logits, label):
    if not 0 <= label < len(logits):
        raise ValueError("label is outside the logits range")
    maximum = max(logits)
    log_partition = maximum + math.log(sum(math.exp(value - maximum) for value in logits))
    return log_partition - logits[label]


def loss_and_gradient(features, labels, weights, bias):
    if len(weights) != len(features[0]) or len(bias) != len(weights[0]):
        raise ValueError("weight dimensions do not match features or classes")
    if len(features) != len(labels):
        raise ValueError("feature and label lengths differ")

    grad_w = [[0.0 for _ in range(len(weights))] for _ in range(len(features[0]))]
    grad_b = [0.0 for _ in bias]
    total = 0.0
    for x, label in zip(features, labels):
        logits = [bias[c] + sum(x[j] * weights[j][c] for j in range(len(x)))
                  for c in range(len(bias))]
        probabilities = stable_softmax(logits)
        total += cross_entropy(logits, label)
        for c in range(len(bias)):
            error = probabilities[c] - (1.0 if c == label else 0.0)
            grad_b[c] += error
            for j in range(len(x)):
                grad_w[j][c] += error * x[j]
    count = len(labels)
    return total / count, [[value / count for value in row] for row in grad_w], [value / count for value in grad_b]


def main():
    features = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5], [0.5, -1.0]]
    labels = [0, 1, 0, 1]
    weights = [[0.2, -0.1], [-0.3, 0.4]]
    bias = [0.1, -0.2]
    loss, grad_w, grad_b = loss_and_gradient(features, labels, weights, bias)

    step = 1e-5
    for j in range(len(weights)):
        for c in range(len(bias)):
            weights[j][c] += step
            plus = loss_and_gradient(features, labels, weights, bias)[0]
            weights[j][c] -= 2.0 * step
            minus = loss_and_gradient(features, labels, weights, bias)[0]
            weights[j][c] += step
            numeric = (plus - minus) / (2.0 * step)
            assert abs(numeric - grad_w[j][c]) < 1e-7
    for c in range(len(bias)):
        bias[c] += step
        plus = loss_and_gradient(features, labels, weights, bias)[0]
        bias[c] -= 2.0 * step
        minus = loss_and_gradient(features, labels, weights, bias)[0]
        bias[c] += step
        numeric = (plus - minus) / (2.0 * step)
        assert abs(numeric - grad_b[c]) < 1e-7

    probabilities = stable_softmax([1000.0, 999.0, 998.0])
    assert abs(sum(probabilities) - 1.0) < 1e-12
    print(f"Python softmax cross-entropy gradient checks passed; loss {loss:.6f}")


if __name__ == "__main__":
    main()
