"""Two-layer tanh network, reverse-mode gradients, VJPs, and finite differences."""

import math


def softmax(logits):
    maximum = max(logits)
    exponents = [math.exp(value - maximum) for value in logits]
    total = sum(exponents)
    return [value / total for value in exponents]


def forward(parameters, features, label):
    if label not in (0, 1):
        raise ValueError("class label must be 0 or 1")
    hidden = [
        math.tanh(parameters[4 + i] + parameters[2 * i] * features[0]
                  + parameters[2 * i + 1] * features[1])
        for i in range(2)
    ]
    logits = [
        parameters[10 + c] + sum(parameters[6 + 2 * i + c] * hidden[i] for i in range(2))
        for c in range(2)
    ]
    probabilities = softmax(logits)
    loss = max(logits) + math.log(sum(math.exp(value - max(logits)) for value in logits)) - logits[label]
    return hidden, probabilities, loss


def backward(parameters, features, label):
    hidden, probabilities, _ = forward(parameters, features, label)
    logits_gradient = list(probabilities)
    logits_gradient[label] -= 1.0
    gradient = [0.0] * 12
    hidden_gradient = [0.0, 0.0]
    for i in range(2):
        for c in range(2):
            gradient[6 + 2 * i + c] = hidden[i] * logits_gradient[c]
            hidden_gradient[i] += parameters[6 + 2 * i + c] * logits_gradient[c]
    gradient[10:12] = logits_gradient
    for i in range(2):
        preactivation_gradient = hidden_gradient[i] * (1.0 - hidden[i] ** 2)
        gradient[4 + i] = preactivation_gradient
        gradient[2 * i] = preactivation_gradient * features[0]
        gradient[2 * i + 1] = preactivation_gradient * features[1]
    return gradient


def residual_block(features):
    return [1.2 * features[0] - 0.1 * features[1],
            0.4 * features[0] + 1.3 * features[1]]


def main():
    parameters = [0.15, -0.25, 0.35, 0.2, 0.05, -0.1,
                  0.4, -0.3, -0.2, 0.25, 0.1, -0.05]
    features, label = [0.6, -1.2], 1
    hidden, probabilities, loss = forward(parameters, features, label)
    assert abs(sum(probabilities) - 1.0) < 1e-14
    gradient = backward(parameters, features, label)

    step = 1e-6
    for i, exact in enumerate(gradient):
        plus, minus = list(parameters), list(parameters)
        plus[i] += step
        minus[i] -= step
        numeric = (forward(plus, features, label)[2] - forward(minus, features, label)[2]) / (2 * step)
        assert abs(numeric - exact) < 2e-7, (i, exact, numeric)

    # Forward-mode tangent and reverse-mode VJP agree on log-sum-exp.
    logits, tangent = [0.2, -0.4, 0.7], [0.3, 1.1, -0.2]
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    forward_tangent = sum(value * d for value, d in zip(exponentials, tangent)) / sum(exponentials)
    reverse_gradient = softmax(logits)
    reverse_vjp = sum(g * d for g, d in zip(reverse_gradient, tangent))
    assert abs(forward_tangent - reverse_vjp) < 1e-14

    # Residual y=x+F(x): J_y^T v = v + J_F^T v.
    point, cotangent = [0.3, -0.4], [1.2, -0.7]
    expected_vjp = [1.2 * cotangent[0] + 0.4 * cotangent[1],
                    -0.1 * cotangent[0] + 1.3 * cotangent[1]]
    objective = lambda x: sum(a * b for a, b in zip(residual_block(x), cotangent))
    for i, exact in enumerate(expected_vjp):
        plus, minus = list(point), list(point)
        plus[i] += step
        minus[i] -= step
        numeric = (objective(plus) - objective(minus)) / (2 * step)
        assert abs(numeric - exact) < 1e-8

    print(f"Week 6 Python checks passed; loss {loss:.8f}; checked {len(gradient)} network gradients")


if __name__ == "__main__":
    main()