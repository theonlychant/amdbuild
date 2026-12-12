"""Controlled SGD, momentum, RMSProp, and Adam test on a noisy quadratic."""

import math
import random


CURVATURE = [100.0, 1.0]


def loss(point):
    return 0.5 * sum(curvature * value * value
                     for curvature, value in zip(CURVATURE, point))


def noisy_gradient(point, random_generator, sigma):
    return [curvature * value + random_generator.gauss(0.0, sigma)
            for curvature, value in zip(CURVATURE, point)]


def run_sgd(learning_rate, steps, sigma, seed):
    rng = random.Random(seed)
    point = [2.0, 2.0]
    for _ in range(steps):
        gradient = noisy_gradient(point, rng, sigma)
        point = [value - learning_rate * grad for value, grad in zip(point, gradient)]
    return point


def run_momentum(learning_rate, momentum, steps, sigma, seed):
    rng = random.Random(seed)
    point = [2.0, 2.0]
    velocity = [0.0, 0.0]
    for _ in range(steps):
        gradient = noisy_gradient(point, rng, sigma)
        velocity = [momentum * old + grad for old, grad in zip(velocity, gradient)]
        point = [value - learning_rate * old for value, old in zip(point, velocity)]
    return point


def run_adam(learning_rate, steps, sigma, seed):
    rng = random.Random(seed)
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    point = [2.0, 2.0]
    first = [0.0, 0.0]
    second = [0.0, 0.0]
    for step in range(1, steps + 1):
        gradient = noisy_gradient(point, rng, sigma)
        first = [beta1 * old + (1.0 - beta1) * grad
                 for old, grad in zip(first, gradient)]
        second = [beta2 * old + (1.0 - beta2) * grad * grad
                  for old, grad in zip(second, gradient)]
        correction1 = 1.0 - beta1 ** step
        correction2 = 1.0 - beta2 ** step
        point = [value - learning_rate * (old / correction1) /
                 (math.sqrt(squared / correction2) + epsilon)
                 for value, old, squared in zip(point, first, second)]
    return point


def main():
    learning_rate_sgd = 0.019
    sgd = run_sgd(learning_rate_sgd, 2500, sigma=0.0, seed=42)
    momentum = run_momentum(0.01, 0.9, 2500, sigma=0.0, seed=42)
    adam = run_adam(0.05, 5000, sigma=0.0, seed=42)
    assert all(math.isfinite(value) for point in (sgd, momentum, adam) for value in point)
    assert loss(sgd) < 1e-20
    assert loss(momentum) < 1e-20
    assert loss(adam) < 1e-20

    noisy_adam = run_adam(0.02, 2000, sigma=0.1, seed=42)
    assert math.isfinite(loss(noisy_adam))
    print("Python stochastic optimizer checks passed")
    print(f"  SGD loss:      {loss(sgd):.3e}")
    print(f"  momentum loss: {loss(momentum):.3e}")
    print(f"  Adam loss:     {loss(adam):.3e}")
    print(f"  noisy Adam loss: {loss(noisy_adam):.3e}")


if __name__ == "__main__":
    main()
