"""A few gradient steps on f(x) = (x - target)^2."""


def minimize_quadratic(initial, target, learning_rate, steps):
    if not 0.0 < learning_rate < 1.0 or steps < 0:
        raise ValueError("learning rate must be in (0, 1) and steps nonnegative")
    value = float(initial)
    for _ in range(steps):
        value -= learning_rate * 2.0 * (value - target)
    return value


def main():
    result = minimize_quadratic(-5.0, target=3.0, learning_rate=0.1, steps=100)
    assert abs(result - 3.0) < 1e-8
    print(f"Python gradient descent passed: minimum x={result:.8f}")


if __name__ == "__main__":
    main()