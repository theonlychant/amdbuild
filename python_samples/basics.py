"""Tiny standard-library examples for vector arithmetic."""


def dot_product(left, right):
    if not left or len(left) != len(right):
        raise ValueError("vectors must have the same nonzero length")
    return sum(x * y for x, y in zip(left, right))


def mean(values):
    if not values:
        raise ValueError("mean requires at least one value")
    return sum(values) / len(values)


def main():
    assert dot_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) == 32.0
    assert mean([1.0, 2.0, 3.0]) == 2.0
    print("Python vector math passed: dot=32, mean=2")


if __name__ == "__main__":
    main()