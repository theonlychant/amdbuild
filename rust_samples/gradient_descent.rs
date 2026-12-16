fn minimize_quadratic(
    initial: f64,
    target: f64,
    learning_rate: f64,
    steps: usize,
) -> Result<f64, &'static str> {
    if !(0.0 < learning_rate && learning_rate < 1.0)
        || !initial.is_finite()
        || !target.is_finite()
    {
        return Err("use finite values and a learning rate in (0, 1)");
    }
    let mut value = initial;
    for _ in 0..steps {
        value -= learning_rate * 2.0 * (value - target);
    }
    Ok(value)
}

fn main() {
    let result = minimize_quadratic(-5.0, 3.0, 0.1, 100).unwrap();
    assert!((result - 3.0).abs() < 1e-8);
    println!("Rust gradient descent passed: minimum x={result:.8}");
}