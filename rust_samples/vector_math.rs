fn dot_product(left: &[f64], right: &[f64]) -> Result<f64, &'static str> {
    if left.is_empty() || left.len() != right.len() {
        return Err("vectors must have the same nonzero length");
    }
    Ok(left.iter().zip(right).map(|(x, y)| x * y).sum())
}

fn mean(values: &[f64]) -> Result<f64, &'static str> {
    if values.is_empty() {
        return Err("mean requires at least one value");
    }
    Ok(values.iter().sum::<f64>() / values.len() as f64)
}

fn main() {
    let left = [1.0, 2.0, 3.0];
    let right = [4.0, 5.0, 6.0];
    assert!((dot_product(&left, &right).unwrap() - 32.0).abs() < 1e-12);
    assert!((mean(&left).unwrap() - 2.0).abs() < 1e-12);
    println!("Rust vector math passed: dot=32, mean=2");
}