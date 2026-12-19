type Parameters = [f64; 12];
type Vector = [f64; 2];

struct ForwardPass {
    hidden: Vector,
    probabilities: Vector,
    loss: f64,
}

fn forward(parameters: &Parameters, input: Vector, label: usize) -> ForwardPass {
    assert!(label < 2, "class label must be 0 or 1");
    let mut hidden = [0.0; 2];
    for i in 0..2 {
        hidden[i] = (parameters[4 + i]
            + parameters[2 * i] * input[0]
            + parameters[2 * i + 1] * input[1])
            .tanh();
    }

    let mut logits = [parameters[10], parameters[11]];
    for i in 0..2 {
        for c in 0..2 {
            logits[c] += parameters[6 + 2 * i + c] * hidden[i];
        }
    }
    let maximum = logits[0].max(logits[1]);
    let first = (logits[0] - maximum).exp();
    let second = (logits[1] - maximum).exp();
    let normalizer = first + second;
    let probabilities = [first / normalizer, second / normalizer];
    let log_partition = maximum + normalizer.ln();
    ForwardPass {
        hidden,
        probabilities,
        loss: log_partition - logits[label],
    }
}

fn backward(parameters: &Parameters, input: Vector, label: usize) -> Parameters {
    let result = forward(parameters, input, label);
    let mut logits_gradient = result.probabilities;
    logits_gradient[label] -= 1.0;
    let mut gradient = [0.0; 12];
    let mut hidden_gradient = [0.0; 2];
    for i in 0..2 {
        for c in 0..2 {
            gradient[6 + 2 * i + c] = result.hidden[i] * logits_gradient[c];
            hidden_gradient[i] += parameters[6 + 2 * i + c] * logits_gradient[c];
        }
    }
    gradient[10] = logits_gradient[0];
    gradient[11] = logits_gradient[1];
    for i in 0..2 {
        let preactivation_gradient =
            hidden_gradient[i] * (1.0 - result.hidden[i] * result.hidden[i]);
        gradient[4 + i] = preactivation_gradient;
        gradient[2 * i] = preactivation_gradient * input[0];
        gradient[2 * i + 1] = preactivation_gradient * input[1];
    }
    gradient
}

fn residual_block(input: Vector) -> Vector {
    [1.2 * input[0] - 0.1 * input[1], 0.4 * input[0] + 1.3 * input[1]]
}

fn residual_objective(input: Vector, cotangent: Vector) -> f64 {
    let output = residual_block(input);
    output[0] * cotangent[0] + output[1] * cotangent[1]
}

fn main() {
    let parameters: Parameters = [
        0.15, -0.25, 0.35, 0.2, 0.05, -0.1, 0.4, -0.3, -0.2, 0.25, 0.1, -0.05,
    ];
    let input = [0.6, -1.2];
    let label = 1;
    let result = forward(&parameters, input, label);
    let gradient = backward(&parameters, input, label);
    let step = 1e-6;
    for i in 0..parameters.len() {
        let mut plus = parameters;
        let mut minus = parameters;
        plus[i] += step;
        minus[i] -= step;
        let numeric = (forward(&plus, input, label).loss - forward(&minus, input, label).loss)
            / (2.0 * step);
        assert!((numeric - gradient[i]).abs() < 2e-7, "parameter {i} gradient mismatch");
    }

    let logits = [0.2_f64, -0.4, 0.7];
    let tangent = [0.3_f64, 1.1, -0.2];
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponentials = logits.map(|value| (value - maximum).exp());
    let total: f64 = exponentials.iter().sum();
    let forward_tangent: f64 = exponentials
        .iter()
        .zip(tangent)
        .map(|(value, direction)| value * direction)
        .sum::<f64>()
        / total;
    let mut probabilities = exponentials;
    probabilities.iter_mut().for_each(|value| *value /= total);
    let reverse_vjp: f64 = probabilities.iter().zip(tangent).map(|(g, d)| g * d).sum();
    assert!((forward_tangent - reverse_vjp).abs() < 1e-14);

    let point = [0.3, -0.4];
    let cotangent = [1.2, -0.7];
    let expected_vjp = [
        1.2 * cotangent[0] + 0.4 * cotangent[1],
        -0.1 * cotangent[0] + 1.3 * cotangent[1],
    ];
    for i in 0..2 {
        let mut plus = point;
        let mut minus = point;
        plus[i] += step;
        minus[i] -= step;
        let numeric = (residual_objective(plus, cotangent) - residual_objective(minus, cotangent))
            / (2.0 * step);
        assert!((numeric - expected_vjp[i]).abs() < 1e-8);
    }

    println!("Week 6 Rust checks passed; loss {:.8}; checked all 12 network gradients", result.loss);
}