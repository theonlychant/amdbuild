"""Optional CPU PyTorch check: autograd graph, VJP, and float precision comparison."""

import torch
import torch.nn.functional as functional


def calculate(dtype):
    features = torch.tensor([0.6, -1.2], dtype=dtype)
    first_weights = torch.tensor([[0.15, -0.25], [0.35, 0.2]], dtype=dtype, requires_grad=True)
    first_bias = torch.tensor([0.05, -0.1], dtype=dtype, requires_grad=True)
    second_weights = torch.tensor([[0.4, -0.3], [-0.2, 0.25]], dtype=dtype, requires_grad=True)
    second_bias = torch.tensor([0.1, -0.05], dtype=dtype, requires_grad=True)

    hidden = torch.tanh(first_weights @ features + first_bias)
    logits = second_weights.T @ hidden + second_bias
    loss = functional.cross_entropy(logits.unsqueeze(0), torch.tensor([1]))
    gradients_and_vjp = torch.autograd.grad(
        loss,
        (first_weights, first_bias, second_weights, second_bias, logits),
        retain_graph=True,
    )
    gradients = gradients_and_vjp[:4]

    # Vector-Jacobian product: d(loss)/d(logits) is the softmax probability minus one-hot target.
    probabilities = torch.softmax(logits.detach(), dim=0)
    expected_logits_vjp = probabilities.clone()
    expected_logits_vjp[1] -= 1.0
    logits_vjp = gradients_and_vjp[4]
    torch.testing.assert_close(logits_vjp, expected_logits_vjp)

    # detach creates a value without history; a fresh graph is needed for another backward pass.
    detached_hidden = hidden.detach()
    assert not detached_hidden.requires_grad and detached_hidden.grad_fn is None
    return loss.detach(), gradients, first_weights, first_bias, second_weights, second_bias, features


def main():
    loss64, gradients64, *_ = calculate(torch.float64)
    loss32, gradients32, *_ = calculate(torch.float32)
    assert torch.isfinite(loss64) and torch.isfinite(loss32)

    # Check one reverse-mode derivative against a central difference in float64.
    loss, gradients, first_weights, first_bias, second_weights, second_bias, features = calculate(torch.float64)
    epsilon = 1e-6
    plus = first_weights.detach().clone()
    minus = first_weights.detach().clone()
    plus[0, 0] += epsilon
    minus[0, 0] -= epsilon

    def evaluate(candidate):
        hidden = torch.tanh(candidate @ features + first_bias.detach())
        logits = second_weights.detach().T @ hidden + second_bias.detach()
        return functional.cross_entropy(logits.unsqueeze(0), torch.tensor([1])).item()

    numerical = (evaluate(plus) - evaluate(minus)) / (2.0 * epsilon)
    torch.testing.assert_close(
        gradients[0][0, 0], torch.tensor(numerical, dtype=torch.float64), rtol=1e-6, atol=1e-8
    )

    difference = max(
        (left - right).abs().max().item()
        for left, right in zip(gradients64, gradients32)
    )
    print(
        "CPU PyTorch autograd checks passed; "
        f"float64 loss {loss64.item():.8f}, float32 loss {loss32.item():.8f}, "
        f"max gradient precision difference {difference:.3e}"
    )


if __name__ == "__main__":
    main()