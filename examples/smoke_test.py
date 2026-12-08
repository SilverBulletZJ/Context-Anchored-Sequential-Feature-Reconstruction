"""Run a CPU-only forward/backward check using synthetic features."""

import math

import torch

from cassr import CASSR, TRAJECTORY_ORDER, cassr_loss, linear_temperature
from cassr.losses import orthogonality_loss, supervised_contrastive_loss


def main() -> None:
    torch.manual_seed(42)
    batch, width, context_width = 4, 16, 24
    model = CASSR(hidden_dim=width, context_dim=context_width)
    features = tuple(torch.randn(batch, width, requires_grad=True) for _ in range(3))
    context = torch.randn(batch, context_width)
    labels = torch.tensor([0, 0, 1, 1])

    assert linear_temperature(0) == 1.0 and linear_temperature(49) == 0.1
    assert math.isclose(linear_temperature(20), 1.0 - 0.9 * 20 / 49)
    result = model(*features, context, tau=linear_temperature(0))
    assert result.logits.shape == (batch, 2)
    assert result.trajectory_embeddings.shape == (batch, 6, width)
    assert result.stage1_corrections.shape == result.stage2_corrections.shape == (batch, 6, width)
    torch.testing.assert_close(result.route_weights.sum(dim=1), torch.ones(batch))
    assert (result.route_weights > 0).all() and (result.route_weights < 1).all()
    torch.testing.assert_close(
        result.embedding,
        (result.route_weights[..., None] * result.trajectory_embeddings).sum(dim=1),
    )
    loss = cassr_loss(result, labels, contrastive_weight=0.2)
    assert torch.isfinite(loss.total)
    loss.total.backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in features)
    router_grad = model.navigator.router[-1].weight.grad
    assert router_grad is not None and torch.isfinite(router_grad).all() and router_grad.norm() > 0
    # Routing must also propagate gradients to every modality representation.
    routing_result = model(*features, context, tau=1.0)
    routing_grads = torch.autograd.grad(routing_result.route_logits.sum(), features)
    assert all(grad.norm() > 0 for grad in routing_grads)

    with torch.inference_mode():
        model.eval()
        first_eval = model(*features, context, tau=0.1)
        second_eval = model(*features, context, tau=0.1)
        torch.testing.assert_close(first_eval.logits, second_eval.logits, rtol=0, atol=0)
        torch.testing.assert_close(
            first_eval.route_weights, (first_eval.route_logits / 0.1).softmax(dim=-1),
        )
        modalities = dict(zip("VAT", features))
        for index, (start, middle, end) in enumerate(TRAJECTORY_ORDER):
            intermediate, delta1 = model.stage1(modalities[start], modalities[middle], context)
            trajectory, delta2 = model.stage2(intermediate, modalities[end], context)
            torch.testing.assert_close(first_eval.trajectory_embeddings[:, index], trajectory)
            torch.testing.assert_close(first_eval.stage1_corrections[:, index], delta1)
            torch.testing.assert_close(first_eval.stage2_corrections[:, index], delta2)

    identical = torch.ones(2, 6, width)
    torch.testing.assert_close(orthogonality_loss(identical), torch.tensor(15.0))
    torch.testing.assert_close(orthogonality_loss(torch.eye(6)[None]), torch.tensor(0.0))
    same_embedding = torch.ones(4, width, requires_grad=True)
    expected_supcon = torch.tensor(4 * math.log(3))
    torch.testing.assert_close(supervised_contrastive_loss(same_embedding, labels, 0.07), expected_supcon)
    no_positives = supervised_contrastive_loss(same_embedding, torch.arange(4), 0.07)
    torch.testing.assert_close(no_positives, torch.tensor(0.0))
    no_positives.backward()
    assert same_embedding.grad is not None and torch.isfinite(same_embedding.grad).all()
    singleton = supervised_contrastive_loss(same_embedding[:1], labels[:1], 0.07)
    torch.testing.assert_close(singleton, torch.tensor(0.0))
    print("CASSR CPU smoke test passed (forward, gradients, six paths, routing, and losses).")


if __name__ == "__main__":
    main()
