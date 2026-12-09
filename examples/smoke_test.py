"""Run a CPU-only forward/backward check using synthetic features."""

import math

import torch

from cassr import CASSR, TRAJECTORY_ORDER, cassr_loss, linear_temperature
from cassr.losses import orthogonality_loss, supervised_contrastive_loss


def check_sequence_inputs() -> None:
    model = CASSR(hidden_dim=8, context_dim=6, num_heads=2).eval()
    video, audio, text = torch.randn(2, 4, 8), torch.randn(2, 3, 8), torch.randn(2, 8)
    context = torch.randn(2, 6)
    video_mask = torch.tensor([[False, False, True, True], [False, False, False, True]])
    audio_mask = torch.tensor([[False, False, False], [False, False, True]])
    masks = dict(video_padding_mask=video_mask, audio_padding_mask=audio_mask)
    with torch.no_grad():
        output = model(video, audio, text, context, tau=1.0, **masks)
        changed = model(video, audio, text, -context, tau=1.0, **masks)
        # ATV and VAT both attend to multiple audio or video tokens at stage 1.
        assert (output.stage1_corrections - changed.stage1_corrections).abs().max() > 1e-5
        assert (output.stage2_corrections - changed.stage2_corrections).abs().max() > 1e-5
        for index, (start, middle, end) in enumerate(TRAJECTORY_ORDER):
            memory = dict(V=video, A=audio, T=text)
            padding = dict(V=video_mask, A=audio_mask, T=None)
            pooled = dict(
                V=video.masked_fill(video_mask[..., None], 0).sum(1) / (~video_mask).sum(1, keepdim=True),
                A=audio.masked_fill(audio_mask[..., None], 0).sum(1) / (~audio_mask).sum(1, keepdim=True),
                T=text,
            )
            state, delta1 = model.stage1(
                pooled[start], memory[middle], context, incoming_padding_mask=padding[middle],
            )
            final, delta2 = model.stage2(
                state, memory[end], context, incoming_padding_mask=padding[end],
            )
            torch.testing.assert_close(output.trajectory_embeddings[:, index], final)
            torch.testing.assert_close(output.stage1_corrections[:, index], delta1)
            torch.testing.assert_close(output.stage2_corrections[:, index], delta2)
        contaminated = video.masked_fill(video_mask[..., None], float("nan"))
        padded = torch.cat((contaminated, torch.full_like(video[:, :1], float("nan"))), dim=1)
        padded_mask = torch.cat((video_mask, torch.ones_like(video_mask[:, :1])), dim=1)
        padding_output = model(
            padded, audio, text, context, tau=1.0,
            video_padding_mask=padded_mask, audio_padding_mask=audio_mask,
        )
        for field in vars(output):
            torch.testing.assert_close(getattr(output, field), getattr(padding_output, field))
        vectors = (video[:, 0], audio[:, 0], text)
        original = model(*vectors, context, tau=1.0)
        single_token = model(
            *(v.unsqueeze(1) for v in vectors), context, tau=1.0,
            video_padding_mask=torch.zeros(2, 1, dtype=torch.bool),
        )
        for field in vars(original):
            torch.testing.assert_close(getattr(original, field), getattr(single_token, field))

    video.requires_grad_()
    result = model(video, audio, text, context, tau=1.0, **masks)
    result.stage1_corrections.square().sum().backward()
    assert torch.isfinite(video.grad).all() and video.grad[video_mask].count_nonzero() == 0
    assert model.stage1.film[0].weight.grad.norm() > 0
    try:
        model(video, audio, text, context, tau=1.0, video_padding_mask=torch.ones_like(video_mask))
    except ValueError as error:
        assert "at least one valid token" in str(error)
    else:
        raise AssertionError("Expected fully padded samples to be rejected")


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
    check_sequence_inputs()
    print("CASSR CPU smoke test passed (forward, gradients, six paths, routing, and losses).")


if __name__ == "__main__":
    main()
