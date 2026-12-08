"""The paper's joint training objective as a standalone PyTorch utility."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import CASSROutput, TRAJECTORY_ORDER


@dataclass
class CASSRLoss:
    total: Tensor
    classification: Tensor
    orthogonality: Tensor
    contrastive: Tensor


def _stable_precision(value: Tensor) -> Tensor:
    return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value


def orthogonality_loss(trajectories: Tensor) -> Tensor:
    """Sum 15 absolute cosines per sample (Eq. 9), then average the batch."""
    normalized = F.normalize(_stable_precision(trajectories), dim=-1)
    i, j = torch.triu_indices(
        len(TRAJECTORY_ORDER), len(TRAJECTORY_ORDER), offset=1, device=trajectories.device,
    )
    return (normalized[:, i] * normalized[:, j]).sum(dim=-1).abs().sum(dim=-1).mean()


def supervised_contrastive_loss(embedding: Tensor, labels: Tensor, temperature: float) -> Tensor:
    """Eq. 10 with the anchor sum and anchors without positives omitted."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("contrastive temperature must be finite and positive")
    embedding = _stable_precision(embedding)
    if embedding.shape[0] < 2:
        return embedding.sum() * 0.0

    normalized = F.normalize(embedding, dim=-1)
    scores = (normalized[:, None, :] * normalized[None, :, :]).sum(dim=-1) / temperature
    self_mask = torch.eye(scores.shape[0], dtype=torch.bool, device=scores.device)
    positives = (labels[:, None] == labels[None, :]) & ~self_mask
    log_denominator = scores.masked_fill(self_mask, -torch.inf).logsumexp(dim=1)
    log_prob = scores - log_denominator[:, None]
    positive_count = positives.sum(dim=1).clamp_min(1)
    return -(log_prob.masked_fill(~positives, 0).sum(dim=1) / positive_count).sum()


def cassr_loss(
    result: CASSROutput, labels: Tensor, *, contrastive_weight: float,
    classification_weight: float = 1.0, orthogonality_weight: float = 0.1,
    focal_gamma: float = 2.0, contrastive_temperature: float = 0.07,
) -> CASSRLoss:
    """Combine Focal Loss, trajectory orthogonality, and supervised contrastive loss."""
    if labels.shape != (result.logits.shape[0],) or labels.dtype != torch.long:
        raise ValueError("labels must contain one torch.long class index per sample")
    logits = _stable_precision(result.logits)
    log_pt = F.log_softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)
    classification = (-(1 - log_pt.exp()).pow(focal_gamma) * log_pt).mean()
    orthogonality = orthogonality_loss(result.trajectory_embeddings)
    contrastive = supervised_contrastive_loss(result.embedding, labels, contrastive_temperature)
    return CASSRLoss(
        total=(
            classification_weight * classification
            + orthogonality_weight * orthogonality
            + contrastive_weight * contrastive
        ),
        classification=classification,
        orthogonality=orthogonality,
        contrastive=contrastive,
    )
