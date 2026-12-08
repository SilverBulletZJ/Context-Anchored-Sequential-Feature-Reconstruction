"""CASSR fusion over independently encoded modality vectors (paper §3)."""

from dataclasses import dataclass
from itertools import permutations
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_ORDERS = tuple(permutations(range(3)))
TRAJECTORY_ORDER = tuple("".join("VAT"[index] for index in order) for order in _ORDERS)


def linear_temperature(epoch: int) -> float:
    """Return the paper's routing temperature for a zero-based training epoch."""
    if epoch < 0:
        raise ValueError("epoch must be non-negative")
    return 0.1 if epoch >= 49 else 1.0 - 0.9 * (epoch / 49)


class CMRA(nn.Module):
    """Context-modulated residual attention (Eqs. 1–4) for pooled features."""

    def __init__(self, hidden_dim: int, context_dim: int, num_heads: int) -> None:
        super().__init__()
        self.film = nn.Sequential(
            nn.Linear(context_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, 2 * hidden_dim),
        )
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, current: Tensor, incoming: Tensor, context: Tensor) -> tuple[Tensor, Tensor]:
        scale, shift = self.film(context).chunk(2, dim=-1)
        query = (scale * current + shift).unsqueeze(1)
        support = incoming.unsqueeze(1)
        # The attention layer projects K and V from the same incoming feature.
        # With one support vector, the attention softmax has a single entry.
        correction, _ = self.attention(query, support, support, need_weights=False)
        correction = correction.squeeze(1)
        return self.norm(current + correction), correction


class CGMITN(nn.Module):
    """Score and softly weight the six modality orders (Eqs. 5–7)."""

    def __init__(self, hidden_dim: int, context_dim: int) -> None:
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(3 * hidden_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(TRAJECTORY_ORDER)),
        )

    def forward(
        self, video: Tensor, audio: Tensor, text: Tensor, context: Tensor,
        *, tau: float, sample_gumbel: bool,
    ) -> tuple[Tensor, Tensor]:
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("tau must be finite and positive")
        logits = self.router(torch.cat((video, audio, text, context), dim=-1))
        if sample_gumbel:
            weights = F.gumbel_softmax(logits, tau=tau, hard=False, dim=-1)
        else:
            weights = F.softmax(logits / tau, dim=-1)
        return logits, weights


@dataclass
class CASSROutput:
    """Classification output and intermediate tensors in TRAJECTORY_ORDER."""

    logits: Tensor
    embedding: Tensor
    route_logits: Tensor
    route_weights: Tensor
    trajectory_embeddings: Tensor
    stage1_corrections: Tensor
    stage2_corrections: Tensor


class CASSR(nn.Module):
    """Fuse three pooled [B, H] features and a question embedding [B, C]."""

    def __init__(
        self, hidden_dim: int = 256, context_dim: int = 768,
        num_heads: int = 4, num_classes: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim < 2 or context_dim < 1 or num_classes < 2:
            raise ValueError("expected hidden_dim >= 2, context_dim >= 1, and num_classes >= 2")
        if num_heads < 1 or hidden_dim % num_heads:
            raise ValueError("num_heads must be positive and divide hidden_dim")

        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.navigator = CGMITN(hidden_dim, context_dim)
        self.stage1 = CMRA(hidden_dim, context_dim, num_heads)
        self.stage2 = CMRA(hidden_dim, context_dim, num_heads)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.register_buffer("_orders", torch.tensor(_ORDERS), persistent=False)

    def forward(
        self, video: Tensor, audio: Tensor, text: Tensor, context: Tensor,
        *, tau: float, sample_gumbel: bool | None = None,
    ) -> CASSROutput:
        """By default, sample Gumbel noise in training and omit it in evaluation."""
        if video.ndim != 2 or video.shape[0] == 0:
            raise ValueError("video must be a nonempty [B, H] tensor")
        batch_size = video.shape[0]
        for name, feature, width in (
            ("video", video, self.hidden_dim), ("audio", audio, self.hidden_dim),
            ("text", text, self.hidden_dim), ("context", context, self.context_dim),
        ):
            if feature.shape != (batch_size, width) or not feature.is_floating_point():
                raise ValueError(f"{name} must be a floating-point tensor of shape [{batch_size}, {width}]")

        route_logits, route_weights = self.navigator(
            video, audio, text, context, tau=tau,
            sample_gumbel=self.training if sample_gumbel is None else sample_gumbel,
        )
        modalities = torch.stack((video, audio, text), dim=1)
        paths = modalities[:, self._orders]  # [B, six trajectories, three stages, H]
        first, second, third = (
            feature.reshape(-1, self.hidden_dim) for feature in paths.unbind(dim=2)
        )
        anchors = context.repeat_interleave(len(TRAJECTORY_ORDER), dim=0)
        intermediate, delta1 = self.stage1(first, second, anchors)
        final, delta2 = self.stage2(intermediate, third, anchors)

        path_shape = (batch_size, len(TRAJECTORY_ORDER), self.hidden_dim)
        trajectory_embeddings = final.reshape(path_shape)
        embedding = (route_weights.unsqueeze(-1) * trajectory_embeddings).sum(dim=1)
        return CASSROutput(
            logits=self.classifier(embedding),
            embedding=embedding,
            route_logits=route_logits,
            route_weights=route_weights,
            trajectory_embeddings=trajectory_embeddings,
            stage1_corrections=delta1.reshape(path_shape),
            stage2_corrections=delta2.reshape(path_shape),
        )
