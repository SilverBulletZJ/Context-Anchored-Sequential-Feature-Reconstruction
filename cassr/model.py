"""CASSR fusion over independently encoded modality vectors or sequences."""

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
    """Use one context-modulated query to attend to an incoming modality."""

    def __init__(self, hidden_dim: int, context_dim: int, num_heads: int) -> None:
        super().__init__()
        self.film = nn.Sequential(
            nn.Linear(context_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, 2 * hidden_dim),
        )
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self, current: Tensor, incoming: Tensor, context: Tensor,
        *, incoming_padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Read a [B, H] vector or [B, L, H] sequence with True for padding."""
        support = incoming.unsqueeze(1) if incoming.ndim == 2 else incoming
        if (support.ndim != 3 or support.shape[1] == 0
                or support.shape[0] != current.shape[0] or support.shape[-1] != current.shape[-1]):
            raise ValueError("incoming must be [B, H] or nonempty [B, L, H], matching current")
        support = _mask_support(support, incoming_padding_mask, "incoming")
        scale, shift = self.film(context).chunk(2, dim=-1)
        query = (scale * current + shift).unsqueeze(1)
        correction, _ = self.attention(
            query, support, support, key_padding_mask=incoming_padding_mask,
            need_weights=False,
        )
        correction = correction.squeeze(1)
        return self.norm(current + correction), correction


def _mask_support(tokens: Tensor, mask: Tensor | None, name: str) -> Tensor:
    if mask is None:
        return tokens
    if mask.shape != tokens.shape[:2] or mask.dtype != torch.bool or mask.device != tokens.device:
        raise ValueError(f"{name} padding mask must be bool [B, L] on the same device")
    if mask.all(dim=1).any():
        raise ValueError(f"{name} must have at least one valid token per sample")
    # Mask before K/V projection as well as in attention. Padding may contain NaNs.
    return tokens.masked_fill(mask.unsqueeze(-1), 0)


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
    """Fuse encoded modality features and a question embedding [B, C]."""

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
        video_padding_mask: Tensor | None = None,
        audio_padding_mask: Tensor | None = None,
        text_padding_mask: Tensor | None = None,
    ) -> CASSROutput:
        """Read each modality as [B, H] or [B, L, H]. Padding masks mark ignored tokens."""
        if context.ndim != 2 or context.shape[0] == 0 or context.shape[1] != self.context_dim:
            raise ValueError(f"context must have shape [B, {self.context_dim}] with B > 0")
        if not context.is_floating_point():
            raise ValueError("context must be floating-point")
        batch_size = context.shape[0]
        pooled, memories, masks = [], [], []
        for name, feature, mask in (
            ("video", video, video_padding_mask), ("audio", audio, audio_padding_mask),
            ("text", text, text_padding_mask),
        ):
            tokens = feature.unsqueeze(1) if feature.ndim == 2 else feature
            if (tokens.ndim != 3 or tokens.shape[1] == 0 or tokens.shape[0] != batch_size
                    or tokens.shape[-1] != self.hidden_dim or not tokens.is_floating_point()):
                raise ValueError(f"{name} must be floating-point [B, H] or nonempty [B, L, H]")
            tokens = _mask_support(tokens, mask, name)
            if mask is None:
                pooled.append(tokens.squeeze(1) if tokens.shape[1] == 1 else tokens.mean(dim=1))
            else:
                pooled.append(tokens.sum(dim=1) / (~mask).sum(dim=1, keepdim=True))
            memories.append(tokens)
            masks.append(mask)

        route_logits, route_weights = self.navigator(
            *pooled, context, tau=tau,
            sample_gumbel=self.training if sample_gumbel is None else sample_gumbel,
        )
        start, middle, end = self._orders.unbind(dim=1)
        first = torch.stack(pooled, dim=1)[:, start].reshape(-1, self.hidden_dim)
        support_length = max(memory.shape[1] for memory in memories)
        padding = [support_length - memory.shape[1] for memory in memories]
        support = torch.stack(
            [F.pad(memory, (0, 0, 0, pad)) if pad else memory
             for memory, pad in zip(memories, padding)],
            dim=1,
        )
        support_mask = None
        if any(padding) or any(mask is not None for mask in masks):
            padded_masks = []
            for memory, mask, pad in zip(memories, masks, padding):
                if mask is None:
                    mask = memory.new_zeros(memory.shape[:2], dtype=torch.bool)
                padded_masks.append(F.pad(mask, (0, pad), value=True) if pad else mask)
            support_mask = torch.stack(padded_masks, dim=1)

        anchors = context.repeat_interleave(len(TRAJECTORY_ORDER), dim=0)
        second = support[:, middle].reshape(-1, support_length, self.hidden_dim)
        third = support[:, end].reshape(-1, support_length, self.hidden_dim)
        second_mask = None if support_mask is None else support_mask[:, middle].reshape(-1, support_length)
        third_mask = None if support_mask is None else support_mask[:, end].reshape(-1, support_length)
        intermediate, delta1 = self.stage1(first, second, anchors, incoming_padding_mask=second_mask)
        final, delta2 = self.stage2(intermediate, third, anchors, incoming_padding_mask=third_mask)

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
