import math
from typing import Literal

import torch
from torch import Tensor, nn


class TriangleMultiplicativeUpdate(nn.Module):
    """Mix pair features along paths that share the third vertex."""

    def __init__(
        self,
        pair_channels: int,
        hidden_channels: int,
        direction: Literal["outgoing", "incoming"],
    ):
        super().__init__()
        if direction not in {"outgoing", "incoming"}:
            raise ValueError("unknown triangle direction")
        self.direction = direction
        self.norm = nn.LayerNorm(pair_channels)
        self.left = nn.Linear(pair_channels, hidden_channels)
        self.right = nn.Linear(pair_channels, hidden_channels)
        self.left_gate = nn.Linear(pair_channels, hidden_channels)
        self.right_gate = nn.Linear(pair_channels, hidden_channels)
        self.hidden_norm = nn.LayerNorm(hidden_channels)
        self.output = nn.Linear(hidden_channels, pair_channels)
        self.output_gate = nn.Linear(pair_channels, pair_channels)

    def forward(self, pair: Tensor, mask: Tensor) -> Tensor:
        if (
            pair.ndim < 3
            or pair.shape[-3] != pair.shape[-2]
            or mask.shape != pair.shape[:-1]
        ):
            raise ValueError("expected pair (..., N, N, C) and mask (..., N, N)")
        pair = self.norm(pair)
        valid = mask[..., None].bool()
        left = (self.left(pair) * self.left_gate(pair).sigmoid()).masked_fill(~valid, 0)
        right = (self.right(pair) * self.right_gate(pair).sigmoid()).masked_fill(
            ~valid, 0
        )
        equation = (
            "...ikc,...jkc->...ijc"
            if self.direction == "outgoing"
            else "...kic,...kjc->...ijc"
        )
        update = self.output(self.hidden_norm(torch.einsum(equation, left, right)))
        result: Tensor = update * self.output_gate(pair).sigmoid()
        return result.masked_fill(~valid, 0)


class AttentionWithPairBias(nn.Module):
    """Multihead sequence attention with a learned bias per residue pair."""

    def __init__(self, channels: int, pair_channels: int, heads: int):
        super().__init__()
        if heads <= 0 or channels <= 0 or channels % heads:
            raise ValueError("sequence channels must be divisible by the head count")
        self.heads = heads
        self.width = channels // heads
        self.qkv = nn.Linear(channels, channels * 3)
        self.bias = nn.Linear(pair_channels, heads, bias=False)
        self.out = nn.Linear(channels, channels)

    def forward(self, sequence: Tensor, pair: Tensor, mask: Tensor) -> Tensor:
        expected = (*sequence.shape[:-2], sequence.shape[-2], sequence.shape[-2])
        if (
            sequence.ndim < 2
            or pair.shape[:-1] != expected
            or mask.shape != sequence.shape[:-1]
        ):
            raise ValueError(
                "expected sequence (..., N, C), pair (..., N, N, P) and mask (..., N)"
            )
        q, k, v = (
            self.qkv(sequence).unflatten(-1, (3, self.heads, self.width)).unbind(-3)
        )
        logits = torch.einsum("...ihc,...jhc->...hij", q, k) / math.sqrt(self.width)
        logits = logits + self.bias(pair).movedim(-1, -3)
        keep_keys = mask[..., None, None, :].bool()
        weights = logits.masked_fill(~keep_keys, torch.finfo(logits.dtype).min).softmax(
            -1
        )
        weights = weights.masked_fill(~keep_keys, 0)
        mix = torch.einsum("...hij,...jhc->...ihc", weights, v).flatten(-2)
        result: Tensor = self.out(mix)
        return result.masked_fill(~mask[..., None].bool(), 0)
