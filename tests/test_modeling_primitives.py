import pytest

pytest.importorskip("torch")

import torch

from workbench.protein_folding.modeling_primitives.triangle_update import (
    AttentionWithPairBias,
    TriangleMultiplicativeUpdate,
)


@pytest.mark.parametrize("direction", ["incoming", "outgoing"])
def test_triangle_masks_and_gradients(direction):
    torch.manual_seed(42)
    pair = torch.randn(2, 4, 4, 6, requires_grad=True)
    mask = torch.ones(2, 4, 4, dtype=torch.bool)
    mask[:, 0, 1] = False
    result = TriangleMultiplicativeUpdate(6, 8, direction)(pair, mask)
    assert result.shape == pair.shape
    assert not result[:, 0, 1].any()
    result.square().mean().backward()
    assert torch.isfinite(pair.grad).all()


def test_pair_bias_attention_shapes_and_gradients():
    torch.manual_seed(42)
    sequence = torch.randn(2, 5, 12, requires_grad=True)
    pair = torch.randn(2, 5, 5, 6, requires_grad=True)
    mask = torch.tensor([[True, True, True, False, False], [False] * 5])
    model = AttentionWithPairBias(12, 6, 3)
    result = model(sequence, pair, mask)
    assert result.shape == sequence.shape
    assert not result[~mask].any()
    result.square().mean().backward()
    assert torch.isfinite(pair.grad).all()
    assert torch.isfinite(sequence.grad).all()
    with pytest.raises(ValueError, match="expected sequence"):
        model(sequence, pair[:, 1:], mask)
