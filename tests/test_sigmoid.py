"""
CLIP sigmoid percent mapping.

``sigmoid_probability`` maps similarity delta → [0, 100].
"""

import torch

from visionguard.core.evaluation.clip_common.model import sigmoid_probability


def test_sigmoid_probability_scalar_midpoint() -> None:
    """delta = 0 is the decision boundary → exactly 50% (beta only sets steepness)."""
    assert abs(float(sigmoid_probability(0.0, 30.0)) - 50.0) < 1e-6


def test_sigmoid_probability_tensor_matches_scalar() -> None:
    """Tensor path must preserve shape and match the scalar midpoint rule."""
    delta = torch.tensor([0.0, 1.0])
    out = sigmoid_probability(delta, 10.0)
    assert isinstance(out, torch.Tensor)
    assert abs(float(out[0]) - 50.0) < 1e-4
    assert float(out[1]) > 50.0  # positive delta → above 50%
