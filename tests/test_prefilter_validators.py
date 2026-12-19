"""
CLIP prefilter config validators (threshold, prompts, folder existence).

These run before any model download — cheap guards against bad CLI / tool args.
"""

import pytest

from visionguard.core.evaluation.clip_common import ValidationError
from visionguard.core.evaluation.clip_prefilter.validators import (
    _check_filter_prompts,
    _check_filter_threshold,
    _is_percentage,
    _validate_prefilter_config,
)


def test_is_percentage() -> None:
    """Accept numeric values in [0, 100]; reject out-of-range and non-numeric."""
    assert _is_percentage(0) is True
    assert _is_percentage(50.5) is True
    assert _is_percentage(100) is True
    assert _is_percentage(-1) is False
    assert _is_percentage(101) is False
    assert _is_percentage("nope") is False


def test_filter_threshold_bounds() -> None:
    """Threshold uses the same [0, 100] rule as ``_is_percentage``."""
    errors, _ = _check_filter_threshold(40.0)
    assert errors == []
    errors, _ = _check_filter_threshold(120.0)
    assert errors


def test_filter_prompts_require_pos_neg() -> None:
    """
    Both ``pos`` and ``neg`` keys are required; entries must be non-empty strings.

    Missing ``neg`` or blank prompt text should surface as validation errors.
    """
    errors, _ = _check_filter_prompts({"pos": ["sunny"], "neg": ["rain"]})
    assert errors == []

    errors, _ = _check_filter_prompts({"pos": ["sunny"]})
    assert any("neg" in e for e in errors)

    errors, _ = _check_filter_prompts({"pos": [""], "neg": ["rain"]})
    assert errors


def test_validate_prefilter_config_raises_on_missing_folder(tmp_path) -> None:
    """Full config check fails fast when the image folder does not exist."""
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValidationError):
        _validate_prefilter_config(
            image_folder=str(missing),
            device="cpu",
            model_names=("ViT-B/32",),
            beta_sigmoid=30.0,
            filter_threshold=50.0,
            filter_prompts={"pos": ["a"], "neg": ["b"]},
            raise_on_error=True,
        )
