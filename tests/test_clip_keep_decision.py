"""CLIP keep labels: confident keep vs borderline keep that needs VLM."""

from visionguard.tools.prefilter_tool import clip_keep_decision


def test_confident_keep_stays_kept() -> None:
    assert clip_keep_decision(25.0, borderline_margin=10.0) == "kept"


def test_borderline_keep_is_kept_to_check() -> None:
    assert clip_keep_decision(10.0, borderline_margin=10.0) == "kept_to_check"
    assert clip_keep_decision(4.2, borderline_margin=10.0) == "kept_to_check"


def test_missing_distance_defaults_to_kept() -> None:
    assert clip_keep_decision(None, borderline_margin=10.0) == "kept"
