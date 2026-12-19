"""
VLM audit selection: which detections become edge cases.

Default band is ``[confidence, confidence + low_confidence_margin]``.
With face/plate conf=0.35 and margin=0.15 the upper bound is 0.50 —
scores ≤ 0.50 are flagged; clear highs (e.g. 0.90) are not.
"""

from visionguard.core.anonymization.config import AnonymizerConfig
from visionguard.core.anonymization.run import _analyze_detections_for_audit


def _cfg(**kwargs) -> AnonymizerConfig:
    """CPU config with the production-like low-confidence window."""
    return AnonymizerConfig(
        device="cpu",
        confidence_face=0.35,
        confidence_plate=0.35,
        low_confidence_margin=0.15,
        **kwargs,
    )


def test_flags_low_confidence_face_and_plate() -> None:
    """0.40 sits inside [0.35, 0.50] → both face and plate issues emitted."""
    cases = _analyze_detections_for_audit(
        filename="x.jpg",
        output_path="/out/x.jpg",
        vehicles=[],
        plates=[[10, 10, 50, 30, 0.40, "plate"]],
        faces=[[1, 1, 20, 30, 0.40, "face"]],
        config=_cfg(),
    )
    issues = {c["issue"] for c in cases}
    assert "low_confidence_face" in issues
    assert "low_confidence_plate" in issues


def test_high_confidence_detections_not_flagged() -> None:
    """Scores well above the audit window must not create VLM work."""
    cases = _analyze_detections_for_audit(
        filename="x.jpg",
        output_path="/out/x.jpg",
        vehicles=[],
        plates=[[10, 10, 50, 30, 0.90, "plate"]],
        faces=[[1, 1, 20, 30, 0.90, "face"]],
        config=_cfg(),
    )
    assert cases == []


def test_vehicle_without_plate_flagged() -> None:
    """Vehicle + empty plate list is a GDPR leak risk → audit issue."""
    cases = _analyze_detections_for_audit(
        filename="x.jpg",
        output_path="/out/x.jpg",
        vehicles=[[0, 0, 100, 80, 0.7, "vehicle"]],
        plates=[],
        faces=[],
        config=_cfg(flag_vehicles_without_plates=True),
    )
    assert any(c["issue"] == "vehicle_detected_without_plate" for c in cases)


def test_vehicle_without_plate_can_be_disabled() -> None:
    """Feature flag lets operators silence the vehicle-without-plate rule."""
    cases = _analyze_detections_for_audit(
        filename="x.jpg",
        output_path="/out/x.jpg",
        vehicles=[[0, 0, 100, 80, 0.7, "vehicle"]],
        plates=[],
        faces=[],
        config=_cfg(flag_vehicles_without_plates=False),
    )
    assert cases == []
