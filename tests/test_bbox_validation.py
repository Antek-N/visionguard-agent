"""
Geometric filters for face / plate boxes (no YOLO weights needed).

Faces must look portrait-ish; plates must clear a size floor and either be
high-confidence or backed by OCR / a wide aspect ratio.
"""

from visionguard.core.anonymization.detection import (
    _is_valid_face_bounding_box,
    _is_valid_plate_bounding_box,
)


def test_face_box_accepts_portrait_ratio() -> None:
    """30x40 -> height/width ~1.33, inside the allowed [0.65, 2.2] band."""
    assert _is_valid_face_bounding_box(30, 40) is True


def test_face_box_rejects_too_small_or_extreme_ratio() -> None:
    """Tiny boxes and very wide/flat boxes are almost always false positives."""
    assert _is_valid_face_bounding_box(8, 10, minimum_size=12) is False
    assert _is_valid_face_bounding_box(100, 40) is False  # aspect 0.4 < 0.65


def test_plate_box_high_confidence_passes() -> None:
    """Confidence ≥ 0.50 skips the OCR / aspect fallback checks."""
    assert _is_valid_plate_bounding_box(100, 30, confidence=0.8) is True


def test_plate_box_rejects_tiny_or_bad_aspect() -> None:
    """Hard floors: width≥10, height≥6; aspect must stay in [0.5, 6.5]."""
    assert _is_valid_plate_bounding_box(5, 5, confidence=0.9) is False
    assert _is_valid_plate_bounding_box(200, 10, confidence=0.9) is False  # aspect 20


def test_plate_box_low_confidence_needs_ocr_or_wide_shape() -> None:
    """
    Weak detections (conf < 0.50) need extra evidence.

    Square-ish boxes without OCR text are rejected; OCR text or width/height
    ≥ 1.1 is enough to keep them.
    """
    # Tall-ish weak detection without OCR → reject
    assert _is_valid_plate_bounding_box(40, 40, confidence=0.3, ocr_text="") is False
    # Same geometry with OCR → accept
    assert _is_valid_plate_bounding_box(40, 40, confidence=0.3, ocr_text="ABC123") is True
    # Wider weak detection without OCR → accept
    assert _is_valid_plate_bounding_box(80, 30, confidence=0.3, ocr_text="") is True
