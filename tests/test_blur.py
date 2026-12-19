"""
Elliptical anonymization blur (pure numpy/OpenCV — no ML models).

Checks that the core region actually changes, tiny ROIs are skipped safely,
and the public in-place API blurs faces when enabled.
"""

import numpy as np

from visionguard.core.anonymization.blur import _apply_blur, apply_anonymization_blur
from visionguard.core.anonymization.config import AnonymizerConfig


def test_apply_blur_changes_core_region() -> None:
    """Dark square on a light background must not survive elliptical blur."""
    image = np.full((80, 80, 3), 200, dtype=np.uint8)
    image[30:50, 30:50] = 0  # distinct core pattern
    blurred = _apply_blur(image.copy(), (30, 30, 50, 50), blur_intensity=31)
    assert blurred.shape == image.shape
    # Sample the ellipse center — should differ from the original zeros
    assert not np.array_equal(blurred[35:45, 35:45], image[35:45, 35:45])


def test_apply_blur_tiny_roi_returns_unchanged() -> None:
    """ROIs smaller than 4x4 cannot be downscaled/blurred — return as-is."""
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    out = _apply_blur(tiny, (0, 0, 2, 2), blur_intensity=31)
    assert np.array_equal(out, tiny)


def test_apply_anonymization_blur_in_place_for_face() -> None:
    """``apply_anonymization_blur`` mutates the image when blur_faces=True."""
    image = np.full((120, 120, 3), 180, dtype=np.uint8)
    image[40:70, 40:70] = 10
    before = image.copy()
    cfg = AnonymizerConfig(device="cpu", blur_faces=True, blur_plates=False, blur_intensity=31)

    apply_anonymization_blur(
        image,
        vehicle_boxes=[],
        plate_boxes=[],
        face_boxes=[[40, 40, 70, 70, 0.9, "face"]],
        config=cfg,
    )
    assert not np.array_equal(image[45:65, 45:65], before[45:65, 45:65])
