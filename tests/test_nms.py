"""
OpenCV NMS on detection boxes.

NMS drops the weaker of two heavily overlapping boxes while keeping distant detections.
"""

from visionguard.core.anonymization.detection import _apply_non_max_suppression


def test_nms_keeps_higher_score_of_overlapping_boxes() -> None:
    """
    Two near-identical boxes → keep the higher score; a far box stays too.

    Boxes are ``[x1, y1, x2, y2, score, type]``; OpenCV NMS uses IoU 0.3 here.
    """
    boxes = [
        [0, 0, 50, 50, 0.9, "face"],
        [5, 5, 55, 55, 0.5, "face"],  # heavy overlap, lower score → suppressed
        [200, 200, 240, 240, 0.8, "face"],  # distant → kept
    ]
    kept = _apply_non_max_suppression(boxes, iou_threshold=0.3)
    assert len(kept) == 2
    scores = sorted(float(b[4]) for b in kept)
    assert scores == [0.8, 0.9]


def test_nms_empty_input() -> None:
    """Empty candidate list is a no-op (no OpenCV call / no crash)."""
    assert _apply_non_max_suppression([]) == []
