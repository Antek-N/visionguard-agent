"""
360° panorama bounding-box remapping across the horizontal seam.

Tiles can straddle the wrap edge (x wraps modulo panorama width). A box that
crosses that edge must split into a right-edge fragment and a left-edge fragment.
"""

from visionguard.core.anonymization.detection import _map_bounding_box_to_global


def test_normal_box_stays_single() -> None:
    """Interior tile: local coords + offset → one global box, no wrap."""
    boxes = _map_bounding_box_to_global(
        box_x1=10,
        box_y1=20,
        box_x2=50,
        box_y2=60,
        confidence_score=0.9,
        offset_x=100,
        offset_y=0,
        original_width=4000,
        box_type="vehicle",
    )
    assert len(boxes) == 1
    # 10+100 … 50+100
    assert boxes[0][:4] == [110, 20, 150, 60]


def test_seam_crossing_box_splits_into_two() -> None:
    """
    Tile near the right edge: local box maps past ``original_width`` and wraps.

    offset_x=900, local [50, 150] → global x in [950, 1050] on a 1000-wide
    panorama → split into [950, 1000] (right) and [0, 50] (left).
    """
    original_width = 1000
    boxes = _map_bounding_box_to_global(
        box_x1=50,
        box_y1=10,
        box_x2=150,
        box_y2=40,
        confidence_score=0.8,
        offset_x=900,
        offset_y=0,
        original_width=original_width,
        box_type="vehicle",
    )
    assert len(boxes) == 2
    left, right = boxes
    assert left[0] == 950
    assert left[2] == original_width
    assert right[0] == 0
    assert right[2] == 50
