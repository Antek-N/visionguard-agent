"""
Equirectangular → diagonal rectilinear crop projection.

Uses tiny synthetic panoramas (gradient JPEGs) so remap + I/O are exercised
without real 360° assets. Crop tags must stay English (no legacy ``skos_``).
"""

from pathlib import Path

import cv2
import numpy as np

from visionguard.core.projection.rectilinear import (
    DIAGONAL_CROP_ANGLES,
    generate_calibration_views,
    generate_rectilinear_maps,
    process_panorama,
    project_panorama_folder,
)


def _write_fake_panorama(path: Path, width: int = 64, height: int = 32) -> Path:
    """Write a small RGB gradient JPEG — enough for cv2.remap to succeed."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :, 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    img[:, :, 2] = 128
    assert cv2.imwrite(str(path), img)
    return path


def test_generate_rectilinear_maps_shapes() -> None:
    """Map grids are float32 and match the requested square crop size."""
    map_x, map_y = generate_rectilinear_maps(64, 32, crop_size=16, fov_deg=90.0, yaw_deg=0.0)
    assert map_x.shape == (16, 16)
    assert map_y.shape == (16, 16)
    assert map_x.dtype == np.float32


def test_process_panorama_writes_four_english_named_crops(tmp_path: Path) -> None:
    """
    One panorama → four diagonal crops named from DIAGONAL_CROP_ANGLES keys.

    Also guards against regressing to the old Polish ``skos_*`` filenames.
    """
    src = _write_fake_panorama(tmp_path / "pano.jpg")
    out_dir = tmp_path / "crops"
    crops = process_panorama(src, out_dir, crop_size=32, camera_yaw_offset=270.0)

    assert len(crops) == 4
    assert all(p.is_file() for p in crops)
    names = {p.name for p in crops}
    for tag in DIAGONAL_CROP_ANGLES:
        assert any(tag in name for name in names)
    assert not any("skos_" in name for name in names)


def test_generate_calibration_views_six_angles(tmp_path: Path) -> None:
    """Yaw calibration always samples 0°…300° in 60° steps."""
    src = _write_fake_panorama(tmp_path / "pano.jpg")
    views = generate_calibration_views(src, crop_size=24)
    assert [yaw for yaw, _ in views] == [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    assert all(img.shape[0] == 24 and img.shape[1] == 24 for _, img in views)


def test_project_panorama_folder_summary(tmp_path: Path) -> None:
    """Batch helper: N panoramas x 4 diagonals -> summary counts and crop list."""
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _write_fake_panorama(in_dir / "a.jpg")
    _write_fake_panorama(in_dir / "b.jpg")

    summary = project_panorama_folder(in_dir, out_dir, crop_size=24)
    assert summary["panoramas_processed"] == 2
    assert summary["crops_generated"] == 8  # 2 x 4
    assert len(summary["crops"]) == 8
