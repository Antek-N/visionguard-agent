"""
Perspective (rectilinear) projection from 360° equirectangular panoramas.
"""

import contextlib
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import piexif

    _HAS_PIEXIF = True
except ImportError:
    _HAS_PIEXIF = False

logger = logging.getLogger(__name__)

# Relative yaw offsets from the calibrated forward axis → diagonal roadside views
DIAGONAL_CROP_ANGLES: dict[str, float] = {
    "diag_front_left_45deg": -45.0,
    "diag_front_right_45deg": 45.0,
    "diag_rear_left_135deg": -135.0,
    "diag_rear_right_135deg": 135.0,
}


def _copy_exif(src_path: Path, dst_path: Path) -> None:
    """
    Copy EXIF metadata from ``src_path`` onto ``dst_path`` when piexif is available.

    Failures are ignored — many images simply have no EXIF header.

    :param src_path: Original panorama path.
    :param dst_path: Written crop JPEG path.
    :return: ``None``.
    """
    if not _HAS_PIEXIF:
        return
    with contextlib.suppress(Exception):
        piexif.transplant(str(src_path), str(dst_path))


def generate_rectilinear_maps(
    eq_width: int,
    eq_height: int,
    crop_size: int,
    fov_deg: float,
    yaw_deg: float,
    pitch_deg: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build OpenCV remap grids that sample a perspective crop from an equirectangular image.

    :param eq_width: Equirectangular panorama width in pixels.
    :param eq_height: Equirectangular panorama height in pixels.
    :param crop_size: Output square crop side length in pixels.
    :param fov_deg: Horizontal field of view of the virtual camera.
    :param yaw_deg: Absolute yaw looking direction in degrees ``[0, 360)``.
    :param pitch_deg: Pitch above the horizon (positive looks slightly downward).
    :return: ``(map_x, map_y)`` float32 arrays of shape ``(crop_size, crop_size)``
        for ``cv2.remap``.
    """
    fov_rad = np.radians(fov_deg)
    focal_length = 0.5 * crop_size / np.tan(0.5 * fov_rad)

    # Pixel coordinates centered on the virtual image plane
    u = np.arange(crop_size) - (crop_size - 1) / 2.0
    v = np.arange(crop_size) - (crop_size - 1) / 2.0
    u_grid, v_grid = np.meshgrid(u, v)

    z = np.full_like(u_grid, focal_length, dtype=np.float32)
    x = u_grid.astype(np.float32)
    y = v_grid.astype(np.float32)

    # Unit rays from the camera through each output pixel
    norm = np.sqrt(x**2 + y**2 + z**2)
    x, y, z = x / norm, y / norm, z / norm

    pitch_rad = np.radians(pitch_deg)
    yaw_rad = np.radians(yaw_deg)

    r_pitch = np.array(
        [
            [1, 0, 0],
            [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
            [0, np.sin(pitch_rad), np.cos(pitch_rad)],
        ]
    )

    r_yaw = np.array(
        [
            [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
            [0, 1, 0],
            [-np.sin(yaw_rad), 0, np.cos(yaw_rad)],
        ]
    )

    r_total = r_yaw @ r_pitch

    rays = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=0)
    rotated_rays = r_total @ rays

    rx = rotated_rays[0].reshape((crop_size, crop_size))
    ry = rotated_rays[1].reshape((crop_size, crop_size))
    rz = rotated_rays[2].reshape((crop_size, crop_size))

    # Convert direction vectors to equirectangular longitude / latitude
    lon = np.arctan2(rx, rz)
    lat = np.arcsin(np.clip(-ry, -1.0, 1.0))

    map_x = (lon / (2 * np.pi) + 0.5) * eq_width
    map_y = (-lat / np.pi + 0.5) * eq_height

    return map_x.astype(np.float32), map_y.astype(np.float32)


def generate_calibration_views(
    image_path: Path | str,
    crop_size: int = 384,
    fov_deg: float = 90.0,
    pitch_deg: float = 6.0,
) -> list[tuple[float, np.ndarray]]:
    """
    Generate six labeled perspective views (yaw 0°…300° step 60°) for VLM yaw calibration.

    :param image_path: Path to an equirectangular panorama.
    :param crop_size: Side length of each calibration crop.
    :param fov_deg: Horizontal field of view per view.
    :param pitch_deg: Camera pitch above the horizon.
    :return: List of ``(yaw_degrees, bgr_image)`` pairs with yaw burned into the frame.
    :raises ValueError: If the panorama cannot be read.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to read panorama: {image_path}")
    h, w = img.shape[:2]

    views: list[tuple[float, np.ndarray]] = []
    for yaw in (0.0, 60.0, 120.0, 180.0, 240.0, 300.0):
        map_x, map_y = generate_rectilinear_maps(w, h, crop_size, fov_deg, yaw, pitch_deg)
        crop = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        # Overlay helps the VLM associate each thumbnail with its absolute yaw
        cv2.putText(
            crop,
            f"YAW: {int(yaw)} deg",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        views.append((yaw, crop))
    return views


def process_panorama(
    image_path: Path | str,
    output_dir: Path | str,
    crop_size: int = 512,
    fov_deg: float = 90.0,
    pitch_deg: float = 6.0,
    camera_yaw_offset: float = 272.0,
) -> list[Path]:
    """
    Extract four diagonal perspective crops from one panorama and preserve EXIF.

    Crops are named with English diagonal tags relative to ``camera_yaw_offset``.

    :param image_path: Path to the equirectangular source image.
    :param output_dir: Directory where crop JPEGs are written.
    :param crop_size: Output crop width/height in pixels.
    :param fov_deg: Horizontal field of view per crop.
    :param pitch_deg: Camera pitch above the horizon.
    :param camera_yaw_offset: Absolute yaw of the vehicle's forward road axis.
    :return: Paths of the four written crop files.
    :raises FileNotFoundError: If ``image_path`` does not exist.
    :raises ValueError: If the image cannot be decoded.
    """
    src_path = Path(image_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Missing file: {src_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(src_path))
    if img is None:
        raise ValueError(f"Failed to read: {src_path}")

    h, w = img.shape[:2]

    saved_crop_paths: list[Path] = []
    for name, rel_angle in DIAGONAL_CROP_ANGLES.items():
        actual_yaw = (camera_yaw_offset + rel_angle) % 360.0
        map_x, map_y = generate_rectilinear_maps(w, h, crop_size, fov_deg, actual_yaw, pitch_deg)
        crop = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        crop_filename = out_path / f"{src_path.stem}_{name}_{crop_size}x{crop_size}.jpg"
        cv2.imwrite(str(crop_filename), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        _copy_exif(src_path, crop_filename)
        saved_crop_paths.append(crop_filename)

    return saved_crop_paths


def project_panorama_folder(
    input_dir: Path | str,
    output_dir: Path | str,
    crop_size: int = 512,
    fov_deg: float = 90.0,
    pitch_deg: float = 6.0,
    camera_yaw_offset: float = 272.0,
) -> dict[str, Any]:
    """
    Batch-project every panorama in ``input_dir`` into diagonal perspective crops.

    :param input_dir: Folder of equirectangular panoramas.
    :param output_dir: Destination folder for all crops.
    :param crop_size: Output crop width/height in pixels.
    :param fov_deg: Horizontal field of view per crop.
    :param pitch_deg: Camera pitch above the horizon.
    :param camera_yaw_offset: Absolute yaw of the forward driving axis.
    :return: Summary dict with counts, paths, and a ``crops`` list of
        ``{source_panorama, crop_filename, crop_path}`` entries.
    """
    in_path = Path(input_dir).expanduser().resolve()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    valid_extensions = {".jpg", ".jpeg", ".png"}
    image_files = sorted(p for p in in_path.glob("*") if p.is_file() and p.suffix.lower() in valid_extensions)

    all_crops: list[dict[str, str]] = []
    for img_path in image_files:
        crops = process_panorama(
            image_path=img_path,
            output_dir=out_path,
            crop_size=crop_size,
            fov_deg=fov_deg,
            pitch_deg=pitch_deg,
            camera_yaw_offset=camera_yaw_offset,
        )
        for crop_path in crops:
            all_crops.append(
                {
                    "source_panorama": img_path.name,
                    "crop_filename": crop_path.name,
                    "crop_path": str(crop_path),
                }
            )

    return {
        "input_dir": str(in_path),
        "output_dir": str(out_path),
        "panoramas_processed": len(image_files),
        "crops_generated": len(all_crops),
        "camera_yaw_offset": camera_yaw_offset,
        "crop_size": crop_size,
        "fov_deg": fov_deg,
        "crops": all_crops,
    }
