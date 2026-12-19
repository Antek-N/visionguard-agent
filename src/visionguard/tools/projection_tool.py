"""
Agent tools for VLM-assisted panorama yaw calibration and rectilinear crop projection.
"""

import os
from pathlib import Path
from typing import Any

import cv2
from google.genai import types
from pydantic import BaseModel, Field

from visionguard.core.projection import generate_calibration_views, project_panorama_folder
from visionguard.paths import PATH_PANORAMA_CROPS
from visionguard.tools.gemini import generate_structured
from visionguard.tools.state import PipelineState


class YawCalibrationResult(BaseModel):
    """Structured VLM response identifying the vehicle's forward road axis."""

    forward_yaw_deg: float = Field(
        description="Estimated yaw angle (0 to 360) pointing straight ahead down the road in the direction of travel."
    )
    confidence: str = Field(description="high, medium, or low")
    reasoning: str = Field(
        description="Visual cues used to identify the forward driving axis (lanes, signs, hood, vanishing point)."
    )


class DiagonalCropVerification(BaseModel):
    """Structured VLM response checking whether projected crops are diagonally framed."""

    is_diagonal_aligned: bool = Field(
        description=(
            "True if the 4 crops show diagonal roadside/building views (~45 deg off road axis) "
            "rather than looking straight down the road."
        )
    )
    suggested_yaw_correction_deg: float = Field(
        default=0.0,
        description="Suggested angle adjustment in degrees if the crops are misaligned (0.0 if aligned).",
    )
    explanation: str


def _encode_bgr_to_jpeg(img_bgr: Any, quality: int = 85) -> bytes:
    """
    Encode an OpenCV BGR image to JPEG bytes for Gemini multimodal input.

    :param img_bgr: BGR ``ndarray`` as returned by ``cv2.imread`` / remap.
    :param quality: JPEG quality in ``[0, 100]``.
    :return: Encoded JPEG byte string.
    :raises RuntimeError: If OpenCV fails to encode the image.
    """
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode calibration image to JPEG.")
    return buf.tobytes()


def run_calibrate_panorama_yaw(image_folder: str, api_key: str = "") -> dict[str, Any]:
    """
    Estimate the forward ``camera_yaw_offset`` for 360° panoramas via VLM.

    Takes the first image in ``image_folder``, renders six perspective samples
    (0°…300°), and asks Gemini which direction points straight along the road.

    :param image_folder: Folder containing anonymized equirectangular panoramas.
    :param api_key: Gemini API key; empty string falls back to client env defaults.
    :return: Dict with ``status``, ``recommended_camera_yaw_offset``, ``confidence``,
        and ``reasoning``, or an error payload when no panoramas are found.
    """
    in_path = Path(image_folder).expanduser().resolve()
    valid_ext = {".jpg", ".jpeg", ".png"}
    panoramas = sorted(p for p in in_path.glob("*") if p.is_file() and p.suffix.lower() in valid_ext)

    if not panoramas:
        return {"status": "error", "message": f"No panoramas found in {image_folder}"}

    sample_pano = panoramas[0]
    views = generate_calibration_views(sample_pano, crop_size=384, fov_deg=90.0, pitch_deg=6.0)

    contents: list[Any] = [
        (
            "You are calibrating a 360-degree vehicle-mounted camera. "
            "Attached are 6 perspective views extracted from one panorama at yaw angles 0, 60, 120, 180, 240, and 300 degrees. "
            "Identify which direction points STRAIGHT AHEAD along the road/lane axis (direction of travel, vanishing point of road markings, traffic signs facing the camera). "
            "Interpolate the exact `forward_yaw_deg` (0-360) even if the road axis lies between two sample angles (e.g., 272 deg)."
        )
    ]

    for yaw, img_bgr in views:
        contents.append(f"Sample angle: {int(yaw)} degrees")
        contents.append(types.Part.from_bytes(data=_encode_bgr_to_jpeg(img_bgr), mime_type="image/jpeg"))

    calibration = generate_structured(contents, YawCalibrationResult, api_key=api_key)
    assert isinstance(calibration, YawCalibrationResult)
    return {
        "status": "calibrated",
        "sample_panorama": sample_pano.name,
        "recommended_camera_yaw_offset": calibration.forward_yaw_deg,
        "confidence": calibration.confidence,
        "reasoning": calibration.reasoning,
    }


def run_project_panoramas(
    state: PipelineState,
    input_dir: str,
    output_dir: str = PATH_PANORAMA_CROPS,
    camera_yaw_offset: float = 272.0,
    crop_size: int = 512,
    fov_deg: float = 90.0,
    pitch_deg: float = 6.0,
    verify_alignment_with_vlm: bool = True,
) -> dict[str, Any]:
    """
    Project each 360° panorama into four diagonal rectilinear crops and update the ledger.

    Optionally verifies with VLM that the crops are diagonal (not straight-down-road).
    Parent panorama ledger entries are removed so downstream CLIP/VLM steps operate on crops.
    Each crop is keyed in ``state.records`` by its on-disk basename (aligned with VLM).

    :param state: Shared pipeline ledger and API key container.
    :param input_dir: Folder of anonymized equirectangular panoramas.
    :param output_dir: Destination for crops (default ``data/workspace/panorama_crops``).
    :param camera_yaw_offset: Absolute yaw (degrees) of the forward driving axis.
    :param crop_size: Output crop width/height in pixels.
    :param fov_deg: Horizontal field of view for each perspective crop.
    :param pitch_deg: Camera pitch above the horizon (positive looks slightly down).
    :param verify_alignment_with_vlm: When ``True``, ask Gemini to check diagonal framing.
    :return: Dict with crop counts, output path, yaw used, and optional
        ``alignment_verification`` report.
    """
    summary = project_panorama_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        crop_size=crop_size,
        fov_deg=fov_deg,
        pitch_deg=pitch_deg,
        camera_yaw_offset=camera_yaw_offset,
    )

    # Inherit local privacy stats from each panorama onto its crops; CLIP sets the
    # final bucket later. Ledger key = on-disk basename (same string VLM will see),
    # so inspect_edge_cases_vlm can resolve records by filename. If two panoramas
    # emit the same crop basename in one folder, core overwrites on disk and the
    # last ledger write wins — intentional simple model (no phantom prefixed keys).
    source_panos_seen: set[str] = set()
    for crop_info in summary["crops"]:
        pano_name = crop_info["source_panorama"]
        crop_path = crop_info["crop_path"]
        source_panos_seen.add(pano_name)

        parent_rec = state.records.get(pano_name)
        # Always key by on-disk basename (== crop_filename) so VLM audit can find the row
        ledger_key = os.path.basename(crop_path)
        rec = state.get_or_create(ledger_key, crop_path)
        rec.filename = ledger_key
        rec.current_path = crop_path
        rec.final_bucket = "raw"
        if parent_rec:
            rec.gdpr_status = parent_rec.gdpr_status
            rec.faces_blurred = parent_rec.faces_blurred
            rec.plates_blurred = parent_rec.plates_blurred

    # Drop full-panorama rows so the curated set is crop-centric
    for pano_name in source_panos_seen:
        state.records.pop(pano_name, None)

    verification_report: dict[str, Any] | None = None
    if verify_alignment_with_vlm and len(summary["crops"]) >= 4:
        sample_crops = summary["crops"][:4]
        contents: list[Any] = [
            (
                "Verify whether these 4 rectilinear crops extracted from a 360 panorama are properly angled DIAGONALLY "
                "(front-left -45°, front-right +45°, rear-left -135°, rear-right +135° relative to the vehicle's forward road axis). "
                "If a crop points straight down the center of the road instead of diagonally toward buildings/roadsides, "
                "set `is_diagonal_aligned=False` and estimate `suggested_yaw_correction_deg`."
            )
        ]
        for c in sample_crops:
            img = cv2.imread(c["crop_path"])
            if img is not None:
                contents.append(f"Crop: {c['crop_filename']}")
                contents.append(types.Part.from_bytes(data=_encode_bgr_to_jpeg(img), mime_type="image/jpeg"))

        verification = generate_structured(
            contents,
            DiagonalCropVerification,
            api_key=state.api_key,
        )
        assert isinstance(verification, DiagonalCropVerification)
        verification_report = verification.model_dump()

    result = {
        "panoramas_processed": summary["panoramas_processed"],
        "crops_generated": summary["crops_generated"],
        "output_dir": summary["output_dir"],
        "camera_yaw_offset": camera_yaw_offset,
        "alignment_verification": verification_report,
    }
    state.history.append({"step": "panorama_projection", "summary": result})
    return result
