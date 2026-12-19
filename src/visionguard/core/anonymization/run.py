"""
Batch orchestrator: iterate over a folder, detect, blur, and save anonymized images.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fast_alpr import ALPR
from ultralytics import YOLO

from visionguard.core.anonymization.blur import apply_anonymization_blur
from visionguard.core.anonymization.config import (
    AnonymizationRunSummary,
    AnonymizerConfig,
)
from visionguard.core.anonymization.detection import detect_objects_hybrid
from visionguard.core.anonymization.io import save_image_with_exif
from visionguard.core.anonymization.models import load_detection_models

logger = logging.getLogger(__name__)


def _analyze_detections_for_audit(
    filename: str,
    output_path: str,
    vehicles: list[list[Any]],
    plates: list[list[Any]],
    faces: list[list[Any]],
    config: AnonymizerConfig,
) -> list[dict[str, Any]]:
    """
    Collect edge-case detections that should be verified by the VLM inspector.

    Flags low-confidence faces/plates (within ``confidence + low_confidence_margin``)
    and optionally vehicles with no ALPR plate (GDPR leak risk).

    :param filename: Source image basename.
    :param output_path: Path of the anonymized output image.
    :param vehicles: Vehicle boxes ``[x1, y1, x2, y2, conf, type]``.
    :param plates: Plate boxes in the same format.
    :param faces: Face boxes in the same format.
    :param config: Thresholds and feature flags for audit selection.
    :return: List of edge-case dicts (``issue``, ``confidence``, optional ``bbox``).
    """
    edge_cases: list[dict[str, Any]] = []

    if config.blur_faces:
        face_upper_bound = config.confidence_face + config.low_confidence_margin
        for face in faces:
            conf = float(face[4])
            if conf <= face_upper_bound:
                edge_cases.append(
                    {
                        "filename": filename,
                        "image_path": output_path,
                        "issue": "low_confidence_face",
                        "confidence": round(conf, 3),
                        "bbox": face[:4],
                    }
                )

    if config.blur_plates:
        plate_upper_bound = config.confidence_plate + config.low_confidence_margin
        for plate in plates:
            conf = float(plate[4])
            if conf <= plate_upper_bound:
                edge_cases.append(
                    {
                        "filename": filename,
                        "image_path": output_path,
                        "issue": "low_confidence_plate",
                        "confidence": round(conf, 3),
                        "bbox": plate[:4],
                    }
                )

        # Large vehicle detected but ALPR found no plate -> GDPR leak risk
        if config.flag_vehicles_without_plates and len(vehicles) > 0 and len(plates) == 0:
            max_vehicle_conf = max(float(v[4]) for v in vehicles)
            edge_cases.append(
                {
                    "filename": filename,
                    "image_path": output_path,
                    "issue": "vehicle_detected_without_plate",
                    "confidence": round(max_vehicle_conf, 3),
                    "vehicle_count": len(vehicles),
                }
            )

    return edge_cases


def process_single_image(
    image_path: Path | str,
    alpr_detector: ALPR,
    face_model: YOLO,
    vehicle_model: YOLO,
    config: AnonymizerConfig,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """
    Load one image, run hybrid detection, apply anonymization blur, and return metadata.

    :param image_path: Path to the source image on disk.
    :param alpr_detector: Initialized ALPR instance for plate detection.
    :param face_model: Loaded face YOLO model.
    :param vehicle_model: Loaded vehicle YOLO model.
    :param config: Anonymizer settings (thresholds, blur toggles, panorama mode).
    :return: ``(anonymized_bgr_image, meta)`` or ``(None, {})`` if the file cannot be read.
        ``meta`` includes blur counts and raw detection lists for audit.
    """
    source_path = Path(image_path)
    original_image = cv2.imread(str(source_path))
    if original_image is None:
        logger.error("Failed to read image file from disk: %s", source_path)
        return None, {}

    output_image = original_image.copy()
    vehicles, plates, faces = detect_objects_hybrid(alpr_detector, face_model, vehicle_model, original_image, config)
    apply_anonymization_blur(output_image, vehicles, plates, faces, config)

    meta = {
        "vehicles_detected": len(vehicles),
        "plates_blurred": len(plates) if config.blur_plates else 0,
        "faces_blurred": len(faces) if config.blur_faces else 0,
        "raw_vehicles": vehicles,
        "raw_plates": plates,
        "raw_faces": faces,
    }
    return output_image, meta


def anonymize_image_folder(config: AnonymizerConfig) -> AnonymizationRunSummary:
    """
    Batch-anonymize all supported images in ``config.input_dir``.

    Loads detection models once, processes images sequentially, and writes JPEGs
    concurrently via a thread pool. Skips existing outputs unless overwrite is on.

    :param config: Full anonymizer configuration (paths, thresholds, device).
    :return: ``AnonymizationRunSummary`` with counts, edge cases, and per-file stats.
    :raises ValueError: If the input folder is missing or both blur targets are disabled.
    """
    input_dir = Path(config.input_dir).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if not config.blur_faces and not config.blur_plates:
        raise ValueError("Enable at least one anonymization target: faces and/or plates.")

    supported_extensions = (".jpg", ".jpeg", ".png")
    all_files = sorted(path for path in input_dir.glob("*") if path.suffix.lower() in supported_extensions)

    files_to_process: list[Path] = []
    skipped_count = 0
    for file_path in all_files:
        output_path = output_dir / file_path.name
        if not config.overwrite_existing and output_path.exists() and output_path.stat().st_size > 0:
            skipped_count += 1
            continue
        files_to_process.append(file_path)

    if not files_to_process:
        return AnonymizationRunSummary(
            input_dir=str(input_dir),
            output_dir=str(output_dir),
            total_images=len(all_files),
            processed_images=0,
            skipped_images=skipped_count,
            failed_images=0,
            total_faces_blurred=0,
            total_plates_blurred=0,
            low_confidence_detections=[],
            per_file_stats=[],
            overwrite_existing=config.overwrite_existing,
            blur_faces=config.blur_faces,
            blur_plates=config.blur_plates,
            device=config.device,
        )

    alpr_detector, face_model, vehicle_model = load_detection_models(config)
    save_futures = []
    failed_count = 0
    processed_count = 0
    total_faces = 0
    total_plates = 0
    all_edge_cases: list[dict[str, Any]] = []
    per_file_stats: list[dict[str, Any]] = []

    # Overlap detection (GPU) with threaded JPEG+EXIF writes
    with ThreadPoolExecutor(max_workers=config.num_save_threads) as executor:
        for index, file_path in enumerate(files_to_process, start=1):
            logger.info("[%d/%d] Processing image: %s", index, len(files_to_process), file_path.name)
            processed_image, meta = process_single_image(file_path, alpr_detector, face_model, vehicle_model, config)
            if processed_image is None:
                failed_count += 1
                continue

            destination_path = output_dir / file_path.name
            future = executor.submit(save_image_with_exif, file_path, destination_path, processed_image)
            save_futures.append(future)

            processed_count += 1
            total_faces += meta["faces_blurred"]
            total_plates += meta["plates_blurred"]

            file_edge_cases = _analyze_detections_for_audit(
                filename=file_path.name,
                output_path=str(destination_path),
                vehicles=meta["raw_vehicles"],
                plates=meta["raw_plates"],
                faces=meta["raw_faces"],
                config=config,
            )
            all_edge_cases.extend(file_edge_cases)

            per_file_stats.append(
                {
                    "filename": file_path.name,
                    "output_path": str(destination_path),
                    "faces_blurred": meta["faces_blurred"],
                    "plates_blurred": meta["plates_blurred"],
                    "needs_vlm_audit": len(file_edge_cases) > 0,
                }
            )

        # Propagate any write errors from the thread pool
        for future in as_completed(save_futures):
            future.result()

    return AnonymizationRunSummary(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        total_images=len(all_files),
        processed_images=processed_count,
        skipped_images=skipped_count,
        failed_images=failed_count,
        total_faces_blurred=total_faces,
        total_plates_blurred=total_plates,
        low_confidence_detections=all_edge_cases,
        per_file_stats=per_file_stats,
        overwrite_existing=config.overwrite_existing,
        blur_faces=config.blur_faces,
        blur_plates=config.blur_plates,
        device=config.device,
    )
