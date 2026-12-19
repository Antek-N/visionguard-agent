"""
Neural network model loading for the anonymization pipeline.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, cast

from fast_alpr import ALPR
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from visionguard.core.anonymization.config import AnonymizerConfig
from visionguard.paths import WEIGHTS_DIR

logger = logging.getLogger(__name__)

YOLO_VEHICLE_WEIGHTS = "yolov8m.pt"


def _ensure_yolo_weights(filename: str) -> Path:
    """
    Return a local path under ``WEIGHTS_DIR`` for an Ultralytics weight file.

    If the file is missing, trigger an Ultralytics download (typically into CWD)
    and relocate it into ``.weights/`` so the project root stays clean.

    :param filename: Ultralytics weight basename (e.g. ``yolov8m.pt``).
    :return: Absolute path to the cached weights file.
    :raises FileNotFoundError: If download / relocate fails.
    """
    weights_dir = Path(WEIGHTS_DIR)
    weights_dir.mkdir(parents=True, exist_ok=True)
    target = weights_dir / filename
    if target.is_file():
        return target.resolve()

    logger.info("Downloading YOLO weights %s into %s", filename, weights_dir)
    # Side effect: Ultralytics downloads ``filename`` into the process CWD when absent
    YOLO(filename)
    cwd_file = Path(filename)
    if cwd_file.is_file():
        shutil.move(str(cwd_file), str(target))
    if not target.is_file():
        raise FileNotFoundError(f"Failed to download or locate YOLO weights: {filename}")
    return target.resolve()


def load_detection_models(config: AnonymizerConfig) -> tuple[ALPR, YOLO, YOLO]:
    """
    Initialize ALPR, face detection YOLO, and vehicle detection YOLO models.

    Downloads weights from HuggingFace Hub / Ultralytics if not already cached,
    moves models to the configured device, and optionally converts to FP16.

    :param config: Anonymizer configuration containing device and precision settings.
    :return: Tuple of ``(alpr_detector, face_model, vehicle_model)``.
    """
    logger.info("Initializing anonymization models on device: %s", config.device.upper())

    # License plate detector + OCR (fast-alpr wraps YOLOv9 detector + MobileViT OCR)
    alpr_detector = ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="global-plates-mobile-vit-v2-model",
    )

    # Face weights live on HuggingFace; download once, then reuse the local cache
    face_model_path = hf_hub_download(repo_id="Bingsu/adetailer", filename="face_yolov8m.pt")
    face_model = YOLO(face_model_path).to(config.device)

    # COCO YOLOv8m — used only for car/motorcycle/bus/truck proposals
    vehicle_weights = _ensure_yolo_weights(YOLO_VEHICLE_WEIGHTS)
    vehicle_model = YOLO(str(vehicle_weights)).to(config.device)

    # Half precision on CUDA roughly doubles throughput with little accuracy loss
    # Ultralytics stubs type `.model` as str | None; at runtime it is an nn.Module
    if config.use_half:
        cast(Any, face_model.model).half()
        cast(Any, vehicle_model.model).half()

    return alpr_detector, face_model, vehicle_model
