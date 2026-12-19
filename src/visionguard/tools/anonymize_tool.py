"""
Agent tool wrapping the YOLO + ALPR privacy anonymization pipeline.
"""

import gc
from pathlib import Path
from typing import Any

import torch

from visionguard.core.anonymization import AnonymizerConfig, anonymize_image_folder
from visionguard.paths import PATH_ANONYMIZED
from visionguard.tools.state import PipelineState


def run_anonymize_images(
    state: PipelineState,
    input_dir: str,
    output_dir: str = PATH_ANONYMIZED,
    blur_faces: bool = True,
    blur_plates: bool = True,
    confidence_threshold: float = 0.35,
    is_panorama: bool = False,
) -> dict[str, Any]:
    """
    Anonymize faces and/or license plates in every image under ``input_dir``.

    Updates the session ledger, frees GPU memory afterward, and returns a compact
    summary suitable for the LLM (``per_file_stats`` is stripped to save context).

    Privacy / GDPR / RODO verification is local (YOLO + ALPR). Do not send
    anonymization edge cases to an external VLM for privacy audit.

    :param state: Shared pipeline ledger and API key container.
    :param input_dir: Folder of source images to anonymize.
    :param output_dir: Destination folder for anonymized images (default ``data/workspace/anonymized``).
    :param blur_faces: When ``True``, detect and blur human faces.
    :param blur_plates: When ``True``, detect and blur license plates.
    :param confidence_threshold: Detection confidence floor for both faces and plates.
    :param is_panorama: When ``True``, enable 360° seam-aware multi-pass detection.
    :return: Summary dict with counts, device info, and local edge-case notes
        (without ``per_file_stats``).
    """
    config = AnonymizerConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        blur_faces=blur_faces,
        blur_plates=blur_plates,
        confidence_face=confidence_threshold,
        confidence_plate=confidence_threshold,
        is_panorama=is_panorama,
        overwrite_existing=True,
    )

    summary = anonymize_image_folder(config)

    # Update ledger for each processed file
    for item in summary.per_file_stats:
        rec = state.get_or_create(item["filename"], str(Path(input_dir) / item["filename"]))
        rec.current_path = item["output_path"]
        rec.faces_blurred = item["faces_blurred"]
        rec.plates_blurred = item["plates_blurred"]
        # Core still names the flag needs_vlm_audit; we map it to a local-only status
        # (do not send these edge cases to inspect_edge_cases_vlm for GDPR).
        rec.gdpr_status = "local_edge_case" if item["needs_vlm_audit"] else "anonymized_clean"
        # Intermediate workspace only — final curated/rejected set by CLIP (+ optional VLM quality quarantine)
        rec.final_bucket = "raw"

    # Free VRAM before a possible CLIP run
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = summary.to_dict()
    # Drop per_file_stats from the LLM response to avoid bloating context on large batches
    result.pop("per_file_stats", None)
    result["privacy_verification"] = (
        "GDPR/RODO anonymization and privacy checks are performed locally (YOLO/ALPR). "
        "Do NOT send low_confidence_detections or anonymization outputs to "
        "inspect_edge_cases_vlm for privacy/RODO audit — that tool is for quality/filter "
        "criteria only and must not receive face/plate privacy review."
    )
    # Keep edge-case list for operator awareness, but label it as local-only
    if "low_confidence_detections" in result:
        result["local_edge_cases_note"] = (
            "low_confidence_detections are local detector edge cases for human/operator "
            "awareness only; they must not be forwarded to an external VLM for GDPR review."
        )
    state.history.append({"step": "anonymize", "summary": result})
    return result
