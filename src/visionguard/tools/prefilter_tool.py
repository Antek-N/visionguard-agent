"""
Agent tool wrapping zero-shot semantic filtering via CLIP.
"""

import gc
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from visionguard.core.evaluation.clip_prefilter import prefilter_folder
from visionguard.paths import PATH_ACCEPTED, PATH_REJECTED_CLIP
from visionguard.tools.state import FileRecord, PipelineState


def clip_keep_decision(distance_to_threshold: float | None, borderline_margin: float) -> str:
    """
    Label a CLIP keep as confident or as a VLM candidate.

    :param distance_to_threshold: Absolute score distance from the CLIP cutoff.
    :param borderline_margin: Half-width around the threshold used to flag VLM candidates.
    :return: ``kept_to_check`` when the keep is borderline, otherwise ``kept``.
    """
    if distance_to_threshold is None:
        return "kept"
    return "kept_to_check" if distance_to_threshold <= borderline_margin else "kept"


def _unique_dest_path(destination_dir: str, filename: str) -> str:
    """
    Build a collision-free destination path (same scheme as core CLIP utils).

    Appends ``__{timestamp}_{counter}`` before the extension until free.
    """
    file_base, file_extension = os.path.splitext(filename)
    candidate_path = os.path.join(destination_dir, filename)
    counter = 1
    while os.path.exists(candidate_path):
        candidate_path = os.path.join(
            destination_dir, f"{file_base}__{int(time.time())}_{counter}{file_extension}"
        )
        counter += 1
    return candidate_path


def _copy_to_folder(source_path: str, destination_dir: str, filename: str) -> str:
    """
    Copy a file into ``destination_dir`` with a unique basename (no silent overwrite).

    :param source_path: Absolute or relative path of the source image.
    :param destination_dir: Target directory (created if missing).
    :param filename: Preferred destination basename.
    :return: Full path of the copied file (may differ from ``filename`` on collision).
    """
    Path(destination_dir).mkdir(parents=True, exist_ok=True)
    dest = _unique_dest_path(destination_dir, filename)
    shutil.copy2(source_path, dest)
    return dest


def _merge_donor_into(rec: FileRecord, donor: FileRecord) -> None:
    """Copy useful anonymization fields from a renamed donor row into the survivor."""
    if rec.gdpr_status == "not_checked" and donor.gdpr_status != "not_checked":
        rec.gdpr_status = donor.gdpr_status
    if not rec.faces_blurred and donor.faces_blurred:
        rec.faces_blurred = donor.faces_blurred
    if not rec.plates_blurred and donor.plates_blurred:
        rec.plates_blurred = donor.plates_blurred


def _upsert_record(
    state: PipelineState,
    path: str,
    *,
    previous_key: str | None = None,
) -> FileRecord:
    """
    Upsert a ledger row keyed by the on-disk basename of ``path``.

    On rename-collision (``previous_key`` → new basename), migrates the old row.
    If the target basename already exists, reuses that row and merges donor fields
    instead of leaving a phantom key. One basename → one ``records`` entry
    (intentional simplification — same basename in accepted vs rejected_clip
    still shares one ledger key; ``current_path`` / ``final_bucket`` reflect the
    latest write).
    """
    actual_key = os.path.basename(path)

    donor: FileRecord | None = None
    if previous_key and previous_key in state.records and previous_key != actual_key:
        donor = state.records.pop(previous_key)

    if actual_key in state.records:
        rec = state.records[actual_key]
        if donor is not None and donor is not rec:
            _merge_donor_into(rec, donor)
    elif donor is not None:
        rec = donor
        state.records[actual_key] = rec
    else:
        rec = state.get_or_create(actual_key, path)

    rec.filename = actual_key
    rec.current_path = path
    return rec


def run_prefilter_clip(
    state: PipelineState,
    image_folder: str,
    pos_prompts: list[str],
    neg_prompts: list[str],
    filter_threshold: float = 50.0,
    borderline_margin: float = 10.0,
    rejected_folder: str = PATH_REJECTED_CLIP,
    curated_folder: str = PATH_ACCEPTED,
) -> dict[str, Any]:
    """
    Filter images semantically using CLIP positive and negative visual prompts.

    Kept images are copied into ``curated_folder`` (unique basename on collision).
    Rejected images are already copied by core ``prefilter_folder`` into
    ``rejected_folder`` (also unique on collision). Workspace ``image_folder``
    is left intact.

    Borderline entries share dict objects with ``kept`` / ``rejected`` lists from
    core, so updating ``image_path`` / ``filename`` after the copy keeps the
    borderline payload aligned with the on-disk curated/rejected copy.

    :param state: Shared pipeline ledger and API key container.
    :param image_folder: Folder of images to score and filter.
    :param pos_prompts: Visual prompts describing images to keep.
    :param neg_prompts: Visual prompts describing images to reject.
    :param filter_threshold: Accept cutoff in percent ``[0, 100]``.
    :param borderline_margin: Half-width around the threshold used to flag VLM candidates.
    :param rejected_folder: Destination for CLIP rejects (default ``data/dataset/rejected_clip``).
    :param curated_folder: Destination for CLIP keeps (default ``data/dataset/accepted``).
    :return: Compact summary with model name, bucket paths, counts, and up to 15
        ``borderline_images`` for optional VLM quality audit.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raw_result = prefilter_folder(
        image_folder=image_folder,
        device=device,
        filter_threshold=filter_threshold,
        borderline_margin=borderline_margin,
        filter_prompts={"pos": pos_prompts, "neg": neg_prompts},
        rejected_folder=rejected_folder,
        copy_instead_of_move=True,
        dry_run=False,
    )

    for item in raw_result["kept"]:
        # Capture before mutating the dict (may be shared with borderline_images)
        source_basename = item["filename"]
        curated_path = _copy_to_folder(item["image_path"], curated_folder, source_basename)
        disk_basename = os.path.basename(curated_path)
        item["image_path"] = curated_path
        item["filename"] = disk_basename
        rec = _upsert_record(state, curated_path, previous_key=source_basename)
        rec.clip_score_pct = item["filter_pct"]
        rec.clip_decision = clip_keep_decision(item.get("distance_to_threshold"), borderline_margin)
        rec.final_bucket = "curated"

    for item in raw_result["rejected"]:
        # Skip path-only placeholder entries without a CLIP score
        if "filter_pct" not in item:
            continue
        # Core already copied via _copy() / _unique_path — trust image_path
        source_basename = item["filename"]
        rejected_path = item["image_path"]
        disk_basename = os.path.basename(rejected_path)
        item["filename"] = disk_basename
        rec = _upsert_record(state, rejected_path, previous_key=source_basename)
        rec.clip_score_pct = item["filter_pct"]
        rec.clip_decision = "rejected"
        rec.final_bucket = "rejected"

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Cap borderline list so the LLM context stays small; full count is still reported.
    # Shared dicts were updated above, so paths/filenames match the copied files.
    compact_response = {
        "model_name": raw_result["model_name"],
        "filter_threshold": filter_threshold,
        "curated_folder": os.path.abspath(curated_folder),
        "rejected_folder": os.path.abspath(rejected_folder),
        "summary": raw_result["summary"],
        "borderline_images": raw_result["borderline_images"][:15],
        "total_borderline_count": len(raw_result["borderline_images"]),
        "note": (
            "CLIP rejects remain on disk under rejected_folder and are included in the "
            "manifest. Ledger keys are on-disk basenames (one row per basename). "
            "Use inspect_edge_cases_vlm(mode='quarantine') on borderline accepted "
            "images, or mode='sample_rejected' to spot-check rejects without moving files."
        ),
    }
    state.history.append({"step": "clip_prefilter", "summary": compact_response})
    return compact_response
