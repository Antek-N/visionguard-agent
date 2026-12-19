"""
Multimodal VLM edge-case inspector using Gemini Flash with structured JSON outputs.
"""

import io
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

from visionguard.paths import (
    DEFAULT_VLM_AUDIT_MAX_IMAGES,
    MAX_VLM_AUDIT_MAX_IMAGES,
    PATH_ACCEPTED,
    PATH_QUARANTINE_VLM,
)
from visionguard.tools.gemini import generate_structured, make_client
from visionguard.tools.state import FileRecord, PipelineState

VlmAuditMode = Literal["quarantine", "sample_rejected"]


class SingleImageAudit(BaseModel):
    """Per-image VLM audit verdict."""

    filename: str
    passed: bool = Field(description="True if image satisfies the provided quality/filter criteria; False otherwise.")
    reason: str = Field(description="Short concrete explanation of what is visible on the image.")


class BatchAuditResponse(BaseModel):
    """Batch wrapper for Gemini structured JSON output."""

    results: list[SingleImageAudit]


def _prepare_thumbnail_bytes(image_path: str, max_side: int = 1024) -> bytes:
    """
    Load an image, downscale so the longest side is at most ``max_side``, and encode as JPEG.

    :param image_path: Path to the source image on disk.
    :param max_side: Maximum width or height of the thumbnail in pixels.
    :return: JPEG-encoded thumbnail bytes.
    """
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def _find_record(
    state: PipelineState,
    filename: str,
    inspected_paths: list[str],
) -> FileRecord | None:
    """
    Resolve a ledger row for a VLM result basename.

    Prefer exact ``records[filename]``, then a row whose ``current_path`` matches
    an inspected path with that basename, then any row whose ``current_path``
    basename equals ``filename``. Keeps audits working when the dict key and the
    on-disk basename briefly diverge.
    """
    rec = state.records.get(filename)
    if rec is not None:
        return rec

    inspected_abs = {
        os.path.abspath(p) for p in inspected_paths if os.path.basename(p) == filename
    }
    if inspected_abs:
        for candidate in state.records.values():
            if os.path.abspath(candidate.current_path) in inspected_abs:
                return candidate

    for candidate in state.records.values():
        if os.path.basename(candidate.current_path) == filename:
            return candidate
    return None


def _resolve_quarantine_source(
    filename: str,
    state: PipelineState,
    curated_dir: str,
    inspected_paths: list[str],
) -> str | None:
    """
    Find the on-disk file to move into quarantine after a failed VLM audit.

    Search order: curated folder copy → ledger ``current_path`` → path sent to the VLM.

    :param filename: Basename returned by the VLM audit result.
    :param state: Shared pipeline ledger.
    :param curated_dir: Accepted folder to prefer as the move source.
    :param inspected_paths: Paths originally passed into the VLM call.
    :return: First existing candidate path, or ``None`` if none are found.
    """
    candidates: list[str] = [
        os.path.join(curated_dir, filename),
    ]
    rec = _find_record(state, filename, inspected_paths)
    if rec:
        candidates.append(rec.current_path)
    for path in inspected_paths:
        if os.path.basename(path) == filename:
            candidates.append(path)

    seen: set[str] = set()
    for path in candidates:
        normalized = os.path.abspath(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        if os.path.isfile(path):
            return path
    return None


def _clamp_max_images(max_images: int | None, state: PipelineState) -> int:
    """Resolve and clamp the VLM batch size against session default and hard ceiling."""
    if max_images is None:
        resolved = getattr(state, "vlm_audit_max_images", None) or DEFAULT_VLM_AUDIT_MAX_IMAGES
    else:
        resolved = max_images
    return max(1, min(int(resolved), MAX_VLM_AUDIT_MAX_IMAGES))


def _apply_audit_to_record(
    state: PipelineState,
    item: SingleImageAudit,
    *,
    valid_paths: list[str],
    move_on_fail: bool,
    quarantine_dir: str,
    curated_dir: str,
) -> None:
    """Update ledger (and optionally move file) for one VLM verdict."""
    rec = _find_record(state, item.filename, valid_paths)
    fallback_path = next(
        (p for p in valid_paths if os.path.basename(p) == item.filename),
        item.filename,
    )

    if not item.passed:
        if move_on_fail:
            source = _resolve_quarantine_source(item.filename, state, curated_dir, valid_paths)
            dest = os.path.join(quarantine_dir, item.filename)
            if source and os.path.abspath(source) != os.path.abspath(dest):
                shutil.move(source, dest)
            if rec is None:
                rec = state.get_or_create(item.filename, dest if os.path.isfile(dest) else fallback_path)
            rec.current_path = dest if os.path.isfile(dest) else (source or rec.current_path)
            rec.filename = item.filename
            rec.final_bucket = "quarantine"
            rec.vlm_audit_status = "quarantined"
            rec.vlm_reason = item.reason
        else:
            # Spot-check of CLIP rejects: keep files where they are.
            # Same basename in different folders still maps to one records key.
            if rec is None:
                rec = state.get_or_create(item.filename, fallback_path)
            rec.vlm_audit_status = "sample_rejected"
            rec.vlm_reason = item.reason
        return

    if rec is None and not move_on_fail:
        rec = state.get_or_create(item.filename, fallback_path)
    if rec is not None:
        rec.vlm_audit_status = "passed" if move_on_fail else "sample_passed"
        rec.vlm_reason = item.reason


def run_inspect_edge_cases_vlm(
    state: PipelineState,
    image_paths: list[str],
    audit_criteria: str,
    quarantine_dir: str = PATH_QUARANTINE_VLM,
    curated_dir: str = PATH_ACCEPTED,
    max_images: int | None = None,
    mode: VlmAuditMode = "quarantine",
) -> dict[str, Any]:
    """
    Inspect up to ``max_images`` edge-case frames with a Vision-Language Model.

    In ``mode="quarantine"`` (CLIP borderline / accepted set), failures are moved
    from ``curated_dir`` into ``quarantine_dir``. In ``mode="sample_rejected"``
    (spot-check of CLIP rejects), files stay put and only ledger / report fields
    are updated.

    Audits quality / filter criteria only — not GDPR/RODO privacy.

    :param state: Shared pipeline ledger and API key container.
    :param image_paths: Absolute or relative paths of images to audit.
    :param audit_criteria: Natural-language pass/fail criteria sent to the VLM.
    :param quarantine_dir: Destination for failed images in quarantine mode
        (default ``data/dataset/quarantine_vlm``).
    :param curated_dir: Accepted folder to remove failures from in quarantine mode
        (default ``data/dataset/accepted``).
    :param max_images: Soft batch cap (defaults to session / ``DEFAULT_VLM_AUDIT_MAX_IMAGES``;
        clamped to ``MAX_VLM_AUDIT_MAX_IMAGES``).
    :param mode: ``quarantine`` moves failures; ``sample_rejected`` records only.
    :return: Status dict with ``inspected`` count and per-image ``results``, or an
        abort payload when the batch is too large / empty.
    """
    limit = _clamp_max_images(max_images, state)
    if len(image_paths) > limit:
        return {
            "status": "aborted_too_many_images",
            "message": (
                f"Requested VLM audit for {len(image_paths)} images, which exceeds limit ({limit}). "
                "Adjust CLIP prompts/threshold, raise `vlm_audit_max_images` in UI settings "
                f"(max {MAX_VLM_AUDIT_MAX_IMAGES}), or pass only the top priority edge cases."
            ),
            "max_images": limit,
            "mode": mode,
        }

    valid_paths = [p for p in image_paths if os.path.isfile(p)]
    if not valid_paths:
        return {"status": "no_valid_files", "inspected": 0, "results": [], "mode": mode}

    contents: list[Any] = [
        (
            "You are a strict computer-vision dataset QA auditor for quality and filter criteria. "
            f"Inspect each attached image against this exact criterion: '{audit_criteria}'. "
            "Judge only the provided quality/filtering criteria — do not audit privacy, GDPR/RODO, "
            "faces, or license plates. "
            "Return structured JSON matching each filename to its audit verdict."
        )
    ]

    for path in valid_paths:
        fname = os.path.basename(path)
        img_bytes = _prepare_thumbnail_bytes(path)
        contents.append(f"Filename: {fname}")
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))

    parsed = generate_structured(
        contents,
        BatchAuditResponse,
        client=make_client(state.api_key),
    )
    assert isinstance(parsed, BatchAuditResponse)

    move_on_fail = mode == "quarantine"
    if move_on_fail:
        Path(quarantine_dir).mkdir(parents=True, exist_ok=True)

    audit_summary: list[dict[str, Any]] = []
    for item in parsed.results:
        _apply_audit_to_record(
            state,
            item,
            valid_paths=valid_paths,
            move_on_fail=move_on_fail,
            quarantine_dir=quarantine_dir,
            curated_dir=curated_dir,
        )
        audit_summary.append(item.model_dump())

    output = {
        "status": "completed",
        "inspected": len(audit_summary),
        "results": audit_summary,
        "mode": mode,
        "max_images": limit,
        "files_moved_on_fail": move_on_fail,
    }
    state.history.append({"step": "vlm_audit", "summary": output})
    return output
