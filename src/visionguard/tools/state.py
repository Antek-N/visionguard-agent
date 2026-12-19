"""
Shared session ledger tracking each file's status across anonymization, CLIP, and VLM steps.
"""

import os
from dataclasses import dataclass, field
from typing import Any

from visionguard.paths import DEFAULT_VLM_AUDIT_MAX_IMAGES


@dataclass
class FileRecord:
    """
    Per-file ledger entry updated by each pipeline tool.

    :param filename: On-disk basename; also the preferred ``PipelineState.records`` key
        (one row per basename — intentional simplification).
    :param source_path: Original path when the file first entered the pipeline.
    :param current_path: Latest on-disk location after moves/copies (must match the real file).
    :param gdpr_status: Local privacy status (``not_checked``, ``anonymized_clean``,
        ``local_edge_case``, …) — never implies an external VLM GDPR audit.
    :param faces_blurred: Number of face regions blurred during anonymization.
    :param plates_blurred: Number of plate regions blurred during anonymization.
    :param clip_score_pct: CLIP accept score in ``[0, 100]``, or ``None`` if not scored.
    :param clip_decision: CLIP outcome (``not_checked``, ``kept``, ``kept_to_check``, ``rejected``).
        ``kept_to_check`` means CLIP kept the image, but the score sits inside the
        borderline margin and the frame is a VLM audit candidate.
    :param vlm_audit_status: VLM quality-audit state (``not_required``, ``passed``,
        ``quarantined``, ``sample_passed``, ``sample_rejected``).
    :param vlm_reason: Short VLM explanation for the audit verdict.
    :param final_bucket: Destination bucket: ``raw``, ``curated``, ``rejected``, or ``quarantine``.
    """

    filename: str
    source_path: str
    current_path: str
    gdpr_status: str = "not_checked"
    faces_blurred: int = 0
    plates_blurred: int = 0
    clip_score_pct: float | None = None
    clip_decision: str = "not_checked"
    vlm_audit_status: str = "not_required"
    vlm_reason: str = ""
    final_bucket: str = "raw"  # raw | curated | rejected | quarantine


@dataclass
class PipelineState:
    """
    Mutable session state passed to every agent tool via PydanticAI ``deps``.

    :param api_key: Gemini / Google API key used by VLM tools.
    :param records: Map of on-disk basename → ``FileRecord`` (one entry per basename).
    :param history: Append-only list of compact step summaries for the final report.
    :param vlm_audit_max_images: Soft cap for ``inspect_edge_cases_vlm`` batch size
        (from UI settings or default).
    """

    api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", ""))
    records: dict[str, FileRecord] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    vlm_audit_max_images: int = DEFAULT_VLM_AUDIT_MAX_IMAGES

    def get_or_create(self, filename: str, path: str) -> FileRecord:
        """
        Return an existing ledger entry or create one seeded with ``path``.

        :param filename: Basename key in ``records``.
        :param path: Path stored as both ``source_path`` and ``current_path`` on first create.
        :return: The existing or newly created ``FileRecord``.
        """
        if filename not in self.records:
            self.records[filename] = FileRecord(
                filename=filename,
                source_path=path,
                current_path=path,
            )
        return self.records[filename]
