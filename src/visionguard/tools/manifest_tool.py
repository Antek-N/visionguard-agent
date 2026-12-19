"""
Export final dataset curation manifest to CSV and JSON.
"""

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from visionguard.paths import (
    PATH_ACCEPTED,
    PATH_QUARANTINE_VLM,
    PATH_REJECTED_CLIP,
    PATH_REPORTS,
)
from visionguard.tools.state import PipelineState


def run_export_manifest(
    state: PipelineState,
    output_dir: str = PATH_REPORTS,
) -> dict[str, Any]:
    """
    Export the session ledger to CSV and JSON under the reports folder.

    JSON includes both per-file records and the append-only ``pipeline_history``.
    CSV is a flat table of ``FileRecord`` fields (written only when records exist).

    Summarizes every curation bucket (accepted, CLIP rejects, VLM quarantine) so
    rejects remain visible for review — suitable for training, evaluation, or
    inference depending on the user's goal.

    :param state: Shared pipeline ledger to serialize.
    :param output_dir: Destination directory (default ``data/reports``).
    :return: Dict with resolved manifest paths, bucket count totals, and
        on-disk bucket paths (``total``, ``curated``, ``rejected``, ``quarantine``).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows = [asdict(rec) for rec in state.records.values()]
    json_file = out_path / "dataset_manifest.json"
    csv_file = out_path / "dataset_manifest.csv"

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({"records": rows, "pipeline_history": state.history}, f, indent=2, ensure_ascii=False)

    if rows:
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    counts = {
        "total": len(rows),
        "curated": sum(1 for r in rows if r["final_bucket"] == "curated"),
        "rejected": sum(1 for r in rows if r["final_bucket"] == "rejected"),
        "quarantine": sum(1 for r in rows if r["final_bucket"] == "quarantine"),
        "raw": sum(1 for r in rows if r["final_bucket"] == "raw"),
    }

    bucket_paths = {
        "accepted": str(Path(PATH_ACCEPTED).resolve()),
        "rejected_clip": str(Path(PATH_REJECTED_CLIP).resolve()),
        "quarantine_vlm": str(Path(PATH_QUARANTINE_VLM).resolve()),
        "reports": str(out_path.resolve()),
    }

    return {
        "json_manifest_path": str(json_file.resolve()),
        "csv_manifest_path": str(csv_file.resolve()),
        "bucket_counts": counts,
        "bucket_paths": bucket_paths,
        "usage_note": (
            "Which subset to use depends on your goal (training, evaluation, inference, …). "
            "Start from dataset/accepted; CLIP rejects and VLM quarantine remain on disk "
            "and in this manifest for review — they are not deleted."
        ),
    }
