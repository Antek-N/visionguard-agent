"""
Dataset manifest export (JSON + CSV).

``run_export_manifest`` dumps the session ledger into report files and returns
bucket counts for the agent / UI summary.
"""

from pathlib import Path

from visionguard.tools.manifest_tool import run_export_manifest
from visionguard.tools.state import PipelineState


def test_export_manifest_writes_json_and_csv(tmp_path: Path) -> None:
    """One curated record → both manifests exist and bucket_counts match."""
    state = PipelineState(api_key="")
    rec = state.get_or_create("a.jpg", str(tmp_path / "a.jpg"))
    rec.final_bucket = "curated"
    rec.clip_decision = "kept"
    rec.clip_score_pct = 77.5

    result = run_export_manifest(state, output_dir=str(tmp_path / "reports"))

    json_path = Path(result["json_manifest_path"])
    csv_path = Path(result["csv_manifest_path"])
    assert json_path.is_file()
    assert csv_path.is_file()
    assert result["bucket_counts"]["total"] == 1
    assert result["bucket_counts"]["curated"] == 1
    assert "a.jpg" in json_path.read_text(encoding="utf-8")
