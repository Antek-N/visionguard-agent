"""Ledger upsert on CLIP rename-collision (basename migration without phantom keys)."""

from pathlib import Path

from visionguard.tools.prefilter_tool import _upsert_record
from visionguard.tools.state import PipelineState
from visionguard.tools.vlm_inspect_tool import _find_record


def test_upsert_migrates_previous_key(tmp_path: Path) -> None:
    state = PipelineState(api_key="")
    src = tmp_path / "a.jpg"
    src.write_bytes(b"a")
    state.get_or_create("a.jpg", str(src))

    renamed = tmp_path / "a__1.jpg"
    renamed.write_bytes(b"a")
    rec = _upsert_record(state, str(renamed), previous_key="a.jpg")

    assert "a.jpg" not in state.records
    assert "a__1.jpg" in state.records
    assert rec.filename == "a__1.jpg"
    assert Path(rec.current_path).name == "a__1.jpg"


def test_upsert_merges_into_existing_target_key(tmp_path: Path) -> None:
    state = PipelineState(api_key="")
    old = tmp_path / "a.jpg"
    old.write_bytes(b"old")
    donor = state.get_or_create("a.jpg", str(old))
    donor.gdpr_status = "anonymized_clean"
    donor.faces_blurred = 2

    target = tmp_path / "a__1.jpg"
    target.write_bytes(b"new")
    # Pre-existing row under the collision basename (e.g. leftover from earlier run)
    existing = state.get_or_create("a__1.jpg", str(tmp_path / "other.jpg"))
    existing.gdpr_status = "not_checked"

    rec = _upsert_record(state, str(target), previous_key="a.jpg")
    assert "a.jpg" not in state.records
    assert state.records["a__1.jpg"] is rec
    assert rec.gdpr_status == "anonymized_clean"
    assert rec.faces_blurred == 2
    assert rec.current_path == str(target)


def test_find_record_by_current_path_basename(tmp_path: Path) -> None:
    state = PipelineState(api_key="")
    path = tmp_path / "crop.jpg"
    path.write_bytes(b"x")
    rec = state.get_or_create("crop.jpg", str(path))
    found = _find_record(state, "crop.jpg", [str(path)])
    assert found is rec
