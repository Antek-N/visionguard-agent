"""
Session ledger tests (PipelineState / FileRecord).

Tools share one mutable ledger across anonymize → CLIP → VLM. These tests
check create-vs-reuse semantics and that step history stays append-only.
"""

from visionguard.tools.state import PipelineState


def test_get_or_create_inserts_new_record() -> None:
    """First sighting of a file seeds defaults (raw bucket, unchecked GDPR)."""
    state = PipelineState(api_key="k")
    rec = state.get_or_create("a.jpg", "/data/a.jpg")

    assert rec.filename == "a.jpg"
    assert rec.source_path == "/data/a.jpg"
    assert rec.current_path == "/data/a.jpg"  # initially same as source
    assert rec.final_bucket == "raw"
    assert rec.gdpr_status == "not_checked"
    assert "a.jpg" in state.records


def test_get_or_create_returns_same_instance() -> None:
    """
    Re-lookup by basename must return the same object.

    Later tools update current_path / decisions in place; a second call with a
    different path argument must not overwrite the original source_path.
    """
    state = PipelineState(api_key="")
    first = state.get_or_create("a.jpg", "/data/a.jpg")
    first.clip_decision = "kept"
    first.current_path = "/data/03/a.jpg"

    # Path arg is ignored once the key exists — ledger is keyed by filename only
    second = state.get_or_create("a.jpg", "/ignored/path.jpg")
    assert second is first
    assert second.current_path == "/data/03/a.jpg"
    assert second.source_path == "/data/a.jpg"
    assert len(state.records) == 1


def test_history_is_append_only_list() -> None:
    """Pipeline tools append compact step summaries; order is the run timeline."""
    state = PipelineState(api_key="")
    state.history.append({"step": "anonymize", "summary": {"n": 1}})
    state.history.append({"step": "clip_prefilter", "summary": {"n": 2}})
    assert [h["step"] for h in state.history] == ["anonymize", "clip_prefilter"]
