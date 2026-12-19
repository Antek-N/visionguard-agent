"""
VLM quarantine source path resolution.

When moving a failed audit into quarantine, prefer the curated copy if it
exists; otherwise fall back to the ledger ``current_path``.
"""

from pathlib import Path

from visionguard.tools.state import PipelineState
from visionguard.tools.vlm_inspect_tool import _resolve_quarantine_source


def test_prefers_curated_copy(tmp_path: Path) -> None:
    """
    Same basename in curated and elsewhere → curated wins.

    Quarantine should ship the accepted (post-CLIP) file, not an older path
    still sitting in the ledger.
    """
    curated = tmp_path / "03_accepted"
    curated.mkdir()
    curated_file = curated / "shot.jpg"
    curated_file.write_bytes(b"curated")

    other = tmp_path / "elsewhere" / "shot.jpg"
    other.parent.mkdir()
    other.write_bytes(b"other")

    state = PipelineState(api_key="")
    state.get_or_create("shot.jpg", str(other))
    state.records["shot.jpg"].current_path = str(other)

    resolved = _resolve_quarantine_source(
        "shot.jpg",
        state,
        str(curated),
        [str(other)],
    )
    assert resolved == str(curated_file)


def test_falls_back_to_ledger_path(tmp_path: Path) -> None:
    """No curated file → use whatever path the ledger currently points at."""
    curated = tmp_path / "03_accepted"
    curated.mkdir()
    ledger_file = tmp_path / "ledger" / "shot.jpg"
    ledger_file.parent.mkdir()
    ledger_file.write_bytes(b"ledger")

    state = PipelineState(api_key="")
    state.get_or_create("shot.jpg", str(ledger_file))

    resolved = _resolve_quarantine_source("shot.jpg", state, str(curated), [])
    assert resolved == str(ledger_file)
