"""
CLIP rejected-folder path resolution.

``resolve_rejected_folder_path`` must accept absolute paths, ``data/...``
relatives (from cwd), and plain sibling names — without doubling ``data/data``.
"""

import os
from pathlib import Path

from visionguard.core.evaluation.clip_prefilter.utils import resolve_rejected_folder_path


def test_absolute_rejected_folder_unchanged(tmp_path: Path) -> None:
    """Absolute rejected path is returned resolved as-is."""
    image_folder = tmp_path / "02_panorama_crops"
    image_folder.mkdir()
    rejected = tmp_path / "04_rejected_by_CLIP"
    resolved = resolve_rejected_folder_path(str(image_folder), str(rejected))
    assert Path(resolved) == rejected.resolve()


def test_relative_data_path_resolves_from_cwd(tmp_path: Path, monkeypatch) -> None:
    """
    Relative ``data/...`` paths resolve against the process cwd.

    Guards the old bug where joining onto an image folder already under
    ``data/`` produced ``data/data/04_rejected_by_CLIP``.
    """
    monkeypatch.chdir(tmp_path)
    image_folder = tmp_path / "data" / "02_panorama_crops"
    image_folder.mkdir(parents=True)
    resolved = resolve_rejected_folder_path(str(image_folder), "data/04_rejected_by_CLIP")
    expected = (tmp_path / "data" / "04_rejected_by_CLIP").resolve()
    assert Path(resolved) == expected
    assert "data" + os.sep + "data" not in resolved.replace("/", os.sep)


def test_plain_sibling_name_joins_parent(tmp_path: Path) -> None:
    """Bare name ``rejected`` → sibling of the image folder's parent."""
    image_folder = tmp_path / "images"
    image_folder.mkdir()
    resolved = resolve_rejected_folder_path(str(image_folder), "rejected")
    assert Path(resolved) == (tmp_path / "rejected").resolve()
