"""
Image discovery, directory checks, and file moves for the prefilter workflow.
"""

import logging
import os
import shutil
import time

log = logging.getLogger(__name__)


def _list_images(folder: str) -> list[str]:
    """
    Return sorted png/jpg/jpeg basenames from ``folder``.

    :param folder: Directory to scan.
    :return: Sorted list of image filenames (not full paths).
    """
    log.debug("Scanning folder for images: %s", folder)
    return sorted(filename for filename in os.listdir(folder) if filename.lower().endswith((".png", ".jpg", ".jpeg")))


def _unique_path(destination_directory: str, filename: str) -> str:
    """
    Build a collision-free destination path under ``destination_directory``.

    Appends ``__{timestamp}_{counter}`` before the extension until free.

    :param destination_directory: Target folder.
    :param filename: Original basename.
    :return: Absolute-or-relative unique path string.
    """
    file_base, file_extension = os.path.splitext(filename)
    candidate_path = os.path.join(destination_directory, filename)
    counter = 1

    while os.path.exists(candidate_path):
        candidate_path = os.path.join(
            destination_directory, f"{file_base}__{int(time.time())}_{counter}{file_extension}"
        )
        counter += 1

    if counter > 1:
        log.debug(
            "File collision detected. Renamed to: %s",
            os.path.basename(candidate_path),
        )

    return candidate_path


def _ensure_dir(directory_path: str) -> None:
    """
    Create ``directory_path`` (and parents) if it does not already exist.

    :param directory_path: Directory to ensure.
    :return: ``None``.
    """
    if not os.path.exists(directory_path):
        log.debug("Creating directory: %s", directory_path)
    os.makedirs(directory_path, exist_ok=True)


def _move(source_path: str, destination_directory: str) -> None:
    """
    Move ``source_path`` into ``destination_directory`` with a unique basename.

    :param source_path: File to move.
    :param destination_directory: Target folder (created if missing).
    :return: ``None``.
    """
    _ensure_dir(destination_directory)
    unique_destination = _unique_path(destination_directory, os.path.basename(source_path))

    if log.isEnabledFor(logging.DEBUG):
        log.debug("Moving file '%s' to '%s'", source_path, unique_destination)

    shutil.move(source_path, unique_destination)


def resolve_rejected_folder_path(image_folder: str, rejected_folder: str) -> str:
    """
    Resolve where rejected images should be stored.

    - Absolute ``rejected_folder`` → used as-is (expanded).
    - Relative path with separators (e.g. ``data/04_...``) → resolved from CWD.
    - Plain name (e.g. ``rejected``) → sibling of ``image_folder``.

    :param image_folder: Folder being filtered (absolute or relative).
    :param rejected_folder: Absolute path, CWD-relative path, or sibling folder name.
    :return: Absolute path to the rejected-images directory.
    """
    image_abs = os.path.abspath(os.path.expanduser(image_folder))
    rejected_folder_input = (rejected_folder or "").strip() or "rejected"
    rejected_folder_expanded = os.path.expanduser(rejected_folder_input)
    if os.path.isabs(rejected_folder_expanded):
        return os.path.abspath(rejected_folder_expanded)
    # Paths like data/04_... must not be joined under image_folder's parent
    # (that produced the accidental data/data/ nest).
    if os.sep in rejected_folder_expanded or "/" in rejected_folder_expanded:
        return os.path.abspath(rejected_folder_expanded)
    return os.path.abspath(os.path.join(os.path.dirname(image_abs), rejected_folder_expanded))


def _validate_dirs(image_folder: str, rejected_absolute_path: str) -> None:
    """
    Ensure source and rejected folders are not the same directory.

    :param image_folder: Source image directory.
    :param rejected_absolute_path: Absolute rejected destination.
    :return: ``None``.
    :raises ValueError: If both paths resolve to the same directory.
    """
    if os.path.abspath(image_folder) == os.path.abspath(rejected_absolute_path):
        error_message = "rejected_folder must be different from image_folder."
        log.error(error_message)
        raise ValueError(error_message)
