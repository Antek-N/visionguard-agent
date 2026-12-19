"""
Filters images into kept or rejected folders using a CLIP semantic accept/reject filter,
and flags borderline images for VLM audit.
"""

import logging
import os
import shutil
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from PIL import Image
from torch import nn

from visionguard.core.evaluation.clip_common import encode_image, encode_texts, load_model, sigmoid_probability

from . import defaults
from .utils import _ensure_dir, _list_images, _move, _unique_path, _validate_dirs, resolve_rejected_folder_path
from .validators import _validate_prefilter_config

log = logging.getLogger(__name__)


@torch.no_grad()
def _build_filter_direction(model: nn.Module, device: str, filter_prompts: Mapping[str, Iterable[str]]) -> torch.Tensor:
    """
    Build a unit direction vector as mean(pos embeddings) - mean(neg embeddings).

    :param model: Loaded CLIP model.
    :param device: Torch device string.
    :param filter_prompts: Mapping with ``pos`` / ``neg`` prompt iterables.
    :return: L2-normalized 1-D direction tensor (or zero vector if norm is 0).
    """
    positive_embeddings = encode_texts(filter_prompts["pos"], model, device).mean(0)
    negative_embeddings = encode_texts(filter_prompts["neg"], model, device).mean(0)

    direction_vector = positive_embeddings - negative_embeddings
    direction_norm = direction_vector.norm(p=2)

    return direction_vector / direction_norm if direction_norm > 0 else direction_vector


def _copy(source_path: str, destination_directory: str) -> str:
    """
    Copy ``source_path`` into ``destination_directory`` with a unique basename.

    :param source_path: File to copy.
    :param destination_directory: Target folder (created if missing).
    :return: Path of the copied file.
    """
    _ensure_dir(destination_directory)
    unique_destination = _unique_path(destination_directory, os.path.basename(source_path))
    shutil.copy2(source_path, unique_destination)
    return unique_destination


@torch.no_grad()
def prefilter_folder(
    image_folder: str = defaults.DEFAULT_IMAGE_FOLDER,
    device: str = defaults.DEFAULT_DEVICE,
    model_names: tuple[str, ...] = defaults.DEFAULT_MODEL_NAMES,
    beta_sigmoid: float = defaults.DEFAULT_BETA_SIGMOID,
    filter_threshold: float = defaults.DEFAULT_FILTER_THRESHOLD,
    borderline_margin: float = 10.0,
    filter_prompts: Mapping[str, Iterable[str]] = defaults.FILTER_PROMPTS,
    rejected_folder: str = defaults.DEFAULT_REJECTED_FOLDER,
    copy_instead_of_move: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Score every image in ``image_folder`` against CLIP pos/neg prompts and split results.

    Images scoring below ``filter_threshold`` are copied/moved to ``rejected_folder``.
    Kept images stay in place. Scores within ``borderline_margin`` of the threshold
    are also listed for optional VLM audit.

    :param image_folder: Directory of images to filter.
    :param device: Torch device (``cuda`` / ``cpu``).
    :param model_names: CLIP models to try in order.
    :param beta_sigmoid: Sigmoid steepness for delta → percent mapping.
    :param filter_threshold: Accept cutoff in percent ``[0, 100]``.
    :param borderline_margin: Distance-to-threshold window that marks VLM candidates.
    :param filter_prompts: Mapping with ``pos`` / ``neg`` visual prompt lists.
    :param rejected_folder: Absolute path, CWD-relative path, or sibling folder name.
    :param copy_instead_of_move: When ``True``, copy rejects; otherwise move them.
    :param dry_run: When ``True``, score only — do not copy/move files.
    :return: Dict with ``kept``, ``rejected``, ``borderline_images``, ``summary``, and metadata.
    """
    _, warning_messages = _validate_prefilter_config(
        image_folder=image_folder,
        device=device,
        model_names=model_names,
        beta_sigmoid=beta_sigmoid,
        filter_threshold=filter_threshold,
        filter_prompts=filter_prompts,
        raise_on_error=True,
    )

    image_filenames = _list_images(image_folder)
    absolute_rejected_folder = resolve_rejected_folder_path(image_folder, rejected_folder)
    _validate_dirs(image_folder, absolute_rejected_folder)

    model, preprocess_function, loaded_model_name = load_model(model_names, device)
    filter_direction_vector = _build_filter_direction(model, device, filter_prompts)

    kept_images: list[dict[str, Any]] = []
    rejected_images: list[dict[str, Any]] = []
    borderline_images: list[dict[str, Any]] = []

    for filename in image_filenames:
        image_path = os.path.abspath(os.path.join(image_folder, filename))
        try:
            with Image.open(image_path) as opened_image:
                image_features = encode_image(opened_image, preprocess_function, model, device)
        except Exception as open_exception:
            log.error("Failed to open/process image '%s': %s", filename, open_exception)
            rejected_images.append({"filename": filename, "reason": f"open_error: {open_exception}"})
            continue

        # Project image embedding onto the pos-neg direction, then map to percent
        delta_value = torch.dot(image_features, filter_direction_vector).item()
        probability_value = float(sigmoid_probability(delta_value, beta_sigmoid))
        rounded_prob = round(probability_value, 1)
        distance_to_threshold = round(abs(probability_value - filter_threshold), 2)

        is_borderline = distance_to_threshold <= borderline_margin

        if probability_value < filter_threshold:
            final_path = image_path
            if not dry_run:
                if copy_instead_of_move:
                    final_path = _copy(image_path, absolute_rejected_folder)
                else:
                    _move(image_path, absolute_rejected_folder)
                    final_path = os.path.join(absolute_rejected_folder, filename)

            entry = {
                "filename": filename,
                "image_path": final_path,
                "filter_pct": rounded_prob,
                "current_decision": "rejected",
                "distance_to_threshold": distance_to_threshold,
            }
            rejected_images.append(entry)
            if is_borderline:
                borderline_images.append(entry)
        else:
            entry = {
                "filename": filename,
                "image_path": image_path,
                "filter_pct": rounded_prob,
                "current_decision": "kept",
                "distance_to_threshold": distance_to_threshold,
            }
            kept_images.append(entry)
            if is_borderline:
                borderline_images.append(entry)

    # Sort borderline by distance to threshold (most uncertain first)
    borderline_images.sort(key=lambda item: item["distance_to_threshold"])

    return {
        "model_name": loaded_model_name,
        "image_folder": os.path.abspath(image_folder),
        "rejected_folder": absolute_rejected_folder,
        "beta_sigmoid": beta_sigmoid,
        "filter_threshold": filter_threshold,
        "borderline_margin": borderline_margin,
        "kept": kept_images,
        "rejected": rejected_images,
        "borderline_images": borderline_images,
        "summary": {
            "total": len(image_filenames),
            "kept": len(kept_images),
            "rejected": len(rejected_images),
            "borderline": len(borderline_images),
        },
        "warnings": warning_messages,
        "dry_run": dry_run,
    }
