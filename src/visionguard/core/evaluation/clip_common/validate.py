"""
Validates CLIP prefilter configuration (device, models, folders, sigmoid beta).
"""

import logging
import os
from collections.abc import Iterable
from typing import Any

import torch

try:
    import clip
except ImportError:
    clip = None
    _HAS_CLIP = False
else:
    _HAS_CLIP = True

log = logging.getLogger(__name__)


class ValidationError(Exception):
    """
    Raised when configuration validation fails.

    :param errors: Blocking error messages.
    :param warnings: Non-blocking warnings collected alongside errors.
    """

    def __init__(self, errors: list[str], warnings: list[str] | None = None):
        super().__init__("\n".join(errors))
        self.errors = errors
        self.warnings = warnings or []


def is_nonempty_string(value: Any) -> bool:
    """
    Return whether ``value`` is a non-empty string (after strip).

    :param value: Arbitrary value to test.
    :return: ``True`` if ``value`` is a non-blank ``str``.
    """
    return isinstance(value, str) and value.strip() != ""


def all_nonempty_strings(values: Iterable[Any]) -> bool:
    """
    Return whether every element of ``values`` is a non-empty string.

    :param values: Iterable of candidate values.
    :return: ``True`` if all elements pass ``is_nonempty_string``.
    """
    return all(is_nonempty_string(value) for value in values)


def check_image_folder(image_folder_path: str) -> tuple[list[str], list[str]]:
    """
    Validate that ``image_folder_path`` exists and contains image files.

    :param image_folder_path: Directory expected to hold png/jpg/jpeg files.
    :return: ``(errors, warnings)`` lists (warnings currently unused / empty).
    """
    errors_list: list[str] = []
    warnings_list: list[str] = []

    log.debug("Validating image folder path: %s", image_folder_path)

    if not is_nonempty_string(image_folder_path):
        error_message = "image_folder: empty path."
        log.error(error_message)
        errors_list.append(error_message)
        return errors_list, warnings_list

    if not os.path.isdir(image_folder_path):
        error_message = f"image_folder: folder does not exist: {image_folder_path!r}."
        log.error(error_message)
        errors_list.append(error_message)
        return errors_list, warnings_list

    try:
        file_names = [
            file_name
            for file_name in os.listdir(image_folder_path)
            if file_name.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        log.debug("Found %s valid image files in folder.", len(file_names))
    except PermissionError:
        error_message = f"image_folder: no read permission: {image_folder_path!r}."
        log.error(error_message)
        errors_list.append(error_message)
        return errors_list, warnings_list

    if not file_names:
        error_message = f"image_folder: no .png/.jpg/.jpeg files found in {image_folder_path!r}."
        log.error(error_message)
        errors_list.append(error_message)

    return errors_list, warnings_list


def check_device(device_name: str) -> tuple[list[str], list[str]]:
    """
    Validate a PyTorch device string (``cpu`` or ``cuda`` / ``cuda:N``).

    :param device_name: Device identifier to validate.
    :return: ``(errors, warnings)``.
    """
    errors_list: list[str] = []
    warnings_list: list[str] = []
    log.debug("Validating device configuration: %s", device_name)

    if not is_nonempty_string(device_name):
        errors_list.append("device: empty string.")
        return errors_list, warnings_list

    if device_name == "cpu":
        return errors_list, warnings_list

    if device_name.startswith("cuda"):
        if not torch.cuda.is_available():
            error_message = "device: 'cuda' specified but CUDA is not available."
            log.error(error_message)
            errors_list.append(error_message)
            return errors_list, warnings_list

        if ":" in device_name:
            _, _, index_str = device_name.partition(":")
            try:
                index_int = int(index_str)
                gpu_count = torch.cuda.device_count()
                if not (0 <= index_int < gpu_count):
                    error_message = f"device: GPU index out of range (0..{gpu_count - 1})."
                    log.error(error_message)
                    errors_list.append(error_message)
            except ValueError:
                errors_list.append("device: invalid format after 'cuda:'.")
        return errors_list, warnings_list

    warning_message = f"device: unknown identifier '{device_name}', PyTorch will attempt to use it automatically."
    log.warning(warning_message)
    warnings_list.append(warning_message)
    return errors_list, warnings_list


def check_model_names(model_name_iterable: Iterable[str]) -> tuple[list[str], list[str]]:
    """
    Validate CLIP model name list and warn about unknown OpenAI CLIP names.

    :param model_name_iterable: Candidate model names to try in order.
    :return: ``(errors, warnings)``.
    """
    errors_list: list[str] = []
    warnings_list: list[str] = []

    names_list = list(model_name_iterable) if model_name_iterable is not None else []
    log.debug("Validating model names: %s", names_list)

    if not names_list:
        errors_list.append("model_names: empty list or tuple.")
        return errors_list, warnings_list

    if not all_nonempty_strings(names_list):
        errors_list.append("model_names: all elements must be non-empty strings.")

    if _HAS_CLIP:
        try:
            available_models_set = set(clip.available_models())
            unknown_names = [name for name in names_list if name not in available_models_set]
            if unknown_names:
                warning_message = f"model_names: unsupported by clip: {', '.join(unknown_names)}."
                log.warning(warning_message)
                warnings_list.append(warning_message)
        except (OSError, RuntimeError, AttributeError):
            log.warning("Failed to retrieve available CLIP models list.")
            warnings_list.append("model_names: failed to read clip.available_models().")
    else:
        log.debug("CLIP module not loaded, skipping model name availability check.")
        warnings_list.append("model_names: 'clip' module not loaded — skipping availability check.")

    return errors_list, warnings_list


def check_beta_sigmoid(beta_value: float) -> tuple[list[str], list[str]]:
    """
    Validate the beta parameter used by ``sigmoid_probability``.

    :param beta_value: Steepness of the sigmoid curve (must be ``> 0``).
    :return: ``(errors, warnings)``.
    """
    errors_list: list[str] = []
    warnings_list: list[str] = []

    if not isinstance(beta_value, int | float):
        errors_list.append("beta_sigmoid: must be a number.")
        return errors_list, warnings_list

    if beta_value <= 0:
        errors_list.append("beta_sigmoid: must be > 0.")
    elif beta_value > 100:
        warning_message = f"beta_sigmoid: {beta_value} > 100 — the curve will be extremely steep."
        log.warning(warning_message)
        warnings_list.append(warning_message)

    return errors_list, warnings_list
