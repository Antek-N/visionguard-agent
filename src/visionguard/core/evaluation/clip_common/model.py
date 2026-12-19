"""
Loads OpenAI CLIP models and provides text encoding / scoring helpers.
"""

import logging
import math
from collections.abc import Callable, Iterable
from typing import Any, cast

import clip
import torch
from PIL import Image

log = logging.getLogger(__name__)


def load_model(
    model_names: Iterable[str],
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, Callable[[Image.Image], torch.Tensor], str]:
    """
    Try loading CLIP models from ``model_names`` in order until one succeeds.

    :param model_names: Iterable of OpenAI CLIP model names to attempt.
    :param device: Device to load the model onto.
    :return: ``(model, preprocess_function, loaded_model_name)``.
    :raises RuntimeError: If none of the named models can be loaded.
    """
    log.info("Attempting to load CLIP model on device: %s", device)

    last_error = None
    for name in model_names:
        try:
            model, preprocess = clip.load(name, device=device, jit=False)
            return model.eval(), preprocess, name
        except RuntimeError as runtime_error:
            last_error = runtime_error
    raise RuntimeError("No model could be loaded into memory.") from last_error


@torch.no_grad()
def encode_texts(
    texts: str | Iterable[str],
    model: torch.nn.Module,
    device: str | torch.device,
) -> torch.Tensor:
    """
    Tokenize and encode text with CLIP; return L2-normalized embeddings.

    :param texts: A single string or a sequence of strings.
    :param model: Loaded CLIP model.
    :param device: Device for tokenization / encoding.
    :return: Normalized text embedding tensor of shape ``(N, D)``.
    """
    text_list = [texts] if isinstance(texts, str) else list(texts)

    if log.isEnabledFor(logging.DEBUG):
        log.debug("Encoding %s text prompt(s)...", len(text_list))

    tokens = clip.tokenize(text_list, truncate=True).to(device)
    model_any = cast(Any, model)
    features = model_any.encode_text(tokens)
    return features / features.norm(dim=-1, keepdim=True)


def sigmoid_probability(
    delta: float | torch.Tensor,
    beta: float | torch.Tensor,
) -> float | torch.Tensor:
    """
    Map a score ``delta`` through a sigmoid scaled to the ``[0, 100]`` range.

    :param delta: Dot-product / similarity delta (scalar or tensor).
    :param beta: Steepness of the sigmoid (larger → sharper threshold).
    :return: Probability in ``[0, 100]`` with the same type as the tensor inputs
        when either argument is a tensor; otherwise a Python ``float``.
    """
    if isinstance(delta, torch.Tensor) or isinstance(beta, torch.Tensor):
        delta_t = delta if isinstance(delta, torch.Tensor) else torch.tensor(delta)
        beta_t = beta if isinstance(beta, torch.Tensor) else torch.tensor(beta)
        return 100.0 / (1.0 + torch.exp(-beta_t * delta_t))

    return 100.0 / (1.0 + math.exp(-beta * delta))
