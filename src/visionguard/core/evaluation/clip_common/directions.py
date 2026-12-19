"""
Image encoding helpers for CLIP prefilter.
"""

import logging
from collections.abc import Callable
from typing import Any, cast

import torch
from PIL import Image
from torch import Tensor, nn

log = logging.getLogger(__name__)


@torch.no_grad()
def encode_image(
    img: Image.Image,
    preprocess: Callable[[Image.Image], Tensor],
    model: nn.Module,
    device: torch.device | str,
) -> Tensor:
    """
    Encode an image into a normalized feature vector using the model.

    :param img: Input PIL image.
    :param preprocess: Preprocessing function for the model.
    :param model: Vision encoder model.
    :param device: Torch device for computations.
    :return: Normalized image embedding tensor.
    """
    if log.isEnabledFor(logging.DEBUG):
        log.debug("Encoding image tensor (size: %s)...", img.size)

    tensor = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
    model_any = cast(Any, model)
    features = model_any.encode_image(tensor)
    return (features / features.norm(dim=-1, keepdim=True)).squeeze()
