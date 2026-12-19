"""
Shared Gemini client helpers: API key wiring, model ladder, structured JSON calls.
"""

import time
from typing import Any

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from visionguard.agent.models import DEFAULT_VLM_MODELS


def make_client(api_key: str = "") -> genai.Client:
    """
    Build a Gemini client, optionally overriding the environment API key.

    :param api_key: Explicit key; when empty, the client uses env defaults.
    :return: Configured ``genai.Client``.
    """
    return genai.Client(api_key=api_key) if api_key else genai.Client()


def generate_structured(
    contents: list[Any],
    response_schema: type[BaseModel],
    *,
    api_key: str = "",
    client: genai.Client | None = None,
    models: tuple[str, ...] = DEFAULT_VLM_MODELS,
    max_attempts_per_model: int = 3,
    temperature: float = 0.1,
) -> BaseModel:
    """
    Call Gemini with model fallback and exponential backoff; parse JSON into ``response_schema``.

    Tries each model in ``models`` up to ``max_attempts_per_model`` times on ``ServerError``
    (503 / overload), sleeping ``2**attempt`` seconds between tries.

    :param contents: Multimodal content list (text parts and image ``Part`` objects).
    :param response_schema: Pydantic model used as Gemini ``response_schema``.
    :param api_key: Optional Gemini API key override (ignored when ``client`` is passed).
    :param client: Pre-built client; when ``None``, one is created via ``make_client``.
    :param models: Ordered model names to try.
    :param max_attempts_per_model: Retries per model on ``ServerError``.
    :param temperature: Sampling temperature for the structured call.
    :return: Validated instance of ``response_schema``.
    :raises Exception: Re-raises the last ``ServerError`` if every attempt fails.
    :raises RuntimeError: If the call fails without a ``ServerError``.
    """
    active_client = client or make_client(api_key)
    last_err: Exception | None = None

    for model_name in models:
        for attempt in range(max_attempts_per_model):
            try:
                response = active_client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=response_schema,
                        temperature=temperature,
                    ),
                )
                if response.text is None:
                    raise RuntimeError(f"Empty response text from model {model_name!r}.")
                return response_schema.model_validate_json(response.text)
            except errors.ServerError as e:
                last_err = e
                time.sleep(2**attempt)  # 1s, 2s, 4s

    if last_err is not None:
        raise last_err
    raise RuntimeError("VLM structured call failed without a ServerError.")
