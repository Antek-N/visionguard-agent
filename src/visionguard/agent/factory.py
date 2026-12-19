"""
Factory helpers for building VisionGuard PydanticAI agents (CLI and UI).
"""

from pydantic_ai import Agent
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.google import GoogleProvider

from visionguard.agent.models import AGENT_MODEL_NAMES
from visionguard.agent.prompts import SYSTEM_PROMPT
from visionguard.agent.tools_registry import register_tools
from visionguard.tools.state import PipelineState


def build_fallback_model(api_key: str | None = None) -> FallbackModel:
    """
    Build the shared Gemini fallback ladder.

    When ``api_key`` is provided (Chainlit BYOK), models are bound to an explicit
    ``GoogleProvider``. Otherwise pydantic-ai resolves keys from the environment
    (``GOOGLE_API_KEY`` / mirrored ``GEMINI_API_KEY``).

    :param api_key: Optional explicit Gemini API key.
    :return: ``FallbackModel`` trying ``AGENT_MODEL_NAMES`` in order.
    """
    if api_key:
        provider = GoogleProvider(api_key=api_key)
        return FallbackModel(*[GoogleModel(name, provider=provider) for name in AGENT_MODEL_NAMES])
    return FallbackModel(*(f"google:{name}" for name in AGENT_MODEL_NAMES))


def build_visionguard_agent(api_key: str | None = None) -> Agent[PipelineState, str]:
    """
    Construct a VisionGuard agent with the shared system prompt and tool set.

    :param api_key: Optional explicit Gemini API key for session-scoped BYOK.
    :return: Ready-to-run ``Agent`` with ``PipelineState`` deps.
    """
    agent: Agent[PipelineState, str] = Agent(
        build_fallback_model(api_key),
        deps_type=PipelineState,
        system_prompt=SYSTEM_PROMPT,
        retries={"output": 2},
    )
    return register_tools(agent)
