"""
Shared Gemini model ladder for the orchestrator agent and VLM tools.

``AGENT_MODEL_NAMES`` is tried in order on 503 / high-demand errors.
``DEFAULT_VLM_MODELS`` reuses the same ladder for structured multimodal calls.
"""

# Primary + fallbacks when Google returns 503 / high demand
AGENT_MODEL_NAMES: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-2.5-flash",
)

DEFAULT_VLM_MODELS: tuple[str, ...] = AGENT_MODEL_NAMES
