"""Agent orchestration and prompts."""

__all__ = ["SYSTEM_PROMPT", "build_visionguard_agent", "register_tools", "visionguard_agent"]


def __getattr__(name: str):
    """
    Lazily resolve public attributes so UI can import prompts without building the CLI agent.

    Constructing ``visionguard_agent`` requires a Google/Gemini API key at import time.

    :param name: Attribute name requested from this package.
    :return: The resolved object.
    :raises AttributeError: If ``name`` is not a public export.
    """
    if name == "visionguard_agent":
        from visionguard.agent.orchestrator import visionguard_agent

        return visionguard_agent
    if name == "SYSTEM_PROMPT":
        from visionguard.agent.prompts import SYSTEM_PROMPT

        return SYSTEM_PROMPT
    if name == "build_visionguard_agent":
        from visionguard.agent.factory import build_visionguard_agent

        return build_visionguard_agent
    if name == "register_tools":
        from visionguard.agent.tools_registry import register_tools

        return register_tools
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
