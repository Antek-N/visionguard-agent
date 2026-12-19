"""
VisionGuard PydanticAI agent definition (CLI entry).

Tool bindings live in ``tools_registry``; model construction in ``factory``.
"""

import os

from dotenv import load_dotenv

from visionguard.agent.factory import build_visionguard_agent

load_dotenv()
# pydantic-ai Google provider reads GOOGLE_API_KEY; mirror GEMINI_API_KEY when only that is set
if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

# Fallback between Google models on 503 / API errors (same ladder as UI)
visionguard_agent = build_visionguard_agent()
