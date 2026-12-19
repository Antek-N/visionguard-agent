"""
Chainlit web interface for VisionGuard Agent.

Provides live tool-call visualization, session chat memory, and BYOK
(Bring Your Own Key) Gemini API key handling scoped to the browser session.
"""

import os
from pathlib import Path

import chainlit as cl
from chainlit.input_widget import Slider, TextInput
from dotenv import load_dotenv
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import FunctionToolCallEvent, FunctionToolResultEvent

from visionguard.agent.factory import build_visionguard_agent
from visionguard.agent.models import AGENT_MODEL_NAMES
from visionguard.paths import (
    DEFAULT_VLM_AUDIT_MAX_IMAGES,
    FOLDER_GUIDE,
    MAX_VLM_AUDIT_MAX_IMAGES,
    PATH_ACCEPTED,
    PATH_ANONYMIZED,
    PATH_INPUT,
    PATH_QUARANTINE_VLM,
    PATH_REJECTED_CLIP,
    PATH_REPORTS,
)
from visionguard.tools.state import PipelineState

load_dotenv()


def _parse_vlm_max_images(raw: object) -> int:
    """Clamp UI slider / text value to the allowed VLM audit batch range."""
    try:
        value = int(float(raw))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        value = DEFAULT_VLM_AUDIT_MAX_IMAGES
    return max(1, min(value, MAX_VLM_AUDIT_MAX_IMAGES))


@cl.on_chat_start
async def on_chat_start() -> None:
    """
    Initialize a new Chainlit chat session.

    Loads the API key from the environment (if present), seeds session state
    (ledger, history, default input folder, VLM audit limit), registers Settings
    widgets, and sends a welcome message with the output folder map.

    :return: ``None``.
    """
    env_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    cl.user_session.set("api_key", env_key)
    cl.user_session.set("default_input_dir", PATH_INPUT)
    cl.user_session.set("vlm_audit_max_images", DEFAULT_VLM_AUDIT_MAX_IMAGES)
    cl.user_session.set("message_history", [])
    cl.user_session.set(
        "pipeline_state",
        PipelineState(api_key=env_key, vlm_audit_max_images=DEFAULT_VLM_AUDIT_MAX_IMAGES),
    )

    settings_widgets = [
        TextInput(
            id="gemini_api_key",
            label="Gemini API Key (optional, overrides .env)",
            initial="••••••••••••" if env_key else "",
            placeholder="Paste key AIzaSy...",
        ),
        TextInput(
            id="default_input_dir",
            label="Default source image folder",
            initial=PATH_INPUT,
        ),
        Slider(
            id="vlm_audit_max_images",
            label="VLM audit max images (quality check batch size)",
            initial=DEFAULT_VLM_AUDIT_MAX_IMAGES,
            min=1,
            max=MAX_VLM_AUDIT_MAX_IMAGES,
            step=1,
        ),
    ]
    await cl.ChatSettings(settings_widgets).send()  # type: ignore[arg-type]

    guide = f"**Output folder map:**\n```\n{FOLDER_GUIDE}\n```"
    if env_key:
        await cl.Message(
            content=(
                "**VisionGuard Agent ready.** API key loaded from `.env`.\n\n"
                "Curates and cleans image collections (e.g. for training, evaluation, or inference) "
                "with local GDPR/RODO anonymization.\n\n"
                f"{guide}\n\n"
                f"Example: *“Anonymize images in `{PATH_INPUT}` and keep only sunny shots”*."
            )
        ).send()
    else:
        await cl.Message(
            content=(
                "**Welcome to VisionGuard!** No `GEMINI_API_KEY` detected.\n"
                "Paste your key in **Settings (gear icon)** — stored only in this session memory.\n\n"
                "Use Settings to raise **VLM audit max images** above the old hard cap of 8 "
                f"(default {DEFAULT_VLM_AUDIT_MAX_IMAGES}, max {MAX_VLM_AUDIT_MAX_IMAGES}).\n\n"
                f"{guide}"
            )
        ).send()


@cl.on_settings_update
async def on_settings_update(settings: dict) -> None:
    """
    Apply ChatSettings changes to the current session.

    Ignores the masked placeholder key (``••…``) so saving settings does not
    wipe a key loaded from ``.env``. Also updates the default input folder and
    VLM audit batch limit.

    :param settings: Dict of widget ids → values from Chainlit Settings.
    :return: ``None``.
    """
    raw_key = (settings.get("gemini_api_key") or "").strip()
    # Placeholder means "keep existing key"; only store real pasted values
    if raw_key and not raw_key.startswith("••"):
        cl.user_session.set("api_key", raw_key)
        state = cl.user_session.get("pipeline_state")
        if isinstance(state, PipelineState):
            state.api_key = raw_key
        await cl.Message(content="API key updated in current session memory.").send()

    if settings.get("default_input_dir"):
        cl.user_session.set("default_input_dir", settings["default_input_dir"].strip())

    if "vlm_audit_max_images" in settings and settings["vlm_audit_max_images"] is not None:
        max_images = _parse_vlm_max_images(settings["vlm_audit_max_images"])
        cl.user_session.set("vlm_audit_max_images", max_images)
        state = cl.user_session.get("pipeline_state")
        if isinstance(state, PipelineState):
            state.vlm_audit_max_images = max_images
        await cl.Message(
            content=f"VLM audit max images set to **{max_images}** for this session."
        ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """
    Handle one user chat message: stream tool steps, then send the final reply.

    On the first turn, prepends the default working folder, ``FOLDER_GUIDE``, and
    the session VLM audit limit so the agent knows the on-disk layout. Subsequent
    turns reuse chat memory and the shared ``PipelineState`` ledger.

    :param message: Incoming Chainlit user message.
    :return: ``None``.
    """
    api_key = cl.user_session.get("api_key", "")
    if not api_key:
        await cl.Message(
            content="No API key. Open **Settings (gear icon)** at the bottom and paste your `GEMINI_API_KEY`."
        ).send()
        return

    default_dir = cl.user_session.get("default_input_dir", PATH_INPUT)
    vlm_max = _parse_vlm_max_images(
        cl.user_session.get("vlm_audit_max_images", DEFAULT_VLM_AUDIT_MAX_IMAGES)
    )
    history = cl.user_session.get("message_history") or []
    state: PipelineState = cl.user_session.get("pipeline_state") or PipelineState(
        api_key=api_key, vlm_audit_max_images=vlm_max
    )
    state.api_key = api_key
    state.vlm_audit_max_images = vlm_max

    # Folder map + working dir + VLM limit only on the first turn; later turns keep chat memory
    user_prompt = (
        f"[Default working folder: {default_dir}]\n"
        f"[vlm_audit_max_images: {vlm_max} — pass as max_images to inspect_edge_cases_vlm; "
        f"hard ceiling {MAX_VLM_AUDIT_MAX_IMAGES}]\n"
        f"{FOLDER_GUIDE}\n{message.content}"
        if not history
        else message.content
    )

    agent = build_visionguard_agent(api_key=api_key)
    active_steps: dict[str, cl.Step] = {}
    final_text = ""

    try:
        async with agent.iter(user_prompt, deps=state, message_history=history) as agent_run:
            async for node in agent_run:
                if Agent.is_call_tools_node(node):
                    async with node.stream(agent_run.ctx) as handle_stream:
                        async for event in handle_stream:
                            if isinstance(event, FunctionToolCallEvent):
                                step = cl.Step(name=f"Tool: {event.part.tool_name}", type="tool")
                                step.input = str(event.part.args)
                                await step.send()
                                active_steps[event.tool_call_id] = step
                            elif isinstance(event, FunctionToolResultEvent):
                                finished_step = active_steps.get(event.tool_call_id)
                                if finished_step is not None:
                                    # pydantic-ai v2: result lives on event.part.content (not event.result)
                                    finished_step.output = str(event.part.content)
                                    await finished_step.update()
                elif Agent.is_end_node(node):
                    data = getattr(node, "data", None)
                    output = getattr(data, "output", None) if data is not None else None
                    final_text = str(output or "").strip()

            # Persist chat memory + pipeline ledger for follow-up turns
            result = getattr(agent_run, "result", None)
            if result is not None and hasattr(result, "all_messages"):
                cl.user_session.set("message_history", result.all_messages())
            cl.user_session.set("pipeline_state", state)
    except ModelAPIError as exc:
        await cl.Message(
            content=(
                f"**Gemini is temporarily unavailable** (`{exc}`).\n\n"
                f"Local pipeline steps (e.g. anonymization) may already have run — check `{PATH_ANONYMIZED}`.\n"
                "Try again in a moment; the agent has a model fallback ladder "
                f"({', '.join(AGENT_MODEL_NAMES)})."
            )
        ).send()
        return

    # Fallback summary when the model returns an empty final message
    if not final_text:
        final_text = (
            f"Processing finished. Session ledger has **{len(state.records)}** files.\n\n"
            f"- Accepted (curated subset): `{PATH_ACCEPTED}`\n"
            f"- Rejected by CLIP: `{PATH_REJECTED_CLIP}`\n"
            f"- Quarantine (VLM): `{PATH_QUARANTINE_VLM}`\n"
            f"- Reports: `{PATH_REPORTS}`\n\n"
            "Which subset to use depends on your goal (train / eval / infer). "
            "Rejects and quarantine stay on disk for review — details are in the manifest."
        )

    elements: list[cl.Element] = []

    # Show a few quarantined previews inline so the user can spot VLM failures quickly
    quarantined = [
        r for r in state.records.values() if r.final_bucket == "quarantine" and Path(r.current_path).is_file()
    ]
    for rec in quarantined[:6]:
        elements.append(
            cl.Image(
                path=rec.current_path,
                name=f"Rejected by VLM: {rec.filename}",
                display="inline",
            )
        )

    csv_manifest = Path(PATH_REPORTS) / "dataset_manifest.csv"
    if csv_manifest.is_file():
        elements.append(
            cl.File(
                path=str(csv_manifest),
                name="dataset_manifest.csv",
            )
        )

    await cl.Message(content=final_text, elements=elements).send()
