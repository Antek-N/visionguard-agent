"""
Shared PydanticAI tool bindings used by CLI and Chainlit UI.
"""

from typing import Any, Literal

from pydantic_ai import Agent, RunContext

from visionguard.paths import (
    DEFAULT_VLM_AUDIT_MAX_IMAGES,
    PATH_ACCEPTED,
    PATH_ANONYMIZED,
    PATH_PANORAMA_CROPS,
    PATH_QUARANTINE_VLM,
    PATH_REJECTED_CLIP,
    PATH_REPORTS,
)
from visionguard.tools.anonymize_tool import run_anonymize_images
from visionguard.tools.manifest_tool import run_export_manifest
from visionguard.tools.prefilter_tool import run_prefilter_clip
from visionguard.tools.projection_tool import run_calibrate_panorama_yaw, run_project_panoramas
from visionguard.tools.state import PipelineState
from visionguard.tools.vlm_inspect_tool import run_inspect_edge_cases_vlm

VlmAuditMode = Literal["quarantine", "sample_rejected"]


def register_tools(agent: Agent[PipelineState, str]) -> Agent[PipelineState, str]:
    """
    Attach the VisionGuard tool set to ``agent`` and return it.

    Both the CLI orchestrator and the Chainlit UI call this so tool signatures
    and docstrings stay in sync.

    :param agent: PydanticAI agent with ``deps_type=PipelineState``.
    :return: The same agent instance with tools registered.
    """

    @agent.tool
    def anonymize_images(
        ctx: RunContext[PipelineState],
        input_dir: str,
        output_dir: str = PATH_ANONYMIZED,
        blur_faces: bool = True,
        blur_plates: bool = True,
        confidence_threshold: float = 0.35,
        is_panorama: bool = False,
    ) -> dict[str, Any]:
        """
        Run YOLO + ALPR face and license plate anonymization on a folder of images.

        Privacy verification is local only — do not forward results to VLM for GDPR/RODO.

        :param ctx: PydanticAI run context; ``ctx.deps`` is the shared ``PipelineState``.
        :param input_dir: Folder of source images to anonymize.
        :param output_dir: Destination for anonymized images (default ``data/workspace/anonymized``).
        :param blur_faces: When ``True``, detect and blur human faces.
        :param blur_plates: When ``True``, detect and blur license plates.
        :param confidence_threshold: Detection confidence floor for faces and plates.
        :param is_panorama: When ``True``, enable 360° seam-aware multi-pass detection.
        :return: Anonymization summary including counts and local edge-case notes.
        """
        return run_anonymize_images(
            state=ctx.deps,
            input_dir=input_dir,
            output_dir=output_dir,
            blur_faces=blur_faces,
            blur_plates=blur_plates,
            confidence_threshold=confidence_threshold,
            is_panorama=is_panorama,
        )

    @agent.tool
    def calibrate_panorama_yaw(
        ctx: RunContext[PipelineState],
        image_folder: str,
    ) -> dict[str, Any]:
        """
        Inspect a sample 360° panorama across six yaw angles (0°…300°) to find the forward axis.

        :param ctx: PydanticAI run context; uses ``ctx.deps.api_key`` for Gemini.
        :param image_folder: Folder containing anonymized equirectangular panoramas.
        :return: Calibration result with ``recommended_camera_yaw_offset``, confidence, and reasoning.
        """
        return run_calibrate_panorama_yaw(image_folder=image_folder, api_key=ctx.deps.api_key)

    @agent.tool
    def project_panoramas_to_crops(
        ctx: RunContext[PipelineState],
        input_dir: str,
        output_dir: str = PATH_PANORAMA_CROPS,
        camera_yaw_offset: float = 272.0,
        crop_size: int = 512,
        fov_deg: float = 90.0,
        pitch_deg: float = 6.0,
        verify_alignment_with_vlm: bool = True,
    ) -> dict[str, Any]:
        """
        Extract four diagonal perspective crops (-45°, +45°, -135°, +135°) from each 360° panorama.

        Optionally verifies diagonal alignment with VLM and may suggest a yaw correction.

        :param ctx: PydanticAI run context; ``ctx.deps`` is the shared ``PipelineState``.
        :param input_dir: Folder of anonymized equirectangular panoramas.
        :param output_dir: Destination for crops (default ``data/workspace/panorama_crops``).
        :param camera_yaw_offset: Absolute yaw (degrees) of the forward driving axis.
        :param crop_size: Output crop width/height in pixels.
        :param fov_deg: Horizontal field of view for each perspective crop.
        :param pitch_deg: Camera pitch above the horizon.
        :param verify_alignment_with_vlm: When ``True``, ask Gemini to check diagonal framing.
        :return: Projection summary with crop counts and optional ``alignment_verification``.
        """
        return run_project_panoramas(
            state=ctx.deps,
            input_dir=input_dir,
            output_dir=output_dir,
            camera_yaw_offset=camera_yaw_offset,
            crop_size=crop_size,
            fov_deg=fov_deg,
            pitch_deg=pitch_deg,
            verify_alignment_with_vlm=verify_alignment_with_vlm,
        )

    @agent.tool
    def prefilter_clip(
        ctx: RunContext[PipelineState],
        image_folder: str,
        pos_prompts: list[str],
        neg_prompts: list[str],
        filter_threshold: float = 50.0,
        borderline_margin: float = 10.0,
        rejected_folder: str = PATH_REJECTED_CLIP,
        curated_folder: str = PATH_ACCEPTED,
    ) -> dict[str, Any]:
        """
        Run CLIP zero-shot semantic filtering; copy keeps and rejects into the output folders.

        :param ctx: PydanticAI run context; ``ctx.deps`` is the shared ``PipelineState``.
        :param image_folder: Folder of images to score (anonymized photos or panorama crops).
        :param pos_prompts: Visual prompts describing images to keep.
        :param neg_prompts: Visual prompts describing images to reject.
        :param filter_threshold: Accept cutoff in percent ``[0, 100]``.
        :param borderline_margin: Half-width around the threshold used to flag VLM candidates.
        :param rejected_folder: Destination for CLIP rejects (default ``data/dataset/rejected_clip``).
        :param curated_folder: Destination for CLIP keeps (default ``data/dataset/accepted``).
        :return: Compact filter summary with counts and borderline candidates for VLM.
        """
        return run_prefilter_clip(
            state=ctx.deps,
            image_folder=image_folder,
            pos_prompts=pos_prompts,
            neg_prompts=neg_prompts,
            filter_threshold=filter_threshold,
            borderline_margin=borderline_margin,
            rejected_folder=rejected_folder,
            curated_folder=curated_folder,
        )

    @agent.tool
    def inspect_edge_cases_vlm(
        ctx: RunContext[PipelineState],
        image_paths: list[str],
        audit_criteria: str,
        quarantine_dir: str = PATH_QUARANTINE_VLM,
        curated_dir: str = PATH_ACCEPTED,
        max_images: int | None = None,
        mode: VlmAuditMode = "quarantine",
    ) -> dict[str, Any]:
        """
        VLM-inspect uncertain images against quality/filter criteria (not GDPR/privacy).

        Use ``mode="quarantine"`` for CLIP borderline images under the accepted set
        (failures move to quarantine). Use ``mode="sample_rejected"`` to spot-check
        CLIP rejects without moving files.

        :param ctx: PydanticAI run context; ``ctx.deps`` is the shared ``PipelineState``.
        :param image_paths: Paths of borderline / sample images to audit.
        :param audit_criteria: Natural-language quality/filter pass/fail criteria for the VLM.
        :param quarantine_dir: Destination for failed images (default ``data/dataset/quarantine_vlm``).
        :param curated_dir: Accepted folder to remove failures from (default ``data/dataset/accepted``).
        :param max_images: Batch size cap (defaults to session ``vlm_audit_max_images``,
            typically 32; hard ceiling 64 — not limited to 8).
        :param mode: ``quarantine`` or ``sample_rejected``.
        :return: Audit status with per-image pass/fail results.
        """
        resolved_max = max_images if max_images is not None else ctx.deps.vlm_audit_max_images
        return run_inspect_edge_cases_vlm(
            state=ctx.deps,
            image_paths=image_paths,
            audit_criteria=audit_criteria,
            quarantine_dir=quarantine_dir,
            curated_dir=curated_dir,
            max_images=resolved_max if resolved_max is not None else DEFAULT_VLM_AUDIT_MAX_IMAGES,
            mode=mode,
        )

    @agent.tool
    def export_manifest(
        ctx: RunContext[PipelineState],
        output_dir: str = PATH_REPORTS,
    ) -> dict[str, Any]:
        """
        Export curated dataset records to CSV and JSON manifests (all buckets).

        :param ctx: PydanticAI run context; ``ctx.deps`` is the shared ``PipelineState``.
        :param output_dir: Reports directory (default ``data/reports``).
        :return: Manifest file paths, bucket count totals, and on-disk bucket paths.
        """
        return run_export_manifest(state=ctx.deps, output_dir=output_dir)

    return agent
