"""
Configuration dataclasses for the anonymization pipeline.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from visionguard.paths import PATH_ANONYMIZED, PATH_INPUT


@dataclass
class AnonymizerConfig:
    """
    Runtime settings for face/plate detection, tiling, and blur.

    :param input_dir: Folder of source images.
    :param output_dir: Folder for anonymized outputs.
    :param overwrite_existing: When ``False``, skip files that already exist in ``output_dir``.
    :param is_panorama: ``False`` for regular photos; ``True`` enables 360° seam padding + tiles.
    :param blur_faces: When ``True``, detect and blur faces.
    :param blur_plates: When ``True``, detect and blur license plates.
    :param batch_size: Number of tiles per YOLO forward pass.
    :param num_save_threads: Thread-pool size for JPEG writes.
    :param show_vehicle_boxes: Draw vehicle outlines (debug; never blurred).
    :param show_plate_boxes: Draw plate debug rectangles after blur.
    :param show_face_boxes: Draw face debug rectangles after blur.
    :param slice_size_alpr: Tile side length for vehicle/ALPR passes.
    :param overlap_alpr: Horizontal/vertical overlap between ALPR tiles.
    :param confidence_plate: Minimum plate detection confidence.
    :param slice_size_face: Tile side length for face detection.
    :param overlap_face: Overlap between face tiles.
    :param confidence_face: Minimum face detection confidence.
    :param confidence_vehicle: Minimum vehicle detection confidence.
    :param low_confidence_margin: Scores in ``[conf, conf + margin]`` are flagged for VLM audit.
    :param flag_vehicles_without_plates: Flag images where vehicles exist but ALPR found no plate.
    :param vehicle_classes: COCO class ids treated as vehicles (car/motorcycle/bus/truck).
    :param blur_intensity: Odd kernel size controlling blur strength (normalized in ``__post_init__``).
    :param max_box_size: Discard face/plate boxes larger than this many pixels on a side.
    :param min_face_size: Minimum face box side length in pixels.
    :param device: Torch device string (``cuda``, ``cpu``, or ``auto``).
    :param use_half: Set automatically — FP16 on CUDA only.
    """

    input_dir: str = PATH_INPUT
    output_dir: str = PATH_ANONYMIZED
    overwrite_existing: bool = False
    is_panorama: bool = False
    blur_faces: bool = True
    blur_plates: bool = True
    batch_size: int = 16
    num_save_threads: int = 4
    show_vehicle_boxes: bool = False
    show_plate_boxes: bool = False
    show_face_boxes: bool = False
    slice_size_alpr: int = 1024
    overlap_alpr: int = 300
    confidence_plate: float = 0.35
    slice_size_face: int = 640
    overlap_face: int = 200
    confidence_face: float = 0.35
    confidence_vehicle: float = 0.35
    low_confidence_margin: float = 0.15
    flag_vehicles_without_plates: bool = True
    vehicle_classes: set[int] = field(default_factory=lambda: {2, 3, 5, 7})
    blur_intensity: int = 99
    max_box_size: int = 400
    min_face_size: int = 12
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_half: bool = field(init=False)

    def __post_init__(self) -> None:
        """Normalize device, force odd blur kernel, and clamp batch/thread sizes."""
        if self.device in ("auto", ""):
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_half = self.device == "cuda"
        # OpenCV Gaussian kernels must be odd positive integers
        self.blur_intensity = max(15, int(self.blur_intensity) | 1)
        self.batch_size = max(1, int(self.batch_size))
        self.num_save_threads = max(1, int(self.num_save_threads))


@dataclass
class AnonymizationRunSummary:
    """
    Aggregate counts and edge cases from one folder anonymization run.

    :param input_dir: Resolved input folder path.
    :param output_dir: Resolved output folder path.
    :param total_images: Images found with supported extensions.
    :param processed_images: Images successfully anonymized in this run.
    :param skipped_images: Images skipped because outputs already existed.
    :param failed_images: Images that could not be read or processed.
    :param total_faces_blurred: Sum of faces blurred across processed files.
    :param total_plates_blurred: Sum of plates blurred across processed files.
    :param low_confidence_detections: Edge cases for optional VLM audit.
    :param per_file_stats: Per-file blur counts and audit flags (tool layer may strip these).
    :param overwrite_existing: Whether overwrite mode was enabled.
    :param blur_faces: Whether face blur was enabled.
    :param blur_plates: Whether plate blur was enabled.
    :param device: Device used for inference.
    """

    input_dir: str
    output_dir: str
    total_images: int
    processed_images: int
    skipped_images: int
    failed_images: int
    total_faces_blurred: int
    total_plates_blurred: int
    low_confidence_detections: list[dict[str, Any]]
    per_file_stats: list[dict[str, Any]]
    overwrite_existing: bool
    blur_faces: bool
    blur_plates: bool
    device: str

    def to_dict(self) -> dict[str, Any]:
        """
        Serialize the summary to a plain dict (e.g. for LLM tool responses).

        :return: Field mapping produced by ``dataclasses.asdict``.
        """
        return asdict(self)
