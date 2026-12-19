"""
Image anonymization pipeline for faces and license plates.
"""

from visionguard.core.anonymization.config import (
    AnonymizationRunSummary,
    AnonymizerConfig,
)
from visionguard.core.anonymization.run import (
    anonymize_image_folder,
    process_single_image,
)

__all__ = [
    "AnonymizationRunSummary",
    "AnonymizerConfig",
    "anonymize_image_folder",
    "process_single_image",
]
