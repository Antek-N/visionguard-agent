"""
Default prompts, thresholds, and folder names for CLIP-based image prefiltering.

These defaults are overridden by the agent tool with user-specific prompts and
the canonical paths from ``visionguard.paths``.
"""

from types import MappingProxyType

from visionguard.paths import PATH_PANORAMA_CROPS, PATH_REJECTED_CLIP

DEFAULT_IMAGE_FOLDER = PATH_PANORAMA_CROPS
DEFAULT_DEVICE = "cuda"
DEFAULT_MODEL_NAMES = ("ViT-L/14@336px",)

DEFAULT_BETA_SIGMOID = 30.0
DEFAULT_FILTER_THRESHOLD = 40.0

DEFAULT_REJECTED_FOLDER = PATH_REJECTED_CLIP

# Built-in sunny-vs-bad-weather prompts used when the caller does not supply any
FILTER_PROMPTS = MappingProxyType(
    {
        "pos": (
            "sunny day",
            "clear sky",
            "blue sky",
            "bright daylight",
            "good weather",
            "sunlit street",
            "dry road surface",
            "high visibility",
        ),
        "neg": (
            "rain",
            "rainy weather",
            "heavy rain",
            "drizzle",
            "wet road surface",
            "puddles on the road",
            "overcast sky",
            "dark cloudy sky",
            "fog",
            "snow",
        ),
    }
)
