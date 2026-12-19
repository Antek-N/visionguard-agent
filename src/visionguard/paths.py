"""
Canonical on-disk folder layout for every VisionGuard pipeline stage.

Import path constants from here in UI, CLI, tools, and prompts so defaults stay
in sync. Layout separates input, intermediate workspace, curated dataset buckets,
and reports.
"""

from pathlib import Path

# Project-relative roots (resolved from the process CWD)
DATA_ROOT = Path("./data")
WEIGHTS_DIR = Path("./.weights")

# Path objects — workspace vs dataset vs reports
DIR_INPUT = DATA_ROOT / "input"
DIR_ANONYMIZED = DATA_ROOT / "workspace" / "anonymized"
DIR_PANORAMA_CROPS = DATA_ROOT / "workspace" / "panorama_crops"
DIR_ACCEPTED = DATA_ROOT / "dataset" / "accepted"
DIR_REJECTED_CLIP = DATA_ROOT / "dataset" / "rejected_clip"
DIR_QUARANTINE_VLM = DATA_ROOT / "dataset" / "quarantine_vlm"
DIR_REPORTS = DATA_ROOT / "reports"

# Back-compat aliases: older code / docs said "rejected_by_VLM"; canonical name is quarantine_vlm.
# Both point at the same folder — keep aliases so imports of PATH_REJECTED_VLM still work.
DIR_REJECTED_VLM = DIR_QUARANTINE_VLM

# String forms for tool signatures, agent defaults, and prompt text
PATH_INPUT = str(DIR_INPUT)
PATH_ANONYMIZED = str(DIR_ANONYMIZED)
PATH_PANORAMA_CROPS = str(DIR_PANORAMA_CROPS)
PATH_ACCEPTED = str(DIR_ACCEPTED)
PATH_REJECTED_CLIP = str(DIR_REJECTED_CLIP)
PATH_QUARANTINE_VLM = str(DIR_QUARANTINE_VLM)
PATH_REJECTED_VLM = PATH_QUARANTINE_VLM  # alias of PATH_QUARANTINE_VLM (same path)
PATH_REPORTS = str(DIR_REPORTS)

# VLM audit batch defaults (UI / tools); hard ceiling prevents runaway API cost
DEFAULT_VLM_AUDIT_MAX_IMAGES = 32
MAX_VLM_AUDIT_MAX_IMAGES = 64

# Human-readable map injected into the system prompt and Chainlit welcome message
FOLDER_GUIDE = """
Output layout (workspace vs dataset vs reports):
  data/input/                         — input images
  data/workspace/anonymized/          — after face/plate blur (intermediate)
  data/workspace/panorama_crops/      — diagonal crops from 360° (if panoramas)
  data/dataset/accepted/              — KEPT by CLIP (curated subset; use for train/eval/infer as needed)
  data/dataset/rejected_clip/         — rejected by CLIP filter (kept visible, not deleted)
  data/dataset/quarantine_vlm/        — failed VLM quality audit (quarantine)
  data/reports/                       — dataset_manifest.csv / .json
""".strip()
