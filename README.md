# VisionGuard Agent

**Autonomous image-collection curation and local privacy anonymization**

VisionGuard prepares street-level, dashcam, and 360° images for downstream use (training, evaluation, or inference) from a single natural-language prompt. It blurs faces and license plates locally, optionally projects equirectangular panoramas into diagonal roadside views, filters scenes with OpenAI CLIP, audits only borderline quality cases with Gemini, and exports a dataset manifest — via CLI or a Chainlit chat UI.

Raw street dumps leak personal data, mix irrelevant scenes, and (for 360°) need perspective crops aligned to the driving axis. VisionGuard wraps that prep in a **tool-calling agent** with a shared session ledger and a fixed layout under `data/`. The curated subset lands in `data/dataset/accepted/`; CLIP rejects and VLM quarantine stay on disk for review.

---

## Technologies

**Agent and apps**
- Python 3.10+ · [PydanticAI](https://ai.pydantic.dev/) · Google Gemini (`google-genai`)
- Typer + Rich (CLI) · Chainlit (chat UI, BYOK API key)

**Computer vision**
- PyTorch · Ultralytics YOLO · fast-alpr / ONNX Runtime
- OpenAI CLIP (`ViT-L/14@336px`) · OpenCV · piexif

**Tooling**
- setuptools (`pip install -e ".[dev]"`) · Black · Ruff · mypy · pytest

---

## Features

- **Local privacy anonymization** — YOLO + ALPR; elliptical blur; 360° seam-aware tiling and wrap-around boxes. Faces and plates stay on the machine.
- **360° panorama path** — Gemini yaw calibration from six views → four English-named diagonal crops, with an alignment check.
- **CLIP zero-shot prefilter** — agent-written `pos` / `neg` visual prompts; `kept`, `kept_to_check`, or `rejected`.
- **Cost-aware VLM quality audit** — Gemini inspects CLIP borderline frames (and optional reject samples), capped by a session batch limit. Privacy is not sent to the API.
- **Session ledger** — per-file local privacy status, CLIP score, VLM verdict, and final bucket.
- **Manifest export** — JSON + CSV under `data/reports/`.
- **One tool set, two UIs** — same `register_tools()` for CLI and Chainlit.

---

## Screenshots

### Chainlit UI

Natural-language request and the final Markdown report in the browser.

![Chainlit chat session](readme_img/chainlit_ui.png)

### Anonymized panorama

360° street frame after local face / plate blur. Raw frames with readable plates stay off this page.

![Anonymized 360 panorama](readme_img/anonymyzed.jpg)

### CLIP keep

Diagonal roadside crop kept for the curated subset. License plates are already blurred.

![Accepted diagonal crop](readme_img/crop.jpg)

### CLIP reject

Underpass crop rejected for a daylight-street filter.

![Rejected underpass crop](readme_img/rejected.jpg)

### Dataset manifest

CSV ledger: local privacy status, CLIP score / decision (`kept`, `kept_to_check`, `rejected`), VLM verdict, and final bucket.

![Dataset manifest CSV](readme_img/manifest.png)

---

## How the agent works

CLI and UI share one PydanticAI agent. Tools update `PipelineState` (filename → `FileRecord`) and write into the `data/` layout. Gemini also drives the orchestrator: it chooses tools, writes CLIP prompts, and produces the final Markdown report.

| Tool | Role |
| --- | --- |
| `anonymize_images` | Local face / plate blur (optional `is_panorama` tiling) |
| `calibrate_panorama_yaw` | Gemini picks the forward driving axis from six yaw views |
| `project_panoramas_to_crops` | Four diagonal rectilinear crops + alignment check |
| `prefilter_clip` | Zero-shot keep → `data/dataset/accepted/` · reject → `data/dataset/rejected_clip/`. Borderline keeps are labeled `kept_to_check`. |
| `inspect_edge_cases_vlm` | Gemini QA on `kept_to_check` frames; failures → `data/dataset/quarantine_vlm/` (`quarantined`) |
| `export_manifest` | Dataset report → `data/reports/` |

```text
data/input
   │
   ▼
anonymize_images  ──────────────►  data/workspace/anonymized
   │                                 │
   │  (if 360° panoramas)            │
   ├─ calibrate_panorama_yaw         │
   └─ project_panoramas_to_crops ──► data/workspace/panorama_crops
                                     │
                              prefilter_clip ──┬──► data/dataset/accepted
                                               └──► data/dataset/rejected_clip
                                     │
                         inspect_edge_cases_vlm (CLIP borderline / optional reject sample)
                                     └── failures ──► data/dataset/quarantine_vlm
                                     │
                              export_manifest ──► data/reports
```

Policy in the system prompt:

1. **Privacy first** on public / street imagery, and **local only** — YOLO / ALPR, no VLM GDPR audit.
2. For 360°, run CLIP on diagonal crops, not on full spheres.
3. CLIP prompts are concrete visual English, not abstract quality words.
4. VLM never sees the whole dataset; default batch is 32 images (hard ceiling 64).
5. Always finish with `export_manifest` and a Markdown report. Which subset to use depends on the goal (train / eval / infer); start from `data/dataset/accepted/`.

`core/` holds pure CV and I/O. `tools/` adapts it for the agent (ledger, defaults, Gemini). Detection, blur, and projection stay testable without spinning up the LLM.

---

## Data layout

Paths are relative to the process working directory. Run CLI and Chainlit from the repository root.

| Folder | Role |
| --- | --- |
| `data/input/` | Raw `.jpg` / `.jpeg` / `.png` (flat folder; subfolders are skipped) |
| `data/workspace/anonymized/` | After face / plate blur |
| `data/workspace/panorama_crops/` | Diagonal crops from 360° |
| `data/dataset/accepted/` | **Curated subset** kept by CLIP (minus later VLM quarantine) |
| `data/dataset/rejected_clip/` | CLIP rejects (kept on disk) |
| `data/dataset/quarantine_vlm/` | Failed VLM quality audit |
| `data/reports/` | `dataset_manifest.json` / `dataset_manifest.csv` |

`data/` is gitignored and created as the pipeline runs. After a fresh clone, create `data/input/` and drop images there.

Vehicle YOLO weights cache under `.weights/`. Face weights use the HuggingFace cache; CLIP and ALPR download on first use.

---

## Project structure

```text
visionguard-agent/
├─ src/visionguard/
│  ├─ paths.py                 # Folder constants + FOLDER_GUIDE
│  ├─ cli.py                   # Typer → agent.run_sync
│  ├─ agent/                   # Factory, prompts, shared tools_registry
│  ├─ tools/                   # Ledger + anonymize / CLIP / VLM / manifest / Gemini
│  ├─ core/
│  │  ├─ anonymization/        # Detect, blur, EXIF, config
│  │  ├─ evaluation/           # CLIP load, score, prefilter
│  │  └─ projection/           # Equirectangular → rectilinear
│  └─ ui/app.py                # Chainlit
├─ tests/                      # Unit tests (no live API required)
├─ .github/workflows/ci.yml    # Black, Ruff, mypy, pytest
├─ data/                       # Runtime pipeline folders (gitignored)
├─ readme_img/                 # Screenshots for this README
├─ .env.example
├─ pyproject.toml
└─ README.md
```

---

## Requirements

- Python 3.10+
- Git on `PATH` (CLIP installs from `openai/CLIP`)
- A [Google AI Studio](https://aistudio.google.com/apikey) Gemini API key
- Internet on the first run (CLIP, YOLO, face model, ALPR)
- CUDA GPU strongly recommended — CLIP loads `ViT-L/14@336px`; CPU works, but slowly
- Disk space for model caches and copies of curated / rejected images

---

## Quick start

Run every command from the repository root.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install --upgrade pip
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` and set the key:

```bash
GEMINI_API_KEY=your_api_key_here
```

Create the input folder and add images:

```bash
mkdir data\input                 # Windows
# mkdir -p data/input            # macOS / Linux
```

Then:

```bash
# CLI — one prompt, printed Markdown report, no chat memory
visionguard "Anonymize faces and plates in data/input, keep only sunny days, generate a report."
# or: python -m visionguard.cli "…"

# Chat UI — session memory, live tool steps, Settings
chainlit run src/visionguard/ui/app.py -w
```

In Chainlit, paste the key in session **Settings** (gear icon) if it is not in `.env`. The same panel sets the default source folder and the VLM audit batch size. The CLI copies `GEMINI_API_KEY` into `GOOGLE_API_KEY` for PydanticAI when needed.

CLI starts a fresh ledger on every run. Chainlit keeps chat history and the ledger for follow-up turns (for example “re-run CLIP with stricter prompts”).

### Example prompts

```text
Anonymize faces and plates in data/input, keep sharp daylight street scenes, export a report.

These are 360 panoramas — anonymize with panorama mode, calibrate yaw, project diagonal crops,
keep only clear dry weather, audit borderline cases, then write the manifest.

Re-run CLIP on data/workspace/panorama_crops with stricter fog/rain rejection; don't re-anonymize.
```

---

## Limitations

- The agent chooses tools from the prompt; a vague request can skip a step or pick the wrong folder. Prefer explicit paths and criteria.
- Input listing is non-recursive: files must sit directly in the folder you pass (default `data/input/`).
- The session ledger keys records by basename. Two different files with the same name share one row.
- EXIF transplant is reliable for JPEG; PNG and stripped files are saved without camera metadata.
- Anonymization is best-effort detection + blur, not a legal guarantee of GDPR / RODO compliance.
- VLM audit is a quality check on a capped batch, not a full-dataset review.

---

## Development

```bash
black src tests
ruff check src tests
mypy src/visionguard
pytest
```

GitHub Actions runs the same checks on pushes and pull requests to `main` and `develop`.

Unit tests cover ledger semantics, config normalization, face / plate geometry, seam wrap, NMS, elliptical blur, panorama crop naming, CLIP validators, quarantine path resolution, and manifest export — without calling Gemini or downloading heavy YOLO weights in the suite.
