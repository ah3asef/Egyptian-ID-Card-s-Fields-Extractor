# 🪪 Egyptian ID Reader

A small, self-contained **Streamlit** application that detects the fields on an
Egyptian national ID card with **YOLO** and reads the Arabic text with
**PaddleOCR**.

The project is a conversion of `Copy_of_test_model.ipynb` into a reusable
application. The notebook logic — model loading, field detection, automatic
90° orientation correction, crop preprocessing and Arabic OCR — now lives in
`src/` and is driven by a browser UI in `app.py`.

> **No separate backend is required.** Streamlit runs the YOLO + PaddleOCR
> pipeline in the same Python process. FastAPI is intentionally not included
> because there is no client/server boundary to maintain for this use case.
> See [Optional REST API](#optional-rest-api) if you later need one.

## Quick start

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL printed by Streamlit (usually
`http://localhost:8501`) and upload an ID card image.

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Model details](#model-details)
- [Project structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the app](#running-the-app)
- [Using the app](#using-the-app)
- [Configuration](#configuration)
- [Output format](#output-format)
- [Troubleshooting](#troubleshooting)
- [Performance tips](#performance-tips)
- [Limitations and privacy](#limitations-and-privacy)
- [Development and testing](#development-and-testing)
- [Optional REST API](#optional-rest-api)
- [Acknowledgements](#acknowledgements)

---

## Features

- **Five-field detection** with the trained YOLO weights in `models/best.pt`.
- **Arabic text recognition** with PaddleOCR's
  `arabic_PP-OCRv5_mobile_rec` model.
- **Automatic orientation correction**: if the card is sideways, the app
  detects it from the `id` / name boxes and rotates the image and every
  bounding box by 90° before OCR.
- **Manual rotation override** for difficult photos.
- **Crop enhancement** before OCR: grayscale, cubic upscaling and optional
  CLAHE local-contrast boost.
- **Detection-only mode** when OCR is not installed or not wanted.
- **Per-field review**: recognized text, OCR confidence, detection confidence,
  bounding box and the exact crop that was read.
- **Annotated preview** with color-coded boxes for every field.
- **Downloads**: UTF-8 JSON results and the annotated PNG image.
- **No external API calls at inference time** — images stay in the local
  process. The only network access is the one-time PaddleOCR model download.
- **Lazy model loading** so the UI starts immediately and models are loaded on
  the first analysis.
- **Unit tests** for the geometry, image decoding and OCR parsing helpers.

---

## How it works

```
                    ┌──────────────────────────────┐
  Upload / camera → │  decode + EXIF orientation   │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │  YOLO (models/best.pt)       │
                    │  address, city, id,          │
                    │  name1, name2                │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │  Orientation check           │
                    │  id vertical? name side?     │
                    │  rotate image + boxes 90°    │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │  Crop each field             │
                    │  grayscale → upscale → CLAHE │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │  PaddleOCR Arabic recognition│
                    │  text + confidence           │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │  Streamlit results UI        │
                    │  table, crops, JSON, PNG     │
                    └──────────────────────────────┘
```

### Step by step

1. **Decode the image**
   `src.pipeline.decode_image()` reads the uploaded bytes with Pillow, applies
   EXIF orientation (important for phone photos), converts to RGB and then to
   OpenCV's BGR format. OpenCV is used as a fallback decoder.

2. **Detect fields**
   The YOLO model is run at the selected confidence threshold and image size.
   Boxes are clipped to the image boundaries and converted into
   `Detection` objects.

3. **Correct orientation**
   The notebook's rule is preserved and slightly extended:

   - Find the `id` box.
   - If the `id` box is taller than it is wide, the card is probably sideways.
   - Compare the horizontal center of `name1` (falling back to `name2`,
     `address`, then `city`) with the center of `id`.
   - If the reference field is to the **right** of `id`, rotate the card
     **counter-clockwise**.
   - If it is to the **left**, rotate **clockwise**.
   - If the `id` box is already horizontal, or no reference field exists, no
     rotation is applied.

   The same transformation is applied to every bounding box, so no second YOLO
   inference is needed.

4. **Crop and enhance**
   Each field is cropped from the corrected image. Crops are converted to
   grayscale, upscaled (default 2×, adjustable from 1× to 3×) with cubic
   interpolation, and optionally processed with CLAHE
   (`clipLimit=2.0`, `tileGridSize=(8, 8)`) to improve local contrast.

5. **Recognize Arabic text**
   PaddleOCR `TextRecognition` with the
   `arabic_PP-OCRv5_mobile_rec` model reads each prepared crop. The parser
   supports the common PaddleOCR 3.x output shapes (`res.rec_text` /
   `res.rec_score`, lists, JSON strings and object attributes).

6. **Present results**
   The UI shows the original and annotated images, per-field text in
   right-to-left layout, confidence values, crops, a detailed table, JSON and
   downloadable files.

---

## Model details

### YOLO weights

| Item | Value |
| --- | --- |
| File | `models/best.pt` |
| Task | Object detection |
| Architecture | YOLO26n (from checkpoint metadata) |
| Trained on | Egyptian national ID cards |
| Classes | `address`, `city`, `id`, `name1`, `name2` |
| Class IDs | `0=address`, `1=city`, `2=id`, `3=name1`, `4=name2` |
| Default confidence | `0.25` |
| Default inference size | `640` |

The class names above were read directly from the checkpoint. If you retrain
the model with a different class order, update `CLASS_NAMES`, `FIELD_LABELS`
and `FIELD_ORDER` in `src/config.py`.

### OCR model

| Item | Value |
| --- | --- |
| Library | PaddleOCR 3.x |
| API | `paddleocr.TextRecognition` |
| Model | `arabic_PP-OCRv5_mobile_rec` |
| Language | Arabic |
| First run | Downloads the model into PaddleOCR's local cache |

You can use a different recognition model with the `OCR_MODEL_NAME`
environment variable. The name must be available in your installed PaddleOCR
version.

---

## Project structure

```
.
├── app.py                      # Streamlit UI and entry point
├── src/
│   ├── __init__.py
│   ├── config.py               # paths, class names, Arabic labels, defaults
│   ├── models.py               # lazy YOLO / PaddleOCR loading + locks
│   ├── pipeline.py             # decode, detect, rotate, crop, OCR, JSON
│   └── visualization.py        # bounding boxes and PNG encoding
├── models/
│   └── best.pt                 # trained YOLO weights
├── tests/
│   └── test_pipeline.py        # unit tests for pure helpers
├── .streamlit/
│   └── config.toml             # theme and upload limit
├── .python-version             # recommended Python (3.12)
├── requirements.txt
├── .gitignore
├── README.md
├── Copy_of_test_model.ipynb    # original reference notebook
├── test_model.ipynb            # original reference notebook
└── Training.ipynb              # optional model-training notebook
```

The notebooks are kept for reference only. The application does not execute
them.

---

## Requirements

### Recommended environment

| Component | Recommendation |
| --- | --- |
| Python | **3.10 – 3.13** (3.12 recommended) |
| OS | Linux, Windows, or macOS (Intel and Apple Silicon) |
| RAM | 4 GB minimum, 8 GB recommended |
| Disk | ~2–3 GB for Python packages and OCR models |
| GPU | Optional; CPU works, but inference is slower |

> **Python 3.14 is not supported by PaddlePaddle yet.** Use Python 3.12 (or
> 3.13) if you see build errors while installing `paddlepaddle`.

### System packages (Linux)

OpenCV may need the usual GUI/GL libraries:

```bash
sudo apt-get update
sudo apt-get install -y libgl1 libglib2.0-0
```

If you are deploying to a headless server and `opencv-python` fails with a
`libGL.so.1` error, replace it with the headless build:

```bash
pip uninstall -y opencv-python opencv-contrib-python
pip install opencv-python-headless
```

---

## Installation

### 1. Get the project

```bash
cd "/path/to/Egyptian ID Task/Project"
```

Make sure `models/best.pt` exists:

```bash
ls -lh models/best.pt
```

### 2. Create a virtual environment

Using standard `venv`:

```bash
python3.12 -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
# .venv\Scripts\Activate.ps1
```

Or with `uv` (faster):

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Or with Conda:

```bash
conda create -n egyptian-id python=3.12 -y
conda activate egyptian-id
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements install:

- `streamlit` — GUI
- `ultralytics` — YOLO inference
- `opencv-python` — image processing
- `numpy`, `pillow` — arrays and image decoding
- `paddlepaddle` — PaddlePaddle runtime (CPU build)
- `paddleocr` — Arabic OCR

### 4. Verify the installation

```bash
python - <<'PY'
import cv2, numpy, streamlit, ultralytics
print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("Streamlit:", streamlit.__version__)
print("Ultralytics:", ultralytics.__version__)

from paddleocr import TextRecognition
print("PaddleOCR import OK")
PY
```

You do not need to download the OCR model manually. It is fetched on the first
analysis.

### GPU (optional)

The default requirements install the CPU build of PaddlePaddle. For an NVIDIA
GPU, follow the official PaddlePaddle installation matrix for your CUDA
version, then install the remaining packages:

```bash
# Example only — use the command from the official PaddlePaddle docs that
# matches your CUDA/cuDNN versions.
pip install paddlepaddle-gpu
pip install -r requirements.txt
```

If pip replaces your GPU build with the CPU package, install the CPU package
from `requirements.txt` first, then reinstall `paddlepaddle-gpu`. Ultralytics
uses CUDA automatically when a compatible PyTorch + CUDA installation is
available.

> PaddlePaddle GPU support depends on the OS, CUDA version and Python version.
> Check the official compatibility table before installing.

---

## Running the app

From the project root, with the virtual environment active:

```bash
streamlit run app.py
```

Streamlit prints a local URL, usually:

```
http://localhost:8501
```

Open it in your browser.

### Useful run options

```bash
# Choose a different port
streamlit run app.py --server.port 8502

# Listen on all network interfaces (for a VM / LAN)
streamlit run app.py --server.address 0.0.0.0 --server.port 8501

# Disable the automatic browser window
streamlit run app.py --server.headless true
```

The upload limit is set to 20 MB in `.streamlit/config.toml`. Change both
`maxUploadSize` there and `MAX_UPLOAD_MB` if you need larger files.

---

## Using the app

1. **Open the sidebar** and check the model status.
   - A green message means `models/best.pt` was found.
   - If PaddleOCR is missing, the app automatically switches to detection-only
     mode and shows a warning.

2. **Upload an image** from the *Upload* tab, or take a photo from the
   *Camera* tab.
   Supported formats: JPG, JPEG, PNG, WEBP, BMP.

3. **Adjust the inference settings** if needed:

   | Setting | What it does |
   | --- | --- |
   | Detection confidence | Lower finds more boxes but may add false positives. Default `0.25`. |
   | YOLO image size | Larger values help with small text but are slower. Default `640`. |
   | Card orientation | `Auto-detect` is recommended. Choose a manual 90° rotation if auto fails. |
   | Run Arabic OCR | Turn off to only draw detection boxes. |
   | Enhance crops before OCR | Grayscale + upscale + optional CLAHE. |
   | OCR upscale factor | 1×–3×; 2× is a good default. |
   | CLAHE contrast boost | Helps low-contrast photos; turn off for clean scans. |

4. **Review the detection preview.**
   The original image is shown next to the annotated image. If the card was
   sideways, the annotated image is the corrected orientation and the caption
   tells you which rotation was applied.

5. **Review the extracted fields.**
   Each field is shown as a card with:
   - the Arabic label and the model class name,
   - recognized text in a right-to-left block,
   - detection confidence and OCR confidence.

   The *Detailed table* expander contains the same information in tabular form.

6. **Inspect crops.**
   The *Crops & OCR* tab shows the exact crop that was sent to PaddleOCR for
   every field, together with its bounding box and confidence values. This is
   the fastest way to understand a bad recognition result.

7. **Download results.**
   The *JSON & downloads* tab shows the complete JSON payload and provides:
   - `egyptian_id_<timestamp>.json` — UTF-8 JSON with Arabic text,
   - `egyptian_id_<timestamp>.png` — the annotated image.

8. **Reload models** with the sidebar button after replacing `models/best.pt`
   or changing `OCR_MODEL_NAME`.

### Tips for good photos

- Keep the card flat and fill most of the frame.
- Avoid glare, shadows and motion blur.
- Use the highest camera resolution available.
- Do not crop the card edges.
- If the card is sideways and auto-rotation fails, select the rotation
  manually in the sidebar.
- If a field is missed, lower the detection confidence slightly.
- If OCR is poor, try increasing the OCR upscale factor or toggling CLAHE.

---

## Configuration

Configuration is centralized in `src/config.py` and can be overridden with
environment variables.

| Variable | Default | Description |
| --- | --- | --- |
| `YOLO_MODEL_PATH` | `models/best.pt` | Path to the YOLO weights. Relative paths are resolved from the project root. |
| `OCR_MODEL_NAME` | `arabic_PP-OCRv5_mobile_rec` | PaddleOCR recognition model name. |
| `DEFAULT_CONFIDENCE` | `0.25` | Initial detection-confidence slider value. |
| `DEFAULT_IMAGE_SIZE` | `640` | Initial YOLO inference size. |
| `DEFAULT_OCR_SCALE` | `2.0` | Initial OCR upscale factor. |
| `MAX_UPLOAD_MB` | `20` | Displayed upload limit; keep in sync with `.streamlit/config.toml`. |

Example:

```bash
export YOLO_MODEL_PATH="/absolute/path/to/best.pt"
export OCR_MODEL_NAME="arabic_PP-OCRv5_mobile_rec"
export DEFAULT_CONFIDENCE=0.3
streamlit run app.py
```

On Windows PowerShell:

```powershell
$env:YOLO_MODEL_PATH = "C:\path\to\best.pt"
$env:OCR_MODEL_NAME = "arabic_PP-OCRv5_mobile_rec"
streamlit run app.py
```

### Theme and upload limit

Edit `.streamlit/config.toml`:

```toml
[server]
maxUploadSize = 20

[browser]
gatherUsageStats = false

[theme]
base = "light"
primaryColor = "#0f766e"
backgroundColor = "#f8fafc"
secondaryBackgroundColor = "#e2e8f0"
textColor = "#0f172a"
font = "sans serif"
```

### Changing class labels

If you retrain the model, update the following in `src/config.py`:

```python
CLASS_NAMES = {
    0: "address",
    1: "city",
    2: "id",
    3: "name1",
    4: "name2",
}

FIELD_LABELS = {
    "name1": "الاسم الأول",
    "name2": "باقي الاسم",
    "address": "العنوان",
    "city": "المدينة / المحافظة",
    "id": "الرقم القومي",
}

FIELD_ORDER = ["name1", "name2", "address", "city", "id"]
```

`FIELD_ORDER` controls the display order; unknown classes are placed at the
end.

---

## Output format

The JSON download has this shape:

```json
{
  "rotation_applied": "counterclockwise",
  "rotation_reason": "id is vertical and name1 lies to its right",
  "image": {
    "width": 1600,
    "height": 1000
  },
  "ocr": {
    "requested": true,
    "error": null,
    "recognized_fields": 4
  },
  "fields": [
    {
      "field": "name1",
      "label": "الاسم الأول",
      "text": "محمد",
      "ocr_confidence": 0.9412,
      "detection_confidence": 0.9231,
      "bbox": [820, 180, 1040, 250]
    }
  ],
  "processing": {
    "rotation": "90° counter-clockwise",
    "rotation_reason": "id is vertical and name1 lies to its right",
    "elapsed_seconds": 2.84
  }
}
```

Notes:

- `rotation_applied` is `null`, `"clockwise"` or `"counterclockwise"`.
- Bounding boxes are `[x1, y1, x2, y2]` in pixels, relative to the
  **corrected** (possibly rotated) image.
- `ocr_confidence` is the recognition score reported by PaddleOCR.
- `detection_confidence` is the YOLO box confidence.
- The `processing` block is added by the UI; the core `AnalysisResult.to_dict()`
  does not include timing.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'paddle'`

PaddlePaddle is not installed in the active environment:

```bash
python -m pip install paddlepaddle
```

Make sure `python` and `streamlit` belong to the same virtual environment:

```bash
which python
which streamlit
```

### PaddlePaddle fails to build or has no wheel

You are probably using Python 3.14, or an unsupported platform/CPU. Create a
Python 3.12 environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

PaddlePaddle publishes Apple Silicon wheels for recent Python versions. If
installation still fails on an Apple Silicon Mac, check the official
PaddlePaddle install matrix or use a Linux VM/cloud machine.

### `Could not load PaddleOCR model 'arabic_PP-OCRv5_mobile_rec'`

- Check the internet connection: the model is downloaded on first use.
- Make sure `paddleocr>=3.0` is installed.
- Try another compatible model with `OCR_MODEL_NAME`.
- Behind a proxy, configure `HTTP_PROXY` / `HTTPS_PROXY` before starting the
  app.

The model cache is managed by PaddleOCR/PaddleX; removing the cached model and
restarting will trigger a fresh download.

### `No module named 'paddle_static'`

The original notebook installed `paddle_static`, but this app does not need it.
Use the versions in `requirements.txt`. If a third-party package still asks for
it, install it in the same environment:

```bash
pip install paddle_static
```

### `libGL.so.1: cannot open shared object file`

On a headless Linux server:

```bash
sudo apt-get install -y libgl1 libglib2.0-0
```

Or switch to the headless OpenCV build:

```bash
pip uninstall -y opencv-python opencv-contrib-python
pip install opencv-python-headless
```

### `YOLO weights not found`

Place the file at `models/best.pt`:

```bash
ls -lh models/best.pt
```

Or point to it explicitly:

```bash
export YOLO_MODEL_PATH="/absolute/path/to/best.pt"
```

### No fields are detected

- Lower the **Detection confidence** (for example to `0.10`).
- Increase the **YOLO image size** (for example to `960`).
- Check that the whole card is visible and not too small.
- Try the manual 90° rotation options.
- Make sure the image is not upside-down (180°); the current auto-rotation only
  handles 90° rotations. Rotate the photo before uploading if needed.

### Fields are detected but OCR text is empty or wrong

- Turn on **Enhance crops before OCR** and **CLAHE contrast boost**.
- Increase **OCR upscale factor** to `2.5` or `3.0`.
- Use a sharper, higher-resolution photo.
- Check the crop in the *Crops & OCR* tab. If the crop cuts off the text, the
  YOLO box is the problem — try a different confidence or image size.
- Arabic text is returned in logical order and displayed right-to-left in the
  UI. If you copy it into another tool, make sure that tool handles RTL.
- Very stylized, handwritten or damaged text may not be recognized by a
  printed-text recognition model.

### The first analysis is very slow

The first request loads the YOLO weights and may download/initialize the OCR
model. Later requests reuse the loaded models. Use **Reload models** only when
you actually replace a model.

### Streamlit shows “File too large”

Increase both:

- `[server] maxUploadSize` in `.streamlit/config.toml`
- `MAX_UPLOAD_MB` (display only)

Then restart Streamlit.

### The app is reachable only from the local machine

To expose it on a LAN or VM:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Check the firewall and cloud security group. Do not expose an unauthenticated
Streamlit app to the public internet.

### `opencv-python` / `opencv-contrib-python` conflict

PaddleOCR pins `opencv-contrib-python`, while Ultralytics installs
`opencv-python`. Both distributions provide the `cv2` module, so pip may install
both. If OpenCV imports fail or you see missing `cv2` attributes, keep a single
provider and reinstall PaddleOCR's pinned build last:

```bash
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless
pip install opencv-contrib-python==4.10.0.84
```

Ultralytics only imports `cv2`, so it works with either distribution. If you
prefer the headless build on a server, install `opencv-python-headless` instead
and make sure it is the only OpenCV package installed.

### Streamlit port already in use

```bash
streamlit run app.py --server.port 8502
```

---

## Performance tips

- **CPU is fine for occasional use.** Expect a few seconds per image; the
  first run is slower because models are loaded.
- **Use a GPU** for higher throughput. Ultralytics uses CUDA automatically when
  PyTorch + CUDA are available; install a GPU PaddlePaddle build for OCR.
- **Keep `imgsz=640`** unless small fields are being missed. `960` or `1280`
  improves small-text detection but increases latency roughly with the square
  of the size.
- **Disable OCR** when you only need boxes. It is the slowest stage.
- **Avoid unnecessary reruns.** The app caches the last result in
  `st.session_state` and only re-runs inference when the image or an inference
  setting changes.
- **Use a single Streamlit process** for a small team. Model loading is
  process-local, so each worker loads its own copy.

---

## Limitations and privacy

- The model detects only five classes: `address`, `city`, `id`, `name1`,
  `name2`. It is not a complete ID parser and does not validate checksums,
  expiry dates or card authenticity.
- OCR accuracy depends on image quality, lighting, glare, card condition and
  the recognition model. Always allow a human to review the output.
- The automatic rotation handles 90° clockwise/counter-clockwise cases. It does
  not detect 180° upside-down cards; rotate those before uploading.
- This project is **not** a certified identity-verification or KYC system. Do
  not use it as the sole basis for legal, financial or security decisions.
- Images are processed in memory by the Streamlit process and are not sent to a
  third-party inference API. PaddleOCR downloads model files on first use, but
  the uploaded image itself stays local.
- Streamlit does not provide authentication out of the box. If you deploy this
  app, put it behind a reverse proxy with authentication, TLS and access
  controls, and follow your local data-protection rules for national ID data.
- Model weights and PaddleOCR have their own licenses and terms. Check them
  before commercial or redistributed use.

---

## Development and testing

### Run the tests

The tests use fake YOLO/OCR objects, so they do **not** require the model
weights or PaddleOCR:

```bash
pip install pytest
pytest -q
```

Expected output:

```
..........                                                               [100%]
10 passed
```

The tests cover:

- PNG decoding and EXIF-safe image loading,
- crop preprocessing shape and channels,
- clockwise/counter-clockwise box transformations,
- automatic rotation selection,
- PaddleOCR output parsing variants,
- end-to-end `analyze()` with fake models,
- detection-only mode and invalid rotation modes.

### Code layout

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit widgets, session state, layout, downloads |
| `src/config.py` | Paths, class names, Arabic labels, defaults |
| `src/models.py` | Lazy singletons and process-wide inference lock |
| `src/pipeline.py` | Image decoding, YOLO, rotation, cropping, OCR, JSON |
| `src/visualization.py` | Bounding-box drawing and PNG encoding |
| `tests/test_pipeline.py` | Unit tests for the pure pipeline logic |

### Adding a new field

1. Retrain YOLO with the new class and update `models/best.pt`.
2. Add the class ID/name to `CLASS_NAMES` in `src/config.py`.
3. Add an Arabic label to `FIELD_LABELS`.
4. Add the field to `FIELD_ORDER` if you want a specific display position.
5. Restart Streamlit or click **Reload models**.

No other code changes are required; the UI renders whatever fields YOLO
returns.

### Replacing the OCR model

Set `OCR_MODEL_NAME` to any recognition model supported by your PaddleOCR
version, then restart the app or click **Reload models**.

---

## Optional REST API

A separate FastAPI service is **not required** for the Streamlit app. The
pipeline is deliberately framework-agnostic, so if you later need a REST
endpoint for a mobile app or batch processing, you can wrap
`src.pipeline.analyze`:

```python
# Sketch only — not part of this project.
from fastapi import FastAPI, UploadFile, File
from src.pipeline import analyze, decode_image

app = FastAPI()

@app.post("/analyze")
async def analyze_card(file: UploadFile = File(...)):
    image = decode_image(await file.read())
    result = analyze(image)
    return result.to_dict()
```

If you add this, keep the model singletons in `src/models.py`, run inference in
a worker thread/process for concurrency, and add authentication and request
size limits. For this repository's intended single-user workflow, the
in-process Streamlit design is simpler and faster to operate.

---

## Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for object
  detection.
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) for Arabic text
  recognition.
- [Streamlit](https://streamlit.io/) for the GUI.
- The original notebook `Copy_of_test_model.ipynb` for the detection,
  orientation-correction and OCR logic.

---

## License

No license file is included in this repository. Add a license before
redistributing the code. The YOLO weights, Ultralytics, PaddleOCR and
PaddlePaddle have their own licenses; review them separately.
