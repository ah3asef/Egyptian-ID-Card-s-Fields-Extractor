"""Central configuration for the Egyptian ID Reader.

Every value can be overridden with an environment variable, which makes the
app easy to deploy without editing source code.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = Path(os.getenv(name, str(default))).expanduser()
    return value if value.is_absolute() else (BASE_DIR / value)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Model paths / names
# ---------------------------------------------------------------------------
MODEL_PATH = _env_path("YOLO_MODEL_PATH", BASE_DIR / "models" / "best.pt")
OCR_MODEL_NAME = os.getenv("OCR_MODEL_NAME", "arabic_PP-OCRv5_mobile_rec")

# ---------------------------------------------------------------------------
# Inference defaults
# ---------------------------------------------------------------------------
DEFAULT_CONFIDENCE = _env_float("DEFAULT_CONFIDENCE", 0.25)
DEFAULT_IMAGE_SIZE = _env_int("DEFAULT_IMAGE_SIZE", 640)
DEFAULT_OCR_SCALE = _env_float("DEFAULT_OCR_SCALE", 2.0)
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 20)

# Class ids stored inside models/best.pt
CLASS_NAMES: dict[int, str] = {
    0: "address",
    1: "city",
    2: "id",
    3: "name1",
    4: "name2",
}

# Arabic labels shown in the UI. Adjust these if your model uses different
# field semantics.
FIELD_LABELS: dict[str, str] = {
    "name1": "الاسم الأول",
    "name2": "باقي الاسم",
    "address": "العنوان",
    "city": "المدينة / المحافظة",
    "id": "الرقم القومي",
}

# Preferred display order.
FIELD_ORDER: list[str] = ["name1", "name2", "address", "city", "id"]

SUPPORTED_EXTENSIONS: list[str] = ["jpg", "jpeg", "png", "webp", "bmp"]

# Streamlit only needs these values for the file uploader; keep the server
# limit in .streamlit/config.toml in sync with MAX_UPLOAD_MB.
