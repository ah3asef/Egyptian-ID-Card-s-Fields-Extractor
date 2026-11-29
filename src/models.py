"""Lazy model loading and process-wide inference locks.

Both models are expensive to load, so they are created once and reused for
every Streamlit rerun. The locks keep Ultralytics/PaddleOCR calls serialized
when multiple browser sessions hit the same process.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from .config import MODEL_PATH, OCR_MODEL_NAME

logger = logging.getLogger(__name__)

_yolo_model: Any | None = None
_ocr_model: Any | None = None

_yolo_lock = threading.Lock()
_ocr_lock = threading.Lock()

# Ultralytics and PaddleOCR predictors are not guaranteed to be thread-safe.
INFERENCE_LOCK = threading.RLock()


def load_yolo(model_path: Path | str = MODEL_PATH) -> Any:
    """Load (once) and return the Ultralytics YOLO model."""
    global _yolo_model

    if _yolo_model is not None:
        return _yolo_model

    with _yolo_lock:
        if _yolo_model is not None:
            return _yolo_model

        path = Path(model_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"YOLO weights not found at '{path}'. Place best.pt in the "
                "models/ directory or set YOLO_MODEL_PATH."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "Ultralytics is not installed. Run: pip install ultralytics"
            ) from exc

        logger.info("Loading YOLO model from %s", path)
        _yolo_model = YOLO(str(path))
        return _yolo_model


def load_ocr(model_name: str = OCR_MODEL_NAME) -> Any:
    """Load (once) and return the PaddleOCR text-recognition model."""
    global _ocr_model

    if _ocr_model is not None:
        return _ocr_model

    with _ocr_lock:
        if _ocr_model is not None:
            return _ocr_model

        try:
            from paddleocr import TextRecognition
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "PaddleOCR is not installed. Run: "
                "pip install paddlepaddle paddleocr"
            ) from exc

        logger.info("Loading PaddleOCR model %s", model_name)
        try:
            _ocr_model = TextRecognition(model_name=model_name)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load PaddleOCR model '{model_name}'. Check your "
                "internet connection (the model is downloaded on first use) "
                "and the PaddleOCR version. You can override the model with "
                "the OCR_MODEL_NAME environment variable. "
                f"Original error: {exc}"
            ) from exc

        return _ocr_model


def reset_models() -> None:
    """Forget loaded models so the next request reloads them from disk."""
    global _yolo_model, _ocr_model
    _yolo_model = None
    _ocr_model = None


def model_status() -> dict[str, Any]:
    """Small, UI-friendly snapshot of the current model state."""
    path = Path(MODEL_PATH)
    size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0.0
    return {
        "yolo_path": str(path),
        "yolo_exists": path.exists(),
        "yolo_size_mb": round(size_mb, 1),
        "yolo_loaded": _yolo_model is not None,
        "ocr_model_name": OCR_MODEL_NAME,
        "ocr_loaded": _ocr_model is not None,
    }
