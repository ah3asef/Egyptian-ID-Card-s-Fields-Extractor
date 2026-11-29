"""Detection + Arabic OCR pipeline for Egyptian ID cards.

The logic is a cleaned-up, production-friendly version of the notebook:

1. Run YOLO to find the five card fields.
2. Detect a 90-degree card rotation from the ``id`` / name boxes.
3. Rotate the image and all boxes together.
4. Crop every field, enhance it and run PaddleOCR text recognition.
"""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from .config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_OCR_SCALE,
    FIELD_LABELS,
    FIELD_ORDER,
)
from .models import INFERENCE_LOCK, load_ocr, load_yolo

logger = logging.getLogger(__name__)

RotationMode = str  # "auto" | "none" | "clockwise" | "counterclockwise"


@dataclass
class Detection:
    """A raw YOLO box before OCR is attached."""

    field: str
    confidence: float
    bbox: tuple[int, int, int, int]


@dataclass
class FieldResult:
    """A detected field plus its OCR output and crop."""

    field: str
    detection_confidence: float
    bbox: tuple[int, int, int, int]
    ocr_text: str = ""
    ocr_confidence: float = 0.0
    crop: np.ndarray | None = field(default=None, repr=False)

    @property
    def label(self) -> str:
        return FIELD_LABELS.get(self.field, self.field)


@dataclass
class AnalysisResult:
    """Everything the UI needs after one image has been analyzed."""

    original: np.ndarray
    processed: np.ndarray
    fields: list[FieldResult]
    rotation_applied: str | None
    rotation_reason: str
    ocr_requested: bool
    ocr_error: str | None = None

    @property
    def width(self) -> int:
        return int(self.processed.shape[1])

    @property
    def height(self) -> int:
        return int(self.processed.shape[0])

    @property
    def recognized_count(self) -> int:
        return sum(1 for item in self.fields if item.ocr_text.strip())

    @property
    def average_detection_confidence(self) -> float:
        if not self.fields:
            return 0.0
        return sum(item.detection_confidence for item in self.fields) / len(self.fields)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (crops are intentionally excluded)."""
        return {
            "rotation_applied": self.rotation_applied,
            "rotation_reason": self.rotation_reason,
            "image": {"width": self.width, "height": self.height},
            "ocr": {
                "requested": self.ocr_requested,
                "error": self.ocr_error,
                "recognized_fields": self.recognized_count,
            },
            "fields": [
                {
                    "field": item.field,
                    "label": item.label,
                    "text": item.ocr_text,
                    "ocr_confidence": round(float(item.ocr_confidence), 4),
                    "detection_confidence": round(
                        float(item.detection_confidence), 4
                    ),
                    "bbox": [int(value) for value in item.bbox],
                }
                for item in self.fields
            ],
        }


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR OpenCV image.

    PIL is used first so EXIF orientation from phone photos is respected.
    """
    if not data:
        raise ValueError("The uploaded file is empty.")

    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(data)) as pil_image:
            pil_image = ImageOps.exif_transpose(pil_image)
            if pil_image.mode != "RGB":
                pil_image = pil_image.convert("RGB")
            rgb = np.array(pil_image)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001 - fall back to OpenCV for odd formats
        buffer = np.frombuffer(data, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(
                "Could not decode the image. Use a JPG, PNG, WEBP or BMP file."
            )
        return image


def preprocess_crop(
    crop: np.ndarray,
    scale: float = DEFAULT_OCR_SCALE,
    use_clahe: bool = True,
) -> np.ndarray:
    """Grayscale, upscale and locally boost contrast before OCR."""
    if crop is None or crop.size == 0:
        return crop

    if crop.ndim == 2:
        gray = crop
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    if scale and scale != 1:
        gray = cv2.resize(
            gray,
            None,
            fx=float(scale),
            fy=float(scale),
            interpolation=cv2.INTER_CUBIC,
        )

    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    # PaddleOCR expects a 3-channel image.
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def rotate_image_and_boxes(
    image: np.ndarray,
    detections: Sequence[Detection],
    direction: str | None,
) -> tuple[np.ndarray, list[Detection]]:
    """Rotate an image by 90 degrees and transform every bounding box."""
    if direction in (None, "", "none"):
        return image, list(detections)

    height, width = image.shape[:2]

    if direction == "counterclockwise":
        rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        transformed = [
            replace(
                item,
                bbox=(
                    int(item.bbox[1]),
                    int(width - item.bbox[2]),
                    int(item.bbox[3]),
                    int(width - item.bbox[0]),
                ),
            )
            for item in detections
        ]
        return rotated, transformed

    if direction == "clockwise":
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        transformed = [
            replace(
                item,
                bbox=(
                    int(height - item.bbox[3]),
                    int(item.bbox[0]),
                    int(height - item.bbox[1]),
                    int(item.bbox[2]),
                ),
            )
            for item in detections
        ]
        return rotated, transformed

    raise ValueError(f"Unknown rotation direction: {direction!r}")


def choose_rotation(detections: Sequence[Detection]) -> tuple[str | None, str]:
    """Infer whether the card is rotated 90 degrees.

    The notebook's rule is kept: if the ``id`` box is taller than it is wide,
    compare the horizontal center of ``name1`` with the center of ``id``.
    ``name2`` / ``address`` / ``city`` are used as fallbacks when ``name1`` was
    not detected.
    """
    id_detection = _first_detection(detections, "id")
    if id_detection is None:
        return None, "id field was not detected"

    x1, y1, x2, y2 = id_detection.bbox
    if (y2 - y1) <= (x2 - x1):
        return None, "id field is horizontal; card is already upright"

    id_center_x = (x1 + x2) / 2

    for reference in ("name1", "name2", "address", "city"):
        reference_detection = _first_detection(detections, reference)
        if reference_detection is None:
            continue

        rx1, _, rx2, _ = reference_detection.bbox
        reference_center_x = (rx1 + rx2) / 2

        if reference_center_x > id_center_x:
            return (
                "counterclockwise",
                f"id is vertical and {reference} lies to its right",
            )
        if reference_center_x < id_center_x:
            return (
                "clockwise",
                f"id is vertical and {reference} lies to its left",
            )

    return None, "id is vertical but no reference field was found"


# ---------------------------------------------------------------------------
# Model inference
# ---------------------------------------------------------------------------
def _resolve_class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def _clip_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width, int(x1)))
    y1 = max(0, min(height, int(y1)))
    x2 = max(0, min(width, int(x2)))
    y2 = max(0, min(height, int(y2)))
    return x1, y1, x2, y2


def detect_fields(
    image: np.ndarray,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMAGE_SIZE,
) -> list[Detection]:
    """Run YOLO and return cleaned detections."""
    model = load_yolo()
    height, width = image.shape[:2]

    with INFERENCE_LOCK:
        results = model.predict(
            source=image,
            conf=float(conf),
            imgsz=int(imgsz),
            verbose=False,
        )

    if not results:
        return []

    result = results[0]
    names = getattr(result, "names", None) or getattr(model, "names", {})
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    detections: list[Detection] = []
    for box in boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        raw_bbox = tuple(round(value) for value in box.xyxy[0].tolist())
        bbox = _clip_bbox(raw_bbox, width, height)

        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue

        detections.append(
            Detection(
                field=_resolve_class_name(names, class_id),
                confidence=confidence,
                bbox=bbox,
            )
        )

    logger.info("YOLO detected %d field(s)", len(detections))
    return detections


def _json_payload(result: Any) -> Any:
    if isinstance(result, (dict, list)):
        return result

    try:
        data = getattr(result, "json", None)
    except Exception:  # noqa: BLE001 - malformed third-party result
        return None

    if callable(data):
        try:
            data = data()
        except Exception:  # noqa: BLE001 - malformed third-party result
            data = None
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            data = None
    return data


def parse_ocr_output(output: Iterable[Any] | Any) -> tuple[str, float]:
    """Parse PaddleOCR ``TextRecognition`` output across 3.x variants."""
    if output is None:
        return "", 0.0

    if isinstance(output, (str, dict)) or hasattr(output, "json"):
        output = [output]

    candidates: list[tuple[str, float]] = []

    for result in output:
        payload = _json_payload(result)

        records: list[dict[str, Any]] = []
        if isinstance(payload, dict):
            inner = payload.get("res", payload)
            if isinstance(inner, dict):
                records.append(inner)
            elif isinstance(inner, list):
                records.extend(item for item in inner if isinstance(item, dict))
        elif isinstance(payload, list):
            records.extend(item for item in payload if isinstance(item, dict))

        if not records:
            text = getattr(result, "rec_text", None)
            score = getattr(result, "rec_score", 0.0)
            if text:
                records.append({"rec_text": text, "rec_score": score})

        for record in records:
            text = record.get("rec_text") or record.get("text") or ""
            score = record.get("rec_score", record.get("score", 0.0))
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 0.0
            if str(text).strip():
                candidates.append((str(text).strip(), score))

    if not candidates:
        return "", 0.0

    # A single crop normally produces one line; keep the most confident one.
    return max(candidates, key=lambda item: item[1])


def recognize_crop(
    crop: np.ndarray,
    preprocess: bool = True,
    scale: float = DEFAULT_OCR_SCALE,
    use_clahe: bool = True,
) -> tuple[str, float]:
    """Run Arabic text recognition on one field crop."""
    if crop is None or crop.size == 0:
        return "", 0.0

    ocr_model = load_ocr()
    prepared = (
        preprocess_crop(crop, scale=scale, use_clahe=use_clahe)
        if preprocess
        else crop
    )

    with INFERENCE_LOCK:
        output = ocr_model.predict(input=prepared, batch_size=1)

    return parse_ocr_output(output)


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------
def analyze(
    image: np.ndarray,
    *,
    conf: float = DEFAULT_CONFIDENCE,
    imgsz: int = DEFAULT_IMAGE_SIZE,
    rotation_mode: RotationMode = "auto",
    use_ocr: bool = True,
    preprocess: bool = True,
    ocr_scale: float = DEFAULT_OCR_SCALE,
    use_clahe: bool = True,
) -> AnalysisResult:
    """Detect fields, correct orientation and OCR every field."""
    if image is None or image.size == 0:
        raise ValueError("The image is empty.")

    if rotation_mode not in {"auto", "none", "clockwise", "counterclockwise"}:
        raise ValueError(f"Unsupported rotation mode: {rotation_mode!r}")

    original = image.copy()
    detections = detect_fields(original, conf=conf, imgsz=imgsz)

    rotation_applied: str | None = None
    rotation_reason = "rotation disabled"

    if rotation_mode == "auto":
        rotation_applied, rotation_reason = choose_rotation(detections)
    elif rotation_mode != "none":
        rotation_applied = rotation_mode
        rotation_reason = "manually selected"

    processed, detections = rotate_image_and_boxes(
        original, detections, rotation_applied
    )

    # Load OCR once so a model/download failure degrades to detection-only
    # instead of crashing the whole request.
    ocr_requested = bool(use_ocr)
    ocr_error: str | None = None
    ocr_active = ocr_requested

    if ocr_active:
        try:
            load_ocr()
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            ocr_active = False
            ocr_error = _short_error(exc)

    height, width = processed.shape[:2]
    fields: list[FieldResult] = []

    for detection in detections:
        bbox = _clip_bbox(detection.bbox, width, height)
        x1, y1, x2, y2 = bbox

        crop: np.ndarray | None = None
        if x2 > x1 and y2 > y1:
            crop = processed[y1:y2, x1:x2].copy()

        text = ""
        score = 0.0

        if ocr_active and crop is not None:
            try:
                text, score = recognize_crop(
                    crop,
                    preprocess=preprocess,
                    scale=ocr_scale,
                    use_clahe=use_clahe,
                )
            except Exception as exc:  # noqa: BLE001 - one bad crop is fine
                ocr_error = ocr_error or _short_error(exc)
                # A predictor failure is normally systemic; avoid repeating it
                # for every remaining field.
                ocr_active = False

        fields.append(
            FieldResult(
                field=detection.field,
                detection_confidence=detection.confidence,
                bbox=bbox,
                ocr_text=text,
                ocr_confidence=score,
                crop=crop,
            )
        )

    fields.sort(key=_field_sort_key)

    return AnalysisResult(
        original=original,
        processed=processed,
        fields=fields,
        rotation_applied=rotation_applied,
        rotation_reason=rotation_reason,
        ocr_requested=ocr_requested,
        ocr_error=ocr_error,
    )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _first_detection(
    detections: Sequence[Detection], field_name: str
) -> Detection | None:
    return next((item for item in detections if item.field == field_name), None)


def _field_sort_key(item: FieldResult) -> tuple[int, int, int]:
    try:
        order = FIELD_ORDER.index(item.field)
    except ValueError:
        order = len(FIELD_ORDER)
    return order, item.bbox[1], item.bbox[0]


def _short_error(exc: Exception, limit: int = 500) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    return message[:limit] + ("…" if len(message) > limit else "")
