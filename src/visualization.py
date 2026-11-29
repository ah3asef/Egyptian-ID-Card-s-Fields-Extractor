"""Drawing and encoding helpers for the Streamlit UI."""

from __future__ import annotations

import cv2
import numpy as np

from .pipeline import FieldResult

# BGR colors, one per class.
FIELD_COLORS: dict[str, tuple[int, int, int]] = {
    "name1": (46, 204, 113),    # green
    "name2": (52, 152, 219),    # blue
    "address": (155, 89, 182),  # purple
    "city": (241, 196, 15),     # yellow
    "id": (231, 76, 60),        # red
}
DEFAULT_COLOR = (0, 200, 255)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB for Streamlit."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def draw_detections(
    image: np.ndarray,
    fields: list[FieldResult],
    thickness: int = 2,
) -> np.ndarray:
    """Draw labeled boxes on a copy of the image."""
    canvas = image.copy()
    _, width = canvas.shape[:2]

    for item in fields:
        color = FIELD_COLORS.get(item.field, DEFAULT_COLOR)
        x1, y1, x2, y2 = item.bbox

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{item.field} {item.detection_confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.8, width / 1800))
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, 1
        )

        # Prefer a label above the box; move it inside if there is no room.
        label_top = y1 - text_height - baseline - 6
        if label_top < 0:
            label_top = y1 + 2
        label_left = min(max(0, x1), max(0, width - text_width - 8))
        label_bottom = label_top + text_height + baseline + 6

        cv2.rectangle(
            canvas,
            (label_left, label_top),
            (label_left + text_width + 8, label_bottom),
            color,
            -1,
        )

        brightness = sum(color)
        text_color = (0, 0, 0) if brightness > 420 else (255, 255, 255)
        cv2.putText(
            canvas,
            label,
            (label_left + 4, label_bottom - baseline - 3),
            font,
            font_scale,
            text_color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def encode_png(image: np.ndarray) -> bytes:
    """Encode an OpenCV image as PNG bytes for download."""
    success, buffer = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Could not encode the image as PNG.")
    return buffer.tobytes()
