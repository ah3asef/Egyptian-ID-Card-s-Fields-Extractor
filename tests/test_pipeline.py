"""Unit tests for the pure pipeline helpers.

Run with:
    pytest -q
"""

from __future__ import annotations

import io
import json
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from src import pipeline
from src.pipeline import (
    Detection,
    analyze,
    choose_rotation,
    decode_image,
    parse_ocr_output,
    preprocess_crop,
    rotate_image_and_boxes,
)


def make_image(height: int = 100, width: int = 200) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_decode_image_respects_png_bytes() -> None:
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    rgb[:, :, 1] = 255
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")

    decoded = decode_image(buffer.getvalue())

    assert decoded.shape == (20, 30, 3)
    # RGB green becomes BGR with the green channel in the middle.
    assert int(decoded[0, 0, 1]) == 255


def test_preprocess_crop_returns_three_channel_image() -> None:
    crop = np.full((10, 20, 3), 127, dtype=np.uint8)

    result = preprocess_crop(crop, scale=2, use_clahe=True)

    assert result.shape == (20, 40, 3)
    assert result.dtype == np.uint8


def test_rotate_counterclockwise_transforms_boxes() -> None:
    image = make_image(100, 200)
    detections = [Detection("id", 0.9, (10, 20, 30, 50))]

    rotated, transformed = rotate_image_and_boxes(
        image, detections, "counterclockwise"
    )

    assert rotated.shape == (200, 100, 3)
    assert transformed[0].bbox == (20, 170, 50, 190)


def test_rotate_clockwise_transforms_boxes() -> None:
    image = make_image(100, 200)
    detections = [Detection("id", 0.9, (10, 20, 30, 50))]

    rotated, transformed = rotate_image_and_boxes(image, detections, "clockwise")

    assert rotated.shape == (200, 100, 3)
    assert transformed[0].bbox == (50, 10, 80, 30)


def test_choose_rotation_uses_name_position() -> None:
    vertical_id = Detection("id", 0.9, (100, 10, 120, 80))

    direction, _ = choose_rotation(
        [vertical_id, Detection("name1", 0.9, (150, 10, 190, 30))]
    )
    assert direction == "counterclockwise"

    direction, _ = choose_rotation(
        [vertical_id, Detection("name1", 0.9, (10, 10, 50, 30))]
    )
    assert direction == "clockwise"


def test_choose_rotation_ignores_horizontal_id() -> None:
    direction, reason = choose_rotation(
        [Detection("id", 0.9, (10, 10, 80, 30))]
    )
    assert direction is None
    assert "horizontal" in reason


class _FakeBox:
    def __init__(self, class_id: int, confidence: float, bbox: list[int]) -> None:
        self.cls = [class_id]
        self.conf = [confidence]
        self.xyxy = [np.array(bbox, dtype=float)]


class _FakeResult:
    names: ClassVar[dict[int, str]] = {
        0: "address",
        1: "city",
        2: "id",
        3: "name1",
        4: "name2",
    }

    def __init__(self, boxes: list[_FakeBox]) -> None:
        self.boxes = boxes


class _FakeYolo:
    def __init__(self, result: _FakeResult) -> None:
        self.result = result
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        return [self.result]


class _FakeOcrResult:
    def __init__(self, text: str, score: float) -> None:
        self.json = {"res": {"rec_text": text, "rec_score": score}}



class _FakeOcr:
    def predict(self, **kwargs):
        return [_FakeOcrResult("محمد أحمد", 0.91)]


def test_analyze_end_to_end_with_fake_models(monkeypatch: pytest.MonkeyPatch) -> None:
    # id is vertical and name1 is to its right -> counter-clockwise rotation.
    result = _FakeResult(
        [
            _FakeBox(2, 0.95, [100, 10, 120, 80]),
            _FakeBox(3, 0.88, [150, 10, 190, 30]),
            _FakeBox(0, 0.80, [10, 60, 90, 80]),
        ]
    )
    fake_yolo = _FakeYolo(result)

    monkeypatch.setattr(pipeline, "load_yolo", lambda: fake_yolo)
    monkeypatch.setattr(pipeline, "load_ocr", lambda: _FakeOcr())

    analysis = analyze(make_image(100, 200), use_ocr=True, rotation_mode="auto")

    assert analysis.rotation_applied == "counterclockwise"
    assert len(analysis.fields) == 3
    assert analysis.recognized_count == 3
    assert analysis.fields[0].field == "name1"
    assert analysis.fields[0].ocr_text == "محمد أحمد"
    assert analysis.fields[0].crop is not None
    assert fake_yolo.calls == 1

    payload = analysis.to_dict()
    assert payload["fields"][0]["label"] == "الاسم الأول"
    json.dumps(payload, ensure_ascii=False)  # must be serializable


def test_parse_ocr_output_variants() -> None:
    class JsonProperty:
        json: ClassVar[dict] = {"res": {"rec_text": "نص", "rec_score": 0.8}}

    class JsonString:
        json = json.dumps({"res": [{"rec_text": "آخر", "rec_score": 0.7}]})

    class Attributes:
        rec_text = "سمة"
        rec_score = 0.6

    assert parse_ocr_output([JsonProperty()]) == ("نص", 0.8)
    assert parse_ocr_output(JsonProperty()) == ("نص", 0.8)
    assert parse_ocr_output([JsonString()]) == ("آخر", 0.7)
    assert parse_ocr_output([Attributes()]) == ("سمة", 0.6)
    assert parse_ocr_output({"res": {"rec_text": "مباشر", "rec_score": 0.5}}) == (
        "مباشر",
        0.5,
    )
    assert parse_ocr_output([]) == ("", 0.0)


def test_analyze_can_skip_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _FakeResult([_FakeBox(3, 0.9, [10, 10, 90, 40])])
    monkeypatch.setattr(pipeline, "load_yolo", lambda: _FakeYolo(result))

    analysis = analyze(make_image(), use_ocr=False)

    assert analysis.ocr_requested is False
    assert analysis.fields[0].ocr_text == ""
    assert analysis.fields[0].crop is not None


def test_invalid_rotation_mode_raises() -> None:
    with pytest.raises(ValueError):
        analyze(make_image(), rotation_mode="sideways")
