"""Streamlit GUI for the Egyptian ID Reader.

Run with:
    streamlit run app.py

There is intentionally no separate backend: Streamlit runs the YOLO and
PaddleOCR pipeline in the same process.
"""

from __future__ import annotations

import hashlib
import html
import importlib.util
import json
import time
from datetime import datetime

import streamlit as st

from src.config import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_OCR_SCALE,
    MAX_UPLOAD_MB,
    MODEL_PATH,
    OCR_MODEL_NAME,
    SUPPORTED_EXTENSIONS,
)
from src.models import model_status, reset_models
from src.pipeline import AnalysisResult, analyze, decode_image
from src.visualization import draw_detections, encode_png, to_rgb

st.set_page_config(
    page_title="Egyptian ID Reader",
    page_icon="🪪",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROTATION_OPTIONS: dict[str, str] = {
    "Auto-detect (recommended)": "auto",
    "No rotation": "none",
    "Rotate 90° clockwise": "clockwise",
    "Rotate 90° counter-clockwise": "counterclockwise",
}

IMAGE_SIZES = [320, 480, 640, 800, 960, 1280]

CSS = """
<style>
    .main .block-container { padding-top: 1.4rem; }
    .hero {
        background: linear-gradient(120deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
        border-radius: 18px;
        padding: 1.4rem 1.7rem;
        color: #f8fafc;
        margin-bottom: 1rem;
    }
    .hero h1 { margin: 0 0 .25rem 0; font-size: 2rem; }
    .hero p { margin: 0; opacity: .92; font-size: 1rem; }
    .rtl-text {
        direction: rtl;
        text-align: right;
        font-family: "Noto Naskh Arabic", "Segoe UI", Tahoma, sans-serif;
        font-size: 1.35rem;
        line-height: 1.9;
        padding: .35rem .1rem;
        word-break: break-word;
    }
    .step-card {
        border: 1px solid rgba(148, 163, 184, .35);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .step-card h4 { margin-top: 0; }
    footer { visibility: hidden; }
</style>
"""


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def package_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def rtl_block(text: str) -> str:
    return f'<div class="rtl-text">{html.escape(text)}</div>'


def rotation_display(analysis: AnalysisResult) -> str:
    if not analysis.rotation_applied:
        return "None"
    return {
        "clockwise": "90° clockwise",
        "counterclockwise": "90° counter-clockwise",
    }.get(analysis.rotation_applied, analysis.rotation_applied)


def render_sidebar() -> dict[str, object]:
    status = model_status()
    ocr_ready = package_available("paddleocr") and package_available("paddle")
    yolo_ready = package_available("ultralytics")

    with st.sidebar:
        st.markdown("## 🪪 Egyptian ID Reader")
        st.caption("YOLO field detection + PaddleOCR Arabic recognition")
        st.divider()

        st.subheader("Model status")
        if status["yolo_exists"]:
            st.success(
                f"`best.pt` found · {status['yolo_size_mb']:.1f} MB"
            )
        else:
            st.error(f"`best.pt` is missing at `{status['yolo_path']}`")

        st.caption(f"OCR model: `{status['ocr_model_name']}`")

        if not yolo_ready:
            st.error("`ultralytics` is not installed")
        if not ocr_ready:
            st.warning("PaddleOCR is not installed — OCR will be disabled")

        st.divider()
        st.subheader("Inference settings")

        confidence = st.slider(
            "Detection confidence",
            min_value=0.05,
            max_value=0.95,
            value=float(DEFAULT_CONFIDENCE),
            step=0.05,
            help="Lower values find more boxes but can add false positives.",
        )

        default_size = min(IMAGE_SIZES, key=lambda value: abs(value - DEFAULT_IMAGE_SIZE))
        image_size = st.select_slider(
            "YOLO image size",
            options=IMAGE_SIZES,
            value=default_size,
            help="Larger sizes can help with small or blurry text, but are slower.",
        )

        rotation_label = st.selectbox(
            "Card orientation",
            options=list(ROTATION_OPTIONS),
            index=0,
            help=(
                "Auto uses the id/name boxes to detect a 90° rotation. "
                "Choose a manual option if the card is sideways and auto fails."
            ),
        )

        use_ocr = st.toggle(
            "Run Arabic OCR",
            value=ocr_ready,
            disabled=not ocr_ready,
            help="Disable to only draw YOLO boxes without reading text.",
        )

        preprocess = st.toggle(
            "Enhance crops before OCR",
            value=True,
            disabled=not use_ocr,
            help="Grayscale, upscale and boost local contrast before recognition.",
        )

        ocr_scale = st.slider(
            "OCR upscale factor",
            min_value=1.0,
            max_value=3.0,
            value=float(DEFAULT_OCR_SCALE),
            step=0.5,
            disabled=not (use_ocr and preprocess),
        )

        use_clahe = st.toggle(
            "CLAHE contrast boost",
            value=True,
            disabled=not (use_ocr and preprocess),
            help="Improves low-contrast card photos. Turn off for clean scans.",
        )

        st.divider()
        if st.button("🔄 Reload models", width="stretch"):
            reset_models()
            for key in ("analysis", "analysis_signature", "analysis_elapsed"):
                st.session_state.pop(key, None)
            st.rerun()

        st.caption(
            "Models are loaded on the first analysis. The first OCR run also "
            "downloads the Arabic recognition model."
        )

    return {
        "confidence": confidence,
        "image_size": image_size,
        "rotation_mode": ROTATION_OPTIONS[rotation_label],
        "use_ocr": use_ocr,
        "preprocess": preprocess,
        "ocr_scale": ocr_scale,
        "use_clahe": use_clahe,
    }


def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
            <h1>🪪 Egyptian ID Reader</h1>
            <p>Detect the fields on an Egyptian national ID card and read the
            Arabic text with YOLO + PaddleOCR.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input():
    upload_tab, camera_tab = st.tabs(["📁 Upload an image", "📷 Use camera"])

    source = None
    with upload_tab:
        uploaded = st.file_uploader(
            "Choose an Egyptian ID card image",
            type=SUPPORTED_EXTENSIONS,
            label_visibility="collapsed",
        )
        if uploaded is not None:
            source = uploaded

    with camera_tab:
        camera = st.camera_input(
            "Take a photo of the card",
            label_visibility="collapsed",
        )
        if camera is not None:
            source = camera

    return source


def render_empty_state() -> None:
    st.markdown("### How it works")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="step-card">
                <h4>1 · Upload</h4>
                <p>Choose a JPG, PNG, WEBP or BMP photo of the card, or take a
                picture with your camera.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="step-card">
                <h4>2 · Detect</h4>
                <p>YOLO finds the name, address, city and national-ID fields.
                The card is rotated automatically when it is sideways.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="step-card">
                <h4>3 · Read</h4>
                <p>PaddleOCR recognizes the Arabic text in every crop. Review,
                download the JSON, or save the annotated image.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Upload a clear, well-lit photo that contains the whole card. "
        f"Maximum file size: {MAX_UPLOAD_MB} MB."
    )

    with st.expander("Tips for the best results"):
        st.markdown(
            """
            - Keep the card flat and avoid glare, shadows and motion blur.
            - Use the highest resolution your phone camera offers.
            - Leave a small margin around the card; do not crop the edges.
            - If a sideways card is not rotated automatically, choose
              **Rotate 90° clockwise** or **counter-clockwise** in the sidebar.
            - Lower the detection confidence if a field is missed; raise it if
              you see false boxes.
            """
        )


def render_fields(analysis: AnalysisResult) -> None:
    if not analysis.fields:
        st.info("No fields to display.")
        return

    for item in analysis.fields:
        with st.container(border=True):
            label_col, text_col, confidence_col = st.columns([1.2, 3.0, 1.3])

            with label_col:
                st.markdown(f"**{item.label}**")
                st.caption(item.field)

            with text_col:
                if item.ocr_text.strip():
                    st.markdown(rtl_block(item.ocr_text), unsafe_allow_html=True)
                else:
                    st.caption("No text recognized for this field.")

            with confidence_col:
                st.progress(
                    min(max(item.detection_confidence, 0.0), 1.0),
                    text=f"Detection {item.detection_confidence:.0%}",
                )
                if item.ocr_text.strip():
                    st.caption(f"OCR confidence: {item.ocr_confidence:.0%}")
                else:
                    st.caption("OCR: —")

    with st.expander("Detailed table"):
        rows = [
            {
                "Field": item.field,
                "Arabic label": item.label,
                "Recognized text": item.ocr_text or "—",
                "OCR confidence": f"{item.ocr_confidence:.0%}"
                if item.ocr_text
                else "—",
                "Detection confidence": f"{item.detection_confidence:.0%}",
                "Bounding box": f"{item.bbox[0]}, {item.bbox[1]}, "
                f"{item.bbox[2]}, {item.bbox[3]}",
            }
            for item in analysis.fields
        ]
        st.dataframe(rows, hide_index=True, width="stretch")


def render_crops(analysis: AnalysisResult) -> None:
    if not analysis.fields:
        st.info("No crops to display.")
        return

    for item in analysis.fields:
        title = (
            f"{item.label} · {item.field} · "
            f"detection {item.detection_confidence:.0%}"
        )
        with st.expander(title):
            crop_col, info_col = st.columns([1, 2])

            with crop_col:
                if item.crop is not None and item.crop.size:
                    st.image(
                        to_rgb(item.crop),
                        caption="Field crop",
                        width="stretch",
                    )
                else:
                    st.caption("Empty crop.")

            with info_col:
                if item.ocr_text.strip():
                    st.markdown(rtl_block(item.ocr_text), unsafe_allow_html=True)
                else:
                    st.caption("No text recognized for this crop.")

                st.write(f"**OCR confidence:** {item.ocr_confidence:.2%}")
                st.write(
                    f"**Detection confidence:** "
                    f"{item.detection_confidence:.2%}"
                )
                st.write(f"**Bounding box:** `{item.bbox}`")


def render_json(analysis: AnalysisResult, annotated) -> None:
    payload = analysis.to_dict()
    payload["processing"] = {
        "rotation": rotation_display(analysis),
        "rotation_reason": analysis.rotation_reason,
        "elapsed_seconds": round(
            float(st.session_state.get("analysis_elapsed", 0.0)), 2
        ),
    }

    st.json(payload)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_bytes = json.dumps(
        payload, ensure_ascii=False, indent=2
    ).encode("utf-8")
    png_bytes = encode_png(annotated)

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            "⬇️ Download JSON",
            data=json_bytes,
            file_name=f"egyptian_id_{stamp}.json",
            mime="application/json",
            width="stretch",
        )
    with download_col2:
        st.download_button(
            "⬇️ Download annotated image",
            data=png_bytes,
            file_name=f"egyptian_id_{stamp}.png",
            mime="image/png",
            width="stretch",
        )


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    render_header()
    settings = render_sidebar()

    if not package_available("ultralytics"):
        st.error(
            "The `ultralytics` package is not installed. Install the project "
            "requirements and restart the app."
        )
        st.code("pip install -r requirements.txt")
        st.stop()

    if not MODEL_PATH.exists():
        st.error(
            f"YOLO weights were not found at `{MODEL_PATH}`. Put `best.pt` in "
            "the `models/` directory or set the `YOLO_MODEL_PATH` environment "
            "variable."
        )
        st.stop()

    source = render_input()
    if source is None:
        render_empty_state()
        return

    data = source.getvalue()
    try:
        image = decode_image(data)
    except Exception as exc:  # noqa: BLE001 - invalid upload should not crash
        st.error(f"Could not read the image: {exc}")
        return

    signature = (
        hashlib.sha256(data).hexdigest(),
        round(float(settings["confidence"]), 3),
        int(settings["image_size"]),
        settings["rotation_mode"],
        bool(settings["use_ocr"]),
        bool(settings["preprocess"]),
        round(float(settings["ocr_scale"]), 2),
        bool(settings["use_clahe"]),
    )

    if (
        st.session_state.get("analysis_signature") != signature
        or "analysis" not in st.session_state
    ):
        started = time.perf_counter()
        with st.spinner("Loading models and analyzing the card…"):
            try:
                result = analyze(
                    image,
                    conf=float(settings["confidence"]),
                    imgsz=int(settings["image_size"]),
                    rotation_mode=str(settings["rotation_mode"]),
                    use_ocr=bool(settings["use_ocr"]),
                    preprocess=bool(settings["preprocess"]),
                    ocr_scale=float(settings["ocr_scale"]),
                    use_clahe=bool(settings["use_clahe"]),
                )
            except FileNotFoundError as exc:
                st.error(str(exc))
                st.stop()
            except RuntimeError as exc:
                st.error(str(exc))
                st.stop()
            except Exception as exc:  # noqa: BLE001 - show details in the UI
                st.error(f"Analysis failed: {exc}")
                with st.expander("Technical details"):
                    st.exception(exc)
                st.stop()

        st.session_state["analysis"] = result
        st.session_state["analysis_signature"] = signature
        st.session_state["analysis_elapsed"] = time.perf_counter() - started

    analysis: AnalysisResult = st.session_state["analysis"]
    elapsed = float(st.session_state.get("analysis_elapsed", 0.0))
    annotated = draw_detections(analysis.processed, analysis.fields)

    if analysis.ocr_error:
        st.warning(f"OCR was not fully available: {analysis.ocr_error}")

    if not analysis.fields:
        st.warning(
            "No fields were detected. Try lowering the detection confidence, "
            "increasing the YOLO image size, or selecting the correct card "
            "orientation in the sidebar."
        )
    elif (
        analysis.ocr_requested
        and analysis.recognized_count == 0
        and not analysis.ocr_error
    ):
        st.info(
            "Fields were detected but no text was recognized. Try increasing "
            "the OCR upscale factor or turning crop enhancement on."
        )

    st.subheader("Detection preview")
    preview_col1, preview_col2 = st.columns(2, gap="medium")

    with preview_col1:
        st.image(
            to_rgb(analysis.original),
            caption=(
                f"Original · {analysis.original.shape[1]}×"
                f"{analysis.original.shape[0]} px"
            ),
            width="stretch",
        )

    with preview_col2:
        caption = "Detected fields"
        if analysis.rotation_applied:
            caption += f" · rotated {rotation_display(analysis)}"
        st.image(
            to_rgb(annotated),
            caption=caption,
            width="stretch",
        )

    if analysis.rotation_applied:
        st.caption(
            f"Rotation applied: **{rotation_display(analysis)}** — "
            f"{analysis.rotation_reason}."
        )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Fields detected", len(analysis.fields))
    metric2.metric(
        "Text recognized",
        f"{analysis.recognized_count}/{len(analysis.fields)}",
    )
    metric3.metric(
        "Avg. detection",
        f"{analysis.average_detection_confidence:.0%}",
    )
    metric4.metric(
        "Processing time",
        f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed / 60:.1f} min",
    )

    fields_tab, crops_tab, json_tab = st.tabs(
        ["📋 Extracted fields", "🔍 Crops & OCR", "🧾 JSON & downloads"]
    )

    with fields_tab:
        render_fields(analysis)

    with crops_tab:
        render_crops(analysis)

    with json_tab:
        render_json(analysis, annotated)

    st.divider()
    st.caption(
        "Images are processed in memory by this Streamlit process. "
        "Nothing is sent to a third-party API. "
        f"YOLO weights: `{MODEL_PATH.name}` · OCR: `{OCR_MODEL_NAME}`"
    )


if __name__ == "__main__":
    main()
