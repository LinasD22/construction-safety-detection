"""Streamlit UI for the construction safety detection API."""

from __future__ import annotations

import io
import os
from hashlib import sha256
from typing import Any

import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

API_URL = os.getenv("API_URL", "http://localhost:8000")
DETECT_ENDPOINT = f"{API_URL.rstrip('/')}/detect"
HEALTH_ENDPOINT = f"{API_URL.rstrip('/')}/health"

# Stable colour palette per class label (deterministic via hash).
PALETTE = [
    "#22D3EE", "#F472B6", "#FBBF24", "#34D399",
    "#A78BFA", "#F87171", "#60A5FA", "#FB923C",
]


def color_for(label: str) -> str:
    return PALETTE[hash(label) % len(PALETTE)]


def draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    show_labels: bool,
) -> Image.Image:
    """Return a copy of `image` with bounding boxes + labels drawn on it."""
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=max(14, canvas.width // 60))
    except OSError:
        font = ImageFont.load_default()

    stroke = max(2, canvas.width // 400)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = det["confidence"]
        color = color_for(label)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

        if show_labels:
            caption = f"{label}  {conf:.0%}"
            bbox = draw.textbbox((0, 0), caption, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad = 6
            bg = [x1, max(0, y1 - th - 2 * pad), x1 + tw + 2 * pad, y1]
            draw.rectangle(bg, fill=color)
            draw.text((x1 + pad, bg[1] + pad - 2), caption, fill="#0B1220", font=font)

    return canvas


def call_detect(file_bytes: bytes, filename: str, content_type: str) -> dict[str, Any]:
    response = requests.post(
        DETECT_ENDPOINT,
        files={"file": (filename, file_bytes, content_type)},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def check_health() -> tuple[bool, str]:
    try:
        r = requests.get(HEALTH_ENDPOINT, timeout=3)
        if r.ok and r.json().get("status") == "ok":
            return True, "online"
        return False, f"unhealthy ({r.status_code})"
    except requests.RequestException as exc:
        return False, f"offline ({exc.__class__.__name__})"


# ---------------------------------------------------------------------------
# Page setup & styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Construction Safety Detection",
    page_icon="CSD",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 15% 10%, rgba(34,211,238,0.12), transparent 40%),
            radial-gradient(circle at 85% 90%, rgba(244,114,182,0.10), transparent 45%),
            linear-gradient(180deg, #0B1220 0%, #0F172A 100%);
        color: #E2E8F0;
    }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }

    .hero {
        padding: 1.6rem 2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(34,211,238,0.18), rgba(168,85,247,0.18));
        border: 1px solid rgba(148,163,184,0.18);
        box-shadow: 0 10px 40px -10px rgba(0,0,0,0.5);
        margin-bottom: 1.5rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.1rem;
        background: linear-gradient(90deg, #22D3EE, #A78BFA, #F472B6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p { margin: 0.4rem 0 0; color: #94A3B8; font-size: 1rem; }

    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.8rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(148,163,184,0.25);
        background: rgba(15,23,42,0.55);
    }
    .pill .dot { width: 8px; height: 8px; border-radius: 50%; }
    .pill.ok .dot { background: #34D399; box-shadow: 0 0 12px #34D399; }
    .pill.bad .dot { background: #F87171; box-shadow: 0 0 12px #F87171; }

    .metric-card {
        background: rgba(15,23,42,0.65);
        border: 1px solid rgba(148,163,184,0.18);
        border-radius: 14px;
        padding: 1rem 1.2rem;
    }
    .metric-card .label { color: #94A3B8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }
    .metric-card .value { color: #F8FAFC; font-size: 1.6rem; font-weight: 700; margin-top: 0.2rem; }

    .det-row {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0.55rem 0.9rem; margin-bottom: 0.4rem;
        background: rgba(15,23,42,0.55);
        border: 1px solid rgba(148,163,184,0.15);
        border-left-width: 4px;
        border-radius: 10px;
    }
    .det-row .left { display: flex; align-items: center; gap: 0.6rem; }
    .det-row .label { font-weight: 600; color: #F8FAFC; text-transform: capitalize; }
    .det-row .conf { color: #94A3B8; font-variant-numeric: tabular-nums; }

    section[data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed rgba(34,211,238,0.45) !important;
        background: rgba(15,23,42,0.55) !important;
        border-radius: 14px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Settings")
    api_url_input = st.text_input("API base URL", value=API_URL, help="FastAPI backend URL.")
    if api_url_input and api_url_input != API_URL:
        DETECT_ENDPOINT = f"{api_url_input.rstrip('/')}/detect"
        HEALTH_ENDPOINT = f"{api_url_input.rstrip('/')}/health"

    min_conf = st.slider("Min confidence", 0.0, 1.0, 0.25, 0.05)
    show_labels = st.toggle("Show labels", value=True)
    image_width = st.slider("Image display width", 360, 900, 620, 20)

    st.markdown("---")
    online, status_text = check_health()
    pill_class = "ok" if online else "bad"
    st.markdown(
        f'<div class="pill {pill_class}"><span class="dot"></span>API {status_text}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption(
        "FastAPI serves the trained YOLO checkpoint; this Streamlit app calls the REST API."
    )

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <h1>Construction Safety Detection</h1>
        <p>Upload a site photo and detect PPE compliance in real time.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Upload area
# ---------------------------------------------------------------------------

uploaded = st.file_uploader(
    "Drop an image here, or click to browse",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    label_visibility="collapsed",
)

if uploaded is None:
    st.info("Upload a JPG, PNG, WEBP or BMP image to run detection.")
    st.stop()

file_bytes = uploaded.getvalue()
upload_id = sha256(file_bytes).hexdigest()
if st.session_state.get("upload_id") != upload_id:
    st.session_state.upload_id = upload_id
    st.session_state.detection_result = None

try:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read image: {exc}")
    st.stop()

preview_width = min(image_width, image.width)
button_label = "Run detection" if st.session_state.detection_result is None else "Run detection again"
run = st.button(button_label, type="primary", use_container_width=True)

if not run and st.session_state.detection_result is None:
    st.image(image, caption=uploaded.name, width=preview_width)
    st.stop()

# ---------------------------------------------------------------------------
# Inference + results
# ---------------------------------------------------------------------------

if run:
    with st.spinner("Running model..."):
        try:
            st.session_state.detection_result = call_detect(
                file_bytes,
                uploaded.name,
                uploaded.type or "image/jpeg",
            )
        except requests.HTTPError as exc:
            st.error(f"API returned {exc.response.status_code}: {exc.response.text}")
            st.stop()
        except requests.RequestException as exc:
            st.error(
                f"Could not reach the API at `{DETECT_ENDPOINT}`.\n\n"
                f"Is FastAPI running? ({exc.__class__.__name__})"
            )
            st.stop()

result = st.session_state.detection_result

confidence_detections = [d for d in result["detections"] if d["confidence"] >= min_conf]
available_classes = sorted({d["label"] for d in confidence_detections})
selected_classes = st.multiselect(
    "Detection classes",
    options=available_classes,
    default=available_classes,
    help="Choose which detected classes to show on the image and in the results list.",
)
detections = [d for d in confidence_detections if d["label"] in selected_classes]
overlay = draw_detections(image, detections, show_labels=show_labels)

col_orig, col_pred = st.columns(2, gap="large")
with col_orig:
    st.markdown("##### Original")
    st.image(image, width=preview_width)
with col_pred:
    st.markdown("##### Detections")
    st.image(overlay, width=preview_width)

m1, m2, m3, m4 = st.columns(4)
metrics = [
    ("Detections", str(len(detections))),
    ("Inference", f"{result['inference_ms']:.1f} ms"),
    ("Resolution", f"{result['image_width']}x{result['image_height']}"),
    ("Min conf.", f"{min_conf:.0%}"),
]
for col, (label, value) in zip((m1, m2, m3, m4), metrics):
    col.markdown(
        f'<div class="metric-card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("#### Results")
if not confidence_detections:
    st.warning("No detections above the current confidence threshold.")
elif not detections:
    st.warning("No detections match the selected class filter.")
else:
    for det in sorted(detections, key=lambda d: d["confidence"], reverse=True):
        color = color_for(det["label"])
        st.markdown(
            f'<div class="det-row" style="border-left-color:{color}">'
            f'  <div class="left">'
            f'    <span class="label">{det["label"]}</span>'
            f'  </div>'
            f'  <span class="conf">{det["confidence"]:.1%}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

with st.expander("Raw API response"):
    st.json(result)
