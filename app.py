import io
import os

import streamlit as st
from PIL import Image

from inference import DEFAULT_MODEL_FILE, DEFAULT_MODEL_REPO, detect, load_model

st.set_page_config(page_title="Vehicle Detection", layout="wide")


def _secret(key: str, default: str | None = None) -> str | None:
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


MODEL_REPO = _secret("HF_MODEL_REPO") or os.getenv("HF_MODEL_REPO") or DEFAULT_MODEL_REPO
MODEL_FILE = _secret("HF_MODEL_FILE") or os.getenv("HF_MODEL_FILE") or DEFAULT_MODEL_FILE
HF_TOKEN = _secret("HF_TOKEN") or os.getenv("HF_TOKEN")
IMGSZ = int(_secret("MODEL_IMGSZ") or os.getenv("MODEL_IMGSZ") or 640)


@st.cache_resource(show_spinner="Loading model from Hugging Face...")
def get_model():
    return load_model(repo_id=MODEL_REPO, filename=MODEL_FILE, token=HF_TOKEN)


st.title("Vehicle Detection")
st.caption(f"Model: `{MODEL_REPO}/{MODEL_FILE}`")

try:
    model = get_model()
except Exception as exc:
    st.error(
        "Could not load the model. Check `HF_MODEL_REPO` / `HF_MODEL_FILE` "
        f"and the Hugging Face token if the repo is private.\n\n{exc}"
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.50, 0.05)

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if not uploaded:
    st.info("Upload a road image to detect and count buses, cars, and vans.")
    st.stop()

image = Image.open(uploaded).convert("RGB")
counts, annotated, result = detect(image, model, conf=conf, iou=iou, imgsz=IMGSZ)

left, right = st.columns([2, 1])
with left:
    st.image(annotated, caption="Detections", use_container_width=True)
with right:
    st.subheader("Counts")
    for name in ("bus", "car", "van"):
        st.metric(name.capitalize(), counts[name])
    st.json(counts)
    st.caption(f"{len(result.boxes)} detections at conf={conf:.2f}")

    buffer = io.BytesIO()
    Image.fromarray(annotated).save(buffer, format="PNG")
    st.download_button(
        "Download result",
        data=buffer.getvalue(),
        file_name="detections.png",
        mime="image/png",
    )
