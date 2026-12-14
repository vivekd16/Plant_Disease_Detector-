"""
Plant Disease Detector — Streamlit app connecting all trained models.

Models discovered automatically (each folder must contain model.keras + class_names.json):
  - MobileNetV2            (model_comparison/results/mobilenetv2)
  - MobileNetV3Large       (model_comparison/results/mobilenetv3large)
  - EfficientNetB0         (model_comparison/results/efficientnetb0)
  - MobileNetV3Large (full training, 1000/class)  (runs/mobilenetv3large)

All models take 224x224 RGB inputs and include their own preprocessing
(rescaling / normalization) layers, so inference only needs a resize.

Run:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
IMG_SIZE = (224, 224)

MODEL_DIRS = {
    "MobileNetV2": BASE_DIR / "model_comparison" / "results" / "mobilenetv2",
    "MobileNetV3Large": BASE_DIR / "model_comparison" / "results" / "mobilenetv3large",
    "EfficientNetB0": BASE_DIR / "model_comparison" / "results" / "efficientnetb0",
    "MobileNetV3Large (Full)": BASE_DIR / "runs" / "mobilenetv3large",
}

METRICS_FILES = ["metrics.json", "results.json"]


# ----------------------------------------------------------------------------
# Model loading / prediction
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_model(model_dir: str):
    import tensorflow as tf

    model_path = Path(model_dir) / "model.keras"
    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {model_path.name} in {model_path.parent.name}. "
            "These models were saved with TensorFlow 2.21 — install it with "
            "`pip install -r requirements-app.txt` (TensorFlow < 2.21 cannot "
            f"read them). Original error: {exc}"
        ) from exc


@st.cache_data(show_spinner=False)
def load_labels(model_dir: str):
    with open(Path(model_dir) / "class_names.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_accuracy(model_dir: str):
    for name in METRICS_FILES:
        p = Path(model_dir) / name
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                acc = data.get("test_accuracy")
                if acc is not None:
                    return float(acc) * 100 if acc <= 1 else float(acc)
            except Exception:
                pass
    return None


def preprocess(image: Image.Image) -> np.ndarray:
    """Resize to 224x224 and build a batch array.

    The saved models contain their own rescaling/normalization layers and
    were trained on raw 0-255 pixel values, so no manual scaling is applied.
    """
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict(model, image: Image.Image) -> np.ndarray:
    """Return a 1-D probability array for all classes."""
    probs = model.predict(preprocess(image), verbose=0)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    total = probs.sum()
    if total > 0:
        probs = probs / total
    return probs


def prettify(label: str) -> tuple[str, str]:
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')."""
    if "___" in label:
        plant, disease = label.split("___", 1)
    else:
        plant, disease = label, ""
    disease = disease.replace("_", " ").strip()
    if disease.lower() == "healthy":
        disease = "Healthy"
    return plant.strip(), disease


def top_k(probs: np.ndarray, labels: list[str], k: int):
    idx = np.argsort(probs)[::-1][:k]
    return [(labels[i], float(probs[i])) for i in idx]


# ----------------------------------------------------------------------------
# Page setup & styling
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.4rem; font-weight: 800; color: #1b5e20;
        margin-bottom: 0.1rem;
    }
    .subtitle { color: #616161; font-size: 1.05rem; margin-bottom: 1rem; }
    .result-card {
        border: 2px solid #2e7d32; border-radius: 14px;
        padding: 1.2rem 1.4rem; background: #e8f5e9;
    }
    .result-card .plant { font-size: 0.95rem; color: #616161; text-transform: uppercase; letter-spacing: 1px; }
    .result-card .disease { font-size: 1.9rem; font-weight: 800; color: #1b5e20; line-height: 1.2; }
    .conf-big { font-size: 2.2rem; font-weight: 800; color: #2e7d32; }
    .conf-label { color: #616161; font-size: 0.9rem; }
    div[data-testid="stProgress"] > div > div > div > div {
        background-color: #2e7d32;
    }
    .healthy-badge {
        display: inline-block; background: #2e7d32; color: white;
        padding: 0.15rem 0.7rem; border-radius: 999px; font-size: 0.85rem; font-weight: 700;
    }
    .disease-badge {
        display: inline-block; background: #c62828; color: white;
        padding: 0.15rem 0.7rem; border-radius: 999px; font-size: 0.85rem; font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Sidebar — model selection
# ----------------------------------------------------------------------------
available = {name: path for name, path in MODEL_DIRS.items() if (path / "model.keras").exists()}

with st.sidebar:
    st.header("🤖 Model Selection")
    mode = st.radio(
        "Prediction mode",
        options=["Ensemble (all models)"] + list(available.keys()),
        index=0,
        help="Ensemble averages the probabilities of all four models. "
        "Pick a single model to see only its prediction.",
    )

    st.divider()
    st.subheader("📊 Model info")
    for name, path in available.items():
        acc = load_accuracy(str(path))
        acc_txt = f"{acc:.2f}%" if acc is not None else "—"
        st.markdown(f"**{name}**  \nTest accuracy: `{acc_txt}`")
    st.divider()

    top_n = st.slider("Top predictions to show", min_value=3, max_value=10, value=5)
    st.caption(
        "All models were trained on the same 46 plant/disease classes "
        "and expect 224×224 leaf images."
    )

if not available:
    st.error("No model.keras files found. Run this app from the repository root.")
    st.stop()

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown('<div class="main-title">🌿 Plant Disease Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload a leaf photo and let all four trained models '
    "(MobileNetV2, MobileNetV3Large, EfficientNetB0 + full-training MobileNetV3Large) "
    "classify it — with confidence scores.</div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Image input
# ----------------------------------------------------------------------------
tab_upload, tab_camera = st.tabs(["📤 Upload image", "📷 Camera"])
uploaded = None
with tab_upload:
    uploaded = st.file_uploader(
        "Choose a leaf image (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )
with tab_camera:
    cam = st.camera_input("Take a photo of a leaf")
    if cam is not None:
        uploaded = cam

if uploaded is None:
    st.info("👆 Upload an image or take a photo to get started.")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except Exception as exc:
    st.error(f"Could not read that image: {exc}")
    st.stop()

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
col_img, col_res = st.columns([1, 1.2], gap="large")

with col_img:
    st.subheader("Leaf image")
    st.image(image, width="stretch")

run_modes = list(available.keys()) if mode.startswith("Ensemble") else [mode]

with st.spinner("Running model(s)…"):
    per_model = {}
    for name in run_modes:
        path = available[name]
        model = load_model(str(path))
        labels = load_labels(str(path))
        per_model[name] = (predict(model, image), labels)

# Ensemble = mean of probabilities (all models share identical label order;
# verify defensively by aligning on label names).
if len(per_model) == 1:
    [(only_name, (probs, labels))] = per_model.items()
    ensemble_probs, ensemble_labels = probs, labels
else:
    ref_name = next(iter(per_model))
    ensemble_labels = per_model[ref_name][1]
    aligned = []
    for probs, labels in per_model.values():
        if labels == ensemble_labels:
            aligned.append(probs)
        else:
            by_label = {lab: p for lab, p in zip(labels, probs)}
            aligned.append(np.array([by_label.get(lab, 0.0) for lab in ensemble_labels]))
    ensemble_probs = np.mean(aligned, axis=0)
    ensemble_probs = ensemble_probs / ensemble_probs.sum()

ranked = top_k(ensemble_probs, ensemble_labels, top_n)
top_label, top_conf = ranked[0]
plant, disease = prettify(top_label)
is_healthy = disease.lower() == "healthy"

with col_res:
    st.subheader("Prediction result")
    badge = (
        '<span class="healthy-badge">HEALTHY</span>'
        if is_healthy
        else '<span class="disease-badge">DISEASE DETECTED</span>'
    )
    st.markdown(
        f"""
        <div class="result-card">
            <div class="plant">🌱 {plant}</div>
            <div class="disease">{disease}</div>
            <div style="margin-top:0.4rem">{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown(f'<div class="conf-big">{top_conf * 100:.1f}%</div>', unsafe_allow_html=True)
        st.markdown('<div class="conf-label">Confidence score</div>', unsafe_allow_html=True)
        st.progress(float(top_conf))
    with c2:
        if top_conf >= 0.9:
            verdict = "Very confident"
        elif top_conf >= 0.7:
            verdict = "Confident"
        elif top_conf >= 0.5:
            verdict = "Moderate"
        else:
            verdict = "Low — try a clearer photo"
        st.metric("Verdict", verdict)
        if mode.startswith("Ensemble"):
            st.metric("Models used", f"{len(per_model)} (ensemble)")

    st.markdown("#### Top predictions")
    for label, conf in ranked:
        p_name, d_name = prettify(label)
        st.markdown(f"**{d_name}** · {p_name} — `{conf * 100:.1f}%`")
        st.progress(float(conf))

    st.markdown("#### Confidence chart")
    chart_data = {
        prettify(lab)[1] + f" ({prettify(lab)[0]})": round(conf * 100, 2)
        for lab, conf in ranked
    }
    st.bar_chart(chart_data)

# ----------------------------------------------------------------------------
# Per-model comparison
# ----------------------------------------------------------------------------
if len(per_model) > 1:
    st.divider()
    st.subheader("🔍 Per-model predictions")

    rows = []
    for name, (probs, labels) in per_model.items():
        lab, conf = top_k(probs, labels, 1)[0]
        p_name, d_name = prettify(lab)
        acc = load_accuracy(str(available[name]))
        rows.append(
            {
                "Model": name,
                "Plant": p_name,
                "Prediction": d_name,
                "Confidence": f"{conf * 100:.1f}%",
                "Test accuracy": f"{acc:.2f}%" if acc is not None else "—",
                "Agrees with ensemble": "✅ Yes" if lab == top_label else "❌ No",
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)

    agree = sum(1 for r in rows if r["Prediction"] == disease and r["Plant"] == plant)
    st.success(f"**{agree} of {len(rows)} models agree** with the ensemble prediction.")

st.caption(
    "Models: MobileNetV2 · MobileNetV3Large · EfficientNetB0 · "
    "MobileNetV3Large (full training). Confidence = softmax probability of the top class."
)
