"""
Plant Disease Detector — Streamlit app connecting all trained Keras models.

Automatically discovers all model folders containing `model.keras` and
`class_names.json` across the project directory, including:
  - MobileNetV2            (model_comparison/results/mobilenetv2)
  - MobileNetV3Large       (model_comparison/results/mobilenetv3large)
  - EfficientNetB0         (model_comparison/results/efficientnetb0)
  - MobileNetV3Large (Full) (runs/mobilenetv3large)

All models take 224x224 RGB inputs and include their own preprocessing
(rescaling / normalization) layers, so inference only needs a resize.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------------
# Config & Model Discovery
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SEARCH_ROOTS = [BASE_DIR, BASE_DIR.parent]
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "node_modules",
    "dataset",
    ".ipynb_checkpoints",
}
IMG_SIZE = (224, 224)

KNOWN_MODELS: dict[Path, dict[str, str]] = {
    (BASE_DIR / "runs" / "mobilenetv3large").resolve(): {
        "name": "MobileNetV3Large (Full)",
        "scope": "Full training (up to 1,000/class)",
    },
    (BASE_DIR / "model_comparison" / "results" / "mobilenetv3large").resolve(): {
        "name": "MobileNetV3Large",
        "scope": "Comparison (up to 200/class)",
    },
    (BASE_DIR / "model_comparison" / "results" / "efficientnetb0").resolve(): {
        "name": "EfficientNetB0",
        "scope": "Comparison (up to 200/class)",
    },
    (BASE_DIR / "model_comparison" / "results" / "mobilenetv2").resolve(): {
        "name": "MobileNetV2",
        "scope": "Comparison (up to 200/class)",
    },
}

METRICS_FILES = ("metrics.json", "results.json")


def discover_models() -> dict[str, dict[str, object]]:
    """Find every folder with both `model.keras` and `class_names.json`."""
    found_dirs: dict[Path, None] = {}

    # Preserve canonical order for known models first.
    for known_path in KNOWN_MODELS:
        if (known_path / "model.keras").is_file() and (known_path / "class_names.json").is_file():
            found_dirs[known_path] = None

    # Also scan all folders in the project / parent workspace for any extra models.
    for root in SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for current_root, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            if "model.keras" in files and "class_names.json" in files:
                resolved = Path(current_root).resolve()
                found_dirs.setdefault(resolved, None)

    models: dict[str, dict[str, object]] = {}
    for path in found_dirs:
        meta = KNOWN_MODELS.get(path)
        if meta:
            display_name = meta["name"]
            scope = meta["scope"]
        else:
            try:
                rel = path.relative_to(BASE_DIR)
            except ValueError:
                rel = path.relative_to(BASE_DIR.parent)
            display_name = f"{path.name} ({rel.as_posix()})"
            scope = "Discovered model"

        # Ensure unique display name if two extra folders share a leaf name.
        unique_name = display_name
        suffix = 2
        while unique_name in models:
            unique_name = f"{display_name} #{suffix}"
            suffix += 1

        try:
            rel_str = path.relative_to(BASE_DIR).as_posix()
        except ValueError:
            rel_str = str(path)

        models[unique_name] = {
            "path": path,
            "rel_path": rel_str,
            "scope": scope,
        }
    return models


# ----------------------------------------------------------------------------
# Model Loading, Metrics & Inference
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Keras model…")
def load_model(model_dir: str):
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow failed to import in this Python environment. "
            "Check that TensorFlow 2.22 and a compatible NumPy (< 3) are installed "
            "via `pip install -r requirements.txt`. "
            f"Original error: {exc}"
        ) from exc

    model_path = Path(model_dir) / "model.keras"
    try:
        return tf.keras.models.load_model(str(model_path))
    except Exception as exc:
        raise RuntimeError(
            f"Could not load `{model_path.name}` in `{model_path.parent.name}`. "
            "These models were saved with Keras 3.15 / TensorFlow 2.21 — install the "
            "project environment with `pip install -r requirements.txt`. "
            f"Original error: {exc}"
        ) from exc


@st.cache_data(show_spinner=False)
def load_labels(model_dir: str) -> list[str]:
    with open(Path(model_dir) / "class_names.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metrics(model_dir: str) -> dict[str, object]:
    for name in METRICS_FILES:
        p = Path(model_dir) / name
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def get_test_accuracy(metrics: dict[str, object]) -> float | None:
    acc = metrics.get("test_accuracy")
    if acc is None:
        return None
    val = float(acc)
    return val * 100.0 if val <= 1.0 else val


def preprocess(image: Image.Image) -> np.ndarray:
    """Resize to 224x224 RGB batch array (models contain internal rescaling)."""
    img = image.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def predict(model, image: Image.Image) -> np.ndarray:
    """Return a normalized 1-D probability array for all classes."""
    probs = model.predict(preprocess(image), verbose=0)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    probs = np.clip(probs, 0.0, None)
    total = float(probs.sum())
    if total > 0.0:
        probs = probs / total
    return probs


def prettify(label: str) -> tuple[str, str]:
    """Convert raw class label into `(plant_name, condition_name)`."""
    if "___" in label:
        raw_plant, raw_disease = label.split("___", 1)
        plant = raw_plant.replace("_", " ").replace(" ,", ",").strip()
        if plant.lower() == "pepper, bell":
            plant = "Bell Pepper"
        disease = raw_disease.replace("_", " ").strip()
    else:
        parts = label.strip().split(" ", 1)
        if len(parts) == 2:
            plant, disease = parts[0], parts[1].capitalize()
        else:
            plant, disease = "Plant", label.replace("_", " ").strip()

    if disease.lower() == "healthy":
        disease = "Healthy"
    elif not disease:
        disease = "Unknown condition"
    return plant, disease


# Practical, non-chemical-first guidance for the classes used by the trained
# models. Advice is intentionally general because treatment depends on local
# growing conditions, crop stage, and confirmed diagnosis.
DISEASE_GUIDANCE: dict[str, tuple[str, tuple[str, ...]]] = {
    "healthy": (
        "No disease symptoms were detected in this image. Keep monitoring the plant, since early symptoms may not be visible yet.",
        ("Continue regular watering and balanced care.", "Check new growth and the undersides of leaves during routine scouting."),
    ),
    "apple scab": (
        "A fungal disease that commonly causes olive, brown, or dark spots on leaves and may also mark fruit.",
        ("Remove fallen infected leaves and fruit to reduce carryover.", "Improve airflow with appropriate pruning and avoid overhead watering.", "For recurring or severe problems, ask a local extension service about resistant varieties and locally approved prevention."),
    ),
    "black rot": (
        "A fungal disease that can cause leaf spots and fruit or stem decay; infected plant debris can carry the pathogen.",
        ("Remove and discard affected fruit, leaves, and dead or cankered wood.", "Prune to improve airflow and avoid wounding plants where possible.", "Get a local diagnosis if lesions are spreading or branches are dying."),
    ),
    "brown spot": (
        "Brown leaf spots are visible or suspected. Several fungi and plant stresses can cause similar spotting, so this image alone cannot confirm the cause.",
        ("Remove badly affected leaves and clear plant debris.", "Water at the soil line and avoid prolonged leaf wetness.", "Check drainage and crop nutrition; seek local crop-specific advice if the problem spreads."),
    ),
    "brown spot disease": (
        "Brown spot symptoms are suspected. On wheat, leaf spots can have multiple causes and should be confirmed in the field.",
        ("Use clean seed and locally recommended resistant varieties where available.", "Rotate crops and manage volunteer plants and crop residue according to local guidance.", "Ask an agricultural extension officer to confirm the diagnosis before choosing a treatment."),
    ),
    "rice brown spot": (
        "Rice brown spot causes oval brown lesions on leaves and is often more severe in stressed or nutrient-deficient plants.",
        ("Use clean seed and locally recommended resistant varieties.", "Check crop nutrition and water management with a rice extension officer.", "Remove or manage infected crop residue according to local recommendations; confirm the diagnosis before treatment."),
    ),
    "cedar apple rust": (
        "A fungal rust disease that produces yellow-orange leaf spots and can also affect fruit.",
        ("Remove infected leaves and fallen debris where practical.", "If nearby junipers are involved, ask local extension about host management and resistant apple varieties.", "For repeat infections, use locally approved prevention advice for your area."),
    ),
    "grey spot": (
        "Leaf spotting is suspected. The model class is broad, and different pathogens or environmental stress can look similar.",
        ("Remove severely affected leaves and avoid handling wet plants.", "Water near the soil and improve airflow around the canopy.", "Have a local plant clinic confirm the cause if symptoms continue."),
    ),
    "mosaic": (
        "Mottled light and dark leaf coloring can be consistent with a viral mosaic disease, but nutrient or chemical injury can look similar.",
        ("Separate the plant from healthy plants while you investigate.", "Control sap-feeding insects and weeds, and clean tools between plants.", "There is no general cure for plant viruses; ask a local extension service whether removal is recommended."),
    ),
    "powdery mildew": (
        "A powdery fungal growth on leaves is consistent with powdery mildew, which can weaken growth and reduce yield.",
        ("Remove heavily affected leaves and dispose of them away from the crop.", "Increase spacing and airflow; avoid excess nitrogen and overhead watering.", "If it continues to spread, consult local extension guidance for a crop-approved treatment."),
    ),
    "cercospora leaf spot gray leaf spot": (
        "Corn gray leaf spot is a fungal leaf disease that can cause rectangular tan-to-gray lesions between leaf veins.",
        ("Use resistant hybrids where available and rotate with non-host crops.", "Manage infected residue and volunteer corn according to local recommendations.", "Scout before and during humid weather; consult local crop advisers if lesions are progressing up the canopy."),
    ),
    "common rust": (
        "Corn common rust typically produces small reddish-brown pustules on leaves.",
        ("Scout the whole field and track whether pustules are increasing.", "Use resistant hybrids when planning future plantings.", "Ask a local agronomist whether the crop stage and disease pressure justify treatment."),
    ),
    "northern leaf blight": (
        "Corn northern leaf blight can cause long, cigar-shaped gray-green to tan lesions on leaves.",
        ("Use resistant hybrids and rotate crops where practical.", "Manage infected residue based on local tillage and conservation guidance.", "Seek local advice if lesions are spreading before or during ear development."),
    ),
    "esca (black measles)": (
        "A grapevine trunk disease that may cause striped or scorched leaves and dark, measles-like fruit marks.",
        ("Mark affected vines and prune only in dry conditions using clean tools.", "Remove dead or severely affected vine material from the vineyard.", "Ask a viticulture adviser to confirm trunk disease and recommend locally appropriate vine management."),
    ),
    "leaf blight (isariopsis leaf spot)": (
        "A fungal grape leaf disease that can cause dark spots which expand into blighted areas.",
        ("Remove fallen infected leaves and improve canopy airflow.", "Avoid overhead irrigation and monitor nearby vines for spread.", "Consult local viticulture guidance if symptoms persist."),
    ),
    "haunglongbing (citrus greening)": (
        "The model suspects citrus greening, a serious disease spread by psyllid insects. Blotchy yellowing can resemble nutrient problems, so confirm promptly.",
        ("Contact your local plant-health authority or extension service for confirmation and reporting guidance.", "Do not move citrus plants or propagation material until you receive local advice.", "Manage psyllids and infected trees only under local official recommendations."),
    ),
    "bacterial spot": (
        "Bacterial spot can cause dark, water-soaked leaf or fruit lesions. It spreads readily when plants are wet, and other causes can look similar.",
        ("Avoid working among wet plants and avoid overhead watering.", "Remove badly affected material and disinfect tools between plants.", "Use clean seed or transplants and ask local extension about resistant varieties and approved controls."),
    ),
    "early blight": (
        "Early blight commonly causes brown leaf spots with concentric rings, often beginning on older leaves.",
        ("Remove affected lower leaves and keep foliage dry when watering.", "Mulch to reduce soil splash, rotate crops, and clear plant debris.", "If the disease keeps progressing, consult local guidance for crop-approved management."),
    ),
    "late blight": (
        "Late blight can spread rapidly in cool, wet conditions and cause water-soaked leaf lesions and dark stem or fruit damage.",
        ("Isolate the suspect plant or area and avoid handling foliage while wet.", "Remove affected plants and dispose of them safely; do not compost diseased material.", "Contact local extension promptly for confirmation and area-specific guidance."),
    ),
    "leaf mold": (
        "Tomato leaf mold often develops in humid conditions, causing pale upper-leaf patches and fuzzy growth underneath.",
        ("Increase ventilation and space plants to reduce humidity around leaves.", "Water at the soil line and remove infected leaves.", "For repeated problems, use resistant varieties and local crop-specific guidance."),
    ),
    "septoria leaf spot": (
        "Septoria leaf spot causes many small, round leaf lesions, often with dark margins and lighter centers.",
        ("Remove affected lower leaves and plant debris.", "Mulch to limit soil splash, water at the base, and rotate crops.", "Seek local advice if it continues to spread."),
    ),
    "spider mites two-spotted spider mite": (
        "The model suspects two-spotted spider mites, which feed on leaf undersides and may cause fine stippling, bronzing, or webbing.",
        ("Inspect leaf undersides closely and rinse plants with a firm stream of water where suitable.", "Reduce dust and avoid broad-spectrum insecticides that can harm beneficial mite predators.", "Ask local extension about suitable controls if populations remain high."),
    ),
    "target spot": (
        "Target spot is a fungal disease that can cause brown leaf lesions with concentric rings.",
        ("Remove infected leaves and crop debris.", "Improve airflow and avoid overhead watering or crowded planting.", "Consult local extension if symptoms are spreading or fruit is affected."),
    ),
    "tomato yellow leaf curl virus": (
        "Tomato yellow leaf curl is a virus commonly spread by whiteflies; affected plants may have curled, yellow leaves and stunted growth.",
        ("Check for whiteflies and use locally recommended exclusion and vector-management steps.", "Remove suspected infected plants if local guidance recommends it.", "Control nearby weeds and ask extension to confirm before treating."),
    ),
    "tomato mosaic virus": (
        "Tomato mosaic virus can cause mottled leaves and uneven growth and can spread through contaminated hands, tools, or plant material.",
        ("Wash hands and disinfect tools after handling suspect plants.", "Remove infected plants and debris if confirmed; do not compost them.", "Use clean seed and avoid tobacco handling around tomato plants."),
    ),
    "leaf blast": (
        "Rice leaf blast is a fungal disease that can produce elongated, spindle-shaped lesions with pale centers and darker margins.",
        ("Use resistant varieties and clean seed where available.", "Avoid excessive nitrogen and follow locally recommended water and crop-management practices.", "Ask a rice extension officer to assess field severity and whether further action is needed."),
    ),
    "neck blast": (
        "Rice neck blast affects the stem just below the panicle and can prevent grain filling or cause panicles to break.",
        ("Contact a local rice extension officer promptly, especially near heading.", "Use resistant varieties and avoid excess nitrogen in future crops.", "Follow local field guidance before applying any crop protection product."),
    ),
    "leaf scorch": (
        "Strawberry leaf scorch can cause purple-red spots that merge into scorched brown leaf areas.",
        ("Remove old and infected leaves and clear debris after harvest.", "Improve airflow and avoid prolonged leaf wetness.", "Use clean planting stock and seek local advice if new leaves are affected."),
    ),
}


CLASS_GUIDANCE_KEY: dict[str, str] = {
    "Apple___Apple_scab": "apple scab",
    "Apple___Black_rot": "black rot",
    "Apple___Brown spot": "brown spot",
    "Apple___Cedar_apple_rust": "cedar apple rust",
    "Apple___Grey spot": "grey spot",
    "Apple___Mosaic": "mosaic",
    "Apple___healthy": "healthy",
    "Blueberry___healthy": "healthy",
    "Cherry___Powdery_mildew": "powdery mildew",
    "Cherry___healthy": "healthy",
    "Corn___Cercospora_leaf_spot_Gray_leaf_spot": "cercospora leaf spot gray leaf spot",
    "Corn___Common_rust": "common rust",
    "Corn___Northern_Leaf_Blight": "northern leaf blight",
    "Corn___healthy": "healthy",
    "Grape___Black_rot": "black rot",
    "Grape___Esca_(Black_Measles)": "esca (black measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "leaf blight (isariopsis leaf spot)",
    "Grape___healthy": "healthy",
    "Orange___Haunglongbing_(Citrus_greening)": "haunglongbing (citrus greening)",
    "Peach___Bacterial_spot": "bacterial spot",
    "Peach___healthy": "healthy",
    "Pepper,_bell___Bacterial_spot": "bacterial spot",
    "Pepper,_bell___healthy": "healthy",
    "Potato___Early_blight": "early blight",
    "Potato___Late_blight": "late blight",
    "Potato___healthy": "healthy",
    "Raspberry___healthy": "healthy",
    "Rice___Brown_Spot": "rice brown spot",
    "Rice___Healthy": "healthy",
    "Rice___Leaf_Blast": "leaf blast",
    "Rice___Neck_Blast": "neck blast",
    "Soybean___healthy": "healthy",
    "Squash___Powdery_mildew": "powdery mildew",
    "Strawberry___Leaf_scorch": "leaf scorch",
    "Strawberry___healthy": "healthy",
    "Tomato___Bacterial_spot": "bacterial spot",
    "Tomato___Early_blight": "early blight",
    "Tomato___Late_blight": "late blight",
    "Tomato___Leaf_Mold": "leaf mold",
    "Tomato___Septoria_leaf_spot": "septoria leaf spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite": "spider mites two-spotted spider mite",
    "Tomato___Target_Spot": "target spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "tomato yellow leaf curl virus",
    "Tomato___Tomato_mosaic_virus": "tomato mosaic virus",
    "Tomato___healthy": "healthy",
    "Wheat brown spot disease": "brown spot disease",
}


def get_disease_guidance(class_label: str, disease: str) -> tuple[str, tuple[str, ...]]:
    """Return guidance for a specific model class, with a safe fallback."""
    key = CLASS_GUIDANCE_KEY.get(class_label)
    if key is None:
        key = " ".join(disease.casefold().replace("_", " ").split())
    guidance = DISEASE_GUIDANCE.get(key)
    if guidance:
        return guidance
    return (
        f"The model classified this image as {disease}. Similar symptoms can have different causes, so treat this as an initial screening result.",
        ("Check several leaves and plants for the same symptoms and note whether the problem is spreading.", "Avoid overhead watering and remove severely affected material where practical.", "Ask a local agricultural extension service or plant clinic to confirm the cause and recommend crop-specific next steps."),
    )


def top_k(probs: np.ndarray, labels: list[str], k: int) -> list[tuple[str, float]]:
    limit = min(k, len(labels), len(probs))
    idx = np.argsort(probs)[::-1][:limit]
    return [(labels[i], float(np.clip(probs[i], 0.0, 1.0))) for i in idx]


def clamp01(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(min(max(value, 0.0), 1.0))


# ----------------------------------------------------------------------------
# Page Setup & Theme-Adaptive Styling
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
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
    }
    .hero-wrap {
        padding: 1.15rem 1.4rem;
        border-radius: 16px;
        border: 1px solid rgba(46, 125, 50, 0.28);
        background: linear-gradient(135deg, rgba(46, 125, 50, 0.12), rgba(102, 187, 106, 0.05));
        margin-bottom: 1.1rem;
    }
    .main-title {
        font-size: 2.15rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 0.3rem 0;
        color: var(--text-color);
    }
    .subtitle {
        font-size: 1rem;
        opacity: 0.85;
        margin: 0;
        color: var(--text-color);
    }
    .result-card {
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        border: 1px solid rgba(46, 125, 50, 0.35);
        background: var(--secondary-background-color);
        margin-bottom: 0.9rem;
    }
    .result-card.is-healthy {
        border-left: 6px solid #2e7d32;
    }
    .result-card.is-disease {
        border-left: 6px solid #d32f2f;
    }
    .result-plant {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.78;
        margin-bottom: 0.2rem;
    }
    .result-disease {
        font-size: 1.8rem;
        font-weight: 800;
        line-height: 1.2;
        margin-bottom: 0.55rem;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #ffffff;
    }
    .healthy-badge { background: #2e7d32; }
    .disease-badge { background: #c62828; }
    .verdict-pill {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-left: 0.4rem;
        border: 1px solid rgba(128, 128, 128, 0.35);
        background: rgba(128, 128, 128, 0.12);
    }
    .conf-row {
        display: flex;
        align-items: baseline;
        gap: 0.6rem;
        margin-top: 0.55rem;
    }
    .conf-big {
        font-size: 2.15rem;
        font-weight: 800;
        color: #2e7d32;
    }
    .conf-big.warn {
        color: #ef6c00;
    }
    .conf-label {
        font-size: 0.9rem;
        opacity: 0.75;
    }
    .model-pill {
        padding: 0.55rem 0.7rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: rgba(128, 128, 128, 0.06);
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Discover Connected Models
# ----------------------------------------------------------------------------
available = discover_models()

if not available:
    st.error(
        "No valid model folders (`model.keras` + `class_names.json`) were found in "
        f"`{BASE_DIR}` or `{BASE_DIR.parent}`."
    )
    st.stop()

# Read class list from the first valid model for sidebar reference.
first_dir = str(next(iter(available.values()))["path"])
all_classes = load_labels(first_dir)
num_classes = len(all_classes)

# ----------------------------------------------------------------------------
# Sidebar — Model Selection & Settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("🤖 Model Selection")
    ensemble_label = f"Ensemble (All {len(available)} models)"
    mode_options = ([ensemble_label] if len(available) > 1 else []) + list(available.keys())
    mode = st.radio(
        "Prediction mode",
        options=mode_options,
        index=0,
        help="Ensemble averages softmax probabilities across all connected models. "
        "Select a single model to inspect its standalone prediction.",
    )

    top_n = st.slider("Top predictions to show", min_value=3, max_value=min(10, num_classes), value=5)

    st.divider()
    st.subheader(f"📦 Connected Models ({len(available)})")
    for name, info in available.items():
        metrics = load_metrics(str(info["path"]))
        acc = get_test_accuracy(metrics)
        acc_txt = f"{acc:.2f}%" if acc is not None else "N/A"
        st.markdown(
            f"""
            <div class="model-pill">
                <strong>{html.escape(name)}</strong><br/>
                <span style="opacity:0.8;">Accuracy: <code>{acc_txt}</code> · {html.escape(str(info["scope"]))}</span><br/>
                <span style="opacity:0.65;font-size:0.78rem;"><code>{html.escape(str(info["rel_path"]))}</code></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    with st.expander(f"🌱 Supported Classes ({num_classes})"):
        grouped: dict[str, list[str]] = {}
        for raw_lab in all_classes:
            p_name, _ = prettify(raw_lab)
            grouped.setdefault(p_name, []).append(f"`{raw_lab}`")
        for p_name, raw_labels in grouped.items():
            st.markdown(f"**{p_name}**  \n" + " · ".join(raw_labels))

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
model_names_inline = " · ".join(available.keys())
st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="main-title">🌿 Plant Disease Detector</div>
        <p class="subtitle">
            Connected to <strong>{len(available)} Keras model(s)</strong>
            ({html.escape(model_names_inline)}) covering <strong>{num_classes} plant &amp; disease classes</strong>
            at 224×224 RGB resolution.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Main Tabs
# ----------------------------------------------------------------------------
tab_diagnose, tab_benchmarks = st.tabs(["🔬 Diagnose Leaf", "📊 Model Benchmarks & Artifacts"])

with tab_diagnose:
    input_source = st.radio(
        "Image input source",
        options=["📤 Upload image", "📷 Camera"],
        horizontal=True,
        label_visibility="collapsed",
    )

    uploaded = None
    if input_source == "📤 Upload image":
        uploaded = st.file_uploader(
            "Choose one or more leaf images (JPG, PNG, BMP, WEBP)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
        )
    else:
        camera_upload = st.camera_input("Take a clear photo of a plant leaf")
        uploaded = [camera_upload] if camera_upload is not None else []

    if not uploaded:
        st.info("Upload one or more leaf photos, or capture one with your camera, to run diagnosis.")
    else:
        for image_index, image_file in enumerate(uploaded, start=1):
            if image_index > 1:
                st.divider()
            uploaded = image_file
            try:
                image = Image.open(uploaded)
                image.load()
            except Exception as exc:
                st.error(f"Could not read that image: {exc}")
                continue

            run_modes = list(available.keys()) if mode == ensemble_label else [mode]

            per_model: dict[str, tuple[np.ndarray, list[str]]] = {}
            with st.spinner(f"Running {len(run_modes)} model(s)…"):
                try:
                    for name in run_modes:
                        model_dir = str(available[name]["path"])
                        model = load_model(model_dir)
                        labels = load_labels(model_dir)
                        per_model[name] = (predict(model, image), labels)
                except Exception as exc:
                    st.error(str(exc))
                    continue

            # Align probabilities by label name before averaging across models.
            if len(per_model) == 1:
                [(only_name, (ensemble_probs, ensemble_labels))] = per_model.items()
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
                total = float(ensemble_probs.sum())
                if total > 0.0:
                    ensemble_probs = ensemble_probs / total

            ranked = top_k(ensemble_probs, ensemble_labels, top_n)
            top_label, top_conf = ranked[0]
            plant, disease = prettify(top_label)
            is_healthy = disease.lower() == "healthy"

            if top_conf >= 0.90:
                verdict = "Very confident"
            elif top_conf >= 0.70:
                verdict = "Confident"
            elif top_conf >= 0.50:
                verdict = "Moderate"
            else:
                verdict = "Low — try a clearer leaf photo"

            col_img, col_res = st.columns([1, 1.35], gap="large")

            with col_img:
                st.subheader(f"Leaf Image {image_index}")
                st.image(image, width="stretch")
                file_name = getattr(uploaded, "name", "camera_capture.jpg")
                st.caption(
                    f"**File:** `{file_name}` · **Original size:** {image.width}×{image.height} px · "
                    f"**Model input:** {IMG_SIZE[0]}×{IMG_SIZE[1]} RGB"
                )

            with col_res:
                st.subheader(f"Diagnosis Result {image_index}")
                card_cls = "is-healthy" if is_healthy else "is-disease"
                badge_html = (
                    '<span class="badge healthy-badge">HEALTHY</span>'
                    if is_healthy
                    else '<span class="badge disease-badge">DISEASE DETECTED</span>'
                )
                conf_cls = "conf-big" if top_conf >= 0.70 else "conf-big warn"
                st.markdown(
                    f"""
                    <div class="result-card {card_cls}">
                        <div class="result-plant">🌱 {html.escape(plant)}</div>
                        <div class="result-disease">{html.escape(disease)}</div>
                        <div style="margin-bottom:0.55rem;font-size:0.9rem;">
                            <strong>Predicted Class Name:</strong> <code>{html.escape(top_label)}</code>
                        </div>
                        <div>
                            {badge_html}
                            <span class="verdict-pill">{html.escape(verdict)}</span>
                        </div>
                        <div class="conf-row">
                            <span class="{conf_cls}">{top_conf * 100:.1f}%</span>
                            <span class="conf-label">confidence ({html.escape(mode)})</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(clamp01(top_conf))

                description, next_steps = get_disease_guidance(top_label, disease)
                with st.container(border=True):
                    st.markdown("#### What this condition means")
                    st.write(description)
                    st.markdown("#### Suggested next steps")
                    for step in next_steps:
                        st.markdown(f"- {step}")
                    st.caption(
                        "This is an image-based prediction, not a confirmed diagnosis. "
                        "Check the plant and local growing guidance before taking treatment action."
                    )

                st.markdown(f"#### Top {len(ranked)} Predictions")
                chart_rows = []
                for idx_rank, (label, conf) in enumerate(ranked, start=1):
                    p_name, d_name = prettify(label)
                    chart_rows.append(
                        {
                            "Rank": idx_rank,
                            "Prediction": f"{p_name} — {d_name}",
                            "Class Label": label,
                            "Confidence (%)": round(conf * 100, 2),
                        }
                    )
                chart_df = pd.DataFrame(chart_rows)

                bar_chart = (
                    alt.Chart(chart_df)
                    .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2e7d32")
                    .encode(
                        x=alt.X("Confidence (%):Q", scale=alt.Scale(domain=[0, 100])),
                        y=alt.Y("Prediction:N", sort=alt.SortField(field="Rank", order="ascending"), title=None),
                        tooltip=["Prediction:N", "Class Label:N", alt.Tooltip("Confidence (%):Q", format=".2f")],
                    )
                    .properties(height=max(180, len(chart_df) * 38))
                )
                st.altair_chart(bar_chart, width="stretch")

                with st.expander("Detailed probability breakdown"):
                    for label, conf in ranked:
                        p_name, d_name = prettify(label)
                        st.markdown(f"**{d_name}** · {p_name} (`{label}`) — `{conf * 100:.2f}%`")
                        st.progress(clamp01(conf))

            # Per-model consensus section when running Ensemble
            if len(per_model) > 1:
                st.divider()
                st.subheader("🔍 Per-Model Comparison & Consensus")

                rows = []
                agree_count = 0
                for name, (probs, labels) in per_model.items():
                    lab, conf = top_k(probs, labels, 1)[0]
                    p_name, d_name = prettify(lab)
                    acc = get_test_accuracy(load_metrics(str(available[name]["path"])))
                    matches = lab == top_label
                    if matches:
                        agree_count += 1
                    rows.append(
                        {
                            "Model": name,
                            "Plant": p_name,
                            "Prediction": d_name,
                            "Class Label": lab,
                            "Confidence (%)": round(conf * 100, 1),
                            "Test Accuracy": f"{acc:.2f}%" if acc is not None else "—",
                            "Agrees with Ensemble": "✅ Yes" if matches else "❌ No",
                        }
                    )

                if agree_count == len(rows):
                    st.success(
                        f"Unanimous agreement: all **{len(rows)} of {len(rows)}** models agree on "
                        f"**{plant} — {disease}** (`{top_label}`)."
                    )
                elif agree_count >= (len(rows) + 1) // 2:
                    st.info(
                        f"Majority consensus: **{agree_count} of {len(rows)}** models agree on "
                        f"**{plant} — {disease}** (`{top_label}`)."
                    )
                else:
                    st.warning(
                        f"Split decision: **{agree_count} of {len(rows)}** models match "
                        f"**{plant} — {disease}** (`{top_label}`)."
                    )

                df_models = pd.DataFrame(rows)
                st.dataframe(
                    df_models,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Confidence (%)": st.column_config.ProgressColumn(
                            "Confidence (%)",
                            format="%.1f%%",
                            min_value=0,
                            max_value=100,
                        ),
                    },
                )

with tab_benchmarks:
    st.subheader("Connected Model Overview")
    bench_rows = []
    for name, info in available.items():
        path = Path(str(info["path"]))
        metrics = load_metrics(str(path))
        acc = get_test_accuracy(metrics)
        loss = metrics.get("test_loss")
        f1 = metrics.get("test_macro_f1")
        labels = load_labels(str(path))
        bench_rows.append(
            {
                "Model": name,
                "Path": str(info["rel_path"]),
                "Classes": len(labels),
                "Test Accuracy": f"{acc:.2f}%" if acc is not None else "—",
                "Test Loss": f"{float(loss):.4f}" if loss is not None else "—",
                "Macro F1": f"{float(f1) * 100:.2f}%" if f1 is not None else "—",
                "Training Scope": str(info["scope"]),
            }
        )
    st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

    st.divider()
    selected_bench = st.selectbox("Inspect saved evaluation artifacts for:", options=list(available.keys()))
    sel_path = Path(str(available[selected_bench]["path"]))

    curves_img = sel_path / "training_curves.png"
    cm_img = sel_path / "confusion_matrix.png"
    report_txt = sel_path / "classification_report.txt"
    f1_csv = sel_path / "per_class_f1.csv"

    if curves_img.is_file() or cm_img.is_file():
        c_left, c_right = st.columns(2)
        if curves_img.is_file():
            with c_left:
                st.markdown("**Training Curves**")
                st.image(str(curves_img), width="stretch")
        if cm_img.is_file():
            with c_right:
                st.markdown("**Confusion Matrix**")
                st.image(str(cm_img), width="stretch")

    if f1_csv.is_file():
        with st.expander("Per-class Precision / Recall / F1 table"):
            f1_df = pd.read_csv(f1_csv)
            if "Unnamed: 0" in f1_df.columns:
                f1_df = f1_df.rename(columns={"Unnamed: 0": "Class"})
            st.dataframe(f1_df, width="stretch", hide_index=True)

    if report_txt.is_file():
        with st.expander("Classification Report (text)"):
            st.code(report_txt.read_text(encoding="utf-8"), language="text")

st.divider()
st.caption(
    f"Connected models ({len(available)}): {model_names_inline}. "
    "Confidence = softmax probability of the top predicted class."
)
