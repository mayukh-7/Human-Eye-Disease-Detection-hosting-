import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="RetinaScan AI | Eye Disease Classifier",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark-Mode Glassmorphism CSS
st.markdown(
    """
    <style>
    /* Main background */
    .stApp {
        background: radial-gradient(circle at top right, #0f2027, #0b1120 45%, #070b14 100%);
        color: #f1f5f9;
    }

    /* Hide default footer and reduce top padding */
    footer {visibility: hidden;}
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1180px;
    }

    /* Glass card container */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 18px;
        padding: 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.35);
    }

    /* Hero header */
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    /* Prediction badge */
    .result-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .badge-normal {
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-alert {
        background: rgba(244, 63, 94, 0.18);
        color: #fb7185;
        border: 1px solid rgba(244, 63, 94, 0.4);
    }
    .result-label {
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0.1rem 0 0.25rem 0;
    }
    .result-desc {
        color: #cbd5e1;
        font-size: 0.95rem;
        margin-bottom: 0;
    }

    /* Custom probability bar */
    .prob-row {
        margin-bottom: 0.9rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.92rem;
        margin-bottom: 0.3rem;
        color: #e2e8f0;
    }
    .prob-track {
        width: 100%;
        height: 10px;
        background: rgba(148, 163, 184, 0.15);
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.5s ease;
    }

    /* Sidebar glass polish */
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.85);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
    }
    .disclaimer-box {
        background: rgba(245, 158, 11, 0.1);
        border-left: 3px solid #f59e0b;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #fde68a;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

CLASS_INFO = {
    "CNV": {
        "full_name": "Choroidal Neovascularization",
        "desc": "Abnormal growth of blood vessels beneath the retina, commonly linked with wet AMD.",
        "color": "#fb7185",
        "is_normal": False,
    },
    "DME": {
        "full_name": "Diabetic Macular Edema",
        "desc": "Fluid accumulation in the macula caused by leaking blood vessels in diabetic retinopathy.",
        "color": "#f59e0b",
        "is_normal": False,
    },
    "DRUSEN": {
        "full_name": "Drusen (Early AMD)",
        "desc": "Yellow lipid deposits under the retina often associated with early age-related macular degeneration.",
        "color": "#a78bfa",
        "is_normal": False,
    },
    "NORMAL": {
        "full_name": "Normal Retina",
        "desc": "No significant retinal abnormalities detected in the uploaded scan.",
        "color": "#34d399",
        "is_normal": True,
    },
}

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("Trained_Model.h5", compile=False)

model = load_model()

# Sidebar
with st.sidebar:
    st.markdown("### 👁️ RetinaScan AI")
    st.caption("Powered by **MobileNetV3Large** (TensorFlow / Keras)")
    st.divider()

    st.markdown("#### Supported Classes")
    for code in CLASS_NAMES:
        info = CLASS_INFO[code]
        st.markdown(
            f"<span style='color:{info['color']}; font-weight:700;'>● {code}</span> — "
            f"<span style='color:#cbd5e1; font-size:0.9rem;'>{info['full_name']}</span>",
            unsafe_allow_html=True
        )

    st.divider()
    st.markdown("#### Model Details")
    st.markdown(
        """
        - **Input Size:** `224 × 224` RGB  
        - **Preprocessing:** Built-in (`[0, 255]`)  
        - **Classes:** 4 retinal categories  
        - **Inference:** CPU-ready
        """
    )
    st.markdown(
        '<div class="disclaimer-box">⚠️ <b>Academic Demo Only:</b> This tool is not intended for clinical diagnosis. Consult an ophthalmologist for medical advice.</div>',
        unsafe_allow_html=True
    )

# Main Hero Header
st.markdown('<div class="hero-title">Human Eye Disease Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Upload a retinal OCT image to classify it across <b>CNV</b>, <b>DME</b>, <b>DRUSEN</b>, and <b>NORMAL</b> using deep learning.</div>',
    unsafe_allow_html=True
)

# Upload Section
uploaded_file = st.file_uploader(
    "Upload a retinal scan (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    help="Images are automatically resized to 224×224 RGB before inference."
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Analyzing retinal scan..."):
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_batch, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        pred_label = CLASS_NAMES[pred_idx]
        confidence = float(preds[pred_idx]) * 100
        info = CLASS_INFO[pred_label]

    col_img, col_res = st.columns([1.05, 1], gap="large")

    with col_img:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("#### Uploaded Scan")
        st.image(image, use_container_width=True)
        st.caption(f"File: `{uploaded_file.name}` • Original size: `{image.size[0]}×{image.size[1]} px`")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_res:
        badge_class = "badge-normal" if info["is_normal"] else "badge-alert"
        badge_text = "Healthy Scan" if info["is_normal"] else "Condition Detected"

        st.markdown(
            f"""
            <div class="glass-card">
                <div class="result-badge {badge_class}">{badge_text}</div>
                <div class="result-label">{pred_label} — {confidence:.2f}%</div>
                <div style="color:#94a3b8; font-weight:600; margin-bottom:0.4rem;">{info['full_name']}</div>
                <p class="result-desc">{info['desc']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Class probabilities card
        bars_html = '<div class="glass-card"><h4 style="margin-top:0; margin-bottom:1rem;">Class Probabilities</h4>'
        sorted_indices = np.argsort(preds)[::-1]
        for idx in sorted_indices:
            label = CLASS_NAMES[idx]
            prob_pct = float(preds[idx]) * 100
            color = CLASS_INFO[label]["color"]
            bars_html += f"""
            <div class="prob-row">
                <div class="prob-header">
                    <span><b>{label}</b> <span style="color:#94a3b8; font-size:0.82rem;">({CLASS_INFO[label]['full_name']})</span></span>
                    <span><b>{prob_pct:.2f}%</b></span>
                </div>
                <div class="prob-track">
                    <div class="prob-fill" style="width:{prob_pct:.2f}%; background:{color};"></div>
                </div>
            </div>
            """
        bars_html += '</div>'
        st.markdown(bars_html, unsafe_allow_html=True)

else:
    # Empty state prompt
    st.markdown(
        """
        <div class="glass-card" style="text-align:center; padding: 3rem 1.5rem;">
            <div style="font-size: 2.8rem; margin-bottom: 0.5rem;">🔬</div>
            <h3 style="margin-bottom: 0.4rem; color: #f8fafc;">Ready for Analysis</h3>
            <p style="color: #94a3b8; max-width: 520px; margin: 0 auto;">
                Drag and drop a retinal image above to view the full-size scan preview, predicted condition, confidence score, and probability breakdown.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
