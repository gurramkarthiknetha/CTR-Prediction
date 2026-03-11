"""
Streamlit web application for CTR Prediction.

Run with:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# ---------------------------------------------------------------------------
# Path setup — allow running from project root or from app/ directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "saved_models")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CTR Prediction",
    page_icon="📊",
    layout="centered",
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("📊 Click-Through Rate Prediction")
st.markdown(
    """
    Predict the probability that a user will **click on an advertisement**
    based on device, banner, and temporal features.

    This app uses an ensemble model trained on the
    [Avazu CTR dataset](https://www.kaggle.com/c/avazu-ctr-prediction).
    """
)

st.divider()

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

@st.cache_resource
def load_saved_model():
    """Load the best saved model from the models directory."""
    # Try to find any saved model
    if not os.path.exists(MODELS_DIR):
        return None

    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".joblib")]
    if not model_files:
        return None

    # Prefer the best model
    for preferred in ["best_ensemble_", "best_model_", "tuned_"]:
        matches = [f for f in model_files if f.startswith(preferred)]
        if matches:
            path = os.path.join(MODELS_DIR, matches[0])
            return joblib.load(path)

    # Fallback: load the first available model
    path = os.path.join(MODELS_DIR, model_files[0])
    return joblib.load(path)


model = load_saved_model()

# ---------------------------------------------------------------------------
# Sidebar — user inputs
# ---------------------------------------------------------------------------
st.sidebar.header("🔧 Input Features")

device_type = st.sidebar.selectbox(
    "Device Type",
    options=[0, 1, 2, 3, 4, 5],
    format_func=lambda x: {
        0: "0 — Unknown", 1: "1 — Mobile", 2: "2 — PC",
        3: "3 — Connected TV", 4: "4 — Tablet", 5: "5 — Other",
    }.get(x, str(x)),
    index=1,
)

banner_pos = st.sidebar.selectbox(
    "Banner Position",
    options=[0, 1, 2, 3, 4, 5, 7],
    index=0,
)

site_category = st.sidebar.text_input(
    "Site Category (hex hash)",
    value="28905ebd",
    help="8-character hex code from the Avazu dataset (e.g. 28905ebd).",
)

hour = st.sidebar.slider("Hour of Day", min_value=0, max_value=23, value=12)

# ---------------------------------------------------------------------------
# Feature vector construction
# ---------------------------------------------------------------------------
# Build a minimal feature set matching what the trained model expects.
# If no saved model is found, we demonstrate with a placeholder prediction.

def build_features(device_type, banner_pos, site_category, hour):
    """Construct a feature DataFrame for a single prediction."""
    features = {
        "C1": 1005,
        "banner_pos": banner_pos,
        "device_type": device_type,
        "device_conn_type": 0,
        "C14": 15707,
        "C15": 320,
        "C16": 50,
        "C17": 1722,
        "C18": 0,
        "C19": 35,
        "C20": -1,
        "C21": 79,
        # Engineered features
        "hour_of_day": hour,
        "day": 21,
        "weekday": pd.Timestamp.now().weekday(),
        "is_weekend": 1 if pd.Timestamp.now().weekday() >= 5 else 0,
        # Interaction features (label-encoded placeholders)
        "device_banner": hash(f"{device_type}_{banner_pos}") % 100,
        "site_device": hash(f"{site_category}_{device_type}") % 100,
        # Statistical features (reasonable defaults)
        "device_type_ctr": 0.17,
        "site_category_ctr": 0.17,
        "banner_pos_ctr": 0.17,
        # Frequency-encoded
        "site_category_freq": 0.05,
        "app_category_freq": 0.05,
        "device_type_freq": 0.30,
        "banner_pos_freq": 0.50,
        # Target-encoded
        "site_category_target_enc": 0.17,
        "app_category_target_enc": 0.17,
        "device_type_target_enc": 0.17,
        "banner_pos_target_enc": 0.17,
        # ID-derived (label-encoded)
        "site_id": hash(site_category) % 5000,
        "site_domain": hash(site_category) % 5000,
        "site_category": hash(site_category) % 50,
        "app_id": 0,
        "app_domain": 0,
        "app_category": 0,
        "device_id": 0,
        "device_ip": 0,
        "device_model": 0,
    }
    return pd.DataFrame([features])


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
st.subheader("Prediction")

if st.button("🔮 Predict Click Probability", use_container_width=True):
    feat_df = build_features(device_type, banner_pos, site_category, hour)

    if model is not None:
        try:
            # Align columns to model's expected features
            if hasattr(model, "feature_names_in_"):
                expected = list(model.feature_names_in_)
                for col in expected:
                    if col not in feat_df.columns:
                        feat_df[col] = 0
                feat_df = feat_df[expected]

            prob = model.predict_proba(feat_df)[0][1]
        except Exception as e:
            st.warning(f"Model prediction issue: {e}. Using fallback.")
            prob = 0.17  # dataset base rate fallback
    else:
        st.info(
            "No saved model found in `models/saved_models/`. "
            "Train a model first using `src/train_models.py`. "
            "Showing a demo prediction."
        )
        # Heuristic demo prediction
        base = 0.17
        hour_effect = 0.02 * np.sin(2 * np.pi * hour / 24)
        prob = np.clip(base + hour_effect, 0.01, 0.99)

    # Display result
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Click Probability", f"{prob:.2%}")
    with col2:
        label = "Likely Click" if prob > 0.5 else "Unlikely Click"
        st.metric("Prediction", label)

    st.progress(float(prob))

    st.caption(
        f"**Inputs:** device_type={device_type}, banner_pos={banner_pos}, "
        f"site_category={site_category}, hour={hour}"
    )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.markdown(
    """
    <div style="text-align: center; color: grey; font-size: 0.85em;">
        CTR Prediction — Ensemble Models & Feature Engineering
    </div>
    """,
    unsafe_allow_html=True,
)
