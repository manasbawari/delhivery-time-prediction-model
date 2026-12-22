# %% [markdown]
# # Phase 6 (Optional UI): Streamlit Delivery ETA Estimator
# Interactive web interface powered by the serialized `delivery_eta_pipeline.joblib`.

# %%
import sys
from pathlib import Path

PROJECT_ROOT = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.config import FEATURE_COLUMNS, MODEL_PATH

# %%
# Page setup and pipeline loader
st.set_page_config(page_title="Delhivery ETA Predictor", layout="centered")
st.title("Delivery Time Prediction (Delhivery Pipeline)")
st.write(
    "Estimate actual trip transit duration in minutes using our trained "
    "Scikit-Learn & XGBoost pipeline."
)


@st.cache_resource
def load_pipeline():
    """Load the serialized preprocessing + ML pipeline from disk."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


pipeline = load_pipeline()
if pipeline is None:
    st.error(
        f"Model artifact not found at `{MODEL_PATH}`. "
        "Run `src/03_train_model.py` first."
    )
    st.stop()

# %%
# User input form (7 operational inputs; avg_osrm_speed derived internally)
with st.form("eta_form"):
    col1, col2 = st.columns(2)

    with col1:
        route_type = st.selectbox("Route Type", options=["Carting", "FTL"])
        osrm_time = st.number_input("OSRM Estimated Time (mins)", min_value=1.0, value=60.0)
        osrm_distance = st.number_input("OSRM Route Distance (km)", min_value=0.5, value=45.0)
        actual_distance = st.number_input(
            "Origin-Destination Distance (km)", min_value=0.5, value=38.0
        )

    with col2:
        creation_hour = st.slider("Trip Creation Hour (0-23)", min_value=0, max_value=23, value=14)
        is_weekend = st.selectbox(
            "Weekend Dispatch?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
        )
        is_same_state = st.selectbox(
            "Same State Delivery?", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No"
        )

    submitted = st.form_submit_button("Predict Delivery Time")

# %%
# Run prediction and compare against raw OSRM estimate
if submitted:
    avg_osrm_speed = osrm_distance / osrm_time
    input_df = pd.DataFrame(
        [
            {
                "route_type": route_type,
                "osrm_time": osrm_time,
                "osrm_distance": osrm_distance,
                "actual_distance_to_destination": actual_distance,
                "creation_hour": creation_hour,
                "is_weekend": is_weekend,
                "is_same_state": is_same_state,
                "avg_osrm_speed": avg_osrm_speed,
            }
        ]
    )[FEATURE_COLUMNS]

    predicted_mins = float(pipeline.predict(input_df)[0])
    delay_delta = predicted_mins - osrm_time

    st.success(f"**Predicted Actual Delivery Time:** {predicted_mins:.1f} minutes ({predicted_mins / 60:.2f} hrs)")
    st.metric(
        label="Predicted vs. Raw OSRM Baseline",
        value=f"{predicted_mins:.1f} mins",
        delta=f"{delay_delta:+.1f} mins over OSRM",
    )
