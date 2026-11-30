import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Predictive Maintenance Dashboard", page_icon="⚙️", layout="wide")

# Simple CSS for status cards
st.markdown(
    """
    <style>
    .status-card, .zone-card { border-radius: 0.75rem; padding: 1rem 1.25rem; border: 1px solid; margin-bottom: 0.5rem; }
    .status-card h3, .zone-card h4 { margin: 0 0 0.4rem 0; }
    .status-card p, .zone-card p { margin: 0.2rem 0; }
    .healthy { color:#14532d; background:#f0fdf4; border-color:#86efac; }
    .warning { color:#713f12; background:#fffbeb; border-color:#fcd34d; }
    .critical { color:#7f1d1d; background:#fef2f2; border-color:#fca5a5; }
    .status-label { font-size:1.35rem; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI‑Based Early Machine Failure Detection")
st.caption(
    "Remaining Useful Life (RUL) estimates for NASA C‑MAPSS FD001 simulated turbofan engines"
)

# ---------------------------------------------------------------------------
# Helper: call the FastAPI backend
# ---------------------------------------------------------------------------
def get_prediction(engine_id: int, df: pd.DataFrame) -> dict:
    """Send a DataFrame of sensor values to the backend and return the prediction dict.
    The payload format matches the Pydantic model defined in backend/api.py.
    """
    payload = {
        "engine_id": int(engine_id),
        "data": df.to_dict(orient="records"),
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()["prediction"]
    except requests.RequestException as exc:
        st.error(f"❗️ Could not reach prediction service: {exc}")
        st.stop()

# ---------------------------------------------------------------------------
# Data loading utilities
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading test data…")
def load_test_data() -> pd.DataFrame:
    column_names = (
        ["unit_nr", "time_cycles", "setting_1", "setting_2", "setting_3"]
        + [f"s_{i}" for i in range(1, 22)]
    )
    return pd.read_csv(
        "dataset/test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=column_names,
    )

# Load once
test_df = load_test_data()
features = joblib.load("models/feature_list.pkl")

# ---------------------------------------------------------------------------
# Sidebar – engine selection
# ---------------------------------------------------------------------------
engine_ids = sorted(test_df["unit_nr"].unique())
engine_id = st.sidebar.selectbox("Select test engine", engine_ids)

# ---------------------------------------------------------------------------
# Prepare data for the selected engine
# ---------------------------------------------------------------------------
raw_engine = test_df.loc[test_df["unit_nr"] == engine_id].copy()
engine_features_df = raw_engine[features].reset_index(drop=True)

# ---------------------------------------------------------------------------
# Get prediction from backend
# ---------------------------------------------------------------------------
prediction = get_prediction(engine_id, engine_features_df)
predicted_rul = prediction["rul"]
status = prediction["health_status"]

# Map status to CSS class and explanations
if status == "Healthy":
    status_class = "healthy"
    explanation = "More than 50 predicted operating cycles remain."
    recommendation = "Continue routine monitoring."
elif status == "Warning":
    status_class = "warning"
    explanation = "Between 20 and 50 predicted operating cycles remain."
    recommendation = "Plan an inspection and monitor sensor trends."
else:
    status_class = "critical"
    explanation = "20 or fewer predicted operating cycles remain."
    recommendation = "Prioritize an inspection and review maintenance actions."

# ---------------------------------------------------------------------------
# UI – health assessment
# ---------------------------------------------------------------------------
st.subheader(f"Engine {engine_id} health assessment")
col_rul, col_status = st.columns([1, 2])
col_rul.metric("Estimated remaining useful life", f"{predicted_rul:.1f} cycles")
col_status.markdown(
    f"""
    <div class=\"status-card {status_class}\">
        <div class=\"status-label\">{status}</div>
        <p>{explanation}</p>
        <p><strong>Suggested action:</strong> {recommendation}</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "RUL is measured in dataset operating cycles, not hours or days. "
    "Health labels use demonstration thresholds and are not maintenance guarantees."
)

# ---------------------------------------------------------------------------
# UI – health status guide
# ---------------------------------------------------------------------------
st.subheader("Health status guide")
guide_cols = st.columns(3)
guide = [
    ("Healthy", "> 50 cycles", "Routine monitoring", "healthy"),
    ("Warning", "20 < RUL ≤ 50 cycles", "Plan an inspection", "warning"),
    ("Critical", "≤ 20 cycles", "Prioritize an inspection", "critical"),
]
for col, (label, thresh, action, css) in zip(guide_cols, guide):
    col.markdown(
        f"""
        <div class=\"zone-card {css}\">
            <h4>{label}</h4>
            <p><strong>{thresh}</strong></p>
            <p>{action}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# UI – sensor trends
# ---------------------------------------------------------------------------
st.subheader("Sensor trends")
available_sensors = [c for c in test_df.columns if c.startswith("s_")]
selected_sensors = st.multiselect(
    "Choose sensors to display",
    options=available_sensors,
    default=["s_2", "s_4", "s_11", "s_15"],
)
st.caption(
    "Values are raw sensor readings across operating cycles. "
    "Sensor ranges differ, so compare each sensor's trend rather than line heights."
)
if selected_sensors:
    sensor_trends = raw_engine.set_index("time_cycles")[selected_sensors]
    st.line_chart(sensor_trends)
else:
    st.info("Select at least one sensor to display its trend.")

# ---------------------------------------------------------------------------
# UI – sensor heatmap
# ---------------------------------------------------------------------------
if selected_sensors:
    st.subheader("Sensor Heatmap")
    fig_heat, ax_heat = plt.subplots(figsize=(8, 4))
    sns.heatmap(raw_engine[selected_sensors].T, cmap="viridis", ax=ax_heat)
    ax_heat.set_xlabel("Time Cycle")
    ax_heat.set_ylabel("Sensor")
    st.pyplot(fig_heat)

# ---------------------------------------------------------------------------
# UI – fleet‑wide RUL distribution (calls backend for each engine)
# ---------------------------------------------------------------------------
st.subheader("Fleet‑wide RUL Distribution")
all_rul = []
for eng in test_df["unit_nr"].unique():
    eng_df = test_df.loc[test_df["unit_nr"] == eng, features].reset_index(drop=True)
    eng_pred = get_prediction(eng, eng_df)["rul"]
    all_rul.append(eng_pred)
fig_hist, ax_hist = plt.subplots()
ax_hist.hist(all_rul, bins=20, edgecolor="black")
ax_hist.set_xlabel("Predicted RUL (cycles)")
ax_hist.set_ylabel("Number of Engines")
ax_hist.set_title("Histogram of Predicted RUL across test engines")
st.pyplot(fig_hist)
