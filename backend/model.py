# backend/model.py
"""Model loading and prediction utilities for the Machine Failure Prediction service.

- Loads the TensorFlow model saved in `models/` (assumed to be `model.h5`).
- Loads a `joblib` scaler stored in `models/scaler.joblib`.
- Provides a `predict` function that takes a pandas DataFrame of sensor readings
  and returns a dict with `rul`, `health_status`, and optionally the raw prediction.
"""

import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

# Paths are relative to the project root
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best_lstm_rul.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "minmax_scaler.pkl")

FEATURE_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "feature_list.pkl")
WINDOW = 30

@lru_cache(maxsize=1)
def load_model() -> tf.keras.Model:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH)

@lru_cache(maxsize=1)
def load_scaler() -> object:
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}")
    return joblib.load(SCALER_PATH)

@lru_cache(maxsize=1)
def load_features() -> list:
    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(f"Feature list not found at {FEATURE_PATH}")
    return joblib.load(FEATURE_PATH)

def _preprocess(df: pd.DataFrame) -> np.ndarray:
    """Select the right feature columns, scale, pad/trim to WINDOW, add batch dim."""
    features = load_features()
    # Keep only the columns the model was trained on (drop any extras)
    df = df[[c for c in features if c in df.columns]]
    scaler = load_scaler()
    scaled = scaler.transform(df.values)
    if scaled.shape[0] < WINDOW:
        pad = np.zeros((WINDOW - scaled.shape[0], scaled.shape[1]))
        scaled = np.vstack([pad, scaled])
    else:
        scaled = scaled[-WINDOW:]
    return np.expand_dims(scaled, axis=0)

def predict(df: pd.DataFrame) -> dict:
    """Run inference; returns RUL, health_status, and raw prediction value."""
    model = load_model()
    X = _preprocess(df)
    raw_pred = float(model.predict(X, verbose=0)[0][0])
    if raw_pred > 50:
        status = "Healthy"
    elif raw_pred > 20:
        status = "Warning"
    else:
        status = "Critical"
    return {"rul": raw_pred, "health_status": status, "raw": raw_pred}
