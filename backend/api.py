# backend/api.py
"""FastAPI service that wraps the ML model for the Machine Failure Prediction app.
Endpoints:
- GET /health          → simple health check
- POST /predict        → accepts JSON with sensor data, returns RUL and health status
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any
import pandas as pd

# Import the model utilities we created earlier
from .model import predict

app = FastAPI(title="Machine Failure Prediction API", version="0.1.0")

class SensorPayload(BaseModel):
    """Payload for a single engine's sensor readings.
    The client should send a list of rows, each row being a dict mapping sensor names
    (e.g., "s_1", "s_2", ...) to numeric values.
    """
    engine_id: int = Field(..., description="Engine identifier (unit_nr)")
    data: List[Dict[str, Any]] = Field(..., description="List of sensor readings for consecutive cycles")
    
    @validator("data")
    def non_empty(cls, v):
        if not v:
            raise ValueError("'data' must contain at least one row of sensor readings")
        return v

@app.get("/health")
def health_check():
    """Simple health‑check endpoint used by the Streamlit UI before sending predictions."""
    return {"status": "ok"}

@app.post("/predict")
def predict_endpoint(payload: SensorPayload):
    """Run the ML model on the supplied sensor series.
    Returns a JSON with RUL, health status and the raw prediction value.
    """
    try:
        # Convert list of dicts into a DataFrame
        df = pd.DataFrame(payload.data)
        # The model utility expects column names exactly as in training (e.g., "s_1" … "s_21")
        result = predict(df)
        return {"engine_id": payload.engine_id, "prediction": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
