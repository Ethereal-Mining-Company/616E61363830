import os
import numpy as np
import skops.io as sio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from config_wine import settings

app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION)

class WineDataPayload(BaseModel):
    features: list[float]

    @field_validator("features")
    @classmethod
    def validate_features_length(cls, v: list[float]) -> list[float]:
        required_length = len(settings.FEATURE_NAMES)
        if len(v) != required_length:
            raise ValueError(f"Features list must contain exactly {required_length} elements.")
        return v

class InferenceEngine:

    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        s_path = os.path.join(base_dir, settings.ARTIFACTS_DIRECTORY, settings.SCALER_FILE)
        m_path = os.path.join(base_dir, settings.ARTIFACTS_DIRECTORY, settings.MODEL_FILE)
        self.scaler = sio.load(s_path, trusted=settings.ALLOWED_TYPES)
        self.model = sio.load(m_path, trusted=settings.ALLOWED_TYPES)

    def predict(self, raw_features: list) -> dict:
        data = np.array(raw_features).reshape(1, -1)
        scaled_data = self.scaler.transform(data)
        prediction = self.model.predict(scaled_data)[0]
        return {"predicted_quality": float(prediction)}

engine = InferenceEngine()

@app.post(f"{settings.API_PREFIX}/predict")
async def process_api_request(payload: WineDataPayload):
    return engine.predict(payload.features)

@app.get("/test")
async def test_browser():
    mock_features = [7.4, 0.7, 0.0, 1.9, 0.076, 11.0, 34.0, 0.9978, 3.51, 0.56, 9.4]
    return engine.predict(mock_features)
