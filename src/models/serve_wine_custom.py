import os
import joblib
import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, HTTPException, Request

app = FastAPI(title="Wine Quality SageMaker Inference")

with open("config.yaml", "r") as file:
    config_data = yaml.safe_load(file)
    MODEL_FILENAME = config_data["wine_app_settings"]["sagemaker_model_filename"]
    EXPECTED_FEATURES = len(config_data["wine_app_settings"]["feature_names"])

MODEL_PATH = os.path.join("/opt/ml/model", MODEL_FILENAME)
artifacts = None

def get_artifacts():
    global artifacts
    if artifacts is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"Model artifact not found at {MODEL_PATH}")
        artifacts = joblib.load(MODEL_PATH)
    return artifacts

@app.get("/ping")
async def ping():
    try:
        get_artifacts()
        return {"status": "healthy"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/invocations")
async def invocations(request: Request):
    try:
        payload = await request.json()
        data = np.array(payload, dtype=float)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[1] != EXPECTED_FEATURES:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {EXPECTED_FEATURES} features, got {data.shape[1]}"
            )
        bundle = get_artifacts()
        scaled_data = bundle["scaler"].transform(data)
        predictions = bundle["model"].predict(scaled_data)
        return predictions.tolist()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
