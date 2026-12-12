import os
import json
import numpy as np
import skops.io as sio
from config import settings

class SecureInferencePipeline:

    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        m_path = os.path.join(base_dir, settings.ARTIFACTS_DIRECTORY, settings.MODEL_FILE)
        s_path = os.path.join(base_dir, settings.ARTIFACTS_DIRECTORY, settings.SCALER_FILE)
        l_path = os.path.join(base_dir, settings.ARTIFACTS_DIRECTORY, settings.LABEL_MAPPING_FILE)

        if os.path.exists(l_path):
            with open(l_path, "r") as file:
                self.label_mapping = json.load(file)
        else:
            self.label_mapping = {"4": "Malignant (Cancerous)", "2": "Benign (Non-Cancerous)"}

        self.scaler = sio.load(s_path, trusted=settings.ALLOWED_TYPES) if os.path.exists(s_path) else None
        self.model = sio.load(m_path, trusted=settings.ALLOWED_TYPES) if os.path.exists(m_path) else None

    def predict(self, raw_features: list) -> dict:
        if not self.model:
            return {"status": "Error", "message": "Model artifacts uninitialized."}

        data = np.array(raw_features).reshape(1, -1)
        if self.scaler:
            data = self.scaler.transform(data)

        prediction_key = str(int(self.model.predict(data)[0]))
        result_label = self.label_mapping.get(prediction_key, "Unknown Classification")

        return {
            "interpretation": result_label,
            "features_evaluated": len(raw_features)
        }

inference_engine = SecureInferencePipeline()
