import os
import json
import yaml
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
import config
from models.train_factory import EnterprisePipelineMatrix

def load_quiz_settings():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    yaml_path = os.path.join(base_dir, "config_quiz.yaml")
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)
    data = {**raw.get("app_settings", {}), **raw.get("data_pipeline", {}), "EVALUATION_QUEUE": raw.get("evaluation_queue", [])}
    return config.EnterpriseConfig(**data)

config.settings = load_quiz_settings()

class QuizPipelineMatrix(EnterprisePipelineMatrix):
    def _fetch_data(self) -> pd.DataFrame:
        path = os.path.join(self.base_dir, config.settings.DATA_SOURCE_PATH)
        return pd.read_csv(path).dropna()

    def execute_matrix(self, target_model_name: str | None = None) -> pd.DataFrame:
        df = self._fetch_data()
        X = np.asarray(df[["math score", "reading score", "writing score"]])
        le = LabelEncoder()
        y = le.fit_transform(np.asarray(df["race/ethnicity"]))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.settings.TEST_SPLIT_RATIO, random_state=config.settings.EVALUATION_SEED
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = LogisticRegression(**config.settings.EVALUATION_QUEUE[0].get("params", {}))
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        sio.dump(scaler, os.path.join(self.artifacts_dir, config.settings.SCALER_FILE))
        sio.dump(model, os.path.join(self.artifacts_dir, config.settings.MODEL_FILE))

        label_map = {str(i): str(label) for i, label in enumerate(le.classes_)}
        with open(os.path.join(self.artifacts_dir, config.settings.LABEL_MAPPING_FILE), "w") as f:
            json.dump(label_map, f)

        return pd.DataFrame([{
            "Model": config.settings.EVALUATION_QUEUE[0]["name"],
            "Accuracy": f"{accuracy_score(y_test, y_pred):.2%}",
            "F1-Score": f"{f1_score(y_test, y_pred, average='weighted'):.2%}"
        }])

if __name__ == "__main__":
    print(QuizPipelineMatrix().execute_matrix())
