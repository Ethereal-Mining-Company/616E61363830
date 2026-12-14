import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

import pandas as pd
import mlflow
from mlflow import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import skops.io as sio

try:
    from config_wine import settings
except ModuleNotFoundError:
    code_root = os.path.dirname(current_dir)
    if code_root not in sys.path:
        sys.path.append(code_root)
    from config_wine import settings

class WinePipeline:

    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if not os.path.exists(os.path.join(self.base_dir, "config.yaml")):
            self.base_dir = os.path.abspath(os.getcwd())
            if not os.path.exists(os.path.join(self.base_dir, "config.yaml")):
                self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.artifacts_dir = os.path.join(self.base_dir, settings.ARTIFACTS_DIRECTORY)
        os.makedirs(self.artifacts_dir, exist_ok=True)

    def train(self):
        RUN_ON_AWS_CLOUD = True
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        
        if not RUN_ON_AWS_CLOUD or not tracking_uri or "arn:aws" not in tracking_uri:
            local_mlruns_path = os.path.join(self.base_dir, "mlruns")
            tracking_uri = f"file:///{local_mlruns_path.replace(os.sep, '/')}"
            os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
            os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
            for aws_var in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_DEFAULT_REGION"]:
                os.environ.pop(aws_var, None)
                
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(settings.PROJECT_NAME)
        
        data_path = os.path.join(self.base_dir, settings.DATA_SOURCE_PATH)
        if not os.path.exists(data_path):
            data_path = os.path.join(os.environ.get("SM_CHANNEL_TRAIN", "."), "winequality-red.csv")
            
        df = pd.read_csv(data_path, sep=settings.DATA_SEPARATOR)
        df.columns = df.columns.str.strip().str.replace('"', '', regex=False).str.replace("'", "", regex=False).str.replace(" ", "_", regex=False)
        
        X = df[settings.FEATURE_NAMES]
        y = df.iloc[:, -1]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=settings.TEST_SPLIT_RATIO, random_state=settings.EVALUATION_SEED)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        with mlflow.start_run(run_name="wine_regression_execution"):
            mlflow.log_params({"test_split_ratio": settings.TEST_SPLIT_RATIO, "evaluation_seed": settings.EVALUATION_SEED})
            model = LinearRegression()
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            r2 = float(r2_score(y_test, y_pred))
            mlflow.log_metric("R2_Score", r2)
            sklearn.log_model(model, artifact_path="wine_regression_model")
            
            output_model_dir = os.environ.get("SM_MODEL_DIR", self.artifacts_dir)
            sio.dump(scaler, os.path.join(output_model_dir, settings.SCALER_FILE))
            sio.dump(model, os.path.join(output_model_dir, settings.MODEL_FILE))

if __name__ == "__main__":
    WinePipeline().train()
