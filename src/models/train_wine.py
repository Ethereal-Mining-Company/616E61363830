import os
import json
import datetime
import uuid
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from config_wine import settings

class WinePipeline:

    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.artifacts_dir = os.path.join(self.base_dir, settings.ARTIFACTS_DIRECTORY)
        self.logs_dir = os.path.join(self.base_dir, settings.LOGS_DIRECTORY)
        os.makedirs(self.artifacts_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

    def train(self):
        data_path = os.path.join(self.base_dir, settings.DATA_SOURCE_PATH)
        df = pd.read_csv(data_path, sep=settings.DATA_SEPARATOR)
        
        df.columns = (
            df.columns
            .str.strip()
            .str.replace('"', '', regex=False)
            .str.replace("'", "", regex=False)
            .str.replace(" ", "_", regex=False)
        )
        
        X = df[settings.FEATURE_NAMES]
        y = df.iloc[:, -1]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=settings.TEST_SPLIT_RATIO, 
            random_state=settings.EVALUATION_SEED
        )
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        r2 = float(r2_score(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        
        sio.dump(scaler, os.path.join(self.artifacts_dir, settings.SCALER_FILE))
        sio.dump(model, os.path.join(self.artifacts_dir, settings.MODEL_FILE))
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        run_uuid = str(uuid.uuid4())
        
        eval_metrics_map = {
            "Run_ID": run_uuid,
            "Timestamp": timestamp,
            "Model_Name": "wine_linear_regression",
            "Sklearn_Class": "sklearn.linear_model._base.LinearRegression",
            "Hyperparameters": json.dumps({"fit_intercept": True}),
            "Accuracy": round(r2, 4),
            "Precision": 0.0,
            "Recall_Sensitivity": round(rmse, 4),
            "Specificity": 0.0,
            "F1-Score": round(r2, 4),
            "Confusion_Matrix_TN_FP_FN_TP": "[0, 0, 0, 0]",
            "Is_Deployed_Champion": True
        }
        
        filtered_log_entry = {key: eval_metrics_map.get(key, None) for key in settings.LOG_METRICS}
        df_new_logs = pd.DataFrame([filtered_log_entry])
        log_file_path = os.path.join(self.logs_dir, settings.EXPERIMENT_LOG_FILENAME)
        
        if os.path.exists(log_file_path):
            df_existing = pd.read_csv(log_file_path)
            df_combined = pd.concat([df_existing, df_new_logs], ignore_index=True)
            df_combined = df_combined[settings.LOG_METRICS]
            df_combined.to_csv(log_file_path, index=False)
        else:
            df_new_logs = df_new_logs[settings.LOG_METRICS]
            df_new_logs.to_csv(log_file_path, index=False)

if __name__ == "__main__":
    WinePipeline().train()
