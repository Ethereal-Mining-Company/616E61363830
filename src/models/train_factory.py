import os
import json
import datetime
import importlib
import uuid
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import config

class EnterprisePipelineMatrix:

    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.artifacts_dir = os.path.join(self.base_dir, config.settings.ARTIFACTS_DIRECTORY)
        self.logs_dir = os.path.join(self.base_dir, config.settings.LOGS_DIRECTORY)
        os.makedirs(self.artifacts_dir, exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

    def _fetch_data(self) -> pd.DataFrame:
        raw_path = config.settings.DATA_SOURCE_PATH
        parsed_url = urlparse(raw_path)

        if parsed_url.scheme == "s3":
            import boto3
            import io
            bucket_name = parsed_url.netloc
            s3_key = parsed_url.path.lstrip("/")
            print(config.settings.LOG_TEMPLATE_FETCH_CLOUD.format(bucket=bucket_name, key=s3_key))
            s3_client = boto3.client("s3")
            response = s3_client.get_object(Bucket=bucket_name, Key=s3_key)
            return pd.read_csv(io.BytesIO(response["Body"].read()), header=None, na_values="?")
        else:
            local_full_path = os.path.abspath(os.path.join(self.base_dir, raw_path)) if not os.path.isabs(raw_path) else raw_path
            print(config.settings.LOG_TEMPLATE_FETCH_LOCAL.format(path=local_full_path))
            if not os.path.exists(local_full_path):
                raise FileNotFoundError(f"Local data target missing at: {local_full_path}")
            return pd.read_csv(local_full_path, header=None, na_values="?")

    def execute_matrix(self, target_model_name: str | None = None) -> pd.DataFrame:
        dataframe = self._fetch_data().dropna()
        X = dataframe.iloc[:, 1:-1].values
        y = dataframe.iloc[:, -1].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=config.settings.TEST_SPLIT_RATIO,
            random_state=config.settings.EVALUATION_SEED
        )

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        best_metric_value = 0.0
        champion_name = "None"
        matrix_results = []
        log_entries = []
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for model_config in config.settings.EVALUATION_QUEUE:
            display_name = model_config.get("name", model_config["class"])

            if target_model_name and display_name != target_model_name:
                continue

            module_name = model_config["module"]
            class_name = model_config["class"]
            hyperparameters = model_config.get("params", {})

            try:
                root_package = "xgboost" if "xgboost" in module_name or module_name == "sklearn" and class_name == "XGBClassifier" else "sklearn"
                
                if root_package == "xgboost":
                    sklearn_module = importlib.import_module("xgboost.sklearn")
                else:
                    sklearn_module = importlib.import_module(f"sklearn.{module_name}")
                    
                model_constructor = getattr(sklearn_module, class_name)
                model_instance = model_constructor(**hyperparameters)

                y_train_working, y_test_working = y_train, y_test
                if class_name == "XGBClassifier":
                    y_train_working = np.where(y_train == 2, 0, 1)
                    y_test_working = np.where(y_test == 2, 0, 1)

                model_instance.fit(X_train_scaled, y_train_working)
                y_pred = model_instance.predict(X_test_scaled)

                accuracy = accuracy_score(y_test_working, y_pred)
                pos_label_value = 1 if class_name == "XGBClassifier" else 4

                precision = precision_score(y_test_working, y_pred, pos_label=pos_label_value, zero_division=0)
                recall = recall_score(y_test_working, y_pred, pos_label=pos_label_value, zero_division=0)
                f1 = f1_score(y_test_working, y_pred, pos_label=pos_label_value, zero_division=0)

                true_negatives, false_positives, false_negatives, true_positives = confusion_matrix(y_test_working, y_pred).ravel()
                specificity = true_negatives / (true_negatives + false_positives) if (true_negatives + false_positives) > 0 else 0

                run_uuid = str(uuid.uuid4())

                eval_metrics_map = {
                    "Run_ID": run_uuid,
                    "Timestamp": timestamp,
                    "Model_Name": display_name,
                    "Model": display_name,
                    "Sklearn_Class": f"{root_package}.{module_name}.{class_name}" if root_package != "xgboost" else f"xgboost.sklearn.{class_name}",
                    "Hyperparameters": json.dumps(hyperparameters),
                    "Accuracy": f"{accuracy * 100:.2f}%" if "Model" in config.settings.DISPLAY_METRICS else round(float(accuracy), 4),
                    "Precision": f"{precision * 100:.2f}%" if "Model" in config.settings.DISPLAY_METRICS else round(float(precision), 4),
                    "Recall": f"{recall * 100:.2f}%",
                    "Recall_Sensitivity": round(float(recall), 4),
                    "Specificity": f"{specificity * 100:.2f}%" if "Model" in config.settings.DISPLAY_METRICS else round(float(specificity), 4),
                    "F1-Score": f"{f1 * 100:.2f}%" if "Model" in config.settings.DISPLAY_METRICS else round(float(f1), 4),
                    "Confusion_Matrix": f"[{true_negatives}, {false_positives}, {false_negatives}, {true_positives}]",
                    "Confusion_Matrix_TN_FP_FN_TP": f"[{true_negatives}, {false_positives}, {false_negatives}, {true_positives}]",
                    "Is_Deployed_Champion": False
                }

                filtered_log_entry = {key: eval_metrics_map.get(key, None) for key in config.settings.LOG_METRICS}
                log_entries.append(filtered_log_entry)

                filtered_display_entry = {key: eval_metrics_map.get(key, None) for key in config.settings.DISPLAY_METRICS}
                matrix_results.append(filtered_display_entry)

                target_score = f1 if config.settings.CHAMPION_OPTIMIZATION_METRIC == "F1-Score" else float(accuracy)
                if target_score > best_metric_value:
                    best_metric_value = target_score
                    sio.dump(scaler, os.path.join(self.artifacts_dir, config.settings.SCALER_FILE))
                    sio.dump(model_instance, os.path.join(self.artifacts_dir, config.settings.MODEL_FILE))
                    champion_name = display_name

                    unique_indices = [int(val) for val in np.unique(y_test_working)]
                    label_map = {str(val): "Malignant (Cancerous)" if val in [4, 1] else "Benign (Non-Cancerous)" for val in unique_indices}
                    with open(os.path.join(self.artifacts_dir, config.settings.LABEL_MAPPING_FILE), "w") as f:
                        json.dump(label_map, f)

            except Exception as exception:
                print(config.settings.LOG_TEMPLATE_SKIP_MODEL.format(name=display_name, error=str(exception)))

        for log in log_entries:
            if log.get("Model_Name") == champion_name:
                log["Is_Deployed_Champion"] = True

        if log_entries:
            log_file_path = os.path.join(self.logs_dir, config.settings.EXPERIMENT_LOG_FILENAME)
            df_new_logs = pd.DataFrame(log_entries)
            if os.path.exists(log_file_path):
                df_existing = pd.read_csv(log_file_path)
                df_combined = pd.concat([df_existing, df_new_logs], ignore_index=True)
                df_combined = df_combined[config.settings.LOG_METRICS]
                df_combined.to_csv(log_file_path, index=False)
            else:
                df_new_logs = df_new_logs[config.settings.LOG_METRICS]
                df_new_logs.to_csv(log_file_path, index=False)

        if not matrix_results:
            print(config.settings.LOG_TEMPLATE_WARNING.format(name=target_model_name))
            return pd.DataFrame()

        print(config.settings.LOG_TEMPLATE_COMPLETE.format(name=champion_name))
        return pd.DataFrame(matrix_results).sort_values(by="F1-Score", ascending=False)

if __name__ == "__main__":
    pipeline_manager = EnterprisePipelineMatrix()
    summary_dataframe = pipeline_manager.execute_matrix()
