import os
import argparse
import json
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    args = parser.parse_args()
    
    with open("src/config.yaml", "r") as file:
        import yaml
        config_data = yaml.safe_load(file)
        features = config_data["wine_app_settings"]["feature_names"]
        separator = config_data["wine_app_settings"]["data_separator"]
        filename = config_data["wine_app_settings"]["sagemaker_model_filename"]
        raw_data_path = config_data["wine_data_pipeline"]["data_source_path"]
        base_filename = os.path.basename(raw_data_path)

    df = pd.read_csv(os.path.join(args.train, base_filename), sep=separator)
    X = df[features]
    y = df.iloc[:, -1]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LinearRegression()
    model.fit(X_scaled, y)
    
    joblib.dump({"scaler": scaler, "model": model}, os.path.join(args.model_dir, filename))
