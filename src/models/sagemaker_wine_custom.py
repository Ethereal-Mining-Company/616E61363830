import os
import pandas as pd
import joblib
import yaml
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

if __name__ == "__main__":
    train_dir = "/opt/ml/input/data/train"
    model_dir = "/opt/ml/model"
    
    with open("config.yaml", "r") as file:
        config_data = yaml.safe_load(file)
        features = config_data["wine_app_settings"]["feature_names"]
        separator = config_data["wine_app_settings"]["data_separator"]
        filename = config_data["wine_app_settings"]["sagemaker_model_filename"]
        raw_data_path = config_data["wine_data_pipeline"]["data_source_path"]
        base_filename = os.path.basename(raw_data_path)

    df = pd.read_csv(os.path.join(train_dir, base_filename), sep=separator)
    df.columns = df.columns.str.strip().str.replace('"', '', regex=False).str.replace("'", "", regex=False).str.replace(" ", "_", regex=False)
    
    X = df[features]
    y = df.iloc[:, -1]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LinearRegression()
    model.fit(X_scaled, y)
    
    joblib.dump({"scaler": scaler, "model": model}, os.path.join(model_dir, filename))
