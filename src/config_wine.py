import os
import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

class WineConfig(BaseSettings):
    PROJECT_NAME: str
    VERSION: str
    API_PREFIX: str
    MODEL_FILE: str
    SCALER_FILE: str
    ARTIFACTS_DIRECTORY: str
    SAGEMAKER_MODEL_FILENAME: str
    DATA_SEPARATOR: str
    FRAMEWORK_VERSION: str
    PY_VERSION: str
    NATIVE_INSTANCE_TYPE: str
    DEPLOY_INSTANCE_TYPE: str
    ALLOWED_TYPES: list[str]
    FEATURE_NAMES: list[str]
    DATA_SOURCE_PATH: str
    S3_KEY_PREFIX: str
    TEST_SPLIT_RATIO: float
    EVALUATION_SEED: int
    EXPERIMENT_LOG_FILENAME: str
    LOGS_DIRECTORY: str
    LOG_METRICS: list[str]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )

def load_wine_settings() -> WineConfig:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yaml_path = os.path.join(base_dir, "config.yaml")
    yaml_data = {}
    if os.path.exists(yaml_path):
        with open(yaml_path, "r") as file:
            raw_data = yaml.safe_load(file)
            yaml_data.update(raw_data.get("wine_app_settings", {}))
            yaml_data.update(raw_data.get("wine_data_pipeline", {}))
    return WineConfig(**yaml_data)

settings = load_wine_settings()
