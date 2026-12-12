import os
import yaml
from typing import Any
from pydantic_settings import BaseSettings, SettingsConfigDict

class EnterpriseConfig(BaseSettings):
    PROJECT_NAME: str
    VERSION: str
    API_PREFIX: str
    MODEL_FILE: str
    SCALER_FILE: str
    ALLOWED_TYPES_FILE: str
    LABEL_MAPPING_FILE: str
    TEMPLATES_DIRECTORY: str
    ARTIFACTS_DIRECTORY: str
    LOGS_DIRECTORY: str
    EXPERIMENT_LOG_FILENAME: str
    LOG_TEMPLATE_FETCH_LOCAL: str
    LOG_TEMPLATE_FETCH_CLOUD: str
    LOG_TEMPLATE_SKIP_MODEL: str
    LOG_TEMPLATE_COMPLETE: str
    LOG_TEMPLATE_WARNING: str
    FEATURE_NAMES: list[str]
    ALLOWED_TYPES: list[str]
    DATA_SOURCE_PATH: str
    TEST_SPLIT_RATIO: float
    EVALUATION_SEED: int
    CHAMPION_OPTIMIZATION_METRIC: str
    DISPLAY_METRICS: list[str]
    LOG_METRICS: list[str]
    EVALUATION_QUEUE: list[dict[str, Any]]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

def load_enterprise_settings() -> EnterpriseConfig:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yaml_path = os.path.join(base_dir, "config.yaml")
    yaml_data = {}

    if os.path.exists(yaml_path):
        with open(yaml_path, "r") as file:
            try:
                raw_data = yaml.safe_load(file)
                yaml_data.update(raw_data.get("app_settings", {}))
                yaml_data.update(raw_data.get("data_pipeline", {}))
                yaml_data["EVALUATION_QUEUE"] = raw_data.get("evaluation_queue", [])
            except Exception:
                pass

    return EnterpriseConfig(**yaml_data)

settings = load_enterprise_settings()
