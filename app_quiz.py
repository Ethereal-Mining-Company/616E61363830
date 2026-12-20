import os
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import config

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
yaml_path = os.path.join(base_dir, "config_quiz.yaml")
with open(yaml_path, "r") as f:
    raw = yaml.safe_load(f)
config.settings = config.EnterpriseConfig(
    **raw.get("app_settings", {}),
    **raw.get("data_pipeline", {}),
    EVALUATION_QUEUE=raw.get("evaluation_queue", [])
)

from pipeline import inference_engine

app = FastAPI(title=config.settings.PROJECT_NAME, version=config.settings.VERSION)
templates = Jinja2Templates(directory=os.path.join(base_dir, config.settings.TEMPLATES_DIRECTORY))
feature_count = len(config.settings.FEATURE_NAMES)

class StudentPayload(BaseModel):
    features: list[float] = Field(..., min_length=feature_count, max_length=feature_count)

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"title": config.settings.PROJECT_NAME, "features": config.settings.FEATURE_NAMES}
    )

@app.post("/predict", response_class=HTMLResponse)
async def process_form(request: Request):
    form_data = await request.form()
    raw_features = [float(str(form_data[f"f_{i}"])) for i in range(feature_count)]
    output = inference_engine.predict(raw_features)

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": config.settings.PROJECT_NAME,
            "features": config.settings.FEATURE_NAMES,
            "prediction": output["interpretation"]
        }
    )

@app.post(f"{config.settings.API_PREFIX}/predict")
async def process_api_request(payload: StudentPayload):
    return inference_engine.predict(payload.features)
