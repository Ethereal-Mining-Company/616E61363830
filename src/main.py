from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from config import settings
from pipeline import inference_engine

app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION)
templates: Jinja2Templates = Jinja2Templates(directory=settings.TEMPLATES_DIRECTORY)

class PatientDataPayload(BaseModel):
    features: list[float] = Field(..., min_length=9, max_length=9)

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"title": settings.PROJECT_NAME, "features": settings.FEATURE_NAMES}
    )

@app.post("/predict", response_class=HTMLResponse)
async def process_form(request: Request):
    form_data = await request.form()
    raw_features = [float(str(form_data[f"f_{i}"])) for i in range(len(settings.FEATURE_NAMES))]
    output = inference_engine.predict(raw_features)

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "title": settings.PROJECT_NAME,
            "features": settings.FEATURE_NAMES,
            "prediction": output["interpretation"]
        }
    )

@app.post(f"{settings.API_PREFIX}/predict")
async def process_api_request(payload: PatientDataPayload):
    return inference_engine.predict(payload.features)
