import os
import joblib
import pandas as pd
import gradio as gr
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from fastapi.middleware.cors import CORSMiddleware

ARTIFACT_PATH = os.getenv("MODEL_PATH", "modelos_hidroponicos.joblib")
bundle = joblib.load(ARTIFACT_PATH)
VALID_CROPS = ["lechuga", "cilantro", "espinaca", "perejil"]

def infer(crop: str, overrides: Optional[Dict[str, Any]] = None):
    crop = crop.strip().lower()
    if crop not in VALID_CROPS:
        raise ValueError(f"tipo_cultivo debe ser uno de {VALID_CROPS}")
    row = dict(bundle["defaults"])
    row["tipo_cultivo"] = crop
    if overrides:
        for k, v in overrides.items():
            if k in bundle["features"]:
                row[k] = v
    X = pd.DataFrame([{k: row.get(k) for k in bundle["features"]}])
    return {
        "tipo_cultivo": crop,
        "clasificacion": str(bundle["models"]["clasificacion"].predict(X)[0]),
        "ph_predicho_30min": round(float(bundle["models"]["ph"].predict(X)[0]), 4),
        "ec_predicha_30min": round(float(bundle["models"]["ec"].predict(X)[0]), 4),
        "horizonte_minutos": 30,
        "tipo_entrada": "cultivo + valores de referencia" if not overrides else "cultivo + mediciones proporcionadas"
    }

api = FastAPI(title="API de modelos hidropónicos", version="1.0.0")

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictionRequest(BaseModel):
    tipo_cultivo: str = Field(..., examples=["lechuga"])
    mediciones: Optional[Dict[str, Any]] = None

@api.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@api.get("/features")
def features():
    return {
        "cultivos": VALID_CROPS,
        "features": [f for f in bundle["features"] if f != "tipo_cultivo"],
        "defaults": {k: v for k, v in bundle["defaults"].items() if k != "tipo_cultivo"},
    }

@api.post("/predict")
def predict(req: PredictionRequest):
    try:
        return infer(req.tipo_cultivo, req.mediciones)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

def gradio_predict(crop):
    try:
        r = infer(crop)
        return r["clasificacion"], r["ph_predicho_30min"], r["ec_predicha_30min"], r["tipo_entrada"]
    except Exception as e:
        return str(e), None, None, "Error"

with gr.Blocks(title="Monitor predictivo hidropónico") as demo:
    gr.Markdown("# Predicción de condiciones hidropónicas")
    crop = gr.Dropdown(choices=VALID_CROPS, value="lechuga", label="Tipo de hortaliza")
    btn = gr.Button("Generar predicción")
    cls = gr.Textbox(label="Clasificación")
    ph = gr.Number(label="pH predicho a 30 minutos")
    ec = gr.Number(label="EC predicha a 30 minutos")
    note = gr.Textbox(label="Origen de las entradas")
    btn.click(gradio_predict, inputs=crop, outputs=[cls, ph, ec, note])

app = gr.mount_gradio_app(api, demo, path="/")