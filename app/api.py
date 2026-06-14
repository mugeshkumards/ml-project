import time
import os
import logging
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest, REGISTRY
from prometheus_client import CONTENT_TYPE_LATEST

from app.schemas import (
    PredictionInput,
    BatchPredictionInput,
    PredictionOutput,
    BatchPredictionOutput,
    HealthResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

app = FastAPI(
    title="House Price Prediction API",
    description="End-to-end ML deployment: predict California house prices",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

REQUEST_COUNT = Counter("api_requests_total", "Total API requests", ["method", "endpoint"])
PREDICTION_TIME = Histogram("prediction_duration_seconds", "Prediction latency", buckets=[0.01, 0.05, 0.1, 0.5, 1.0])

model = None
scaler = None
model_info = None


def load_model():
    global model, scaler, model_info
    model_path = os.path.join(MODEL_DIR, "model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    info_path = os.path.join(MODEL_DIR, "model_info.pkl")

    if not all(os.path.exists(p) for p in [model_path, scaler_path, info_path]):
        logger.warning("Model files not found. Run training/train.py first.")
        return

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    model_info = joblib.load(info_path)
    logger.info(f"Model loaded: {model_info['model_name']}")


@app.on_event("startup")
async def startup():
    load_model()


@app.get("/", response_model=HealthResponse)
async def health():
    REQUEST_COUNT.labels(method="GET", endpoint="/").inc()
    return HealthResponse(
        status="healthy" if model is not None else "degraded",
        model_loaded=model is not None,
        model_name=model_info["model_name"] if model_info else "none",
    )


@app.get("/metrics")
async def metrics():
    return generate_latest(REGISTRY), 200, {"Content-Type": CONTENT_TYPE_LATEST}


@app.get("/info")
async def info():
    REQUEST_COUNT.labels(method="GET", endpoint="/info").inc()
    if model_info is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return model_info


@app.post("/predict", response_model=PredictionOutput)
async def predict(input_data: PredictionInput):
    REQUEST_COUNT.labels(method="POST", endpoint="/predict").inc()

    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    with PREDICTION_TIME.time():
        features = np.array([[
            input_data.MedInc,
            input_data.HouseAge,
            input_data.AveRooms,
            input_data.AveBedrms,
            input_data.Population,
            input_data.AveOccup,
            input_data.Latitude,
            input_data.Longitude,
        ]])
        features_scaled = scaler.transform(features)
        prediction = float(model.predict(features_scaled)[0])

    logger.info(f"Prediction: {prediction:.4f}")

    return PredictionOutput(
        prediction=round(prediction, 4),
        model_name=model_info["model_name"],
        model_version="1.0",
    )


@app.post("/predict/batch", response_model=BatchPredictionOutput)
async def predict_batch(batch: BatchPredictionInput):
    REQUEST_COUNT.labels(method="POST", endpoint="/predict/batch").inc()

    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    with PREDICTION_TIME.time():
        records = [i.model_dump() for i in batch.instances]
        df = pd.DataFrame(records)
        features_scaled = scaler.transform(df[model_info["feature_names"]])
        predictions = model.predict(features_scaled).tolist()
        predictions = [round(p, 4) for p in predictions]

    logger.info(f"Batch prediction: {len(predictions)} items")

    return BatchPredictionOutput(
        predictions=predictions,
        model_name=model_info["model_name"],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
