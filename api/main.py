from pathlib import Path
from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI, Request, HTTPException
from xgboost import XGBClassifier

from api.schemas import (
    PredictionRequest,
    PredictionResponse
)


# Configuration

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "xgboost.json"
)

OPERATING_THRESHOLD = 0.79400104


# Load the trained model during application startup

@asynccontextmanager
async def lifespan(app: FastAPI):

    model = XGBClassifier()

    model.load_model(str(MODEL_PATH))

    feature_names = model.get_booster().feature_names

    if feature_names is None or len(feature_names) != 30:
        raise RuntimeError("Expected 30 named model features")

    app.state.model = model
    app.state.feature_names = feature_names

    print("XGBoost model loaded successfully!")

    yield


# Create the API application

app = FastAPI(
    title="5G Handover Prediction API",
    version="1.0.0",
    lifespan=lifespan
)


# Health endpoint

@app.get("/health")
def health_check(request: Request):

    return {
        "status": "ok",
        "model_loaded": True,
        "model": "XGBoost",
        "number_of_features": len(
            request.app.state.feature_names
        ),
        "threshold": OPERATING_THRESHOLD
    }


# Prediction endpoint

@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):

    model = request.app.state.model

    feature_names = request.app.state.feature_names

    expected = set(feature_names)
    received = set(payload.features)

    missing_features = expected - received
    unexpected_features = received - expected

    if missing_features or unexpected_features:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": sorted(missing_features),
                "unexpected_features": sorted(unexpected_features)
            }
        )

    X_input = pd.DataFrame(
        [payload.features],
        columns=feature_names
    )

    probability = float(
        model.predict_proba(X_input)[0, 1]
    )

    warning = probability >= OPERATING_THRESHOLD

    return {
        "handover_probability": probability,
        "handover_warning": warning,
        "threshold": OPERATING_THRESHOLD,
        "prediction_horizon_s": 1.0
    }