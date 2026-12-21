from pydantic import BaseModel, ConfigDict, FiniteFloat


class PredictionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    features: dict[str, FiniteFloat]


class PredictionResponse(BaseModel):

    handover_probability: float
    handover_warning: bool
    threshold: float
    prediction_horizon_s: float