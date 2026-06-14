from pydantic import BaseModel, Field
from typing import List, Dict, Any

class PredictionInput(BaseModel):
    MedInc: float = Field(..., description="Median income in block group")
    HouseAge: float = Field(..., description="Median house age")
    AveRooms: float = Field(..., description="Average rooms per household")
    AveBedrms: float = Field(..., description="Average bedrooms per household")
    Population: float = Field(..., description="Block group population")
    AveOccup: float = Field(..., description="Average household occupancy")
    Latitude: float = Field(..., description="Latitude")
    Longitude: float = Field(..., description="Longitude")

class BatchPredictionInput(BaseModel):
    instances: List[PredictionInput]

class PredictionOutput(BaseModel):
    prediction: float
    model_name: str
    model_version: str

class BatchPredictionOutput(BaseModel):
    predictions: List[float]
    model_name: str

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str

class MetricsResponse(BaseModel):
    total_requests: int
    total_prediction_time_ms: float
    avg_prediction_time_ms: float
