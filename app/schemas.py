"""
PropVal Analytics — Pydantic v2 Request & Response Schemas
==========================================================
Defines strict input validation matching include/ml/preprocess.py domain
bounds and structured response contracts for the FastAPI inference service.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PropertyFeatures(BaseModel):
    """Single California Housing property record (8 required numeric features)."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "MedInc": 3.8716,
                "HouseAge": 21.0,
                "AveRooms": 5.429,
                "AveBedrms": 1.096,
                "Population": 1425.0,
                "AveOccup": 3.07,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }
    )

    MedInc: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
        description="Median income in block group (tens of thousands of USD); must be > 0.",
    )
    HouseAge: float = Field(
        ...,
        ge=0,
        allow_inf_nan=False,
        description="Median house age in block group (years); must be >= 0.",
    )
    AveRooms: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
        description="Average number of rooms per household; must be > 0.",
    )
    AveBedrms: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
        description="Average number of bedrooms per household; must be > 0.",
    )
    Population: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
        description="Block group population; must be > 0.",
    )
    AveOccup: float = Field(
        ...,
        gt=0,
        allow_inf_nan=False,
        description="Average number of household members; must be > 0.",
    )
    Latitude: float = Field(
        ...,
        ge=32.0,
        le=42.5,
        allow_inf_nan=False,
        description="Block group latitude in California [32.0, 42.5].",
    )
    Longitude: float = Field(
        ...,
        ge=-125.0,
        le=-114.0,
        allow_inf_nan=False,
        description="Block group longitude in California [-125.0, -114.0].",
    )


class BatchPredictRequest(BaseModel):
    """Batch inference payload containing 1 to 50 validated property records."""

    records: list[PropertyFeatures] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="List of 1 to 50 property feature objects to score.",
    )


class PredictResponse(BaseModel):
    """Single-record valuation prediction response."""

    predicted_median_value: float = Field(
        ...,
        description="Predicted median house value ($100,000s), rounded to 4 decimals.",
    )
    model_version: str = Field(..., description="Active champion model version.")
    latency_ms: float = Field(
        ..., description="End-to-end inference latency in milliseconds (2 decimals)."
    )
    inference_source: Literal["local", "sagemaker"] = Field(
        ..., description="Inference backend that served this prediction."
    )


class BatchSummary(BaseModel):
    """Summary statistics for a batch prediction response."""

    count: int
    mean: float
    min: float
    max: float


class BatchPredictResponse(BaseModel):
    """Batch valuation prediction response with summary metrics."""

    predictions: list[float] = Field(
        ..., description="Predicted median house values rounded to 4 decimals."
    )
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: Literal["local", "sagemaker"]


class HealthResponse(BaseModel):
    """Service health and loaded-model status response."""

    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    """Active champion metadata and held-out evaluation metrics."""

    model_version: str
    model_family: str
    feature_names: list[str]
    eval_rows: int | None = None
    rmse: float | None = None
    mae: float | None = None
    r2: float | None = None
    trained_at: str | None = None
    promoted_at: str | None = None
    previous_version: str | None = None
    promoted_from_run_id: str | None = None
    inference_mode: Literal["local", "sagemaker"] = "local"


class BatchStatsSummary(BaseModel):
    """Latest Airflow batch-scoring summary read from artifacts/batch_stats.json."""

    record_count: int
    mean_prediction: float
    min_prediction: float
    max_prediction: float
    extreme_prediction_count: int
    model_version: str
    generated_at: str


class StatsResponse(BaseModel):
    """Live API serving statistics combined with latest Airflow batch stats."""

    server_started_at: str
    total_predictions_served: int
    total_requests_served: int
    mean_latency_ms: float
    latest_batch_stats: BatchStatsSummary | None = None


class ReloadResponse(BaseModel):
    """Response returned after hot-reloading the champion model and metadata."""

    status: str
    previous_model_version: str
    new_model_version: str
