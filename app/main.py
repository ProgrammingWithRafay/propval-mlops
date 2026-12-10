"""
PropVal Analytics — FastAPI Model Inference Service
===================================================
Serves real-time single and batch California Housing valuations using either
the locally promoted champion pipeline (default) or an AWS SageMaker endpoint.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Literal

import dill  # noqa: F401 - required to unpickle Astro-trained joblib pipelines
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    BatchStatsSummary,
    BatchSummary,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    PropertyFeatures,
    ReloadResponse,
    StatsResponse,
)
from include.ml.preprocess import FEATURE_COLUMNS

logger = logging.getLogger("propval.api")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def _resolve_path(env_var: str, default: str) -> Path:
    raw = os.getenv(env_var, default).strip() or default
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _load_local_artifacts(model_path: Path, metadata_path: Path) -> tuple[Any, dict[str, Any]]:
    """Load champion model pipeline and metadata JSON from disk, failing fast if missing."""
    if not model_path.exists():
        logger.error("Champion model artifact not found at: %s", model_path)
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    if not metadata_path.exists():
        logger.error("Champion metadata file not found at: %s", metadata_path)
        raise FileNotFoundError(f"Model metadata file not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("model_version"):
        logger.error("'model_version' missing from metadata file: %s", metadata_path)
        raise ValueError(f"'model_version' missing from metadata file: {metadata_path}")

    model = joblib.load(model_path)
    return model, metadata


def _parse_sagemaker_predictions(raw_body: bytes, expected_count: int) -> list[float]:
    """Parse JSON predictions returned by a SageMaker runtime endpoint."""
    payload = json.loads(raw_body.decode("utf-8"))
    if isinstance(payload, dict):
        if "predictions" in payload and isinstance(payload["predictions"], list):
            values = [float(v) for v in payload["predictions"]]
        elif "predicted_median_value" in payload:
            values = [float(payload["predicted_median_value"])]
        else:
            raise ValueError(f"Unexpected SageMaker response payload: {payload}")
    elif isinstance(payload, list):
        values = [float(v) for v in payload]
    elif isinstance(payload, (int, float)):
        values = [float(payload)]
    else:
        raise ValueError(f"Unsupported SageMaker response type: {type(payload).__name__}")

    if len(values) != expected_count:
        raise ValueError(
            f"SageMaker returned {len(values)} predictions, expected {expected_count}"
        )
    return values


@dataclass
class ServiceState:
    """Thread-safe container for loaded model, metadata, config, and locks."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    log_lock: threading.Lock = field(default_factory=threading.Lock)
    inference_mode: Literal["local", "sagemaker"] = "local"
    model_path: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts/champion/model.joblib")
    metadata_path: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts/champion/metrics.json")
    batch_stats_path: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts/batch_stats.json")
    prediction_log_path: Path = field(default_factory=lambda: PROJECT_ROOT / "artifacts/prediction_log.jsonl")
    model: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    model_loaded: bool = False
    sagemaker_endpoint_name: str = ""
    aws_region: str = "us-east-1"
    sagemaker_client: Any = None
    server_started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _append_prediction_log(state: ServiceState, entry: dict[str, Any]) -> None:
    """Append a single JSON line to PREDICTION_LOG_PATH safely across threads."""
    try:
        log_path = state.prediction_log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry) + "\n"
        with state.log_lock:
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception:
        logger.exception("Failed to append prediction log entry to %s", state.prediction_log_path)


def _invoke_sagemaker(
    client: Any,
    endpoint_name: str,
    records: list[dict[str, float]],
) -> list[float]:
    """Invoke a SageMaker runtime endpoint with an 8-feature JSON payload."""
    body_obj: Any = records[0] if len(records) == 1 else records
    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(body_obj).encode("utf-8"),
    )
    raw_body = response["Body"].read()
    return _parse_sagemaker_predictions(raw_body, expected_count=len(records))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts or initialize SageMaker runtime once on startup."""
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv()

    mode_raw = os.getenv("INFERENCE_MODE", "local").strip().lower()
    if mode_raw not in ("local", "sagemaker"):
        logger.error("Invalid INFERENCE_MODE '%s'. Must be 'local' or 'sagemaker'.", mode_raw)
        raise ValueError(f"Unsupported INFERENCE_MODE: {mode_raw!r}")

    state = ServiceState(
        inference_mode=mode_raw,  # type: ignore[arg-type]
        model_path=_resolve_path("MODEL_PATH", "artifacts/champion/model.joblib"),
        metadata_path=_resolve_path("METADATA_PATH", "artifacts/champion/metrics.json"),
        batch_stats_path=_resolve_path("BATCH_STATS_PATH", "artifacts/batch_stats.json"),
        prediction_log_path=_resolve_path("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"),
        server_started_at=datetime.now(timezone.utc),
    )

    if state.inference_mode == "local":
        model, metadata = _load_local_artifacts(state.model_path, state.metadata_path)
        state.model = model
        state.metadata = metadata
        state.model_loaded = True
        logger.info(
            "Loaded local champion model v%s (%s) from %s",
            metadata["model_version"],
            metadata.get("model_family", "Unknown"),
            state.model_path,
        )
    else:
        endpoint_name = os.getenv("SAGEMAKER_ENDPOINT_NAME", "").strip()
        aws_region = os.getenv("AWS_REGION", "").strip()
        if not endpoint_name:
            logger.error("INFERENCE_MODE=sagemaker requires SAGEMAKER_ENDPOINT_NAME to be set.")
            raise ValueError("SAGEMAKER_ENDPOINT_NAME must be set when INFERENCE_MODE=sagemaker.")
        if not aws_region:
            logger.error("INFERENCE_MODE=sagemaker requires AWS_REGION to be set.")
            raise ValueError("AWS_REGION must be set when INFERENCE_MODE=sagemaker.")

        import boto3  # lazy import so local mode works without boto3

        state.sagemaker_endpoint_name = endpoint_name
        state.aws_region = aws_region
        state.sagemaker_client = boto3.client("sagemaker-runtime", region_name=aws_region)

        if state.metadata_path.exists():
            state.metadata = json.loads(state.metadata_path.read_text(encoding="utf-8"))
        else:
            state.metadata = {
                "model_version": f"sagemaker:{endpoint_name}",
                "model_family": "SageMaker",
                "feature_names": list(FEATURE_COLUMNS),
            }
        state.model_loaded = True
        logger.info(
            "Initialized SageMaker runtime client for endpoint '%s' in region '%s'",
            endpoint_name,
            aws_region,
        )

    app.state.service = state
    yield
    logger.info("Shutting down PropVal Analytics inference service.")


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    description="Real-time single and batch California Housing valuation service.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_state() -> ServiceState:
    state: ServiceState | None = getattr(app.state, "service", None)
    if state is None or not state.model_loaded:
        raise HTTPException(status_code=503, detail="Model service is not initialized.")
    return state


def _features_to_ordered_dict(features: PropertyFeatures) -> dict[str, float]:
    return {col: float(getattr(features, col)) for col in FEATURE_COLUMNS}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and currently loaded champion version."""
    state = _get_state()
    with state.lock:
        model_loaded = state.model_loaded
        model_version = str(state.metadata.get("model_version", "unknown"))
    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        model_version=model_version,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(
    payload: PropertyFeatures,
    background_tasks: BackgroundTasks,
) -> PredictResponse:
    """Score a single validated California Housing record."""
    state = _get_state()
    start = time.perf_counter()

    with state.lock:
        inference_mode = state.inference_mode
        model = state.model
        model_version = str(state.metadata.get("model_version", "unknown"))
        sm_client = state.sagemaker_client
        sm_endpoint = state.sagemaker_endpoint_name

    ordered_record = _features_to_ordered_dict(payload)
    if inference_mode == "local":
        df = pd.DataFrame([ordered_record], columns=FEATURE_COLUMNS)
        pred_raw = float(model.predict(df)[0])
    else:
        pred_raw = _invoke_sagemaker(sm_client, sm_endpoint, [ordered_record])[0]

    predicted_value = round(pred_raw, 4)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict",
        "model_version": model_version,
        "latency_ms": latency_ms,
        "predicted_value": predicted_value,
        "inference_source": inference_mode,
    }
    background_tasks.add_task(_append_prediction_log, state, log_entry)

    return PredictResponse(
        predicted_median_value=predicted_value,
        model_version=model_version,
        latency_ms=latency_ms,
        inference_source=inference_mode,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(
    payload: BatchPredictRequest,
    background_tasks: BackgroundTasks,
) -> BatchPredictResponse:
    """Score a batch of 1 to 50 validated California Housing records."""
    state = _get_state()
    start = time.perf_counter()

    with state.lock:
        inference_mode = state.inference_mode
        model = state.model
        model_version = str(state.metadata.get("model_version", "unknown"))
        sm_client = state.sagemaker_client
        sm_endpoint = state.sagemaker_endpoint_name

    ordered_records = [_features_to_ordered_dict(rec) for rec in payload.records]
    if inference_mode == "local":
        df = pd.DataFrame(ordered_records, columns=FEATURE_COLUMNS)
        raw_preds = [float(v) for v in model.predict(df)]
    else:
        raw_preds = _invoke_sagemaker(sm_client, sm_endpoint, ordered_records)

    predictions = [round(v, 4) for v in raw_preds]
    summary = BatchSummary(
        count=len(predictions),
        mean=round(sum(raw_preds) / len(raw_preds), 4),
        min=round(min(raw_preds), 4),
        max=round(max(raw_preds), 4),
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": "/predict/batch",
        "model_version": model_version,
        "latency_ms": latency_ms,
        "batch_size": len(predictions),
        "inference_source": inference_mode,
    }
    background_tasks.add_task(_append_prediction_log, state, log_entry)

    return BatchPredictResponse(
        predictions=predictions,
        summary=summary,
        model_version=model_version,
        latency_ms=latency_ms,
        inference_source=inference_mode,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """Return active champion metadata and held-out evaluation metrics."""
    state = _get_state()
    with state.lock:
        metadata = dict(state.metadata)
        inference_mode = state.inference_mode

    return ModelInfoResponse(
        model_version=str(metadata.get("model_version", "unknown")),
        model_family=str(metadata.get("model_family", "Unknown")),
        feature_names=list(metadata.get("feature_names", FEATURE_COLUMNS)),
        eval_rows=metadata.get("eval_rows"),
        rmse=metadata.get("rmse"),
        mae=metadata.get("mae"),
        r2=metadata.get("r2"),
        trained_at=metadata.get("trained_at"),
        promoted_at=metadata.get("promoted_at"),
        previous_version=metadata.get("previous_version"),
        promoted_from_run_id=metadata.get("promoted_from_run_id"),
        inference_mode=inference_mode,
    )


@app.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    """Return live API serving stats since startup plus latest Airflow batch stats."""
    state = _get_state()
    started_at = state.server_started_at
    log_path = state.prediction_log_path
    batch_stats_path = state.batch_stats_path

    total_requests = 0
    total_predictions = 0
    latencies: list[float] = []

    if log_path.exists():
        with state.log_lock:
            lines = log_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entry = json.loads(stripped)
                ts_raw = entry.get("timestamp")
                if ts_raw:
                    entry_ts = datetime.fromisoformat(ts_raw)
                    if entry_ts.tzinfo is None:
                        entry_ts = entry_ts.replace(tzinfo=timezone.utc)
                    if entry_ts < started_at:
                        continue
                total_requests += 1
                total_predictions += int(entry.get("batch_size", 1))
                if "latency_ms" in entry:
                    latencies.append(float(entry["latency_ms"]))
            except (json.JSONDecodeError, ValueError, TypeError):
                logger.warning("Skipping malformed prediction log line.")

    mean_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    latest_batch_stats: BatchStatsSummary | None = None
    if batch_stats_path.exists():
        try:
            raw_batch_stats = json.loads(batch_stats_path.read_text(encoding="utf-8"))
            latest_batch_stats = BatchStatsSummary(**raw_batch_stats)
        except Exception:
            logger.exception("Failed to parse batch stats from %s", batch_stats_path)

    return StatsResponse(
        server_started_at=started_at.isoformat(),
        total_predictions_served=total_predictions,
        total_requests_served=total_requests,
        mean_latency_ms=mean_latency_ms,
        latest_batch_stats=latest_batch_stats,
    )


@app.post("/model/reload", response_model=ReloadResponse)
def reload_model() -> ReloadResponse:
    """Hot-reload the champion model and metadata from disk without restarting."""
    state = _get_state()

    if state.inference_mode == "local":
        try:
            new_model, new_metadata = _load_local_artifacts(
                state.model_path,
                state.metadata_path,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to reload champion artifacts.")
            raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc

        with state.lock:
            previous_version = str(state.metadata.get("model_version", "unknown"))
            state.model = new_model
            state.metadata = new_metadata
            state.model_loaded = True
            new_version = str(new_metadata["model_version"])
    else:
        with state.lock:
            previous_version = str(state.metadata.get("model_version", "unknown"))
            if state.metadata_path.exists():
                state.metadata = json.loads(state.metadata_path.read_text(encoding="utf-8"))
            new_version = str(state.metadata.get("model_version", previous_version))

    logger.info("Model reloaded: v%s -> v%s", previous_version, new_version)
    return ReloadResponse(
        status="reloaded",
        previous_model_version=previous_version,
        new_model_version=new_version,
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port)
