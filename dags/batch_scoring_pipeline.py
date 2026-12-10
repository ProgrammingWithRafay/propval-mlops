"""
PropVal Analytics — Scheduled Batch Scoring Pipeline DAG
========================================================
Airflow 3 TaskFlow DAG that validates the active champion model and
incoming unlabeled scoring data, runs batch inference, and fans out
in parallel to persist timestamped predictions and compute monitoring
statistics.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import sys
from typing import Any

from airflow.sdk import dag, get_current_context, task
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

logger = logging.getLogger("airflow.task")


def sanitize_run_id(run_id: str) -> str:
    """Replace characters outside [A-Za-z0-9_-] with '_' for safe filenames."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", run_id)


@dag(
    dag_id="batch_scoring_pipeline",
    schedule="0 */6 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval",
        "retries": 2,
        "retry_delay": timedelta(seconds=15),
    },
    tags=["mlops", "batch_scoring"],
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> dict[str, Any]:
        """Verify champion artifacts and validate unlabeled incoming scoring data."""
        model_path = ARTIFACTS_DIR / "champion" / "model.joblib"
        metrics_path = ARTIFACTS_DIR / "champion" / "metrics.json"
        input_path = DATA_DIR / "incoming_scoring.csv"

        missing_files = [
            str(p) for p in (model_path, metrics_path, input_path) if not p.exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Required batch scoring input file(s) not found: {missing_files}"
            )

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        model_version = metrics.get("model_version")
        if not model_version or not isinstance(model_version, str):
            raise ValueError(
                f"'model_version' missing or invalid in {metrics_path}"
            )

        df = pd.read_csv(input_path)
        validate_dataframe(df, require_target=False)

        missing_features = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing_features:
            raise ValueError(f"Missing required feature columns: {missing_features}")

        null_count = int(df[FEATURE_COLUMNS].isnull().sum().sum())
        if null_count != 0:
            raise ValueError(f"Expected 0 nulls in feature columns, found {null_count}")

        logger.info(
            "Preflight passed | champion v%s | input=%s (%d rows, %d features, 0 nulls)",
            model_version,
            input_path,
            len(df),
            len(FEATURE_COLUMNS),
        )

        return {
            "model_version": model_version,
            "row_count": int(len(df)),
            "model_path": str(model_path),
            "metrics_path": str(metrics_path),
            "input_path": str(input_path),
        }

    @task
    def run_batch_inference(preflight_info: dict[str, Any]) -> dict[str, Any]:
        """Score incoming records with the active champion model and save temp CSV."""
        context = get_current_context()
        safe_run_id = sanitize_run_id(context["run_id"])

        model_path = Path(preflight_info["model_path"])
        input_path = Path(preflight_info["input_path"])
        model_version = str(preflight_info["model_version"])

        model = joblib.load(model_path)
        df = pd.read_csv(input_path)

        scored_df = df.copy()
        scored_df["predicted_median_value"] = model.predict(df[FEATURE_COLUMNS])

        tmp_dir = ARTIFACTS_DIR / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        temp_scored_path = tmp_dir / f"scored_{safe_run_id}.csv"
        scored_df.to_csv(temp_scored_path, index=False)

        logger.info(
            "Batch inference complete | model v%s | %d rows scored -> %s",
            model_version,
            len(scored_df),
            temp_scored_path,
        )

        return {
            "temp_scored_path": str(temp_scored_path),
            "safe_run_id": safe_run_id,
            "model_version": model_version,
        }

    @task
    def save_batch_predictions(inference_info: dict[str, Any]) -> dict[str, Any]:
        """Persist timestamped batch predictions to artifacts/predictions/."""
        temp_scored_path = Path(inference_info["temp_scored_path"])
        safe_run_id = str(inference_info["safe_run_id"])

        predictions_dir = ARTIFACTS_DIR / "predictions"
        predictions_dir.mkdir(parents=True, exist_ok=True)
        output_path = predictions_dir / f"batch_{safe_run_id}.csv"

        scored_df = pd.read_csv(temp_scored_path)
        scored_at = datetime.now(timezone.utc).isoformat()
        scored_df["scored_at"] = scored_at

        tmp_output_path = predictions_dir / f".batch_{safe_run_id}.csv.tmp"
        scored_df.to_csv(tmp_output_path, index=False)
        os.replace(tmp_output_path, output_path)

        logger.info(
            "Saved %d batch predictions -> %s (scored_at=%s)",
            len(scored_df),
            output_path,
            scored_at,
        )

        return {
            "output_path": str(output_path),
            "row_count": int(len(scored_df)),
            "scored_at": scored_at,
        }

    @task
    def compute_monitoring_stats(inference_info: dict[str, Any]) -> dict[str, Any]:
        """Compute prediction summary statistics and write artifacts/batch_stats.json."""
        temp_scored_path = Path(inference_info["temp_scored_path"])
        model_version = str(inference_info["model_version"])

        preds = pd.read_csv(temp_scored_path, usecols=["predicted_median_value"])[
            "predicted_median_value"
        ]

        stats: dict[str, Any] = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": int(((preds < 0.5) | (preds > 5.0)).sum()),
            "model_version": model_version,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        stats_path = ARTIFACTS_DIR / "batch_stats.json"
        tmp_stats_path = ARTIFACTS_DIR / ".batch_stats.json.tmp"
        tmp_stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        os.replace(tmp_stats_path, stats_path)

        logger.info(
            "Monitoring stats (v%s, n=%d): mean=%.4f, min=%.4f, max=%.4f, "
            "extreme=%d -> %s",
            stats["model_version"],
            stats["record_count"],
            stats["mean_prediction"],
            stats["min_prediction"],
            stats["max_prediction"],
            stats["extreme_prediction_count"],
            stats_path,
        )

        return stats

    preflight = check_inputs_and_model()
    inference = run_batch_inference(preflight)
    saved = save_batch_predictions(inference)
    stats = compute_monitoring_stats(inference)

    preflight >> inference >> [saved, stats]


batch_scoring_pipeline()
