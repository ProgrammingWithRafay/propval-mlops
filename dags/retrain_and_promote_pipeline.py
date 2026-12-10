"""
PropVal Analytics — Retraining & Promotion Pipeline DAG
=====================================================
Airflow 3 TaskFlow DAG that merges baseline and newly arrived training
batches, validates schema/nulls/domain bounds, and prepares a clean
training dataset for downstream model training, evaluation, and promotion.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path
import re
import sys
from typing import Any

from airflow.sdk import TriggerRule, dag, get_current_context, task
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe

# Downstream model training tasks will import from include.ml.train here later.

logger = logging.getLogger("airflow.task")


def run_dir(run_id: str) -> Path:
    """Return and create a sanitized per-run temporary directory under artifacts/tmp."""
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
    path = ARTIFACTS_DIR / "tmp" / safe_run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


@dag(
    dag_id="retrain_and_promote_pipeline",
    schedule="@daily",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "mlops",
        "retries": 2,
        "retry_delay": timedelta(minutes=1),
    },
    tags=["mlops", "retraining"],
)
def retrain_and_promote_pipeline():
    @task
    def merge_datasets() -> dict[str, Any]:
        """Merge baseline_train.csv and new_batch.csv into a per-run CSV."""
        context = get_current_context()
        work_dir = run_dir(context["run_id"])

        baseline_path = DATA_DIR / "baseline_train.csv"
        new_batch_path = DATA_DIR / "new_batch.csv"

        baseline_df = pd.read_csv(baseline_path)
        new_batch_df = pd.read_csv(new_batch_path)
        merged_df = pd.concat([baseline_df, new_batch_df], ignore_index=True)

        merged_path = work_dir / "merged_train.csv"
        merged_df.to_csv(merged_path, index=False)

        logger.info(
            "Merged %d baseline rows + %d new rows = %d total rows -> %s",
            len(baseline_df),
            len(new_batch_df),
            len(merged_df),
            merged_path,
        )

        return {
            "merged_path": str(merged_path),
            "baseline_rows": int(len(baseline_df)),
            "new_rows": int(len(new_batch_df)),
            "total_rows": int(len(merged_df)),
        }

    @task
    def validate_training_data(merge_info: dict[str, Any]) -> dict[str, Any]:
        """Validate schema, nulls, numeric dtypes, and domain bounds on merged data."""
        context = get_current_context()
        work_dir = run_dir(context["run_id"])

        merged_path = Path(merge_info["merged_path"])
        df = pd.read_csv(merged_path)

        validate_dataframe(df, require_target=True)

        required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
        missing_columns = [col for col in required_columns if col not in df.columns]
        assert not missing_columns, f"Missing required columns: {missing_columns}"
        assert len(FEATURE_COLUMNS) == 8, (
            f"Expected 8 feature columns, got {len(FEATURE_COLUMNS)}"
        )

        null_count = int(df[required_columns].isnull().sum().sum())
        assert null_count == 0, f"Expected 0 nulls, found {null_count}"

        validated_path = work_dir / "validated_train.csv"
        df.to_csv(validated_path, index=False)

        logger.info(
            "Validated %d rows across %d columns with %d nulls -> %s",
            len(df),
            len(required_columns),
            null_count,
            validated_path,
        )

        return {
            "validated_path": str(validated_path),
            "total_rows": int(len(df)),
            "null_count": 0,
        }

    merged = merge_datasets()
    validated = validate_training_data(merged)
    merged >> validated

    # Parallel model training, evaluation, champion-vs-challenger branching,
    # promotion, and final join tasks will be wired downstream of `validated` here.


retrain_and_promote_pipeline()
