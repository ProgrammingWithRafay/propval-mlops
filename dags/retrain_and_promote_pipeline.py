"""
PropVal Analytics — Retraining & Promotion Pipeline DAG
=====================================================
Airflow 3 TaskFlow DAG that merges baseline and newly arrived training
batches, validates schema/nulls/domain bounds, and prepares a clean
training dataset for downstream model training, evaluation, and promotion.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any

from airflow.sdk import TriggerRule, dag, get_current_context, task
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

MIN_R2 = 0.78
MIN_DELTA_R2 = 0.005

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe
from include.ml.train import train_model

logger = logging.getLogger("airflow.task")


def run_dir(run_id: str) -> Path:
    """Return and create a sanitized per-run temporary directory under artifacts/tmp."""
    safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
    path = ARTIFACTS_DIR / "tmp" / safe_run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def bump_major_version(version: str) -> str:
    """Increment semantic major version (e.g., '1.0.0' -> '2.0.0')."""
    major = int(version.lstrip("v").split(".")[0])
    return f"{major + 1}.0.0"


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

    @task
    def train_random_forest(validate_info: dict[str, Any]) -> dict[str, Any]:
        """Train RandomForest candidate pipeline on validated data."""
        context = get_current_context()
        work_dir = run_dir(context["run_id"])
        model_path = work_dir / "model_random_forest.joblib"

        start = time.perf_counter()
        saved_path = train_model(
            data_path=validate_info["validated_path"],
            output_path=model_path,
            model_name="random_forest",
            random_state=42,
        )
        train_seconds = round(time.perf_counter() - start, 2)
        train_rows = int(validate_info["total_rows"])

        logger.info(
            "Trained random_forest (RandomForest) on %d rows in %.2fs -> %s",
            train_rows,
            train_seconds,
            saved_path,
        )

        return {
            "model_name": "random_forest",
            "model_family": "RandomForest",
            "model_path": str(saved_path),
            "train_rows": train_rows,
            "train_seconds": train_seconds,
        }

    @task
    def train_hist_gb(validate_info: dict[str, Any]) -> dict[str, Any]:
        """Train HistGB candidate pipeline on validated data."""
        context = get_current_context()
        work_dir = run_dir(context["run_id"])
        model_path = work_dir / "model_hist_gb.joblib"

        start = time.perf_counter()
        saved_path = train_model(
            data_path=validate_info["validated_path"],
            output_path=model_path,
            model_name="hist_gb",
            random_state=42,
        )
        train_seconds = round(time.perf_counter() - start, 2)
        train_rows = int(validate_info["total_rows"])

        logger.info(
            "Trained hist_gb (HistGB) on %d rows in %.2fs -> %s",
            train_rows,
            train_seconds,
            saved_path,
        )

        return {
            "model_name": "hist_gb",
            "model_family": "HistGB",
            "model_path": str(saved_path),
            "train_rows": train_rows,
            "train_seconds": train_seconds,
        }

    @task
    def evaluate_candidates(
        rf_info: dict[str, Any],
        hgb_info: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Evaluate both candidate models on data/eval_holdout.csv."""
        eval_path = DATA_DIR / "eval_holdout.csv"
        results: list[dict[str, Any]] = []

        for candidate in (rf_info, hgb_info):
            metrics = evaluate_model(
                model_path=candidate["model_path"],
                eval_path=eval_path,
                metrics_path=None,
                model_version="candidate",
                model_family=candidate["model_family"],
                random_state=42,
            )
            result = {
                "model_name": candidate["model_name"],
                "model_family": candidate["model_family"],
                "model_path": candidate["model_path"],
                "rmse": float(metrics["rmse"]),
                "mae": float(metrics["mae"]),
                "r2": float(metrics["r2"]),
                "eval_rows": int(metrics["eval_rows"]),
            }
            logger.info(
                "Candidate %s (%s) -> RMSE=%.4f | MAE=%.4f | R2=%.4f (eval_rows=%d)",
                result["model_name"],
                result["model_family"],
                result["rmse"],
                result["mae"],
                result["r2"],
                result["eval_rows"],
            )
            results.append(result)

        return results

    @task.branch
    def choose_branch(evaluations: list[dict[str, Any]]) -> str:
        """Compare best challenger against current Champion and pick next branch."""
        context = get_current_context()
        ti = context["ti"]

        champion_metrics_path = ARTIFACTS_DIR / "champion" / "metrics.json"
        champion_metrics = json.loads(
            champion_metrics_path.read_text(encoding="utf-8")
        )
        champion_version = str(champion_metrics["model_version"])
        champion_family = str(champion_metrics.get("model_family", "Unknown"))
        champion_r2 = float(champion_metrics["r2"])

        best_candidate = max(
            evaluations,
            key=lambda c: (float(c["r2"]), -float(c["rmse"])),
        )
        best_r2 = float(best_candidate["r2"])
        delta = round(best_r2 - champion_r2, 6)

        promote = best_r2 >= MIN_R2 and delta >= MIN_DELTA_R2
        branch = "promote_challenger" if promote else "keep_current_champion"

        if promote:
            reason = (
                f"Best challenger {best_candidate['model_family']} achieved "
                f"R2={best_r2:.4f} (>= {MIN_R2}) and beat Champion v{champion_version} "
                f"({champion_family}, R2={champion_r2:.4f}) by delta={delta:+.4f} "
                f"(>= {MIN_DELTA_R2}); promoting challenger."
            )
        elif best_r2 < MIN_R2 and delta < MIN_DELTA_R2:
            reason = (
                f"Best challenger {best_candidate['model_family']} failed both "
                f"thresholds (R2={best_r2:.4f} < {MIN_R2} and "
                f"delta={delta:+.4f} < {MIN_DELTA_R2}); keeping Champion v{champion_version}."
            )
        elif best_r2 < MIN_R2:
            reason = (
                f"Best challenger {best_candidate['model_family']} fell below "
                f"minimum R2 floor (R2={best_r2:.4f} < {MIN_R2}, delta={delta:+.4f}); "
                f"keeping Champion v{champion_version}."
            )
        else:
            reason = (
                f"Best challenger {best_candidate['model_family']} did not improve "
                f"over Champion v{champion_version} ({champion_family}, R2={champion_r2:.4f}) "
                f"by at least {MIN_DELTA_R2} (R2={best_r2:.4f}, delta={delta:+.4f}); "
                f"keeping current champion."
            )

        logger.info(
            "Champion vs Challenger | Champion: v%s (%s, R2=%.4f) | "
            "Best Challenger: %s (%s, R2=%.4f, RMSE=%.4f, MAE=%.4f) | "
            "Delta R2: %+.4f | Thresholds: MIN_R2=%.4f, MIN_DELTA_R2=%.4f | "
            "Branch: %s | Reason: %s",
            champion_version,
            champion_family,
            champion_r2,
            best_candidate["model_name"],
            best_candidate["model_family"],
            best_r2,
            best_candidate["rmse"],
            best_candidate["mae"],
            delta,
            MIN_R2,
            MIN_DELTA_R2,
            branch,
            reason,
        )

        decision: dict[str, Any] = {
            "branch": branch,
            "promote": promote,
            "champion_version": champion_version,
            "champion_family": champion_family,
            "champion_r2": champion_r2,
            "best_model_name": best_candidate["model_name"],
            "best_model_family": best_candidate["model_family"],
            "best_model_path": best_candidate["model_path"],
            "best_r2": best_r2,
            "best_rmse": float(best_candidate["rmse"]),
            "best_mae": float(best_candidate["mae"]),
            "best_eval_rows": int(best_candidate["eval_rows"]),
            "delta_r2": delta,
            "min_r2": MIN_R2,
            "min_delta_r2": MIN_DELTA_R2,
            "reason": reason,
        }
        ti.xcom_push(key="decision", value=decision)
        return branch

    @task
    def promote_challenger(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
        """Archive current champion and atomically promote the winning challenger."""
        context = get_current_context()
        ti = context["ti"]
        run_id = context["run_id"]
        decision = ti.xcom_pull(task_ids="choose_branch", key="decision")

        winner = next(
            c for c in evaluations if c["model_name"] == decision["best_model_name"]
        )

        old_version = str(decision["champion_version"])
        new_version = bump_major_version(old_version)

        champion_dir = ARTIFACTS_DIR / "champion"
        champion_dir.mkdir(parents=True, exist_ok=True)
        champion_model_path = champion_dir / "model.joblib"
        champion_metrics_path = champion_dir / "metrics.json"

        archive_dir = ARTIFACTS_DIR / "archive" / f"v{old_version}"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_model_path = archive_dir / "model.joblib"
        archive_metrics_path = archive_dir / "metrics.json"

        current_champ_version = None
        if champion_metrics_path.exists():
            current_champ_version = str(
                json.loads(champion_metrics_path.read_text(encoding="utf-8")).get(
                    "model_version"
                )
            )

        if current_champ_version == old_version or not archive_metrics_path.exists():
            if champion_model_path.exists():
                shutil.copy2(champion_model_path, archive_model_path)
            if champion_metrics_path.exists():
                shutil.copy2(champion_metrics_path, archive_metrics_path)
            logger.info(
                "Archived previous Champion v%s -> %s",
                old_version,
                archive_dir,
            )
        else:
            logger.info(
                "Archive for Champion v%s already exists at %s; skipping archive copy on retry.",
                old_version,
                archive_dir,
            )

        winner_model_path = Path(winner["model_path"])
        trained_at = datetime.fromtimestamp(
            winner_model_path.stat().st_mtime,
            tz=timezone.utc,
        ).isoformat()
        promoted_at = datetime.now(timezone.utc).isoformat()

        new_metrics: dict[str, Any] = {
            "model_version": new_version,
            "model_family": winner["model_family"],
            "feature_names": list(FEATURE_COLUMNS),
            "eval_rows": int(winner["eval_rows"]),
            "rmse": round(float(winner["rmse"]), 4),
            "mae": round(float(winner["mae"]), 4),
            "r2": round(float(winner["r2"]), 4),
            "random_state": 42,
            "trained_at": trained_at,
            "promoted_at": promoted_at,
            "previous_version": old_version,
            "promoted_from_run_id": run_id,
        }

        tmp_model_path = champion_dir / ".model.joblib.tmp"
        shutil.copy2(winner_model_path, tmp_model_path)
        os.replace(tmp_model_path, champion_model_path)

        tmp_metrics_path = champion_dir / ".metrics.json.tmp"
        tmp_metrics_path.write_text(
            json.dumps(new_metrics, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_metrics_path, champion_metrics_path)

        logger.info(
            "Promoted %s (%s) from v%s -> v%s (R2=%.4f, RMSE=%.4f, MAE=%.4f)",
            winner["model_name"],
            winner["model_family"],
            old_version,
            new_version,
            new_metrics["r2"],
            new_metrics["rmse"],
            new_metrics["mae"],
        )

        return {
            "promoted": True,
            "old_version": old_version,
            "new_version": new_version,
            "model_family": winner["model_family"],
            "archive_dir": str(archive_dir),
        }

    @task
    def keep_current_champion() -> dict[str, Any]:
        """Log why promotion was skipped without modifying artifacts/champion/."""
        context = get_current_context()
        ti = context["ti"]
        decision = ti.xcom_pull(task_ids="choose_branch", key="decision")

        logger.info(
            "Keeping current Champion v%s (%s, R2=%.4f). "
            "Best challenger: %s (%s, R2=%.4f, RMSE=%.4f, MAE=%.4f, delta=%+.4f). "
            "Reason: %s",
            decision["champion_version"],
            decision["champion_family"],
            decision["champion_r2"],
            decision["best_model_name"],
            decision["best_model_family"],
            decision["best_r2"],
            decision["best_rmse"],
            decision["best_mae"],
            decision["delta_r2"],
            decision["reason"],
        )

        return {
            "promoted": False,
            "champion_version": decision["champion_version"],
            "reason": decision["reason"],
        }

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary() -> dict[str, Any]:
        """Log a single-paragraph end-of-run summary regardless of branch chosen."""
        context = get_current_context()
        ti = context["ti"]
        run_id = context["run_id"]

        decision = ti.xcom_pull(task_ids="choose_branch", key="decision")
        promo_info = ti.xcom_pull(task_ids="promote_challenger")

        if promo_info:
            champion_version_after = str(promo_info["new_version"])
            outcome = (
                f"Promoted {decision['best_model_family']} from "
                f"v{promo_info['old_version']} to v{champion_version_after}"
            )
        else:
            champion_version_after = str(decision["champion_version"])
            outcome = (
                f"Kept Champion v{champion_version_after} "
                f"({decision['reason']})"
            )

        logger.info(
            "Pipeline Summary — Run '%s' chose '%s'. Before this run, Champion was "
            "v%s (%s, R2=%.4f). Best challenger was %s (%s) with RMSE=%.4f, "
            "MAE=%.4f, R2=%.4f (delta=%+.4f vs thresholds R2>=%.2f, delta>=%.3f). "
            "Outcome: %s.",
            run_id,
            decision["branch"],
            decision["champion_version"],
            decision["champion_family"],
            decision["champion_r2"],
            decision["best_model_name"],
            decision["best_model_family"],
            decision["best_rmse"],
            decision["best_mae"],
            decision["best_r2"],
            decision["delta_r2"],
            decision["min_r2"],
            decision["min_delta_r2"],
            outcome,
        )

        return {
            "run_id": run_id,
            "decision": decision["branch"],
            "champion_version_before": decision["champion_version"],
            "champion_version_after": champion_version_after,
            "best_challenger": decision["best_model_family"],
            "best_rmse": decision["best_rmse"],
            "best_mae": decision["best_mae"],
            "best_r2": decision["best_r2"],
            "delta_r2": decision["delta_r2"],
            "outcome": outcome,
        }

    merged = merge_datasets()
    validated = validate_training_data(merged)
    rf_info = train_random_forest(validated)
    hgb_info = train_hist_gb(validated)
    eval_results = evaluate_candidates(rf_info, hgb_info)
    branch = choose_branch(eval_results)
    promoted = promote_challenger(eval_results)
    kept = keep_current_champion()
    summary = log_pipeline_summary()

    (
        merged
        >> validated
        >> [rf_info, hgb_info]
        >> eval_results
        >> branch
        >> [promoted, kept]
        >> summary
    )


retrain_and_promote_pipeline()
