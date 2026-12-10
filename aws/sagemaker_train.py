"""
PropVal Analytics — SageMaker Scikit-Learn Training & Inference Script
======================================================================
Self-contained entrypoint for AWS SageMaker Scikit-Learn containers
(framework_version="1.4-2", Python 3.10). Handles both managed Training Jobs
(and local/notebook execution) as well as real-time endpoint inference via
model_fn, input_fn, predict_fn, and output_fn.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: List[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN: str = "MedHouseVal"


def load_training_data(
    train_path: str,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load training data from CSV(s) in train_path or fall back to California Housing."""
    dfs: List[pd.DataFrame] = []

    if train_path:
        path = Path(train_path)
        if path.is_file() and path.suffix.lower() == ".csv":
            csv_files = [path]
        elif path.is_dir():
            csv_files = sorted(path.glob("*.csv"))
        else:
            csv_files = []

        required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
        for csv_file in csv_files:
            df_part = pd.read_csv(csv_file)
            if required.issubset(df_part.columns):
                dfs.append(df_part)

    if dfs:
        df = pd.concat(dfs, ignore_index=True)
    else:
        dataset = fetch_california_housing(as_frame=True)
        full_df = dataset.frame.copy()
        rng = np.random.default_rng(random_state)
        shuffled_idx = rng.permutation(len(full_df))
        n_train = int(len(full_df) * 0.80)
        df = full_df.iloc[shuffled_idx[:n_train]].reset_index(drop=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_pipeline(
    max_iter: int = 600,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    l2_regularization: float = 0.0,
    random_state: int = 42,
) -> Pipeline:
    """Build the winning HistGradientBoostingRegressor preprocessing pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=max_iter,
                    learning_rate=learning_rate,
                    max_leaf_nodes=max_leaf_nodes,
                    l2_regularization=l2_regularization,
                    random_state=random_state,
                ),
            ),
        ]
    )


def model_fn(model_dir: str) -> Pipeline:
    """Load and return the serialized scikit-learn Pipeline from model_dir."""
    model_path = Path(model_dir) / "model.joblib"
    return joblib.load(model_path)


def input_fn(
    request_body: Union[str, bytes],
    request_content_type: str = "application/json",
) -> pd.DataFrame:
    """Parse JSON single or batch feature payloads into an ordered DataFrame."""
    content_type = (request_content_type or "").split(";")[0].strip().lower()
    if content_type != "application/json":
        raise ValueError(
            f"Unsupported content type '{request_content_type}'. Expected 'application/json'."
        )

    if isinstance(request_body, bytes):
        raw_text = request_body.decode("utf-8")
    else:
        raw_text = request_body

    payload = json.loads(raw_text)

    if isinstance(payload, dict):
        if "records" in payload:
            records = payload["records"]
        elif "instances" in payload:
            records = payload["instances"]
        else:
            records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(
            "JSON payload must be a feature dict, a list of feature dicts, "
            "or an object containing 'records' or 'instances'."
        )

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("Payload must contain at least one feature record.")

    ordered_rows: List[Dict[str, float]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Record at index {idx} must be a JSON object.")
        missing = [col for col in FEATURE_COLUMNS if col not in rec]
        if missing:
            raise ValueError(
                f"Record at index {idx} is missing required feature(s): {missing}"
            )
        ordered_rows.append({col: float(rec[col]) for col in FEATURE_COLUMNS})

    return pd.DataFrame(ordered_rows, columns=FEATURE_COLUMNS)


def predict_fn(input_data: pd.DataFrame, model: Pipeline) -> List[float]:
    """Run inference with the loaded Pipeline and return rounded float predictions."""
    preds = model.predict(input_data[FEATURE_COLUMNS])
    return [round(float(v), 4) for v in preds]


def output_fn(
    prediction: List[float],
    response_content_type: str = "application/json",
) -> str:
    """Serialize predictions to the JSON structure expected by app/main.py."""
    accept_type = (response_content_type or "application/json").split(";")[0].strip().lower()
    if accept_type not in ("application/json", "*/*"):
        raise ValueError(
            f"Unsupported response content type '{response_content_type}'. "
            "Expected 'application/json'."
        )

    preds_list = [round(float(v), 4) for v in prediction]
    return json.dumps({"predictions": preds_list})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PropVal HistGradientBoostingRegressor pipeline for SageMaker."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"),
        help="Output directory for serialized model.joblib.",
    )
    parser.add_argument(
        "--train",
        type=str,
        default=os.environ.get("SM_CHANNEL_TRAIN", ""),
        help="Directory or CSV file containing training data with MedHouseVal.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=600,
        help="HistGradientBoostingRegressor max_iter (default: 600).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.05,
        help="HistGradientBoostingRegressor learning_rate (default: 0.05).",
    )
    parser.add_argument(
        "--max-leaf-nodes",
        type=int,
        default=31,
        help="HistGradientBoostingRegressor max_leaf_nodes (default: 31).",
    )
    parser.add_argument(
        "--l2-regularization",
        type=float,
        default=0.0,
        help="HistGradientBoostingRegressor l2_regularization (default: 0.0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    X_train, y_train = load_training_data(
        train_path=args.train,
        random_state=args.random_state,
    )
    model_pipeline = build_pipeline(
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.max_leaf_nodes,
        l2_regularization=args.l2_regularization,
        random_state=args.random_state,
    )
    model_pipeline.fit(X_train, y_train)

    out_dir = Path(args.model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_model_path = out_dir / "model.joblib"
    joblib.dump(model_pipeline, saved_model_path)

    print(
        f"Trained HistGradientBoostingRegressor on {len(X_train):,} rows -> "
        f"saved model artifact to '{saved_model_path}'"
    )
