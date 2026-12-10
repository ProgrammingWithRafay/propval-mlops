"""
PropVal Analytics — Streamlit Valuation & Monitoring Frontend
=============================================================
Single-page UI strictly decoupled from model code and local storage:
all predictions, model metadata, stats, and reloads flow over HTTP
via httpx against the configured FastAPI service (API_BASE_URL).
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
import httpx
import streamlit as st

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip().rstrip("/")
HTTP_TIMEOUT_SECONDS = 15.0

DEFAULT_FEATURES: dict[str, float] = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def format_422_error(response: httpx.Response) -> str:
    """Parse FastAPI HTTP 422 validation errors into a readable summary."""
    try:
        body = response.json()
        details = body.get("detail", [])
    except ValueError:
        return f"HTTP 422 Unprocessable Entity: {response.text}"

    if not isinstance(details, list) or not details:
        return f"HTTP 422 Unprocessable Entity: {body}"

    lines = ["**HTTP 422 Validation Error:**"]
    for item in details:
        if isinstance(item, dict):
            loc = [str(part) for part in item.get("loc", []) if part != "body"]
            field_name = ".".join(loc) if loc else "request"
            msg = item.get("msg", "Invalid value")
            lines.append(f"- `{field_name}`: {msg}")
        else:
            lines.append(f"- {item}")
    return "\n".join(lines)


def api_get(path: str) -> tuple[dict[str, Any] | None, str | None]:
    """Perform a GET request against FastAPI and return (json_data, error_msg)."""
    url = f"{API_BASE_URL}{path}"
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
            resp = client.get(url)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"GET `{path}` failed with HTTP {resp.status_code}: {resp.text}"
    except httpx.RequestError as exc:
        return None, f"Could not connect to API at `{url}` ({exc})."


def api_post(
    path: str,
    payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Perform a POST request against FastAPI and return (json_data, error_msg)."""
    url = f"{API_BASE_URL}{path}"
    try:
        with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
            resp = client.post(url, json=payload)
        if resp.status_code == 200:
            return resp.json(), None
        if resp.status_code == 422:
            return None, format_422_error(resp)
        return None, f"POST `{path}` failed with HTTP {resp.status_code}: {resp.text}"
    except httpx.RequestError as exc:
        return None, f"Could not connect to API at `{url}` ({exc})."


def fmt_metric(value: Any, decimals: int = 4) -> str:
    """Format numeric metrics cleanly with fallback for None."""
    if value is None:
        return "N/A"
    return f"{float(value):.{decimals}f}"


st.set_page_config(
    page_title="PropVal Analytics",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 1rem;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Concise Header
hdr_left, hdr_right = st.columns([3, 2])
with hdr_left:
    st.markdown("## PropVal Analytics — Housing Valuation Dashboard")
with hdr_right:
    st.markdown(
        f"<div style='text-align:right; padding-top:0.85rem; color:#6b7280;'>"
        f"Connected API: <code>{API_BASE_URL}</code></div>",
        unsafe_allow_html=True,
    )

st.divider()

# Session state initialization
st.session_state.setdefault("prediction_result", None)
st.session_state.setdefault("prediction_error", None)
st.session_state.setdefault("reload_result", None)
st.session_state.setdefault("reload_error", None)

left_col, right_col = st.columns([1.05, 1.0], gap="large")

# ---------------------------------------------------------------------------
# Left Column — Property Valuation Input & Prediction
# ---------------------------------------------------------------------------
with left_col:
    st.subheader("Property Valuation Input")

    in_col1, in_col2 = st.columns(2)
    with in_col1:
        med_inc = st.number_input(
            "MedInc ($10k)",
            value=DEFAULT_FEATURES["MedInc"],
            step=0.1,
            format="%.4f",
        )
        ave_rooms = st.number_input(
            "AveRooms",
            value=DEFAULT_FEATURES["AveRooms"],
            step=0.1,
            format="%.4f",
        )
        population = st.number_input(
            "Population",
            value=DEFAULT_FEATURES["Population"],
            step=10.0,
            format="%.1f",
        )
        latitude = st.number_input(
            "Latitude",
            value=DEFAULT_FEATURES["Latitude"],
            step=0.05,
            format="%.4f",
        )

    with in_col2:
        house_age = st.number_input(
            "HouseAge (years)",
            value=DEFAULT_FEATURES["HouseAge"],
            step=1.0,
            format="%.1f",
        )
        ave_bedrms = st.number_input(
            "AveBedrms",
            value=DEFAULT_FEATURES["AveBedrms"],
            step=0.1,
            format="%.4f",
        )
        ave_occup = st.number_input(
            "AveOccup",
            value=DEFAULT_FEATURES["AveOccup"],
            step=0.1,
            format="%.4f",
        )
        longitude = st.number_input(
            "Longitude",
            value=DEFAULT_FEATURES["Longitude"],
            step=0.05,
            format="%.4f",
        )

    if st.button("Predict", type="primary", width="stretch"):
        payload = {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
        }
        result, err = api_post("/predict", payload=payload)
        st.session_state["prediction_result"] = result
        st.session_state["prediction_error"] = err

    if st.session_state["prediction_error"]:
        st.error(st.session_state["prediction_error"])
    elif st.session_state["prediction_result"]:
        res = st.session_state["prediction_result"]
        raw_val = float(res["predicted_median_value"])
        usd_val = raw_val * 100_000.0

        with st.container(border=True):
            st.markdown("**Latest Valuation Result**")
            m1, m2 = st.columns(2)
            m1.metric("Estimated Value (USD)", f"${usd_val:,.0f}")
            m2.metric("Raw Value ($100k units)", f"{raw_val:.4f}")

            m3, m4, m5 = st.columns(3)
            m3.metric("Model Version", f"v{res['model_version']}")
            m4.metric("Latency", f"{float(res['latency_ms']):.2f} ms")
            m5.metric("Inference Source", str(res["inference_source"]))

# ---------------------------------------------------------------------------
# Right Column — Model & Batch Stats Card + Reload
# ---------------------------------------------------------------------------
with right_col:
    title_col, refresh_col, reload_col = st.columns([2.2, 1.0, 1.4])
    with title_col:
        st.subheader("Model & Serving Stats")
    with refresh_col:
        if st.button("Refresh Stats", width="stretch"):
            st.rerun()
    with reload_col:
        if st.button("Reload Champion Model", width="stretch"):
            reload_res, reload_err = api_post("/model/reload")
            st.session_state["reload_result"] = reload_res
            st.session_state["reload_error"] = reload_err
            st.rerun()

    if st.session_state["reload_error"]:
        st.error(st.session_state["reload_error"])
    elif st.session_state["reload_result"]:
        rel = st.session_state["reload_result"]
        st.success(
            f"Reload status: **{rel['status']}** "
            f"(v{rel['previous_model_version']} → v{rel['new_model_version']})"
        )

    model_info, model_err = api_get("/model/info")
    stats_data, stats_err = api_get("/stats")

    # 1. Champion Model Section
    with st.container(border=True):
        st.markdown("**Champion Model**")
        if model_err:
            st.error(model_err)
        elif model_info:
            c1, c2 = st.columns(2)
            c1.metric("Version", f"v{model_info['model_version']}")
            c2.metric("Model Family", str(model_info["model_family"]))

            c3, c4, c5 = st.columns(3)
            c3.metric("RMSE", fmt_metric(model_info.get("rmse"), 4))
            c4.metric("MAE", fmt_metric(model_info.get("mae"), 4))
            c5.metric("R²", fmt_metric(model_info.get("r2"), 4))

    # 2. Live API Serving Stats Section
    with st.container(border=True):
        st.markdown("**Live API Serving Stats**")
        if stats_err:
            st.error(stats_err)
        elif stats_data:
            s1, s2, s3 = st.columns(3)
            s1.metric("Predictions Served", f"{int(stats_data['total_predictions_served']):,}")
            s2.metric("Requests Served", f"{int(stats_data['total_requests_served']):,}")
            s3.metric("Mean Latency", f"{float(stats_data['mean_latency_ms']):.2f} ms")

    # 3. Airflow Batch Scoring Summary Section
    with st.container(border=True):
        st.markdown("**Airflow Batch Scoring Summary**")
        if stats_err:
            st.error(stats_err)
        elif stats_data and stats_data.get("latest_batch_stats"):
            batch = stats_data["latest_batch_stats"]
            b1, b2, b3 = st.columns(3)
            b1.metric("Record Count", f"{int(batch['record_count']):,}")
            b2.metric("Mean Prediction", fmt_metric(batch["mean_prediction"], 4))
            b3.metric("Extreme Count", f"{int(batch['extreme_prediction_count']):,}")

            b4, b5, b6 = st.columns(3)
            b4.metric("Min Prediction", fmt_metric(batch["min_prediction"], 4))
            b5.metric("Max Prediction", fmt_metric(batch["max_prediction"], 4))
            b6.metric("Model Version", f"v{batch['model_version']}")

            st.caption(f"Generated at: `{batch['generated_at']}`")
        elif stats_data:
            st.info("No Airflow batch scoring summary available yet.")
