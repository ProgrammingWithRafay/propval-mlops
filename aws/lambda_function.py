"""
PropVal Analytics — AWS Lambda Serverless Proxy Function
========================================================
Lightweight stdlib-only AWS Lambda handler (Python 3.12 / 3.13) that validates
incoming 8-feature California Housing payloads at the edge and forwards them
to the EC2 FastAPI /predict endpoint, annotating responses with proxy metadata
and logging structured summaries to CloudWatch Logs.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import time
from typing import Any
import urllib.error
import urllib.request

logger = logging.getLogger()
logger.setLevel(logging.INFO)

REQUIRED_FEATURES: tuple[str, ...] = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
)

REQUEST_TIMEOUT_SECONDS = 25


def _json_response(status_code: int, payload: dict[str, Any]) -> dict[str, Any]:
    """Build a Lambda Function URL / API Gateway JSON response."""
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _parse_event_payload(event: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Parse either a Lambda Function URL event or a direct Console JSON event."""
    if not isinstance(event, dict):
        return None, "Event payload must be a JSON object."

    # Lambda Function URL / HTTP API event envelope
    if "body" in event or "requestContext" in event:
        raw_body = event.get("body")
        if raw_body is None or (isinstance(raw_body, str) and not raw_body.strip()):
            return None, "Request body is missing."
        if isinstance(raw_body, dict):
            return raw_body, None
        if not isinstance(raw_body, str):
            return None, "Request body must be a JSON string or object."

        if event.get("isBase64Encoded"):
            try:
                raw_body = base64.b64decode(raw_body).decode("utf-8")
            except Exception as exc:
                return None, f"Failed to decode base64 request body: {exc}"

        try:
            parsed = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON in request body: {exc.msg}"

        if not isinstance(parsed, dict):
            return None, "JSON request body must be an object."
        return parsed, None

    # Direct JSON test event from the AWS Lambda Console
    if not event:
        return None, "Request payload is empty."
    return event, None


def _validate_features(
    payload: dict[str, Any],
) -> tuple[dict[str, float] | None, list[str], list[str]]:
    """Verify all 8 required California Housing keys exist and are finite numbers."""
    missing_fields: list[str] = []
    invalid_fields: list[str] = []
    validated: dict[str, float] = {}

    for key in REQUIRED_FEATURES:
        if key not in payload:
            missing_fields.append(key)
            continue

        value = payload[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            invalid_fields.append(key)
            continue

        validated[key] = float(value)

    if missing_fields or invalid_fields:
        return None, missing_fields, invalid_fields
    return validated, [], []


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint for POST /predict proxying to EC2 FastAPI."""
    start_time = time.perf_counter()

    ec2_api_url = os.environ.get("EC2_API_URL", "").strip().rstrip("/")
    if not ec2_api_url:
        logger.error("Configuration error: EC2_API_URL environment variable is not set.")
        return _json_response(
            500,
            {
                "error": "EC2_API_URL is not configured.",
                "proxy_source": "aws_lambda",
            },
        )

    payload, parse_error = _parse_event_payload(event)
    if parse_error or payload is None:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        logger.warning(
            "Rejected malformed request (HTTP 400, %.2fms): %s",
            latency_ms,
            parse_error,
        )
        return _json_response(
            400,
            {
                "error": "Invalid request payload",
                "detail": parse_error,
                "proxy_source": "aws_lambda",
            },
        )

    validated, missing_fields, invalid_fields = _validate_features(payload)
    if validated is None:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        logger.warning(
            "Validation failed at Lambda edge (HTTP 400, %.2fms) | missing=%s | invalid=%s",
            latency_ms,
            missing_fields,
            invalid_fields,
        )
        return _json_response(
            400,
            {
                "error": "Input validation failed",
                "missing_fields": missing_fields,
                "invalid_fields": invalid_fields,
                "proxy_source": "aws_lambda",
            },
        )

    target_url = f"{ec2_api_url}/predict"
    request_bytes = json.dumps(validated).encode("utf-8")
    req = urllib.request.Request(
        url=target_url,
        data=request_bytes,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            raw_resp = resp.read().decode("utf-8")
            ec2_status = resp.status
    except urllib.error.HTTPError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        raw_err = exc.read().decode("utf-8", errors="replace")
        try:
            err_body = json.loads(raw_err)
            if not isinstance(err_body, dict):
                err_body = {"detail": err_body}
        except json.JSONDecodeError:
            err_body = {"detail": raw_err}

        logger.warning(
            "EC2 returned HTTP %d (lambda_total_latency_ms=%.2fms) for %s",
            exc.code,
            latency_ms,
            target_url,
        )
        return _json_response(exc.code, err_body)
    except (urllib.error.URLError, TimeoutError) as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        reason = getattr(exc, "reason", str(exc))
        logger.error(
            "Failed to reach EC2 at %s (HTTP 502, lambda_total_latency_ms=%.2fms): %s",
            target_url,
            latency_ms,
            reason,
        )
        return _json_response(
            502,
            {
                "error": "Upstream EC2 inference service unavailable",
                "detail": str(reason),
                "proxy_source": "aws_lambda",
                "lambda_total_latency_ms": latency_ms,
            },
        )

    try:
        ec2_data = json.loads(raw_resp)
        if not isinstance(ec2_data, dict):
            ec2_data = {"response": ec2_data}
    except json.JSONDecodeError:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        logger.error(
            "EC2 returned non-JSON response (HTTP %d, lambda_total_latency_ms=%.2fms)",
            ec2_status,
            latency_ms,
        )
        return _json_response(
            502,
            {
                "error": "Upstream EC2 returned invalid JSON",
                "proxy_source": "aws_lambda",
                "lambda_total_latency_ms": latency_ms,
            },
        )

    lambda_total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    ec2_data["proxy_source"] = "aws_lambda"
    ec2_data["lambda_total_latency_ms"] = lambda_total_latency_ms

    logger.info(
        "Proxy success | status=%d | model_version=%s | inference_source=%s | "
        "predicted_median_value=%s | ec2_latency_ms=%s | lambda_total_latency_ms=%.2f",
        ec2_status,
        ec2_data.get("model_version"),
        ec2_data.get("inference_source"),
        ec2_data.get("predicted_median_value"),
        ec2_data.get("latency_ms"),
        lambda_total_latency_ms,
    )
    return _json_response(200, ec2_data)
