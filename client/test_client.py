"""
PropVal Analytics — Automated API Verification Test Client
==========================================================
Standalone HTTP test client for verifying all FastAPI inference endpoints
locally (default http://127.0.0.1:8000) or remotely (e.g., EC2 deployment).

Usage:
    python client/test_client.py
    python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
import time
from typing import Any, Callable

import httpx

HTTP_TIMEOUT_SECONDS = 30.0

VALID_PROPERTIES: list[tuple[str, dict[str, float]]] = [
    (
        "Predict Valid #1 (Bay Area)",
        {
            "MedInc": 8.3252,
            "HouseAge": 41.0,
            "AveRooms": 6.9841,
            "AveBedrms": 1.0238,
            "Population": 322.0,
            "AveOccup": 2.5556,
            "Latitude": 37.88,
            "Longitude": -122.23,
        },
    ),
    (
        "Predict Valid #2 (Los Angeles)",
        {
            "MedInc": 4.2500,
            "HouseAge": 28.0,
            "AveRooms": 5.1500,
            "AveBedrms": 1.0800,
            "Population": 1650.0,
            "AveOccup": 3.1200,
            "Latitude": 34.05,
            "Longitude": -118.24,
        },
    ),
    (
        "Predict Valid #3 (San Diego)",
        {
            "MedInc": 6.1200,
            "HouseAge": 18.0,
            "AveRooms": 6.3000,
            "AveBedrms": 1.0500,
            "Population": 980.0,
            "AveOccup": 2.7500,
            "Latitude": 32.72,
            "Longitude": -117.16,
        },
    ),
]

INVALID_PROPERTY: dict[str, Any] = {
    "MedInc": -5.0,
    "HouseAge": 20.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 500.0,
    "AveOccup": 2.5,
    "Latitude": 37.5,
    # Longitude intentionally omitted alongside invalid negative MedInc
}


@dataclass
class CheckResult:
    test_case: str
    method: str
    endpoint: str
    expected: str
    actual: str
    latency_ms: float
    passed: bool
    error_detail: str = ""


def run_check(
    client: httpx.Client,
    base_url: str,
    test_case: str,
    method: str,
    endpoint: str,
    expected_status: int,
    validator: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
    json_payload: dict[str, Any] | None = None,
) -> tuple[CheckResult, dict[str, Any] | None]:
    """Execute one HTTP check, time round-trip latency, and validate the response."""
    url = f"{base_url}{endpoint}"
    start = time.perf_counter()
    try:
        response = client.request(method, url, json=json_payload)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    except httpx.RequestError as exc:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return (
            CheckResult(
                test_case=test_case,
                method=method,
                endpoint=endpoint,
                expected=str(expected_status),
                actual="CONN_ERR",
                latency_ms=latency_ms,
                passed=False,
                error_detail=str(exc),
            ),
            None,
        )

    actual_status = response.status_code
    body: dict[str, Any] | None = None
    try:
        parsed = response.json()
        if isinstance(parsed, dict):
            body = parsed
    except ValueError:
        body = None

    if actual_status != expected_status:
        return (
            CheckResult(
                test_case=test_case,
                method=method,
                endpoint=endpoint,
                expected=str(expected_status),
                actual=str(actual_status),
                latency_ms=latency_ms,
                passed=False,
                error_detail=f"Expected HTTP {expected_status}, got {actual_status}: {response.text[:200]}",
            ),
            body,
        )

    if validator is not None:
        if body is None:
            return (
                CheckResult(
                    test_case=test_case,
                    method=method,
                    endpoint=endpoint,
                    expected=str(expected_status),
                    actual=str(actual_status),
                    latency_ms=latency_ms,
                    passed=False,
                    error_detail="Response body was not a valid JSON object.",
                ),
                None,
            )
        ok, err_msg = validator(body)
        return (
            CheckResult(
                test_case=test_case,
                method=method,
                endpoint=endpoint,
                expected=str(expected_status),
                actual=str(actual_status),
                latency_ms=latency_ms,
                passed=ok,
                error_detail=err_msg,
            ),
            body,
        )

    return (
        CheckResult(
            test_case=test_case,
            method=method,
            endpoint=endpoint,
            expected=str(expected_status),
            actual=str(actual_status),
            latency_ms=latency_ms,
            passed=True,
        ),
        body,
    )


def print_summary_table(
    results: list[CheckResult],
    model_version: str,
    inference_source: str,
) -> None:
    """Print an aligned ASCII summary table and overall result line."""
    headers = [
        "Test Case",
        "Method",
        "Endpoint",
        "Expected",
        "Actual",
        "Latency (ms)",
        "PASS/FAIL",
    ]
    rows = [
        [
            r.test_case,
            r.method,
            r.endpoint,
            r.expected,
            r.actual,
            f"{r.latency_ms:.2f}",
            "PASS" if r.passed else "FAIL",
        ]
        for r in results
    ]

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    right_aligned = {3, 4, 5}

    def fmt_row(cells: list[str]) -> str:
        formatted = [
            cells[i].rjust(widths[i]) if i in right_aligned else cells[i].ljust(widths[i])
            for i in range(len(cells))
        ]
        return "| " + " | ".join(formatted) + " |"

    border = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    print(border)
    print(fmt_row(headers))
    print(border)
    for row in rows:
        print(fmt_row(row))
    print(border)

    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    status_label = "PASSED" if passed_count == total_count else "FAILED"
    print(
        f"Summary: model_version={model_version} | "
        f"inference_source={inference_source} | "
        f"{passed_count}/{total_count} {status_label}"
    )

    failures = [r for r in results if not r.passed]
    if failures:
        print("\nFailure details:")
        for fail in failures:
            print(f"  - {fail.test_case}: {fail.error_detail}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run automated end-to-end checks against the PropVal FastAPI service."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Base URL of the FastAPI server (default: http://127.0.0.1:8000).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.base_url.strip().rstrip("/")
    print(f"Target API: {base_url}\n")

    results: list[CheckResult] = []
    active_model_version = "unknown"
    active_inference_source = "unknown"

    with httpx.Client(timeout=HTTP_TIMEOUT_SECONDS) as client:
        # 1. GET /health
        def check_health(body: dict[str, Any]) -> tuple[bool, str]:
            if body.get("status") != "ok":
                return False, f"Expected status=='ok', got {body.get('status')!r}"
            if body.get("model_loaded") is not True:
                return False, f"Expected model_loaded is True, got {body.get('model_loaded')!r}"
            return True, ""

        res, body = run_check(
            client, base_url, "Health Check", "GET", "/health", 200, check_health
        )
        results.append(res)
        if body and body.get("model_version"):
            active_model_version = str(body["model_version"])

        # 2. GET /model/info
        def check_model_info(body: dict[str, Any]) -> tuple[bool, str]:
            missing = [
                key
                for key in ("model_version", "model_family", "r2")
                if key not in body or body[key] is None
            ]
            if missing:
                return False, f"Missing required keys in /model/info: {missing}"
            return True, ""

        res, body = run_check(
            client, base_url, "Model Info", "GET", "/model/info", 200, check_model_info
        )
        results.append(res)
        if body and body.get("model_version"):
            active_model_version = str(body["model_version"])

        # 3-5. POST /predict (3 distinct valid California property payloads)
        def check_predict(body: dict[str, Any]) -> tuple[bool, str]:
            required = (
                "predicted_median_value",
                "model_version",
                "latency_ms",
                "inference_source",
            )
            missing = [k for k in required if k not in body or body[k] is None]
            if missing:
                return False, f"Missing required keys in /predict: {missing}"
            return True, ""

        for label, payload in VALID_PROPERTIES:
            res, body = run_check(
                client,
                base_url,
                label,
                "POST",
                "/predict",
                200,
                check_predict,
                json_payload=payload,
            )
            results.append(res)
            if body:
                if body.get("model_version"):
                    active_model_version = str(body["model_version"])
                if body.get("inference_source"):
                    active_inference_source = str(body["inference_source"])

        # 6. POST /predict (invalid payload -> 422)
        res, _ = run_check(
            client,
            base_url,
            "Predict Invalid (422)",
            "POST",
            "/predict",
            422,
            json_payload=INVALID_PROPERTY,
        )
        results.append(res)

        # 7. POST /predict/batch (3 valid records)
        def check_batch(body: dict[str, Any]) -> tuple[bool, str]:
            preds = body.get("predictions")
            summary = body.get("summary")
            if not isinstance(preds, list) or len(preds) != 3:
                return False, f"Expected 3 predictions, got {preds!r}"
            if not isinstance(summary, dict) or summary.get("count") != 3:
                return False, f"Expected summary['count']==3, got {summary!r}"
            return True, ""

        batch_payload = {"records": [payload for _, payload in VALID_PROPERTIES]}
        res, body = run_check(
            client,
            base_url,
            "Predict Batch (3 records)",
            "POST",
            "/predict/batch",
            200,
            check_batch,
            json_payload=batch_payload,
        )
        results.append(res)
        if body and body.get("inference_source"):
            active_inference_source = str(body["inference_source"])

        # 8. GET /stats
        def check_stats(body: dict[str, Any]) -> tuple[bool, str]:
            missing = [
                k
                for k in ("total_predictions_served", "mean_latency_ms")
                if k not in body or body[k] is None
            ]
            if missing:
                return False, f"Missing required keys in /stats: {missing}"
            return True, ""

        res, _ = run_check(
            client, base_url, "Serving & Batch Stats", "GET", "/stats", 200, check_stats
        )
        results.append(res)

        # 9. POST /model/reload
        def check_reload(body: dict[str, Any]) -> tuple[bool, str]:
            missing = [
                k
                for k in ("previous_model_version", "new_model_version")
                if k not in body or body[k] is None
            ]
            if missing:
                return False, f"Missing required keys in /model/reload: {missing}"
            return True, ""

        res, body = run_check(
            client, base_url, "Model Hot Reload", "POST", "/model/reload", 200, check_reload
        )
        results.append(res)
        if body and body.get("new_model_version"):
            active_model_version = str(body["new_model_version"])

    print_summary_table(results, active_model_version, active_inference_source)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
