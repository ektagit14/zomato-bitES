"""Privacy-minimal prediction logging and in-process serving metrics."""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "predictions.jsonl"
PREDICTION_ENDPOINTS = frozenset({"/predict/eta", "/predict/cancel-risk"})


class MonitoringState:
    """Thread-safe counters, rolling cancellation gauge, and latency samples."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total_predictions = 0
        self._total_errors = 0
        self._cancel_flags: deque[bool] = deque(maxlen=100)
        self._latencies_ms: deque[float] = deque(maxlen=10_000)

    def record(
        self,
        *,
        endpoint: str,
        model_version: str,
        prediction: float | None,
        confidence: float | None,
        latency_ms: float,
        error: bool = False,
        cancel_flag: bool | None = None,
    ) -> dict[str, Any]:
        latency_ms = float(latency_ms)
        if not math.isfinite(latency_ms) or latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        if confidence is not None and not math.isfinite(float(confidence)):
            raise ValueError("confidence must be finite or None")
        if prediction is not None and not math.isfinite(float(prediction)):
            raise ValueError("prediction must be finite or None")

        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "error": bool(error),
            "cancel_flag": cancel_flag,
        }
        serialized = json.dumps(entry, separators=(",", ":"), allow_nan=False)
        with self._lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8", newline="\n") as log_file:
                log_file.write(serialized + "\n")
            if error:
                self._total_errors += 1
            else:
                self._total_predictions += 1
            if (
                not error
                and endpoint == "/predict/cancel-risk"
                and cancel_flag is not None
            ):
                self._cancel_flags.append(bool(cancel_flag))
            self._latencies_ms.append(latency_ms)
        return entry

    def reset_metrics(self) -> None:
        """Reset in-memory metrics without deleting persistent prediction logs."""
        with self._lock:
            self._total_predictions = 0
            self._total_errors = 0
            self._cancel_flags.clear()
            self._latencies_ms.clear()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = np.asarray(self._latencies_ms, dtype=float)
            if latencies.size:
                percentiles = np.percentile(latencies, [50, 95, 99])
                latency_summary: dict[str, float | int | None] = {
                    "count": int(latencies.size),
                    "p50_ms": float(percentiles[0]),
                    "p95_ms": float(percentiles[1]),
                    "p99_ms": float(percentiles[2]),
                }
            else:
                latency_summary = {
                    "count": 0,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None,
                }
            cancel_rate = (
                sum(self._cancel_flags) / len(self._cancel_flags)
                if self._cancel_flags
                else None
            )
            return {
                "total_predictions": self._total_predictions,
                "total_errors": self._total_errors,
                "cancel_flag_rate_last_100": cancel_rate,
                "cancel_flag_observations": len(self._cancel_flags),
                "latency_ms": latency_summary,
            }


MONITORING = MonitoringState()


def record_prediction(
    *,
    endpoint: str,
    model_version: str,
    prediction: float | None,
    confidence: float | None,
    latency_ms: float,
    error: bool = False,
    cancel_flag: bool | None = None,
) -> dict[str, Any]:
    """Write an allow-listed prediction event and update in-memory metrics."""
    if endpoint not in PREDICTION_ENDPOINTS:
        raise ValueError(f"Unsupported prediction endpoint: {endpoint}")
    return MONITORING.record(
        endpoint=endpoint,
        model_version=model_version,
        prediction=prediction,
        confidence=confidence,
        latency_ms=latency_ms,
        error=error,
        cancel_flag=cancel_flag,
    )


def reset_metrics() -> None:
    MONITORING.reset_metrics()


def monitoring_snapshot() -> dict[str, Any]:
    return MONITORING.snapshot()