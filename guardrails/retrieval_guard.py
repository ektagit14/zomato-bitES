"""Similarity-threshold guardrail for policy retrieval."""

from __future__ import annotations

import math


REFUSAL_TEXT = "I don't have information about that. Please contact support."
THRESHOLDS = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def should_refuse(similarity: float, threshold: float) -> bool:
    if not math.isfinite(similarity):
        raise ValueError("similarity must be finite")
    if threshold not in THRESHOLDS:
        raise ValueError(f"threshold must be one of {THRESHOLDS}")
    return similarity < threshold
