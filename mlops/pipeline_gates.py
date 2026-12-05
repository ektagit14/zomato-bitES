"""Release gates for data quality, model performance, and prediction outputs."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import MODEL_FEATURES  # noqa: E402

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
ETA_MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
REPORT_PATH = ROOT / "reports" / "partE_serving_and_responsible_ai.md"
VERIFICATION_PATH = ROOT / "docs" / "verification_log.md"
EXPECTED_ENGINEERED_FEATURE_COUNT = len(MODEL_FEATURES)
EXPECTED_TRANSFORMED_FEATURE_COUNT = 30
MINIMUM_MINOR_CLASS_SHARE = 0.05
RAW_MODEL_INPUTS = (
    "order_ts",
    "restaurant_id",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
)


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    reasons: tuple[str, ...]
    metrics: dict[str, Any]


def _result(
    name: str,
    checks: list[tuple[bool, str]],
    metrics: dict[str, Any],
) -> GateResult:
    reasons = tuple(
        f"{'PASS' if passed else 'FAIL'}: {description}"
        for passed, description in checks
    )
    return GateResult(
        name=name,
        passed=all(passed for passed, _ in checks),
        reasons=reasons,
        metrics=metrics,
    )


def _dense(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def _model_input(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    excluded = {
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
    }
    excluded.discard(target)
    return frame.drop(columns=list(excluded), errors="ignore")


def data_quality_gate(data: pd.DataFrame | None = None) -> GateResult:
    source = pd.read_csv(TRAIN_PATH) if data is None else data.copy()
    required = {"cancelled", *RAW_MODEL_INPUTS}
    missing_columns = required.difference(source.columns)
    if missing_columns:
        return GateResult(
            name="data-quality",
            passed=False,
            reasons=(
                f"FAIL: required columns are missing: {sorted(missing_columns)}",
            ),
            metrics={"missing_columns": sorted(missing_columns)},
        )

    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    model_data = _model_input(source, target="cancelled")
    try:
        engineered = cancel_pipeline.named_steps["features"].transform(model_data)
        processed = _dense(
            cancel_pipeline.named_steps["preprocess"].transform(engineered)
        )
    except (KeyError, TypeError, ValueError) as error:
        return GateResult(
            name="data-quality",
            passed=False,
            reasons=(f"FAIL: fitted preprocessing could not transform the data: {error}",),
            metrics={},
        )

    target = source["cancelled"]
    classes = set(target.dropna().unique().tolist())
    target_is_binary = not target.isna().any() and classes == {0, 1}
    class_shares = target.value_counts(normalize=True)
    minority_share = (
        float(class_shares.min()) if target_is_binary and not class_shares.empty else 0.0
    )
    missing_processed = int((~np.isfinite(processed)).sum())
    constant_features = int(
        np.sum(np.ptp(processed, axis=0) == 0.0)
    ) if processed.size else processed.shape[1]
    actual_engineered_count = int(engineered.shape[1])
    actual_transformed_count = int(processed.shape[1])
    checks = [
        (
            actual_engineered_count == EXPECTED_ENGINEERED_FEATURE_COUNT
            and tuple(engineered.columns) == tuple(MODEL_FEATURES),
            f"engineered feature count/order is {actual_engineered_count}; expected "
            f"{EXPECTED_ENGINEERED_FEATURE_COUNT}",
        ),
        (
            actual_transformed_count == EXPECTED_TRANSFORMED_FEATURE_COUNT,
            f"preprocessed feature count is {actual_transformed_count}; expected "
            f"{EXPECTED_TRANSFORMED_FEATURE_COUNT}",
        ),
        (
            missing_processed == 0,
            f"non-finite values after fitted imputation: {missing_processed}",
        ),
        (
            target_is_binary,
            f"cancelled target is {'binary with both classes' if target_is_binary else 'not binary or contains missing values'}",
        ),
        (
            constant_features == 0,
            f"constant preprocessed features: {constant_features}",
        ),
        (
            minority_share >= MINIMUM_MINOR_CLASS_SHARE,
            f"minority-class share is {minority_share:.6f}; minimum is "
            f"{MINIMUM_MINOR_CLASS_SHARE:.2f}",
        ),
    ]
    return _result(
        "data-quality",
        checks,
        {
            "rows": int(len(source)),
            "engineered_feature_count": actual_engineered_count,
            "preprocessed_feature_count": actual_transformed_count,
            "non_finite_after_imputation": missing_processed,
            "constant_feature_count": constant_features,
            "minority_class_share": minority_share,
        },
    )


def model_performance_gate() -> GateResult:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)

    eta_target = test["delivery_time_min"].astype(float)
    eta_prediction = np.asarray(
        eta_pipeline.predict(_model_input(test, target="delivery_time_min")),
        dtype=float,
    )
    baseline_prediction = np.full(
        len(eta_target), float(train["delivery_time_min"].mean())
    )
    eta_rmse = float(np.sqrt(mean_squared_error(eta_target, eta_prediction)))
    baseline_rmse = float(
        np.sqrt(mean_squared_error(eta_target, baseline_prediction))
    )
    eta_improvement = (
        1.0 - eta_rmse / baseline_rmse if baseline_rmse > 0 else float("-inf")
    )

    cancel_target = test["cancelled"].astype(int)
    cancel_input = _model_input(test, target="cancelled")
    probabilities = np.asarray(
        cancel_pipeline.predict_proba(cancel_input), dtype=float
    )
    classes = np.asarray(cancel_pipeline.classes_)
    positive_indices = np.flatnonzero(classes == 1)
    if len(positive_indices) != 1:
        raise ValueError("Cancellation pipeline must contain exactly one class 1")
    positive_probability = probabilities[:, int(positive_indices[0])]
    positive_rate = float(cancel_target.mean())
    pr_auc = float(average_precision_score(cancel_target, positive_probability))
    probabilities_finite = bool(np.isfinite(probabilities).all())

    checks = [
        (
            eta_improvement >= 0.30,
            f"ETA RMSE is {eta_rmse:.6f} versus baseline {baseline_rmse:.6f}; "
            f"improvement is {eta_improvement:.4%} (minimum 30%)",
        ),
        (
            pr_auc >= 2.0 * positive_rate,
            f"cancellation PR-AUC is {pr_auc:.6f} versus twice the positive rate "
            f"{2.0 * positive_rate:.6f}",
        ),
        (
            probabilities_finite,
            f"cancellation probabilities contain "
            f"{int((~np.isfinite(probabilities)).sum())} non-finite values",
        ),
    ]
    return _result(
        "model-performance",
        checks,
        {
            "eta_test_rmse": eta_rmse,
            "eta_baseline_rmse": baseline_rmse,
            "eta_rmse_improvement": eta_improvement,
            "cancel_test_pr_auc": pr_auc,
            "cancel_test_positive_rate": positive_rate,
            "cancel_probability_count": int(len(positive_probability)),
            "cancel_probabilities_finite": probabilities_finite,
        },
    )


def output_validation_gate() -> GateResult:
    test = pd.read_csv(TEST_PATH)
    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    import json

    threshold = float(
        json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))["threshold"]
    )
    eta_predictions = np.asarray(
        eta_pipeline.predict(_model_input(test, target="delivery_time_min")),
        dtype=float,
    )
    cancel_probabilities = np.asarray(
        cancel_pipeline.predict_proba(_model_input(test, target="cancelled")),
        dtype=float,
    )
    positive_indices = np.flatnonzero(np.asarray(cancel_pipeline.classes_) == 1)
    if len(positive_indices) != 1:
        raise ValueError("Cancellation pipeline must contain exactly one class 1")
    positive_probability = cancel_probabilities[:, int(positive_indices[0])]
    cancel_labels = (positive_probability >= threshold).astype(int)
    eta_positive = bool(np.isfinite(eta_predictions).all() and (eta_predictions > 0).all())
    labels_binary = bool(set(np.unique(cancel_labels).tolist()) <= {0, 1})
    checks = [
        (
            labels_binary,
            f"cancellation labels are limited to 0/1: {sorted(set(cancel_labels.tolist()))}",
        ),
        (
            eta_positive,
            f"all ETA predictions are finite and positive: "
            f"{int(np.sum(eta_predictions <= 0))} non-positive values",
        ),
    ]
    return _result(
        "output-validation",
        checks,
        {
            "test_rows": int(len(test)),
            "threshold": threshold,
            "cancel_label_counts": {
                str(label): int(count)
                for label, count in zip(*np.unique(cancel_labels, return_counts=True))
            },
            "eta_min_prediction": float(np.min(eta_predictions)),
        },
    )


def _format_result(result: GateResult) -> str:
    status = "PASS" if result.passed else "FAIL"
    lines = [f"### {result.name}: {status}", ""]
    lines.extend(f"- {reason}" for reason in result.reasons)
    lines.append("")
    lines.append("Metrics:")
    lines.extend(
        f"- `{key}`: {value}"
        for key, value in result.metrics.items()
    )
    return "\n".join(lines)


def _replace_section(path: Path, heading: str, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    marker = f"## {heading}"
    if marker in existing:
        before, after = existing.split(marker, maxsplit=1)
        next_heading = after.find("\n## ")
        suffix = after[next_heading:] if next_heading >= 0 else ""
        existing = before.rstrip() + suffix
    path.write_text(
        f"{existing.rstrip()}\n\n{marker}\n\n{content.rstrip()}\n",
        encoding="utf-8",
    )


def _record_results(results: list[GateResult]) -> None:
    content = "\n\n".join(_format_result(result) for result in results)
    _replace_section(
        REPORT_PATH, "Part E Task 3 — Release gates (actual run)", content
    )
    _replace_section(
        VERIFICATION_PATH, "Part E Task 3 — Release gates (actual run)", content
    )


def _demonstrate_failure() -> int:
    data = pd.read_csv(TRAIN_PATH)
    data["items"] = 1
    result = data_quality_gate(data)
    if result.passed or not any(
        "constant preprocessed features" in reason and "FAIL" in reason
        for reason in result.reasons
    ):
        raise RuntimeError("The deliberate constant-feature failure was not detected")
    content = "\n".join(
        [
            "This invocation intentionally sets every training-row `items` value to 1 "
            "in memory; no dataset file is changed.",
            "",
            _format_result(result),
            "",
            "Exit status: **1** (expected, because the data-quality gate failed).",
        ]
    )
    _replace_section(
        REPORT_PATH, "Part E Task 3 — Deliberate failing run", content
    )
    _replace_section(
        VERIFICATION_PATH, "Part E Task 3 — Deliberate failing run", content
    )
    print("Deliberate failing data-quality gate: FAIL (expected)")
    for reason in result.reasons:
        if reason.startswith("FAIL:"):
            print(reason)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demonstrate-failure",
        action="store_true",
        help="run the constant-feature failure demonstration and exit non-zero",
    )
    args = parser.parse_args(argv)
    if args.demonstrate_failure:
        return _demonstrate_failure()

    results = [
        data_quality_gate(),
        model_performance_gate(),
        output_validation_gate(),
    ]
    _record_results(results)
    for result in results:
        print(f"{result.name}: {'PASS' if result.passed else 'FAIL'}")
        for reason in result.reasons:
            print(f"  {reason}")
    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())