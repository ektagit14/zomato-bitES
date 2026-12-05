from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TEST_PATH = ROOT / "data" / "test.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
REPORT_PATH = ROOT / "reports" / "partE_serving_and_responsible_ai.md"
SECTION_TITLE = "## Part E Responsible AI — fairness and human oversight"
PRIVACY_TITLE = "## Part E Responsible AI — privacy inventory"
CITIES = ("Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune")
FN_COST_INR = 120.0
FP_COST_INR = 15.0


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _markdown_table(headers: tuple[str, ...], rows: list[tuple[object, ...]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _take_section(report: str, title: str) -> tuple[str, str]:
    lines = report.splitlines(keepends=True)
    start = next(
        (index for index, line in enumerate(lines) if line.rstrip("\r\n") == title),
        None,
    )
    if start is None:
        return report, ""
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("## ")
        ),
        len(lines),
    )
    section = "".join(lines[start:end]).strip()
    remaining = "".join(lines[:start] + lines[end:]).strip()
    return remaining, section


def build_report_section() -> tuple[str, dict[str, float]]:
    test = pd.read_csv(TEST_PATH)
    threshold_config = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(threshold_config["threshold"])
    model = joblib.load(MODEL_PATH)

    y = test["cancelled"].astype(int).to_numpy()
    x = test.drop(
        columns=["cancelled", "delivery_time_min", "refund_issued"],
        errors="ignore",
    )
    probabilities = model.predict_proba(x)[:, 1]
    predictions = probabilities >= threshold
    assert len(probabilities) == len(test)
    assert np.isfinite(probabilities).all()
    assert set(test["city"].dropna().unique()) == set(CITIES)

    city_rows: list[tuple[object, ...]] = []
    selection_rates: list[float] = []
    true_positive_rates: list[float] = []
    for city in CITIES:
        mask = test["city"].to_numpy() == city
        city_y = y[mask]
        city_pred = predictions[mask]
        tp = int(np.sum(city_pred & (city_y == 1)))
        fp = int(np.sum(city_pred & (city_y == 0)))
        positives = int(np.sum(city_y == 1))
        negatives = int(np.sum(city_y == 0))
        selected = int(np.sum(city_pred))
        selection_rate = _rate(selected, len(city_y))
        tpr = _rate(tp, positives)
        fpr = _rate(fp, negatives)
        precision = _rate(tp, selected)
        selection_rates.append(selection_rate)
        true_positive_rates.append(tpr)
        city_rows.append(
            (
                city,
                len(city_y),
                positives,
                selected,
                f"{selection_rate:.6f}",
                f"{tpr:.6f}",
                f"{fpr:.6f}",
                f"{precision:.6f}",
            )
        )

    demographic_parity_difference = max(selection_rates) - min(selection_rates)
    equal_opportunity_difference = max(true_positive_rates) - min(true_positive_rates)
    selection_ratio = min(selection_rates) / max(selection_rates) if max(selection_rates) else 0.0

    fairness_table = _markdown_table(
        (
            "City",
            "Test orders",
            "Actual cancellations",
            "Flagged",
            "Selection rate",
            "True-positive rate",
            "False-positive rate",
            "Precision",
        ),
        city_rows,
    )

    boundaries = (threshold, 0.50)
    assert 0.0 < boundaries[0] < boundaries[1] < 1.0
    band_specs = (
        ("Low", probabilities < boundaries[0], "No action"),
        (
            "Moderate",
            (probabilities >= boundaries[0]) & (probabilities < boundaries[1]),
            "Proactive confirmation message",
        ),
        ("High", probabilities >= boundaries[1], "Human support call"),
    )
    band_rows: list[tuple[object, ...]] = []
    band_summary: list[dict[str, object]] = []
    n = len(y)
    for label, mask, action in band_specs:
        band_y = y[mask]
        band_prediction = predictions[mask]
        tp = int(np.sum(band_prediction & (band_y == 1)))
        fp = int(np.sum(band_prediction & (band_y == 0)))
        fn = int(np.sum(~band_prediction & (band_y == 1)))
        tn = int(np.sum(~band_prediction & (band_y == 0)))
        cost_per_1000 = (FN_COST_INR * fn + FP_COST_INR * fp) / n * 1000
        expected_orders = int(mask.sum()) / n * 1000
        band_rows.append(
            (
                label,
                action,
                f"{expected_orders:.1f}",
                int(mask.sum()),
                tp,
                fp,
                fn,
                f"{cost_per_1000:.2f}",
            )
        )
        band_summary.append(
            {
                "band": label,
                "action": action,
                "expected_orders_per_1000": expected_orders,
                "test_orders": int(mask.sum()),
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "true_negatives": tn,
                "cost_inr_per_1000": cost_per_1000,
            }
        )

    overall_cost = sum(float(row["cost_inr_per_1000"]) for row in band_summary)
    selected_threshold_flags = int(predictions.sum())
    assert sum(int(row["test_orders"]) for row in band_summary) == n
    assert sum(int(row["true_positives"]) + int(row["false_negatives"]) for row in band_summary) == int(y.sum())
    assert np.isclose(
        overall_cost,
        (FN_COST_INR * int(np.sum((~predictions) & (y == 1))) +
         FP_COST_INR * int(np.sum(predictions & (y == 0)))) / n * 1000,
    )

    section = f"""\
{SECTION_TITLE}

Fairness is evaluated on the held-out `data/test.csv` at the threshold selected from training-only out-of-fold costs (**{threshold:.2f}**). A selection means the classifier flags an order for cancellation-risk intervention; it does not mean the customer or order is rejected.

### Per-city outcomes

{fairness_table}

| Group fairness measure | Observed value | Calculation |
|---|---:|---|
| Demographic parity difference | {demographic_parity_difference:.6f} | Maximum minus minimum city selection rate |
| Equal-opportunity difference | {equal_opportunity_difference:.6f} | Maximum minus minimum city true-positive rate |
| Selection ratio | {selection_ratio:.6f} | Minimum divided by maximum city selection rate; values below 0.80 are flagged |

These are descriptive estimates on one synthetic held-out sample, not proof of fairness or discrimination. Positive cancellation counts are limited in each city, so true-positive rates and their range are noisy; city is also a proxy for geography and may reflect synthetic generator patterns. The selection ratio is {selection_ratio:.3f}, {"below" if selection_ratio < 0.80 else "at or above"} the 0.80 review threshold. A mitigation is to review city-stratified error counts and confidence intervals on a larger, representative, consented sample, then consider calibrated group-threshold adjustments only if policy and law permit; this can trade off global calibration and equal treatment of similarly scored orders, so do not deploy such adjustments based only on this sample.

### Human oversight policy

The low-risk boundary (**{threshold:.2f}**) is the Stage 2 cost-minimizing training OOF threshold. The upper boundary (**0.50**) is also in the Stage 2 sweep and is its reported default-threshold comparison point; it is an operational triage boundary, not a second cost-minimizing threshold. Volumes are projected from the held-out test probabilities to 1,000 orders. Cost implications apply the assignment's INR 120 false-negative and INR 15 false-positive costs; unpriced staff and messaging costs are excluded.

{_markdown_table(
    ("Risk band", "Probability range", "Action", "Expected orders / 1,000", "Test orders", "TP", "FP", "FN", "Decision cost (INR / 1,000)"),
    [
        ("Low", f"< {threshold:.2f}", "No action", f"{band_summary[0]['expected_orders_per_1000']:.1f}", band_summary[0]["test_orders"], band_summary[0]["true_positives"], band_summary[0]["false_positives"], band_summary[0]["false_negatives"], f"{band_summary[0]['cost_inr_per_1000']:.2f}"),
        ("Moderate", f"{threshold:.2f} to < 0.50", "Proactive confirmation message", f"{band_summary[1]['expected_orders_per_1000']:.1f}", band_summary[1]["test_orders"], band_summary[1]["true_positives"], band_summary[1]["false_positives"], band_summary[1]["false_negatives"], f"{band_summary[1]['cost_inr_per_1000']:.2f}"),
        ("High", ">= 0.50", "Human support call", f"{band_summary[2]['expected_orders_per_1000']:.1f}", band_summary[2]["test_orders"], band_summary[2]["true_positives"], band_summary[2]["false_positives"], band_summary[2]["false_negatives"], f"{band_summary[2]['cost_inr_per_1000']:.2f}"),
    ],
)}

Combined model decision cost at the selected threshold is **INR {overall_cost:.2f} per 1,000 orders** on the test sample (the Stage 2 training-only OOF estimate used to select the threshold was INR {float(threshold_config['training_oof_cost_inr_per_1000_orders']):.2f} per 1,000). Human review is an escalation recommendation, not an automated cancellation; agents must be able to override it and record a reason.
"""
    summary = {
        "threshold": threshold,
        "demographic_parity_difference": demographic_parity_difference,
        "equal_opportunity_difference": equal_opportunity_difference,
        "selection_ratio": selection_ratio,
        "test_orders": float(n),
        "selected_flags": float(selected_threshold_flags),
        "test_cost_inr_per_1000": overall_cost,
    }
    return section.rstrip(), summary


def main() -> None:
    section, summary = build_report_section()
    report = REPORT_PATH.read_text(encoding="utf-8")
    report, privacy_section = _take_section(report, PRIVACY_TITLE)
    report, _ = _take_section(report, SECTION_TITLE)
    report = f"{report.rstrip()}\n\n{section}"
    if privacy_section:
        report = f"{report}\n\n{privacy_section}"
    report = f"{report}\n"
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(
        "Responsible AI results written: "
        f"threshold={summary['threshold']:.2f}, "
        f"city groups={len(CITIES)}, test orders={int(summary['test_orders'])}, "
        f"selection ratio={summary['selection_ratio']:.4f}, "
        f"test cost INR/1000={summary['test_cost_inr_per_1000']:.2f}."
    )


if __name__ == "__main__":
    main()
