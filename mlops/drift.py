"""KS and PSI drift checks using the original Part A train/test split."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import MODEL_FEATURES  # noqa: E402

TRAIN_PATH = ROOT / "data" / "train.csv"
TEST_PATH = ROOT / "data" / "test.csv"
REPORT_PATH = ROOT / "reports" / "partE_serving_and_responsible_ai.md"
VERIFICATION_PATH = ROOT / "docs" / "verification_log.md"
NUMERIC_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
)
WEATHER_CATEGORIES = ("clear", "rain", "heavy_rain", "missing")
PSI_QUANTILES = np.linspace(0.0, 1.0, 11)


def _shares_with_epsilon(counts: np.ndarray, total: int) -> np.ndarray:
    if total < 1:
        raise ValueError("A PSI distribution must contain at least one observation")
    shares = counts.astype(float) / float(total)
    shares[shares == 0.0] = 1e-4
    return shares


def numeric_psi(
    reference: pd.Series, actual: pd.Series
) -> tuple[float, int]:
    reference_values = pd.to_numeric(reference, errors="raise").dropna().to_numpy(
        dtype=float
    )
    actual_values = pd.to_numeric(actual, errors="raise").dropna().to_numpy(
        dtype=float
    )
    if not reference_values.size or not actual_values.size:
        raise ValueError("Numeric PSI requires non-missing values in both samples")
    if not np.isfinite(reference_values).all() or not np.isfinite(actual_values).all():
        raise ValueError("Numeric PSI inputs must be finite after dropping missing values")

    quantile_edges = np.unique(np.quantile(reference_values, PSI_QUANTILES))
    if quantile_edges.size < 2:
        edges = np.array([-np.inf, np.inf], dtype=float)
    else:
        edges = np.concatenate(
            ([-np.inf], quantile_edges[1:-1], [np.inf])
        ).astype(float)
    reference_counts = np.histogram(reference_values, bins=edges)[0]
    actual_counts = np.histogram(actual_values, bins=edges)[0]
    expected_share = _shares_with_epsilon(reference_counts, len(reference_values))
    actual_share = _shares_with_epsilon(actual_counts, len(actual_values))
    psi = float(
        np.sum((actual_share - expected_share) * np.log(actual_share / expected_share))
    )
    return psi, int(len(edges) - 1)


def categorical_psi(
    reference: pd.Series,
    actual: pd.Series,
    categories: tuple[str, ...] = WEATHER_CATEGORIES,
) -> float:
    reference_values = reference.astype("object").where(reference.notna(), "missing")
    actual_values = actual.astype("object").where(actual.notna(), "missing")
    unexpected = (
        set(reference_values.unique()).union(actual_values.unique())
        - set(categories)
    )
    if unexpected:
        raise ValueError(f"Unexpected weather categories: {sorted(unexpected)}")
    reference_counts = np.array(
        [(reference_values == category).sum() for category in categories],
        dtype=int,
    )
    actual_counts = np.array(
        [(actual_values == category).sum() for category in categories],
        dtype=int,
    )
    expected_share = _shares_with_epsilon(reference_counts, len(reference_values))
    actual_share = _shares_with_epsilon(actual_counts, len(actual_values))
    return float(
        np.sum((actual_share - expected_share) * np.log(actual_share / expected_share))
    )


def _drift_label(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def _numeric_row(
    reference: pd.DataFrame, actual: pd.DataFrame, column: str
) -> dict[str, Any]:
    reference_values = pd.to_numeric(reference[column], errors="raise").dropna()
    actual_values = pd.to_numeric(actual[column], errors="raise").dropna()
    ks = ks_2samp(reference_values.to_numpy(), actual_values.to_numpy())
    psi, bins = numeric_psi(reference[column], actual[column])
    return {
        "feature": column,
        "model_feature": column in MODEL_FEATURES,
        "reference_n": int(len(reference_values)),
        "actual_n": int(len(actual_values)),
        "ks_statistic": float(ks.statistic),
        "ks_p_value": float(ks.pvalue),
        "bins": bins,
        "psi": psi,
        "status": _drift_label(psi),
    }


def compare_data(
    reference: pd.DataFrame, actual: pd.DataFrame
) -> list[dict[str, Any]]:
    missing_columns = set((*NUMERIC_FEATURES, "weather")).difference(
        reference.columns
    ).union(set((*NUMERIC_FEATURES, "weather")).difference(actual.columns))
    if missing_columns:
        raise ValueError(f"Drift input is missing columns: {sorted(missing_columns)}")
    rows = [
        _numeric_row(reference, actual, column)
        for column in NUMERIC_FEATURES
    ]
    weather_psi = categorical_psi(reference["weather"], actual["weather"])
    rows.append(
        {
            "feature": "weather",
            "model_feature": True,
            "reference_n": int(len(reference)),
            "actual_n": int(len(actual)),
            "ks_statistic": None,
            "ks_p_value": None,
            "bins": len(WEATHER_CATEGORIES),
            "psi": weather_psi,
            "status": _drift_label(weather_psi),
        }
    )
    return rows


def make_shifted_test(test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    shifted = test.copy(deep=True)
    shifted["distance_km"] = pd.to_numeric(
        shifted["distance_km"], errors="raise"
    ) + 4.0
    shifted["weather"] = shifted["weather"].astype("object")
    target_heavy_rain = int(round(0.25 * len(shifted)))
    current_heavy_rain = int((shifted["weather"] == "heavy_rain").sum())
    relabel_count = target_heavy_rain - current_heavy_rain
    if relabel_count < 0:
        raise ValueError("Test data already exceeds the shifted heavy_rain target")
    candidates = np.flatnonzero(
        (shifted["weather"] != "heavy_rain").to_numpy()
    )
    if relabel_count > len(candidates):
        raise ValueError("Not enough rows to reach the shifted weather target")
    selected = np.random.default_rng(42).choice(
        candidates, size=relabel_count, replace=False
    )
    weather_position = shifted.columns.get_loc("weather")
    shifted.iloc[selected, weather_position] = "heavy_rain"
    assert int((shifted["weather"] == "heavy_rain").sum()) == target_heavy_rain
    return shifted, relabel_count


def _markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = (
        "Feature",
        "Model feature",
        "N (reference / actual)",
        "KS statistic",
        "KS p-value",
        "Bins",
        "PSI",
        "Status",
    )
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["ks_statistic"] is None:
            statistic = p_value = "n/a"
        else:
            statistic = f"{row['ks_statistic']:.6f}"
            p_value = f"{row['ks_p_value']:.6g}"
        model_feature = "yes" if row["model_feature"] else "no — not a model feature"
        lines.append(
            "| "
            + " | ".join(
                (
                    row["feature"],
                    model_feature,
                    f"{row['reference_n']} / {row['actual_n']}",
                    statistic,
                    p_value,
                    str(row["bins"]),
                    f"{row['psi']:.6f}",
                    row["status"],
                )
            )
            + " |"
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


def run() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    reference = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(reference) == 9568 and len(test) == 2392
    assert int(reference["weather"].isna().sum()) == 193
    assert int(test["weather"].isna().sum()) == 46

    shifted, relabelled_count = make_shifted_test(test)
    assert relabelled_count == 414
    reference_rows = compare_data(reference, test)
    shifted_rows = compare_data(reference, shifted)
    assert all(row["psi"] <= 0.2 for row in reference_rows)
    shifted_distance = next(
        row for row in shifted_rows if row["feature"] == "distance_km"
    )
    assert shifted_distance["psi"] > 0.2

    section = "\n".join(
        [
            "Reference data are `data/train.csv`; unshifted comparison is "
            "`data/test.csv`. Numeric KS and PSI calculations ignore missing values. "
            "Numeric PSI uses reference deciles, duplicate edges removed, and "
            "1e-4 substituted for empty-bin shares; weather PSI uses clear, rain, "
            "heavy_rain, and missing as four fixed categories.",
            "",
            "The shifted copy adds 4 km to every observed `distance_km` and uses "
            "`numpy.random.default_rng(42)` to relabel non-heavy-rain weather rows, "
            "including missing-weather rows, until heavy_rain is 25% of 2,392 rows "
            f"(598 total; {relabelled_count} relabelled). The source CSVs are unchanged.",
            "",
            "PSI labels: no drift <0.1; monitor 0.1–0.2 inclusive; significant drift >0.2. "
            "`prep_time_min` is monitored but is not a model feature; `rider_load` is "
            "a model feature under the Part B availability decision.",
            "",
            "### Unshifted test comparison",
            "",
            _markdown_table(reference_rows),
            "",
            "### Deliberately shifted test comparison",
            "",
            _markdown_table(shifted_rows),
            "",
            "The unshifted comparison has no feature above PSI 0.2. The shifted "
            f"`distance_km` PSI is {shifted_distance['psi']:.6f}, meeting the "
            "significant-drift check.",
        ]
    )
    heading = "Part E Task 5 — Drift detection"
    _replace_section(REPORT_PATH, heading, section)
    _replace_section(VERIFICATION_PATH, heading, section)
    print(f"Reference rows: {len(reference)}; test rows: {len(test)}")
    print(
        "Weather missing: "
        f"reference={int(reference['weather'].isna().sum())}; "
        f"test={int(test['weather'].isna().sum())}"
    )
    print(
        f"Shifted weather: relabelled={relabelled_count}; "
        f"heavy_rain={int((shifted['weather'] == 'heavy_rain').sum())}/"
        f"{len(shifted)}"
    )
    print(
        "Unshifted PSI above 0.2: "
        f"{sum(row['psi'] > 0.2 for row in reference_rows)}"
    )
    print(
        f"Shifted distance_km PSI: {shifted_distance['psi']:.6f} "
        f"({shifted_distance['status']})"
    )
    return reference_rows, shifted_rows


if __name__ == "__main__":
    run()