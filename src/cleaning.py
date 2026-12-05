from __future__ import annotations

from typing import TypeAlias

import numpy as np
import pandas as pd


AUDIT_MISSING_COLUMNS = ("distance_km", "prep_time_min", "rider_load", "weather")
EXPECTED_CITIES = frozenset({"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"})
AuditEntry: TypeAlias = dict[str, int | str]


def _missing_cell_count(frame: pd.DataFrame) -> int:
    return int(frame[list(AUDIT_MISSING_COLUMNS)].isna().sum().sum())


def _record_audit(
    audit_log: list[AuditEntry] | None, stage: str, frame: pd.DataFrame
) -> None:
    if audit_log is not None:
        audit_log.append(
            {
                "stage": stage,
                "rows": len(frame),
                "missing_cells": _missing_cell_count(frame),
            }
        )


def _assert_clean_orders(frame: pd.DataFrame) -> None:
    assert not frame.duplicated().any(), "Cleaned orders contain duplicate rows."
    assert set(frame["city"].unique()) == EXPECTED_CITIES, "Unexpected city values."
    assert frame["items"].ge(1).all(), "Items must be at least one."
    assert frame["distance_km"].dropna().gt(0).all(), "Present distances must be positive."
    assert frame["order_ts"].notna().all(), "Every order timestamp must be parsed."
    assert pd.api.types.is_datetime64_any_dtype(frame["order_ts"]), (
        "order_ts must have a datetime dtype."
    )
    assert frame["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    ).all(), "Order timestamps fall outside the assignment window."
    assert pd.api.types.is_numeric_dtype(frame["order_value_inr"]), (
        "order_value_inr must be numeric."
    )


def _clean_orders(
    df: pd.DataFrame, audit_log: list[AuditEntry] | None
) -> pd.DataFrame:
    required = {
        "order_ts",
        "city",
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Orders data is missing columns: {sorted(missing_columns)}")

    cleaned = df.copy()
    _record_audit(audit_log, "Raw input", cleaned)

    cleaned = cleaned.drop_duplicates(keep="first").copy()
    _record_audit(audit_log, "Step 1: remove exact duplicates", cleaned)

    for column in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[column] = cleaned[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )
    cleaned["city"] = (
        cleaned["city"]
        .astype("string")
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    cleaned["weather"] = cleaned["weather"].mask(cleaned["weather"].eq("NA"))
    _record_audit(audit_log, "Step 2: standardize strings and missing weather", cleaned)

    amount = (
        cleaned["order_value_inr"]
        .astype("string")
        .str.replace(r"(?i)^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )
    cleaned["order_value_inr"] = pd.to_numeric(amount, errors="raise")

    timestamps = cleaned["order_ts"].astype("string")
    year_first = timestamps.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False
    )
    day_first = timestamps.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False
    )
    if not (year_first | day_first).all():
        raise ValueError("order_ts contains a value outside the two supported formats.")
    parsed_timestamps = pd.Series(
        pd.NaT, index=cleaned.index, dtype="datetime64[ns]"
    )
    parsed_timestamps.loc[year_first] = pd.to_datetime(
        timestamps.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )
    parsed_timestamps.loc[day_first] = pd.to_datetime(
        timestamps.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )
    cleaned["order_ts"] = parsed_timestamps
    _record_audit(audit_log, "Step 3: correct numeric and timestamp types", cleaned)

    impossible = cleaned["items"].eq(0) | cleaned["distance_km"].lt(0)
    cleaned = cleaned.loc[~impossible].copy().reset_index(drop=True)
    _record_audit(audit_log, "Step 4: remove impossible values", cleaned)

    _assert_clean_orders(cleaned)
    return cleaned


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders in the assignment's four required stages."""
    return _clean_orders(df, audit_log=None)


def clean_orders_with_audit(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[AuditEntry]]:
    """Clean orders and return the per-stage row and missing-cell counts."""
    audit_log: list[AuditEntry] = []
    cleaned = _clean_orders(df, audit_log=audit_log)
    return cleaned, audit_log


def calculate_iqr_bounds(values: pd.Series) -> tuple[float, float]:
    """Return Tukey IQR fences calculated from the supplied training values."""
    first_quartile = float(values.quantile(0.25))
    third_quartile = float(values.quantile(0.75))
    interquartile_range = third_quartile - first_quartile
    return (
        first_quartile - 1.5 * interquartile_range,
        third_quartile + 1.5 * interquartile_range,
    )


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag value outliers using fences fitted on training data only."""
    lower_fence, upper_fence = calculate_iqr_bounds(train["order_value_inr"])
    flagged_train = train.copy()
    flagged_test = test.copy()
    for frame in (flagged_train, flagged_test):
        frame["is_value_outlier"] = (
            frame["order_value_inr"].lt(lower_fence)
            | frame["order_value_inr"].gt(upper_fence)
        ).astype("int8")
    return flagged_train, flagged_test


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute numeric medians and weather mode learned from training data."""
    numeric_columns = train.select_dtypes(include=[np.number]).columns
    medians = train[numeric_columns].median()
    weather_modes = train["weather"].dropna().mode()
    if weather_modes.empty:
        raise ValueError("Cannot impute weather: training data has no observed mode.")
    weather_mode = weather_modes.iloc[0]

    imputed_train = train.copy().fillna(medians.to_dict())
    imputed_test = test.copy().fillna(medians.to_dict())
    imputed_train["weather"] = imputed_train["weather"].fillna(weather_mode)
    imputed_test["weather"] = imputed_test["weather"].fillna(weather_mode)

    assert not imputed_train.isna().any().any(), "Training imputation left missing values."
    assert not imputed_test.isna().any().any(), "Test imputation left missing values."
    return imputed_train, imputed_test