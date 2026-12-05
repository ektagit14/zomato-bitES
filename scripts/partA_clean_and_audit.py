from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import (  # noqa: E402
    AUDIT_MISSING_COLUMNS,
    calculate_iqr_bounds,
    clean_orders_with_audit,
    flag_outliers,
    impute_train_test,
)

DATA_DIR = PROJECT_ROOT / "data"
REPORT_PATH = PROJECT_ROOT / "reports" / "partA_data_audit.md"
ALPHA = 0.05
CITY_ORDER = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHER_ORDER = ["clear", "rain", "heavy_rain"]
TIMELINESS_START = pd.Timestamp("2026-01-01 00:00")
TIMELINESS_END = pd.Timestamp("2026-04-30 23:59")


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", r"\|").replace("\n", "<br>")

    header = "| " + " | ".join(cell(value) for value in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def _missing_cell_count(frame: pd.DataFrame) -> int:
    return int(frame[list(AUDIT_MISSING_COLUMNS)].isna().sum().sum())


def _data_quality_rows(
    raw_orders: pd.DataFrame, cleaned_orders: pd.DataFrame
) -> list[list[str]]:
    unique_raw = raw_orders.drop_duplicates(keep="first")

    zero_items = unique_raw["items"].eq(0)
    negative_distance = unique_raw["distance_km"].lt(0)
    accuracy_rows = int((zero_items | negative_distance).sum())

    existing_missing = unique_raw[list(AUDIT_MISSING_COLUMNS)].isna()
    text_na_weather = unique_raw["weather"].eq("NA").fillna(False)
    completeness_rows = int(
        (existing_missing.any(axis=1) | text_na_weather).sum()
    )
    completeness_cells = int(existing_missing.sum().sum())
    text_na_count = int(text_na_weather.sum())

    raw_dates = unique_raw["order_ts"].astype("string")
    year_first_count = int(
        raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", na=False).sum()
    )
    day_first_count = int(
        raw_dates.str.fullmatch(r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}", na=False).sum()
    )
    raw_city = unique_raw["city"].astype("string")
    normalized_city = (
        raw_city.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    )
    city_variant_count = int(raw_city.ne(normalized_city).fillna(False).sum())
    text_amount_count = int(
        unique_raw["order_value_inr"]
        .astype("string")
        .str.match(r"(?i)^INR\s*", na=False)
        .sum()
    )

    out_of_window = int(
        (~cleaned_orders["order_ts"].between(TIMELINESS_START, TIMELINESS_END)).sum()
    )
    return [
        [
            "Accuracy",
            (
                f"{int(zero_items.sum())} zero-item rows and "
                f"{int(negative_distance.sum())} negative-distance rows; "
                f"{accuracy_rows} unique rows affected."
            ),
            "Step 4 removed zero-item and negative-distance rows.",
        ],
        [
            "Completeness",
            (
                f"{completeness_cells} pre-existing missing cells across the four "
                f"audit columns; {text_na_count} weather values were the text NA; "
                f"{completeness_rows} unique rows affected."
            ),
            (
                "Step 2 converts text NA to missing; training-only median/mode "
                "imputation fills remaining gaps."
            ),
        ],
        [
            "Consistency",
            (
                f"{year_first_count} year-first and {day_first_count} day-first "
                f"timestamps; {city_variant_count} city values required normalization; "
                f"{text_amount_count} order values contained INR text. Defect counts "
                "can overlap."
            ),
            "Steps 2 and 3 standardize strings and parse each date format explicitly.",
        ],
        [
            "Timeliness",
            (
                f"{out_of_window} cleaned timestamps outside 2026-01-01 00:00 "
                "through 2026-04-30 23:59 or in the future relative to that "
                "required observation window."
            ),
            "None found; 0 rows.",
        ],
    ]


def _hypothesis_test_results(
    training: pd.DataFrame,
) -> tuple[list[list[str]], pd.DataFrame, pd.DataFrame, str, float, float]:
    clear = training.loc[training["weather"].eq("clear"), "delivery_time_min"]
    rain = training.loc[training["weather"].eq("rain"), "delivery_time_min"]
    if len(clear) < 500 or len(rain) < 500:
        raise ValueError("Part A requires at least 500 clear and 500 rain training rows.")

    clear_sample = clear.sample(n=500, random_state=42)
    rain_sample = rain.sample(n=500, random_state=42)
    clear_shapiro = stats.shapiro(clear_sample.to_numpy())
    rain_shapiro = stats.shapiro(rain_sample.to_numpy())

    rows: list[list[str]] = [
        [
            "Shapiro-Wilk (clear, n=500)",
            "H0: clear-weather delivery times are normally distributed.",
            "H1: clear-weather delivery times are not normally distributed.",
            _fmt(float(clear_shapiro.statistic)),
            f"{clear_shapiro.pvalue:.6g}",
            _fmt(ALPHA, 2),
            (
                "Reject normality for this sample."
                if clear_shapiro.pvalue < ALPHA
                else "Do not reject normality for this sample."
            ),
        ],
        [
            "Shapiro-Wilk (rain, n=500)",
            "H0: rain-weather delivery times are normally distributed.",
            "H1: rain-weather delivery times are not normally distributed.",
            _fmt(float(rain_shapiro.statistic)),
            f"{rain_shapiro.pvalue:.6g}",
            _fmt(ALPHA, 2),
            (
                "Reject normality for this sample."
                if rain_shapiro.pvalue < ALPHA
                else "Do not reject normality for this sample."
            ),
        ],
    ]

    both_normal = clear_shapiro.pvalue >= ALPHA and rain_shapiro.pvalue >= ALPHA
    if both_normal:
        comparison_name = "Welch independent two-sample t-test"
        comparison = stats.ttest_ind(clear, rain, equal_var=False)
        comparison_h0 = "H0: the clear and rain group means are equal."
        comparison_h1 = "H1: the clear and rain group means differ."
    else:
        comparison_name = "Mann-Whitney U test"
        comparison = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        comparison_h0 = "H0: clear and rain delivery-time distributions are equal."
        comparison_h1 = "H1: clear and rain delivery-time distributions differ."
    comparison_decision = (
        "Evidence of a weather-group difference in delivery time."
        if comparison.pvalue < ALPHA
        else "Insufficient evidence of a weather-group difference in delivery time."
    )
    rows.append(
        [
            comparison_name,
            comparison_h0,
            comparison_h1,
            _fmt(float(comparison.statistic)),
            f"{comparison.pvalue:.6g}",
            _fmt(ALPHA, 2),
            comparison_decision,
        ]
    )

    city_groups = [
        training.loc[training["city"].eq(city), "delivery_time_min"].to_numpy()
        for city in CITY_ORDER
    ]
    if both_normal:
        city_test_name = "One-way ANOVA"
        city_test = stats.f_oneway(*city_groups)
        city_h0 = "H0: mean delivery time is equal across all five cities."
        city_h1 = "H1: at least one city mean delivery time differs."
    else:
        city_test_name = "Kruskal-Wallis test"
        city_test = stats.kruskal(*city_groups)
        city_h0 = "H0: delivery-time distributions are equal across the five cities."
        city_h1 = "H1: at least one city distribution differs."
    city_decision = (
        "Evidence of a city difference in delivery time."
        if city_test.pvalue < ALPHA
        else "Insufficient evidence of a city difference in delivery time."
    )
    rows.append(
        [
            city_test_name,
            city_h0,
            city_h1,
            _fmt(float(city_test.statistic)),
            f"{city_test.pvalue:.6g}",
            _fmt(ALPHA, 2),
            city_decision,
        ]
    )

    observed = pd.crosstab(training["payment_mode"], training["cancelled"]).reindex(
        columns=[0, 1], fill_value=0
    )
    chi_square, chi_pvalue, _, expected_values = stats.chi2_contingency(
        observed.to_numpy(), correction=False
    )
    expected = pd.DataFrame(
        expected_values, index=observed.index, columns=observed.columns
    )
    chi_decision = (
        "Evidence of an association between payment mode and cancellation."
        if chi_pvalue < ALPHA
        else "Insufficient evidence of an association between payment mode and cancellation."
    )
    rows.append(
        [
            "Chi-square independence",
            "H0: payment mode and cancellation are independent.",
            "H1: payment mode and cancellation are associated.",
            _fmt(float(chi_square)),
            f"{chi_pvalue:.6g}",
            _fmt(ALPHA, 2),
            chi_decision,
        ]
    )
    return rows, observed, expected, comparison_name, float(comparison.pvalue), float(
        chi_pvalue
    )


def run_part_a() -> None:
    raw_path = DATA_DIR / "orders.csv"
    raw_orders = pd.read_csv(
        raw_path, keep_default_na=False, na_values=[""]
    )
    cleaned, audit_log = clean_orders_with_audit(raw_orders)
    assert len(cleaned) == 11_960, f"Unexpected cleaned row count: {len(cleaned)}"

    train, test = train_test_split(
        cleaned,
        test_size=0.2,
        random_state=42,
        stratify=cleaned["cancelled"],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    lower_fence, upper_fence = calculate_iqr_bounds(train["order_value_inr"])
    train_flagged, test_flagged = flag_outliers(train, test)
    train_outlier_count = int(train_flagged["is_value_outlier"].sum())
    test_outlier_count = int(test_flagged["is_value_outlier"].sum())
    for label, frame in (
        (f"Train after outlier flag ({train_outlier_count} flagged)", train_flagged),
        (f"Test after outlier flag ({test_outlier_count} flagged)", test_flagged),
    ):
        audit_log.append(
            {
                "stage": label,
                "rows": len(frame),
                "missing_cells": _missing_cell_count(frame),
            }
        )

    train_flagged.to_csv(DATA_DIR / "train.csv", index=False)
    test_flagged.to_csv(DATA_DIR / "test.csv", index=False)
    train_imputed, test_imputed = impute_train_test(train_flagged, test_flagged)
    for label, frame in (
        ("Train after imputation", train_imputed),
        ("Test after imputation", test_imputed),
    ):
        assert not frame.isna().any().any()
        audit_log.append(
            {
                "stage": label,
                "rows": len(frame),
                "missing_cells": _missing_cell_count(frame),
            }
        )
    train_imputed.to_csv(DATA_DIR / "train_imputed.csv", index=False)
    test_imputed.to_csv(DATA_DIR / "test_imputed.csv", index=False)

    restaurants = pd.read_csv(DATA_DIR / "restaurants.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv").drop(columns=["city"])
    joined = train_imputed.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )
    joined = joined.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )
    assert not joined["_merge_restaurant"].eq("left_only").any()
    assert not joined["_merge_customer"].eq("left_only").any()
    assert len(joined) == len(train_imputed)

    city_weather = (
        joined.groupby(["city", "weather"], sort=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reindex(pd.MultiIndex.from_product([CITY_ORDER, WEATHER_ORDER]))
    )
    city_weather.index.names = ["city", "weather"]
    assert not city_weather.isna().any().any()

    pandas_city_percent = (
        joined.assign(_over_60=joined["delivery_time_min"].gt(60))
        .groupby("city")["_over_60"]
        .mean()
        .mul(100)
        .reindex(CITY_ORDER)
    )

    city_values = np.asarray(joined["city"], dtype=str)
    weather_values = np.asarray(joined["weather"], dtype=str)
    delivery_values = joined["delivery_time_min"].to_numpy(dtype=float)
    city_categories = np.asarray(CITY_ORDER, dtype=str)
    weather_categories = np.asarray(WEATHER_ORDER, dtype=str)

    city_masks = city_values[:, None] == city_categories[None, :]
    city_counts = city_masks.sum(axis=0)
    numpy_city_percent = (
        (
            city_masks
            & (delivery_values[:, None] > 60)
        ).sum(axis=0)
        / city_counts
        * 100
    )

    city_weather_masks = (
        city_values[:, None, None] == city_categories[None, :, None]
    ) & (
        weather_values[:, None, None] == weather_categories[None, None, :]
    )
    city_weather_counts = city_weather_masks.sum(axis=0)
    numpy_city_weather_mean = (
        np.where(city_weather_masks, delivery_values[:, None, None], 0.0).sum(axis=0)
        / city_weather_counts
    )

    pandas_city_weather_mean = city_weather["mean_delivery_time_min"].to_numpy().reshape(
        len(CITY_ORDER), len(WEATHER_ORDER)
    )
    pandas_city_percent_values = pandas_city_percent.to_numpy(dtype=float)
    percentage_difference = float(
        np.max(np.abs(pandas_city_percent_values - numpy_city_percent))
    )
    matrix_difference = float(
        np.max(np.abs(pandas_city_weather_mean - numpy_city_weather_mean))
    )
    maximum_numpy_difference = max(percentage_difference, matrix_difference)
    assert percentage_difference <= 1e-6
    assert matrix_difference <= 1e-6
    assert numpy_city_weather_mean.shape == (5, 3)

    skew_rows = []
    for column in ("delivery_time_min", "order_value_inr"):
        values = train_imputed[column]
        skew_rows.append(
            [
                column,
                _fmt(float(values.skew())),
                _fmt(float(np.log1p(values).skew())),
            ]
        )

    correlation_features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
    ]
    correlations = (
        train_imputed[correlation_features + ["delivery_time_min"]]
        .corr(numeric_only=True)["delivery_time_min"]
        .drop("delivery_time_min")
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .head(3)
    )

    quality_rows = _data_quality_rows(raw_orders, cleaned)
    hypothesis_rows, observed_table, expected_table, weather_test_name, weather_p, chi_p = (
        _hypothesis_test_results(train_imputed)
    )
    weather_means = (
        train_imputed.groupby("weather")["delivery_time_min"]
        .mean()
        .reindex(["clear", "rain"])
    )
    city_means = (
        train_imputed.groupby("city")["delivery_time_min"].mean().reindex(CITY_ORDER)
    )
    delivery_values_train = train_imputed["delivery_time_min"]
    sample_size = len(delivery_values_train)
    delivery_mean = float(delivery_values_train.mean())
    delivery_std = float(delivery_values_train.std(ddof=1))
    confidence_margin = 1.96 * delivery_std / np.sqrt(sample_size)
    confidence_low = delivery_mean - confidence_margin
    confidence_high = delivery_mean + confidence_margin

    audit_rows = [
        [entry["stage"], entry["rows"], entry["missing_cells"]]
        for entry in audit_log
    ]
    city_weather_rows = [
        [
            city,
            weather,
            _fmt(float(values["mean_delivery_time_min"]), 3),
            int(values["order_count"]),
            _fmt(float(values["cancellation_rate"]), 6),
        ]
        for (city, weather), values in city_weather.iterrows()
    ]
    city_percentage_rows = [
        [
            city,
            _fmt(float(pandas_city_percent.loc[city]), 6),
            _fmt(float(numpy_city_percent[index]), 6),
        ]
        for index, city in enumerate(CITY_ORDER)
    ]
    numpy_matrix_rows = [
        [
            city,
            *[_fmt(float(numpy_city_weather_mean[row, col]), 6) for col in range(3)],
        ]
        for row, city in enumerate(CITY_ORDER)
    ]
    correlation_rows = [
        [feature, _fmt(float(value))]
        for feature, value in correlations.items()
    ]
    city_mean_rows = [
        [city, _fmt(float(city_means.loc[city]), 3)]
        for city in CITY_ORDER
    ]

    observed_markdown = _markdown_table(
        ["payment_mode", "cancelled=0", "cancelled=1"],
        [
            [payment_mode, int(row[0]), int(row[1])]
            for payment_mode, row in observed_table.iterrows()
        ],
    )
    expected_markdown = _markdown_table(
        ["payment_mode", "cancelled=0", "cancelled=1"],
        [
            [payment_mode, _fmt(float(row[0]), 3), _fmt(float(row[1]), 3)]
            for payment_mode, row in expected_table.iterrows()
        ],
    )

    report = f"""# Part A — Data foundation and statistical audit

## Reproducibility and data handling

The report was generated by `scripts/partA_clean_and_audit.py` from the original `data/orders.csv`. The raw datasets were read only and were not modified. The shared split is stratified on `cancelled` with `random_state=42`; all exploratory statistics, IQR fences, imputation values, and hypothesis tests below use the training split only. The test split is saved for later evaluation and was not used for those calculations.

## Cleaning and missing-value audit

`clean_orders` applies the four required stages in order. Missing-cell counts below include only `distance_km`, `prep_time_min`, `rider_load`, and `weather`.

{_markdown_table(["Stage", "Rows", "Missing cells"], audit_rows)}

The cleaned order count is **{len(cleaned):,}**. Assertions passed for duplicate rows, the five valid cities, item and distance validity, parsed timestamps in the inclusive assignment window, and numeric `order_value_inr`.

## Shared split, outlier flags, and imputation

- Split sizes: **{len(train):,}** training and **{len(test):,}** test rows.
- Training-set IQR fences for `order_value_inr`: **{lower_fence:.3f}** to **{upper_fence:.3f}** INR.
- Rows flagged (and retained): **{train_outlier_count:,}** training and **{test_outlier_count:,}** test.
- Numeric medians and the `weather` mode were learned from the training split only and applied to both splits. Both imputed files contain zero missing values.
- `data/train.csv` and `data/test.csv` retain missing values and include `is_value_outlier`; the imputed versions are separate files.

## Restaurant and customer joins; pandas and NumPy checks

The imputed training data was left-joined to restaurants using `_merge_restaurant`, then to customers (excluding the duplicate customer city column) using `_merge_customer`. Both joins have no unmatched left rows.

Mean delivery time, order count, and cancellation rate by city and weather:

{_markdown_table(["City", "Weather", "Mean delivery (min)", "Orders", "Cancellation rate"], city_weather_rows)}

Percentage of orders with delivery time above 60 minutes by city:

{_markdown_table(["City", "Pandas (%)", "NumPy (%)"], city_percentage_rows)}

NumPy 5 by 3 mean-delivery-time matrix, with columns in the order `clear`, `rain`, `heavy_rain`:

{_markdown_table(["City", *WEATHER_ORDER], numpy_matrix_rows)}

The maximum absolute difference between pandas and NumPy results was **{maximum_numpy_difference:.12g}** (percentage difference: {percentage_difference:.12g}; matrix difference: {matrix_difference:.12g}). Both assertions passed at tolerance 1e-6. The NumPy calculations use broadcast Boolean masks and axis reductions, not row-wise Python loops.

## Exploratory analysis

Skewness was computed on the imputed training split. The log transform is `log1p`.

{_markdown_table(["Feature", "Skewness before log1p", "Skewness after log1p"], skew_rows)}

The top three absolute Pearson correlations with `delivery_time_min` among the numeric order inputs (IDs and outcome columns excluded) are:

{_markdown_table(["Feature", "Pearson correlation"], correlation_rows)}

Data-quality findings are counted over unique raw orders where applicable; defect counts for consistency can overlap.

{_markdown_table(["Dimension", "Observed defect and affected rows", "Cleaning action"], quality_rows)}

## Hypothesis tests

The significance level is **alpha = 0.05**. Shapiro-Wilk normality checks used independent random samples of 500 clear-weather and 500 rain-weather training orders (`random_state=42`). Because the normality result led to the **{weather_test_name}** (p={weather_p:.6g}) for the weather comparison, the same normality decision determined whether city comparison used ANOVA or Kruskal-Wallis.

Mean delivery times in the training split were **{weather_means.loc["clear"]:.3f} minutes** for clear weather and **{weather_means.loc["rain"]:.3f} minutes** for rain; the selected test follows the normality rule above.

{_markdown_table(["Test", "H0", "H1", "Statistic", "p-value", "Alpha", "Decision"], hypothesis_rows)}

Mean delivery time by city:

{_markdown_table(["City", "Mean delivery time (minutes)"], city_mean_rows)}

Observed payment-mode by cancellation counts:

{observed_markdown}

Expected counts under independence:

{expected_markdown}

A significant payment-mode association does not establish that payment mode causes cancellation; the data are observational and other order or customer factors may explain the association (chi-square p={chi_p:.6g}).

The 95% confidence interval for the mean training delivery time, using x-bar plus or minus 1.96 times the sample standard deviation over the square root of n, is **[{confidence_low:.3f}, {confidence_high:.3f}] minutes** (n={sample_size:,}, mean={delivery_mean:.3f}, sample standard deviation={delivery_std:.3f}). A 95% confidence procedure would cover the true population mean in 95% of repeated samples; it does not mean that this fixed interval has a 95% probability of containing the mean.

For the clear-versus-rain comparison (test 1), a Type I error would conclude that delivery times differ when they do not; a Type II error would fail to detect a real difference.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"Cleaned rows: {len(cleaned)}")
    print(f"Split rows: train={len(train)}, test={len(test)}")
    print(
        "IQR outliers flagged (retained): "
        f"train={train_outlier_count}, test={test_outlier_count}"
    )
    print(
        "Missing cells after imputation (four audit columns): "
        f"train={_missing_cell_count(train_imputed)}, "
        f"test={_missing_cell_count(test_imputed)}"
    )
    print(f"Maximum pandas/NumPy absolute difference: {maximum_numpy_difference:.12g}")
    print(f"Weather comparison test: {weather_test_name} (p={weather_p:.6g})")
    print(f"Part A report written to {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_part_a()