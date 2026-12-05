from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


_RESTAURANTS_PATH = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"

NUMERIC_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "restaurant_rating",
    "restaurant_avg_prep_min",
    "restaurant_price_tier",
    "restaurant_frequency",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "distance_rain_interaction",
    "promo_used",
)
CATEGORICAL_FEATURES = (
    "city",
    "weather",
    "payment_mode",
    "restaurant_cuisine",
    "distance_band",
)
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(
    df: pd.DataFrame, freq_counts: dict[int, int]
) -> pd.DataFrame:
    """Build order-time ETA features and join static restaurant attributes."""
    required = {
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
    }
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"ETA input is missing columns: {sorted(missing_columns)}")

    restaurants = pd.read_csv(_RESTAURANTS_PATH).rename(
        columns={
            "cuisine": "restaurant_cuisine",
            "rating": "restaurant_rating",
            "avg_prep_min": "restaurant_avg_prep_min",
            "price_tier": "restaurant_price_tier",
        }
    )
    features = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if features["restaurant_cuisine"].isna().any():
        raise ValueError("ETA input contains a restaurant_id absent from restaurants.csv.")

    timestamps = pd.to_datetime(
        features["order_ts"], format="%Y-%m-%d %H:%M:%S", errors="raise"
    )
    hour = timestamps.dt.hour
    features["hour"] = hour.astype("int8")
    features["is_peak_hour"] = hour.between(19, 21).astype("int8")
    features["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    features["restaurant_frequency"] = (
        features["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    rain_indicator = features["weather"].map(
        {"clear": 0.0, "rain": 1.0, "heavy_rain": 1.0}
    )
    features["distance_rain_interaction"] = (
        features["distance_km"] * rain_indicator
    )
    features["distance_band"] = pd.cut(
        features["distance_km"],
        bins=[-np.inf, 2.0, 5.0, np.inf],
        labels=["short", "medium", "long"],
    ).astype("object")

    return features.loc[:, MODEL_FEATURES].copy()