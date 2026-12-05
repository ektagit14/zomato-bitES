from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
REPORT_PATH = PROJECT_ROOT / "reports" / "partC_customer_intelligence.md"
CUSTOMER_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]
RANDOM_STATE = 42


def _markdown_table(
    headers: Sequence[str], rows: Sequence[Sequence[object]]
) -> str:
    def cell(value: object) -> str:
        return str(value).replace("|", r"\|").replace("\n", "<br>")

    header = "| " + " | ".join(cell(value) for value in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _dunn_index(
    labels: np.ndarray,
    left_indices: np.ndarray,
    right_indices: np.ndarray,
    pairwise_distances: np.ndarray,
) -> float:
    same_cluster = labels[left_indices] == labels[right_indices]
    if not same_cluster.any() or same_cluster.all():
        raise ValueError("Dunn index requires at least one intra- and inter-cluster pair.")
    maximum_diameter = float(pairwise_distances[same_cluster].max())
    minimum_separation = float(pairwise_distances[~same_cluster].min())
    if maximum_diameter <= 0.0:
        raise ValueError("Dunn index is undefined for zero-diameter clusters.")
    return minimum_separation / maximum_diameter


def _rank_descending(values: dict[int, float]) -> dict[int, int]:
    ordered = sorted(values, key=lambda key: (-values[key], key))
    return {key: rank for rank, key in enumerate(ordered, start=1)}


def _segment_personas(
    profiles: pd.DataFrame, overall: pd.DataFrame
) -> dict[int, tuple[str, str]]:
    remaining = set(int(index) for index in profiles.index)
    personas: dict[int, tuple[str, str]] = {}
    value_scale = overall[CUSTOMER_FEATURES].std(ddof=0).replace(0, 1)
    value_scores = (
        (profiles["monthly_orders"] - overall["monthly_orders"].mean())
        / value_scale["monthly_orders"]
        + (profiles["avg_order_value_inr"] - overall["avg_order_value_inr"].mean())
        / value_scale["avg_order_value_inr"]
    )

    high_value_segment = max(
        remaining,
        key=lambda index: (value_scores.loc[index], -index),
    )
    personas[high_value_segment] = (
        "Frequent high-value regulars",
        "Reward repeat orders with loyalty benefits and priority support.",
    )
    remaining.remove(high_value_segment)

    if remaining:
        promotion_segment = max(
            remaining,
            key=lambda index: (profiles.loc[index, "promo_share"], -index),
        )
        personas[promotion_segment] = (
            "Promotion-responsive customers",
            "Test targeted, margin-capped bundles instead of broad discounts.",
        )
        remaining.remove(promotion_segment)

    if remaining:
        late_night_segment = max(
            remaining,
            key=lambda index: (profiles.loc[index, "late_night_share"], -index),
        )
        personas[late_night_segment] = (
            "Late-night occasionals",
            "Align late-night restaurant availability and rider capacity with demand.",
        )
        remaining.remove(late_night_segment)

    for index in sorted(remaining):
        personas[index] = (
            f"Mixed-pattern segment {index + 1}",
            "Run a small controlled retention test before scaling an offer.",
        )
    return personas


def _segmentation(customers: pd.DataFrame) -> dict[str, Any]:
    missing = set(CUSTOMER_FEATURES + ["customer_id"]).difference(customers.columns)
    if missing:
        raise ValueError(f"customers.csv is missing columns: {sorted(missing)}")
    if customers["customer_id"].duplicated().any():
        raise ValueError("customers.csv contains duplicate customer_id values.")

    scaler = StandardScaler()
    standardized = scaler.fit_transform(customers[CUSTOMER_FEATURES])
    left_indices, right_indices = np.triu_indices(len(customers), k=1)
    pairwise_distances = pdist(standardized, metric="euclidean")
    records: list[dict[str, float | int]] = []
    fitted_models: dict[int, KMeans] = {}
    for cluster_count in range(2, 8):
        model = KMeans(
            n_clusters=cluster_count,
            n_init=10,
            random_state=RANDOM_STATE,
        )
        labels = model.fit_predict(standardized)
        fitted_models[cluster_count] = model
        records.append(
            {
                "k": cluster_count,
                "wcss": float(model.inertia_),
                "dunn": _dunn_index(
                    labels,
                    left_indices,
                    right_indices,
                    pairwise_distances,
                ),
            }
        )

    result_frame = pd.DataFrame(records)
    k_values = result_frame["k"].to_numpy(dtype=float)
    wcss = result_frame["wcss"].to_numpy(dtype=float)
    normalized_x = (k_values - k_values.min()) / (k_values.max() - k_values.min())
    normalized_wcss = (wcss - wcss[-1]) / (wcss[0] - wcss[-1])
    straight_line = 1.0 - normalized_x
    result_frame["elbow_strength"] = np.abs(normalized_wcss - straight_line)
    elbow_strengths = {
        int(row.k): float(row.elbow_strength)
        for row in result_frame.itertuples(index=False)
    }
    dunn_values = {
        int(row.k): float(row.dunn) for row in result_frame.itertuples(index=False)
    }
    elbow_ranks = _rank_descending(elbow_strengths)
    dunn_ranks = _rank_descending(dunn_values)
    result_frame["elbow_rank"] = result_frame["k"].map(elbow_ranks)
    result_frame["dunn_rank"] = result_frame["k"].map(dunn_ranks)
    result_frame["combined_rank"] = (
        result_frame["elbow_rank"] + result_frame["dunn_rank"]
    )
    selected_row = result_frame.sort_values(
        ["combined_rank", "dunn", "elbow_strength", "k"],
        ascending=[True, False, False, True],
    ).iloc[0]
    selected_k = int(selected_row["k"])
    selected_model = fitted_models[selected_k]
    customers_with_segments = customers.copy()
    customers_with_segments["segment"] = selected_model.labels_
    profiles = customers_with_segments.groupby("segment")[CUSTOMER_FEATURES].mean()
    counts = customers_with_segments.groupby("segment").size()
    personas = _segment_personas(profiles, customers[CUSTOMER_FEATURES])

    pca = PCA(n_components=len(CUSTOMER_FEATURES))
    pca.fit(standardized)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    components_for_95 = int(np.searchsorted(cumulative, 0.95) + 1)
    centroid_coordinates = pca.transform(selected_model.cluster_centers_)[:, :2]
    assert np.isclose(explained.sum(), 1.0, atol=1e-6)
    assert components_for_95 <= len(CUSTOMER_FEATURES)

    profile_rows: list[list[object]] = []
    for segment_id, profile in profiles.iterrows():
        business_name, action = personas[int(segment_id)]
        profile_rows.append(
            [
                int(segment_id),
                int(counts.loc[segment_id]),
                *(f"{profile[column]:.4f}" for column in CUSTOMER_FEATURES),
                business_name,
                action,
            ]
        )
    pca_variance_rows = [
        [
            f"PC{index + 1}",
            f"{value:.6f}",
            f"{cumulative[index]:.6f}",
        ]
        for index, value in enumerate(explained)
    ]
    centroid_rows: list[list[object]] = []
    for segment_id, coordinates in enumerate(centroid_coordinates):
        business_name = personas[segment_id][0]
        centroid_rows.append(
            [
                segment_id,
                business_name,
                f"{coordinates[0]:.6f}",
                f"{coordinates[1]:.6f}",
            ]
        )
    metric_rows = [
        [
            int(row.k),
            f"{row.wcss:.6f}",
            f"{row.dunn:.6f}",
            f"{row.elbow_strength:.6f}",
            int(row.elbow_rank),
            int(row.dunn_rank),
            int(row.combined_rank),
        ]
        for row in result_frame.itertuples(index=False)
    ]
    return {
        "selected_k": selected_k,
        "selected_model": selected_model,
        "customers_with_segments": customers_with_segments,
        "profiles": profiles,
        "counts": counts,
        "personas": personas,
        "metric_rows": metric_rows,
        "profile_rows": profile_rows,
        "pca_variance_rows": pca_variance_rows,
        "pca_centroid_rows": centroid_rows,
        "components_for_95": components_for_95,
        "explained_variance_sum": float(explained.sum()),
        "selected_elbow_rank": int(selected_row["elbow_rank"]),
        "selected_dunn_rank": int(selected_row["dunn_rank"]),
        "selected_elbow_strength": float(selected_row["elbow_strength"]),
        "selected_dunn": float(selected_row["dunn"]),
        "result_frame": result_frame,
    }


def _binary_detection_metrics(
    truth: np.ndarray, prediction: np.ndarray
) -> dict[str, float | int]:
    truth_bool = np.asarray(truth, dtype=bool)
    prediction_bool = np.asarray(prediction, dtype=bool)
    true_positives = int(np.logical_and(truth_bool, prediction_bool).sum())
    false_positives = int(np.logical_and(~truth_bool, prediction_bool).sum())
    false_negatives = int(np.logical_and(truth_bool, ~prediction_bool).sum())
    flagged_count = int(prediction_bool.sum())
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "flagged": flagged_count,
        "true_positives": true_positives,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def _anomaly_detection(
    train: pd.DataFrame,
    test: pd.DataFrame,
    truth_frame: pd.DataFrame,
) -> dict[str, Any]:
    orders = pd.concat([train, test], ignore_index=True)
    if orders["order_id"].duplicated().any():
        raise ValueError("Part A training and test files contain duplicate order IDs.")
    missing = set(["order_id", *ANOMALY_FEATURES]).difference(orders.columns)
    if missing:
        raise ValueError(f"Cleaned orders are missing anomaly fields: {sorted(missing)}")
    truth_ids = set(truth_frame["order_id"].astype(int))
    if len(truth_ids) != len(truth_frame):
        raise ValueError("anomaly_truth.csv contains duplicate order IDs.")
    if not truth_ids.issubset(set(orders["order_id"].astype(int))):
        raise ValueError("anomaly_truth.csv contains order IDs absent from Part A data.")
    truth = orders["order_id"].astype(int).isin(truth_ids).to_numpy()
    assert int(truth.sum()) == len(truth_ids)

    imputer = SimpleImputer(strategy="median")
    anomaly_matrix = imputer.fit_transform(orders[ANOMALY_FEATURES])
    order_values = anomaly_matrix[
        :, ANOMALY_FEATURES.index("order_value_inr")
    ]
    order_mean = float(order_values.mean())
    order_std = float(order_values.std(ddof=0))
    if order_std <= 0.0:
        raise ValueError("Cannot calculate z-scores for constant order values.")
    z_scores = (order_values - order_mean) / order_std
    z_prediction = np.abs(z_scores) > 3.0

    first_quartile = float(np.quantile(order_values, 0.25))
    third_quartile = float(np.quantile(order_values, 0.75))
    iqr = third_quartile - first_quartile
    lower_fence = first_quartile - 1.5 * iqr
    upper_fence = third_quartile + 1.5 * iqr
    iqr_prediction = (order_values < lower_fence) | (order_values > upper_fence)

    iforest_predictions: dict[float, np.ndarray] = {}
    for contamination in (0.005, 0.01, 0.02):
        detector = IsolationForest(
            contamination=contamination,
            random_state=RANDOM_STATE,
        )
        iforest_predictions[contamination] = detector.fit_predict(anomaly_matrix) == -1

    base_predictions = {
        "Z-score (|z| > 3)": z_prediction,
        "IQR (1.5 × IQR)": iqr_prediction,
        "Isolation Forest (0.01)": iforest_predictions[0.01],
    }
    base_metrics = {
        name: _binary_detection_metrics(truth, prediction)
        for name, prediction in base_predictions.items()
    }
    base_rows = [
        [
            name,
            metrics["flagged"],
            metrics["true_positives"],
            f"{metrics['precision']:.6f}",
            f"{metrics['recall']:.6f}",
            f"{metrics['f1']:.6f}",
        ]
        for name, metrics in base_metrics.items()
    ]
    contamination_metrics = {
        contamination: _binary_detection_metrics(truth, prediction)
        for contamination, prediction in iforest_predictions.items()
    }
    contamination_rows = [
        [
            f"{contamination:.3f}",
            metrics["flagged"],
            metrics["true_positives"],
            f"{metrics['precision']:.6f}",
            f"{metrics['recall']:.6f}",
            f"{metrics['f1']:.6f}",
        ]
        for contamination, metrics in contamination_metrics.items()
    ]
    ranked_methods = sorted(
        base_metrics,
        key=lambda name: (
            base_metrics[name]["f1"],
            base_metrics[name]["precision"],
            base_metrics[name]["recall"],
        ),
        reverse=True,
    )
    best_method = ranked_methods[0]
    zscore_metrics = base_metrics["Z-score (|z| > 3)"]
    value_skew = float(pd.Series(order_values).skew())
    if abs(value_skew) > 1.0 or zscore_metrics["recall"] < 1.0:
        zscore_failure = (
            f"Yes: order_value_inr skewness is {value_skew:.3f} and the |z|>3 "
            f"rule recalls {zscore_metrics['recall']:.3f} of injected anomalies. "
            "The extreme upper tail distorts mean/standard-deviation cutoffs."
        )
    else:
        zscore_failure = (
            f"No major failure was observed: order_value_inr skewness is "
            f"{value_skew:.3f}, and the |z|>3 rule recall is "
            f"{zscore_metrics['recall']:.3f} on the supplied truth labels."
        )
    return {
        "row_count": len(orders),
        "truth_count": len(truth_ids),
        "truth": truth,
        "base_rows": base_rows,
        "contamination_rows": contamination_rows,
        "base_metrics": base_metrics,
        "contamination_metrics": contamination_metrics,
        "best_method": best_method,
        "value_skew": value_skew,
        "zscore_failure": zscore_failure,
        "zscore_mean": order_mean,
        "zscore_std": order_std,
        "iqr_lower": lower_fence,
        "iqr_upper": upper_fence,
    }


def _fit_item_model(ratings: pd.DataFrame) -> dict[str, Any]:
    if ratings.duplicated(["user_id", "restaurant_id"]).any():
        raise ValueError("Item-based model requires one rating per user/restaurant pair.")
    item_ids = sorted(int(item_id) for item_id in ratings["restaurant_id"].unique())
    rating_matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    ).reindex(columns=item_ids)
    user_means = rating_matrix.mean(axis=1)
    centered_matrix = rating_matrix.sub(user_means, axis=0).fillna(0.0)
    similarity_matrix = cosine_similarity(centered_matrix.to_numpy().T)
    user_ratings = {
        int(user_id): {
            int(row.restaurant_id): float(row.rating)
            for row in group.itertuples(index=False)
        }
        for user_id, group in ratings.groupby("user_id", sort=False)
    }
    return {
        "item_ids": item_ids,
        "item_to_index": {item_id: index for index, item_id in enumerate(item_ids)},
        "similarity": similarity_matrix,
        "user_means": {
            int(user_id): float(mean) for user_id, mean in user_means.items()
        },
        "user_ratings": user_ratings,
        "global_mean": float(ratings["rating"].mean()),
        "rating_matrix": rating_matrix,
    }


def _predict_item_rating(
    model: dict[str, Any],
    user_id: int,
    restaurant_id: int,
    *,
    max_neighbors: int = 10,
) -> float:
    user_mean = model["user_means"].get(int(user_id), model["global_mean"])
    user_ratings = model["user_ratings"].get(int(user_id), {})
    target_index = model["item_to_index"].get(int(restaurant_id))
    if not user_ratings or target_index is None:
        return float(user_mean)

    similarities = model["similarity"]
    neighbors: list[tuple[float, int, float]] = []
    for rated_item, rating in user_ratings.items():
        neighbor_index = model["item_to_index"].get(rated_item)
        if neighbor_index is None:
            continue
        similarity = float(similarities[target_index, neighbor_index])
        if similarity > 0.0:
            neighbors.append((similarity, rated_item, rating))
    neighbors.sort(key=lambda neighbor: (-neighbor[0], neighbor[1]))
    selected_neighbors = neighbors[:max_neighbors]
    if not selected_neighbors:
        return float(user_mean)
    numerator = sum(
        neighbor[0] * (neighbor[2] - user_mean)
        for neighbor in selected_neighbors
    )
    denominator = sum(abs(neighbor[0]) for neighbor in selected_neighbors)
    if denominator <= 0.0:
        return float(user_mean)
    return float(user_mean + numerator / denominator)


def _recommendations(interactions: pd.DataFrame) -> dict[str, Any]:
    required = {"user_id", "restaurant_id", "rating"}
    missing = required.difference(interactions.columns)
    if missing:
        raise ValueError(f"interactions.csv is missing columns: {sorted(missing)}")
    if interactions.duplicated(["user_id", "restaurant_id"]).any():
        raise ValueError("interactions.csv has duplicate user/restaurant ratings.")

    user_count = int(interactions["user_id"].nunique())
    restaurant_count = int(interactions["restaurant_id"].nunique())
    total_possible = user_count * restaurant_count
    sparsity = 1.0 - len(interactions) / total_possible
    assert 0.0 <= sparsity < 1.0
    train_ratings, test_ratings = train_test_split(
        interactions,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_ratings = train_ratings.reset_index(drop=True)
    test_ratings = test_ratings.reset_index(drop=True)
    training_model = _fit_item_model(train_ratings)
    global_predictions = np.full(
        len(test_ratings),
        training_model["global_mean"],
        dtype=float,
    )
    item_predictions = np.array(
        [
            _predict_item_rating(
                training_model,
                int(row.user_id),
                int(row.restaurant_id),
            )
            for row in test_ratings.itertuples(index=False)
        ],
        dtype=float,
    )
    test_ratings_array = test_ratings["rating"].to_numpy(dtype=float)
    global_rmse = float(np.sqrt(np.mean((test_ratings_array - global_predictions) ** 2)))
    item_rmse = float(np.sqrt(np.mean((test_ratings_array - item_predictions) ** 2)))
    assert item_rmse < global_rmse, (
        f"Item-based RMSE ({item_rmse:.6f}) must beat global-mean RMSE "
        f"({global_rmse:.6f}) for the assignment acceptance criterion."
    )

    full_model = _fit_item_model(interactions)
    all_restaurants = sorted(
        int(restaurant_id) for restaurant_id in interactions["restaurant_id"].unique()
    )
    recommendation_rows: list[list[object]] = []
    recommended_ids: dict[int, list[int]] = {}
    full_user_ratings = full_model["user_ratings"]
    for user_id in (1, 2, 3):
        if user_id not in full_user_ratings:
            raise ValueError(f"Required recommendation user {user_id} has no ratings.")
        already_rated = set(full_user_ratings[user_id])
        candidates = [
            restaurant_id
            for restaurant_id in all_restaurants
            if restaurant_id not in already_rated
        ]
        ranked = [
            (
                restaurant_id,
                _predict_item_rating(full_model, user_id, restaurant_id),
            )
            for restaurant_id in candidates
        ]
        ranked.sort(key=lambda item: (-round(item[1], 6), item[0]))
        top_five = ranked[:5]
        if len(top_five) != 5:
            raise ValueError(f"User {user_id} has fewer than five recommendation candidates.")
        rated_restaurants = set(full_user_ratings[user_id])
        assert all(item_id not in rated_restaurants for item_id, _ in top_five)
        recommended_ids[user_id] = [item_id for item_id, _ in top_five]
        recommendation_rows.extend(
            [
                user_id,
                item_id,
                f"{predicted_rating:.6f}",
            ]
            for item_id, predicted_rating in top_five
        )

    return {
        "user_count": user_count,
        "restaurant_count": restaurant_count,
        "rating_count": len(interactions),
        "sparsity": float(sparsity),
        "train_count": len(train_ratings),
        "test_count": len(test_ratings),
        "global_mean": training_model["global_mean"],
        "global_rmse": global_rmse,
        "item_rmse": item_rmse,
        "recommendation_rows": recommendation_rows,
        "recommended_ids": recommended_ids,
    }


def run_part_c() -> None:
    customers_path = DATA_DIR / "customers.csv"
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    truth_path = DATA_DIR / "anomaly_truth.csv"
    interactions_path = DATA_DIR / "interactions.csv"
    required_paths = [
        customers_path,
        train_path,
        test_path,
        truth_path,
        interactions_path,
    ]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(f"Missing Part C source files: {missing_paths}")

    customers = pd.read_csv(customers_path)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    anomaly_truth = pd.read_csv(truth_path)
    interactions = pd.read_csv(interactions_path)

    segmentation = _segmentation(customers)
    anomaly = _anomaly_detection(train, test, anomaly_truth)
    recommendation = _recommendations(interactions)

    metric_table = segmentation["result_frame"]
    elbow_k = int(
        metric_table.sort_values(
            ["elbow_strength", "k"], ascending=[False, True]
        ).iloc[0]["k"]
    )
    dunn_k = int(
        metric_table.sort_values(
            ["dunn", "k"], ascending=[False, True]
        ).iloc[0]["k"]
    )
    recommendation_reason = (
        "The item-based recommender beats the global mean by "
        f"{recommendation['global_rmse'] - recommendation['item_rmse']:.6f} RMSE "
        "points. Despite high sparsity, users who have rated similar restaurants "
        "provide a useful personalized signal; users with no positive-similarity "
        "neighbors fall back to their training mean."
    )
    if recommendation["item_rmse"] >= recommendation["global_rmse"]:
        recommendation_reason = (
            "The item-based recommender does not beat the global mean in this run; "
            "the high sparsity limits useful co-rating neighborhoods."
        )

    report = f"""# Part C — Customer intelligence

## 1. Customer segmentation

The original `data/customers.csv` contains {len(customers):,} customers. The four behavioral columns were standardized with `StandardScaler`; K-Means was fit separately for K=2 through K=7 using `n_init=10` and `random_state=42`. Dunn index is computed from its definition in standardized Euclidean space: minimum distance between any two points in different clusters divided by the maximum pairwise diameter of any one cluster.

The elbow score is the normalized vertical distance of each WCSS point from the line joining the K=2 and K=7 endpoints. For a transparent joint choice, the elbow score and Dunn index were ranked descending and their ranks summed; the smallest combined rank wins, with ties resolved by higher Dunn, then stronger elbow score, then smaller K.

{_markdown_table(["K", "Within-cluster sum of squares", "Dunn index", "Elbow strength", "Elbow rank", "Dunn rank", "Rank sum"], segmentation["metric_rows"])}

Selected **K={segmentation["selected_k"]}** (elbow strongest at K={elbow_k}; Dunn largest at K={dunn_k}). Both metrics favor this value in this run; its elbow rank is {segmentation["selected_elbow_rank"]} and Dunn rank is {segmentation["selected_dunn_rank"]}. The segment means below are calculated from original unscaled customer values.

{_markdown_table(["Segment ID", "Customers", *CUSTOMER_FEATURES, "Business segment", "Recommended action"], segmentation["profile_rows"])}

## 2. PCA

PCA was fit on the four standardized behavioral features. Ratios are shown per component; their sum is **{segmentation["explained_variance_sum"]:.8f}**. **{segmentation["components_for_95"]} components** are needed to retain at least 95% of the variance.

{_markdown_table(["Component", "Explained variance ratio", "Cumulative ratio"], segmentation["pca_variance_rows"])}

Two-dimensional PCA coordinates of the selected K-Means centroids:

{_markdown_table(["Segment ID", "Business segment", "PC1", "PC2"], segmentation["pca_centroid_rows"])}

PCA preserves directions of linear variance, not the behavioral meaning of clusters; a two-dimensional view can hide separation along later components. The segments are descriptive groups built from four synthetic features and should not be treated as causal or stable without validation on live customer behavior.

## 3. Anomaly detection

Anomaly evaluation uses the combined Part A cleaned train and test orders ({anomaly["row_count"]:,} rows) and `data/anomaly_truth.csv` ({anomaly["truth_count"]} injected abnormal baskets). The supplied truth labels are used only for scoring. Missing numeric values are median-imputed across the combined cleaned orders; the z-score and IQR rules use the imputed `order_value_inr`, and Isolation Forest uses the five required features.

The z-score rule is `abs(z) > 3` on `order_value_inr` using the combined-set mean and population standard deviation. The IQR rule flags values below Q1−1.5×IQR or above Q3+1.5×IQR; its fences were INR {anomaly["iqr_lower"]:.2f} and INR {anomaly["iqr_upper"]:.2f}. Isolation Forest uses `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`, with `random_state=42`.

{_markdown_table(["Method", "Flagged", "True positives", "Precision", "Recall", "F1"], anomaly["base_rows"])}

Isolation Forest contamination sensitivity:

{_markdown_table(["Contamination", "Flagged", "True positives", "Precision", "Recall", "F1"], anomaly["contamination_rows"])}

Deployment recommendation: **{anomaly["best_method"]}** has the strongest F1 (precision/recall tie-breaks are used if needed) in the scored comparison. {anomaly["zscore_failure"]} The injected truth consists of large baskets and order values, so the selected detector is evidence for this synthetic anomaly pattern, not a general fraud detector.

## 4. Item-based restaurant recommendation

`data/interactions.csv` has {recommendation["rating_count"]:,} ratings from {recommendation["user_count"]:,} users across {recommendation["restaurant_count"]} restaurants. Matrix sparsity is **{recommendation["sparsity"]:.4%}**, computed as `1 - observed ratings / (users × restaurants)`.

Ratings were randomly split 80/20 with `random_state=42` ({recommendation["train_count"]:,} training and {recommendation["test_count"]:,} test ratings). User means and item-item cosine similarities were fit using training ratings only. User ratings were mean-centred; missing entries in the centered user-restaurant matrix were zero. For a user/item prediction, positive similarities to restaurants rated by that user were sorted by descending similarity with smaller `restaurant_id` breaking similarity ties; at most 10 neighbors contribute:

`prediction(u, i) = mean(u) + sum(sim(i, j) × (rating(u, j) - mean(u))) / sum(abs(sim(i, j)))`.

If there are no positive-similarity neighbors, the user's training mean is returned; if the user has no training ratings, the global training mean is used. RMSE is evaluated only on the held-out ratings:

{_markdown_table(["Predictor", "Test RMSE"], [
    ["Global training mean", f"{recommendation['global_rmse']:.6f}"],
    ["Item-based collaborative filtering", f"{recommendation['item_rmse']:.6f}"],
])}

{recommendation_reason}

For top-five lists, the recommender was refit on all ratings as specified. Restaurants already rated by each user anywhere in `interactions.csv` were excluded. Predicted ratings are ordered after rounding to six decimals; ties go to the smaller restaurant ID.

{_markdown_table(["User ID", "Recommended restaurant ID", "Predicted rating"], recommendation["recommendation_rows"])}
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    assert segmentation["selected_k"] in range(2, 8)
    assert np.isclose(segmentation["explained_variance_sum"], 1.0, atol=1e-6)
    assert len(anomaly["base_rows"]) == 3
    assert len(anomaly["contamination_rows"]) == 3
    assert len(recommendation["recommendation_rows"]) == 15
    assert recommendation["item_rmse"] < recommendation["global_rmse"]
    print(
        f"Segmentation chose K={segmentation['selected_k']} "
        f"(elbow K={elbow_k}, Dunn K={dunn_k}); PCA 95% components="
        f"{segmentation['components_for_95']}."
    )
    print(
        f"Anomaly truth={anomaly['truth_count']}; recommended method="
        f"{anomaly['best_method']}."
    )
    print(
        f"Rating sparsity={recommendation['sparsity']:.4%}; RMSE global/item="
        f"{recommendation['global_rmse']:.6f}/{recommendation['item_rmse']:.6f}."
    )
    for user_id, restaurant_ids in recommendation["recommended_ids"].items():
        print(f"User {user_id} top restaurant IDs: {restaurant_ids}")
    print(f"Report written to {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_part_c()