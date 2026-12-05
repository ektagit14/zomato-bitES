from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "partB_cancel_risk.md"
TARGET = "cancelled"
LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
RANDOM_STATE = 42
FALSE_NEGATIVE_COST_INR = 120.0
FALSE_POSITIVE_COST_INR = 15.0
SCORING = {
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


def _make_preprocessor(drop_first: bool) -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def _make_pipeline(
    estimator: Any,
    freq_counts: dict[int, int],
    *,
    drop_first: bool,
    use_smote: bool = False,
) -> Pipeline | ImbalancedPipeline:
    steps: list[tuple[str, Any]] = [
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocess", _make_preprocessor(drop_first=drop_first)),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        return ImbalancedPipeline([*steps, ("model", estimator)])
    return Pipeline([*steps, ("model", estimator)])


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


def _confusion_and_metrics(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    _, fp, fn, tp = (int(value) for value in matrix.ravel())
    manual = {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
    library = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    assert np.isclose(manual["precision"], library["precision"], atol=1e-12)
    assert np.isclose(manual["recall"], library["recall"], atol=1e-12)
    assert np.isclose(manual["f1"], library["f1"], atol=1e-12)
    return matrix, manual, library


def _threshold_metrics(
    y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype("int8")
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    count = len(y_true)
    cost_per_1000 = (
        FALSE_NEGATIVE_COST_INR * fn + FALSE_POSITIVE_COST_INR * fp
    ) / count * 1000.0
    return {
        "threshold": float(threshold),
        "predictions": predictions,
        "confusion_matrix": matrix,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cost_per_1000": float(cost_per_1000),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
    }


def _label_feature(name: str) -> str:
    return name.replace("numeric__", "").replace("categorical__", "").replace("_", " ")


def _extract_binary_shap(
    explanation: shap.Explanation, row_count: int
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(explanation.values)
    if values.ndim == 3:
        class_index = 1 if values.shape[2] > 1 else 0
        values = values[:, :, class_index]
    if values.ndim != 2 or values.shape[0] != row_count:
        raise ValueError(f"Unexpected binary SHAP value shape: {values.shape}")

    base_values = np.asarray(explanation.base_values)
    if base_values.ndim == 0:
        normalized_bases = np.full(row_count, float(base_values))
    elif base_values.ndim == 1:
        if len(base_values) == row_count:
            normalized_bases = base_values.astype(float)
        elif len(base_values) == 1:
            normalized_bases = np.full(row_count, float(base_values[0]))
        else:
            raise ValueError(f"Unexpected SHAP base value shape: {base_values.shape}")
    elif base_values.ndim == 2 and base_values.shape[0] == row_count:
        class_index = 1 if base_values.shape[1] > 1 else 0
        normalized_bases = base_values[:, class_index].astype(float)
    else:
        raise ValueError(f"Unexpected SHAP base value shape: {base_values.shape}")
    return values.astype(float), normalized_bases


def _write_report(text: str) -> None:
    REPORT_PATH.write_text(text, encoding="utf-8")


def run_stage2() -> None:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            "Part A data/train.csv and data/test.csv are required; run Part A first."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if TARGET not in train.columns or TARGET not in test.columns:
        raise ValueError(f"Both Part A splits must contain target {TARGET!r}.")
    if not set(train[TARGET].unique()).issubset({0, 1}) or not set(
        test[TARGET].unique()
    ).issubset({0, 1}):
        raise ValueError("Cancellation target must be encoded as 0 or 1.")

    y_train = train[TARGET].astype("int8")
    y_test = test[TARGET].astype("int8")
    assert set(y_train.unique()) == {0, 1}
    assert set(y_test.unique()) == {0, 1}
    train_counts = y_train.value_counts().sort_index()
    test_counts = y_test.value_counts().sort_index()
    positive_rate = float(y_train.mean())
    data_version = hashlib.sha256(train_path.read_bytes()).hexdigest()

    freq_counts = train["restaurant_id"].value_counts().to_dict()
    # Final-model inputs exclude the post-outcome leakage fields before any fit.
    X_train = train.drop(columns=[TARGET, *LEAKAGE_COLUMNS])
    X_test = test.drop(columns=[TARGET, *LEAKAGE_COLUMNS])
    leakage_features_train = train.loc[:, list(LEAKAGE_COLUMNS)]
    leakage_features_test = test.loc[:, list(LEAKAGE_COLUMNS)]

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_predictions = dummy.predict(X_test)
    dummy_accuracy = float(accuracy_score(y_test, dummy_predictions))
    no_skill_pr_auc = positive_rate

    leakage_demo = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression()),
        ]
    )
    leakage_demo.fit(leakage_features_train, y_train)
    leakage_probabilities = leakage_demo.predict_proba(leakage_features_test)[:, 1]
    leakage_test_roc_auc = float(roc_auc_score(y_test, leakage_probabilities))

    cv_folds = list(
        StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE,
        ).split(X_train, y_train)
    )
    negative_positive_ratio = float(
        (y_train == 0).sum() / (y_train == 1).sum()
    )
    approaches: dict[str, Pipeline | ImbalancedPipeline] = {
        "Logistic regression": _make_pipeline(
            LogisticRegression(),
            freq_counts,
            drop_first=True,
        ),
        "Class-weighted logistic regression": _make_pipeline(
            LogisticRegression(class_weight="balanced"),
            freq_counts,
            drop_first=True,
        ),
        "SMOTE + logistic regression": _make_pipeline(
            LogisticRegression(),
            freq_counts,
            drop_first=True,
            use_smote=True,
        ),
        "Class-weighted Random Forest": _make_pipeline(
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            freq_counts,
            drop_first=False,
        ),
        "XGBoost (scale_pos_weight)": _make_pipeline(
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=negative_positive_ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
            freq_counts,
            drop_first=False,
        ),
    }
    cv_results: dict[str, dict[str, float]] = {}
    cv_rows: list[list[object]] = []
    for approach_name, estimator in approaches.items():
        scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv_folds,
            scoring=SCORING,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        result = {
            "precision": float(scores["test_precision"].mean()),
            "recall": float(scores["test_recall"].mean()),
            "f1": float(scores["test_f1"].mean()),
            "pr_auc": float(scores["test_pr_auc"].mean()),
            "pr_auc_std": float(scores["test_pr_auc"].std(ddof=0)),
            "roc_auc": float(scores["test_roc_auc"].mean()),
        }
        cv_results[approach_name] = result
        cv_rows.append(
            [
                approach_name,
                f"{result['precision']:.6f}",
                f"{result['recall']:.6f}",
                f"{result['f1']:.6f}",
                f"{result['pr_auc']:.6f}",
                f"{result['roc_auc']:.6f}",
                f"{result['pr_auc_std']:.6f}",
            ]
        )

    ranked_approaches = sorted(
        cv_results, key=lambda name: cv_results[name]["pr_auc"], reverse=True
    )
    chosen_name = ranked_approaches[0]
    second_name = ranked_approaches[1]
    chosen_cv = cv_results[chosen_name]
    second_cv = cv_results[second_name]
    pr_auc_gap = chosen_cv["pr_auc"] - second_cv["pr_auc"]
    near_tie = pr_auc_gap < chosen_cv["pr_auc_std"]
    chosen_template = approaches[chosen_name]

    oof_probabilities = cross_val_predict(
        chosen_template,
        X_train,
        y_train,
        cv=cv_folds,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    assert len(oof_probabilities) == len(y_train)
    assert np.isfinite(oof_probabilities).all()
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    assert thresholds[0] == 0.05 and thresholds[-1] == 0.95
    assert len(thresholds) == 91
    oof_threshold_results = [
        _threshold_metrics(y_train, oof_probabilities, float(threshold))
        for threshold in thresholds
    ]
    minimum_oof_cost = min(
        result["cost_per_1000"] for result in oof_threshold_results
    )
    best_threshold_index = next(
        index
        for index, result in enumerate(oof_threshold_results)
        if np.isclose(result["cost_per_1000"], minimum_oof_cost, atol=1e-12)
    )
    chosen_threshold = float(thresholds[best_threshold_index])
    threshold_ties = sum(
        np.isclose(result["cost_per_1000"], minimum_oof_cost, atol=1e-12)
        for result in oof_threshold_results
    )

    final_pipeline = chosen_template
    final_pipeline.fit(X_train, y_train)
    first_step = final_pipeline.steps[0][1]
    assert isinstance(first_step, FunctionTransformer)
    assert first_step.func is build_features
    assert first_step.kw_args == {"freq_counts": freq_counts}
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    model_size_bytes = MODEL_PATH.stat().st_size
    model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    assert model_size_bytes < 25_000_000, (
        f"Cancellation pipeline exceeds 25 MB: {model_size_bytes} bytes."
    )

    final_probabilities = final_pipeline.predict_proba(X_test)[:, 1]
    assert np.isfinite(final_probabilities).all()
    test_at_selected_threshold = _threshold_metrics(
        y_test, final_probabilities, chosen_threshold
    )
    test_at_half_threshold = _threshold_metrics(y_test, final_probabilities, 0.5)
    test_pr_auc = float(average_precision_score(y_test, final_probabilities))
    test_roc_auc = float(roc_auc_score(y_test, final_probabilities))

    logistic_pipeline = approaches["Logistic regression"]
    weighted_logistic_pipeline = approaches["Class-weighted logistic regression"]
    logistic_pipeline.fit(X_train, y_train)
    weighted_logistic_pipeline.fit(X_train, y_train)
    logistic_probabilities = logistic_pipeline.predict_proba(X_test)[:, 1]
    weighted_logistic_probabilities = weighted_logistic_pipeline.predict_proba(
        X_test
    )[:, 1]
    logistic_predictions = (logistic_probabilities >= 0.5).astype("int8")
    weighted_logistic_predictions = (
        weighted_logistic_probabilities >= 0.5
    ).astype("int8")
    logistic_matrix, logistic_manual, logistic_library = _confusion_and_metrics(
        y_test, logistic_predictions
    )
    weighted_matrix, weighted_manual, weighted_library = _confusion_and_metrics(
        y_test, weighted_logistic_predictions
    )

    logistic_order_rows: list[list[object]] = []
    for row_index in range(min(5, len(test))):
        logistic_order_rows.append(
            [
                test.iloc[row_index].get("order_id", row_index),
                int(y_test.iloc[row_index]),
                int(logistic_predictions[row_index]),
                f"{logistic_probabilities[row_index]:.6f}",
            ]
        )
    assert len(logistic_order_rows) == 5

    tree_preprocessor = _make_preprocessor(drop_first=False)
    train_features = build_features(X_train, freq_counts)
    test_features = build_features(X_test, freq_counts)
    tree_X_train = tree_preprocessor.fit_transform(train_features, y_train)
    tree_X_test = tree_preprocessor.transform(test_features)
    tree_feature_names = tree_preprocessor.get_feature_names_out()
    unpruned_tree = DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE,
    )
    unpruned_tree.fit(tree_X_train, y_train)
    unpruned_train_ap = float(
        average_precision_score(y_train, unpruned_tree.predict_proba(tree_X_train)[:, 1])
    )
    unpruned_test_ap = float(
        average_precision_score(y_test, unpruned_tree.predict_proba(tree_X_test)[:, 1])
    )
    class_proportions = y_train.value_counts(normalize=True).reindex(
        [0, 1], fill_value=0.0
    )
    manual_root_gini = float(1.0 - np.square(class_proportions.to_numpy()).sum())
    library_root_gini = float(unpruned_tree.tree_.impurity[0])
    assert abs(manual_root_gini - library_root_gini) < 1e-9

    pruned_tree = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_leaf=30,
        random_state=RANDOM_STATE,
    )
    pruned_tree.fit(tree_X_train, y_train)
    pruned_train_ap = float(
        average_precision_score(y_train, pruned_tree.predict_proba(tree_X_train)[:, 1])
    )
    pruned_test_ap = float(
        average_precision_score(y_test, pruned_tree.predict_proba(tree_X_test)[:, 1])
    )
    unpruned_gap = unpruned_train_ap - unpruned_test_ap
    pruned_gap = pruned_train_ap - pruned_test_ap
    tree_rules = export_text(
        pruned_tree,
        feature_names=[str(name) for name in tree_feature_names],
        max_depth=4,
    )

    if chosen_name == "XGBoost (scale_pos_weight)":
        shap_pipeline = final_pipeline
        shap_model_source = "the selected XGBoost pipeline"
    else:
        shap_pipeline = _make_pipeline(
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=4,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=negative_positive_ratio,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=4,
            ),
            freq_counts,
            drop_first=False,
        )
        shap_pipeline.fit(X_train, y_train)
        shap_model_source = (
            "an XGBoost model fitted on the training set for SHAP explanation "
            "because the CV-selected model was not XGBoost"
        )
    shap_feature_transformer = shap_pipeline.named_steps["features"]
    shap_preprocessor = shap_pipeline.named_steps["preprocess"]
    shap_model = shap_pipeline.named_steps["model"]
    shap_X_test_built = shap_feature_transformer.transform(X_test)
    shap_X_test_transformed = shap_preprocessor.transform(shap_X_test_built)
    shap_explainer = shap.TreeExplainer(shap_model)
    shap_explanation = shap_explainer(shap_X_test_transformed)
    shap_values, shap_base_values = _extract_binary_shap(
        shap_explanation, len(X_test)
    )
    shap_feature_names = shap_preprocessor.get_feature_names_out()
    global_shap_importance = np.mean(np.abs(shap_values), axis=0)
    global_shap_order = np.argsort(global_shap_importance)[::-1][:5]
    shap_global_rows = [
        [
            str(shap_feature_names[index]),
            f"{global_shap_importance[index]:.6f}",
        ]
        for index in global_shap_order
    ]
    shap_probabilities = shap_model.predict_proba(shap_X_test_transformed)[:, 1]
    shap_raw_margins = shap_model.predict(
        shap_X_test_transformed, output_margin=True
    )
    risk_order = np.argsort(shap_probabilities)
    selected_shap_rows = [
        int(risk_order[-1]),
        int(risk_order[len(risk_order) // 2]),
        int(risk_order[0]),
    ]
    shap_case_rows: list[list[object]] = []
    shap_sentences: list[str] = []
    shap_case_names = ["Highest predicted risk", "Near-median predicted risk", "Lowest predicted risk"]
    assert len(set(selected_shap_rows)) == 3
    for case_name, row_index in zip(shap_case_names, selected_shap_rows):
        additive_output = float(shap_base_values[row_index] + shap_values[row_index].sum())
        raw_margin = float(shap_raw_margins[row_index])
        assert abs(additive_output - raw_margin) < 1e-4, (
            f"SHAP additivity failed at test row {row_index}: "
            f"{additive_output} != {raw_margin}."
        )
        top_local = np.argsort(np.abs(shap_values[row_index]))[::-1][:3]
        contributions: list[str] = []
        for feature_index in top_local:
            contributions.append(
                f"{_label_feature(str(shap_feature_names[feature_index]))} "
                f"{shap_values[row_index, feature_index]:+.4f}"
            )
        shap_case_rows.append(
            [
                case_name,
                test.iloc[row_index].get("order_id", row_index),
                f"{shap_probabilities[row_index]:.6f}",
                f"{shap_base_values[row_index]:.6f}",
                f"{raw_margin:.6f}",
                "; ".join(contributions),
            ]
        )
        leading_name = _label_feature(str(shap_feature_names[top_local[0]]))
        leading_sign = (
            "raises"
            if shap_values[row_index, top_local[0]] > 0
            else "lowers"
        )
        shap_sentences.append(
            f"- **{case_name}:** The model estimates "
            f"{shap_probabilities[row_index]:.1%} cancellation risk; the strongest "
            f"model signal is {leading_name}, which {leading_sign} the predicted "
            "cancellation log-odds (these are associations, not causes)."
        )

    threshold_payload = {
        "threshold": chosen_threshold,
        "positive_class": 1,
        "positive_class_meaning": "order cancelled",
        "selection_method": (
            "Minimum business cost on stratified five-fold out-of-fold "
            "training probabilities; sweep 0.05 to 0.95 by 0.01."
        ),
        "false_negative_cost_inr": FALSE_NEGATIVE_COST_INR,
        "false_positive_cost_inr": FALSE_POSITIVE_COST_INR,
        "training_oof_cost_inr_per_1000_orders": float(minimum_oof_cost),
        "selected_approach": chosen_name,
        "training_csv_sha256": data_version,
    }
    THRESHOLD_PATH.write_text(
        json.dumps(threshold_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    loaded_pipeline = joblib.load(MODEL_PATH)
    assert isinstance(loaded_pipeline, (Pipeline, ImbalancedPipeline))
    assert loaded_pipeline.steps[0][0] == "features"
    assert isinstance(loaded_pipeline.steps[0][1], FunctionTransformer)
    assert loaded_pipeline.steps[0][1].func is build_features
    assert loaded_pipeline.steps[0][1].kw_args == {"freq_counts": freq_counts}
    reloaded_probabilities = loaded_pipeline.predict_proba(X_test.head(5))[:, 1]
    assert np.allclose(
        reloaded_probabilities,
        final_probabilities[:5],
        rtol=0.0,
        atol=1e-12,
    )
    assert THRESHOLD_PATH.is_file()
    persisted_threshold = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert persisted_threshold["threshold"] == chosen_threshold

    train_positive = int(train_counts.loc[1])
    train_negative = int(train_counts.loc[0])
    test_positive = int(test_counts.loc[1])
    test_negative = int(test_counts.loc[0])
    cost_sweep_rows = [
        [
            f"{threshold:.2f}",
            f"{result['cost_per_1000']:.3f}",
            result["fn"],
            result["fp"],
        ]
        for threshold, result in zip(thresholds, oof_threshold_results)
    ]
    logistic_matrix_rows = [
        ["Actual 0", int(logistic_matrix[0, 0]), int(logistic_matrix[0, 1])],
        ["Actual 1", int(logistic_matrix[1, 0]), int(logistic_matrix[1, 1])],
    ]
    weighted_matrix_rows = [
        ["Actual 0", int(weighted_matrix[0, 0]), int(weighted_matrix[0, 1])],
        ["Actual 1", int(weighted_matrix[1, 0]), int(weighted_matrix[1, 1])],
    ]
    if near_tie:
        tie_summary = (
            f"The top two mean PR-AUC scores differ by {pr_auc_gap:.6f}, less than "
            f"the selected approach's fold standard deviation "
            f"({chosen_cv['pr_auc_std']:.6f}); this is a near-tie. The selected "
            "approach is still the one with the highest mean PR-AUC."
        )
    else:
        tie_summary = (
            f"The top two mean PR-AUC scores differ by {pr_auc_gap:.6f}, at least "
            "one selected-model fold standard deviation; the highest mean PR-AUC "
            "approach was selected."
        )
    comparison_test_predictions = (
        f"Final test PR-AUC: **{test_pr_auc:.6f}**; ROC-AUC: **{test_roc_auc:.6f}**."
    )
    report = f"""# Part B Stage 2 — Cancellation-risk prediction

## Framing and class imbalance

The target is `cancelled`; positive class **1 means the order is cancelled**. False negatives cost INR {FALSE_NEGATIVE_COST_INR:.0f} and false positives cost INR {FALSE_POSITIVE_COST_INR:.0f}. The Part A training split has {train_negative:,} completed and {train_positive:,} cancelled orders (positive rate {positive_rate:.4%}); the test split has {test_negative:,} completed and {test_positive:,} cancelled orders (positive rate {test_positive / len(test):.4%}).

The never-cancelled dummy classifier has test accuracy **{dummy_accuracy:.6f}**. The no-skill precision-recall AUC is the training positive rate, **{no_skill_pr_auc:.6f}**.

Accuracy is a poor headline metric because a classifier can appear highly accurate by predicting the majority non-cancelled class while missing most cancellations. ROC-AUC considers ranking across both classes and can look deceptively favorable under this class imbalance; precision-recall AUC focuses on positive-class retrieval and its baseline reflects cancellation prevalence.

## Leakage audit

As a deliberate leakage demonstration, a logistic regression using only `refund_issued` and `delivery_time_min` achieved test ROC-AUC **{leakage_test_roc_auc:.6f}**. Both fields are unavailable when an order-time cancellation risk is scored: refund issuance follows an outcome, and delivery time is realized after fulfillment. They are explicitly removed from final-model inputs; all final models use the Stage 1 leak-free `build_features` feature set.

{_markdown_table(["orders.csv field", "Decision", "Availability reason"], [
    ["order_id", "Excluded", "Identifier; not a serving feature."],
    ["customer_id", "Excluded", "Identifier; avoids memorizing customer identity."],
    ["restaurant_id", "Transformed", "Raw identifier is replaced by training frequency and joined restaurant attributes."],
    ["order_ts", "Transformed", "Use hour, peak, and cyclical time features."],
    ["city", "Kept", "Known at order time."],
    ["items", "Kept", "Known from the basket at order time."],
    ["order_value_inr", "Kept", "Known from the basket at order time."],
    ["distance_km", "Kept", "Known from the restaurant/customer locations; missing values are imputed in the pipeline."],
    ["prep_time_min", "Excluded", "Per-order realized preparation duration is not known at order time; use static restaurant_avg_prep_min instead."],
    ["rider_load", "Kept with serving assumption", "Assumed available as a live dispatch snapshot when the risk score is served; if unavailable before rider assignment, remove and retrain."],
    ["weather", "Kept", "Current weather category, imputed within the pipeline."],
    ["payment_mode", "Kept", "Selected payment mode is assumed known at checkout."],
    ["promo_used", "Kept", "Known when the order is placed."],
    ["delivery_time_min", "Excluded", "ETA/fulfillment outcome; unavailable at order time and directly leaks future information."],
    ["refund_issued", "Excluded", "Post-outcome field; used only in the isolated leakage demonstration."],
    ["cancelled", "Target only", "Never included in model features."],
    ["is_value_outlier", "Excluded", "Part A audit flag; not an order-time serving feature."],
])}

The final model inputs omit both leakage-demonstration columns before fitting. The train CSV SHA-256 is `{data_version}`.

## Five-approach stratified cross-validation

All five approaches use the identical stratified five-fold splits (`shuffle=True`, `random_state=42`) on `data/train.csv`. Precision, recall, and F1 use the default 0.5 probability threshold; PR-AUC is average precision. The class-weighted logistic model uses `class_weight="balanced"`; the random forest also uses class weights. XGBoost uses `scale_pos_weight={negative_positive_ratio:.6f}` from the training-label negative-to-positive ratio.

SMOTE is placed after feature construction and preprocessing in an `imblearn.pipeline.Pipeline`; each CV fit resamples only its training fold. Validation folds and the test set are passed only through transform/predict and are never resampled.

{_markdown_table(["Approach", "Precision", "Recall", "F1", "Mean PR-AUC", "ROC-AUC", "PR-AUC fold SD"], cv_rows)}

Selected by mean cross-validated PR-AUC: **{chosen_name}** (mean **{chosen_cv["pr_auc"]:.6f}**, fold SD **{chosen_cv["pr_auc_std"]:.6f}**). The runner-up was **{second_name}** (mean **{second_cv["pr_auc"]:.6f}**). {tie_summary}

The chosen pipeline's held-out test ranking metrics are shown for reporting only after model selection. {comparison_test_predictions}

## Logistic-regression checks at threshold 0.5

The confusion matrix rows are actual class and columns are predicted class (0, 1). Manual precision, recall, and F1 were calculated directly from TN/FP/FN/TP and asserted equal to scikit-learn's metrics.

Unweighted logistic regression confusion matrix:

{_markdown_table(["Actual / predicted", "Predicted 0", "Predicted 1"], logistic_matrix_rows)}

Manual/library metrics: precision **{logistic_manual["precision"]:.6f}** / **{logistic_library["precision"]:.6f}**, recall **{logistic_manual["recall"]:.6f}** / **{logistic_library["recall"]:.6f}**, F1 **{logistic_manual["f1"]:.6f}** / **{logistic_library["f1"]:.6f}**. Hand-calculation assertions passed.

Class-weighted logistic regression confusion matrix:

{_markdown_table(["Actual / predicted", "Predicted 0", "Predicted 1"], weighted_matrix_rows)}

Manual/library metrics: precision **{weighted_manual["precision"]:.6f}** / **{weighted_library["precision"]:.6f}**, recall **{weighted_manual["recall"]:.6f}** / **{weighted_library["recall"]:.6f}**, F1 **{weighted_manual["f1"]:.6f}** / **{weighted_library["f1"]:.6f}**. Hand-calculation assertions passed.

Five test orders show why a hard class decision loses probability information:

{_markdown_table(["Order ID", "Actual", "Predicted class at 0.5", "Cancellation probability"], logistic_order_rows)}

## Interpretable decision trees and pruning

Unpruned Gini tree PR-AUC was **{unpruned_train_ap:.6f}** on training and **{unpruned_test_ap:.6f}** on test (train-minus-test gap **{unpruned_gap:.6f}**). The depth-4, minimum-leaf-30 pruned tree achieved **{pruned_train_ap:.6f}** on training and **{pruned_test_ap:.6f}** on test (gap **{pruned_gap:.6f}**); the gap changed by **{pruned_gap - unpruned_gap:+.6f}**.

Manual root Gini: `1 - sum(class_proportion²)` = **{manual_root_gini:.12f}**; library root impurity = **{library_root_gini:.12f}**. The absolute-difference assertion (<1e-9) passed.

Pruned tree rules (maximum printed depth 4):

```text
{tree_rules.rstrip()}
```

## Cost-based threshold selection

Out-of-fold probabilities were generated on training data with the selected approach and the same stratified five-fold splits. Threshold sweep covers 0.05 through 0.95 inclusive in 0.01 steps. Per-1,000 cost is `((120 × FN) + (15 × FP)) / orders × 1,000`. The selected threshold is **{chosen_threshold:.2f}**, the lowest-cost threshold using training OOF predictions only; OOF cost was **INR {minimum_oof_cost:.3f} per 1,000 orders**. There were {threshold_ties} threshold(s) tied at the minimum; when tied, the lowest swept threshold is reported.

Full training OOF cost sweep:

{_markdown_table(["Threshold", "Cost (INR / 1,000)", "False negatives", "False positives"], cost_sweep_rows)}

Test evaluation at the selected threshold and the default 0.5 threshold:

{_markdown_table(["Threshold", "Confusion matrix [[TN, FP], [FN, TP]]", "Cost (INR / 1,000)", "Precision", "Recall"], [
    [
        f"{test_at_selected_threshold['threshold']:.2f}",
        str(test_at_selected_threshold["confusion_matrix"].tolist()),
        f"{test_at_selected_threshold['cost_per_1000']:.3f}",
        f"{test_at_selected_threshold['precision']:.6f}",
        f"{test_at_selected_threshold['recall']:.6f}",
    ],
    [
        "0.50",
        str(test_at_half_threshold["confusion_matrix"].tolist()),
        f"{test_at_half_threshold['cost_per_1000']:.3f}",
        f"{test_at_half_threshold['precision']:.6f}",
        f"{test_at_half_threshold['recall']:.6f}",
    ],
])}

The threshold was fixed before test evaluation; test results did not influence threshold selection.

## SHAP explanations

Tree SHAP used {shap_model_source}. Explanations use the model's raw log-odds margin. Global importance is mean absolute SHAP value over the test rows; the three local contributions for each case are the largest absolute contributions for that order.

{_markdown_table(["Feature", "Mean absolute SHAP value (log-odds)"], shap_global_rows)}

{_markdown_table(["Test order selection", "Order ID", "Predicted cancellation risk", "Base value", "Raw margin", "Top three signed contributions"], shap_case_rows)}

For each displayed case, base value plus all feature SHAP values was asserted equal to the model raw margin within 1e-4.

{chr(10).join(shap_sentences)}

## Saved artifacts and verification

The complete fitted preprocessing/model pipeline is saved as `models/cancel_pipeline.joblib` with the Stage 1 feature transformer as its first step. Its size is **{model_size_bytes:,} bytes ({model_size_bytes / 1_000_000:.3f} MB)** and SHA-256 is `{model_hash}`; the 25 MB assertion passed. Reloading the model and comparing probabilities for five test orders passed at absolute tolerance 1e-12.

The training-only selected threshold and its business-cost metadata are saved to `models/cancel_threshold.json`.

**Never load a joblib model from an untrusted source.**
"""
    _write_report(report)

    print(f"Positive class 1=cancelled; train counts 0/1: {train_negative}/{train_positive}")
    print(f"Test counts 0/1: {test_negative}/{test_positive}; dummy test accuracy={dummy_accuracy:.6f}")
    print(f"No-skill PR-AUC={no_skill_pr_auc:.6f}; leakage-demo test ROC-AUC={leakage_test_roc_auc:.6f}")
    print(f"Selected approach: {chosen_name}, mean CV PR-AUC={chosen_cv['pr_auc']:.6f}")
    print(f"Threshold={chosen_threshold:.2f}; training OOF cost INR/1000={minimum_oof_cost:.3f}")
    print(
        f"Test cost INR/1000: selected={test_at_selected_threshold['cost_per_1000']:.3f}; "
        f"0.50={test_at_half_threshold['cost_per_1000']:.3f}"
    )
    print(
        f"Manual metric and Gini assertions passed; SHAP additivity passed for "
        f"{len(selected_shap_rows)} orders."
    )
    print(
        f"Saved pipeline: {MODEL_PATH.relative_to(PROJECT_ROOT)} "
        f"({model_size_bytes} bytes); threshold: {THRESHOLD_PATH.relative_to(PROJECT_ROOT)}"
    )
    print(f"Report written to {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_stage2()