from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)

DATA_DIR = PROJECT_ROOT / "data"
MODEL_PATH = PROJECT_ROOT / "models" / "eta_pipeline.joblib"
REPORT_PATH = PROJECT_ROOT / "reports" / "partB_eta_model.md"
LOG_PATH = PROJECT_ROOT / "experiments" / "experiment_log.csv"
TARGET = "delivery_time_min"
RANDOM_STATE = 42
CV_SCORING = "neg_root_mean_squared_error"
ALPHA_GRID = np.logspace(-4, 2, 13)
K_VALUES = list(range(3, 32, 2))
LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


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
    estimator: Any, freq_counts: dict[int, int], drop_first: bool
) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", _make_preprocessor(drop_first=drop_first)),
            ("model", estimator),
        ]
    )


def _to_dense(matrix: Any) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def _as_json(params: dict[str, Any]) -> str:
    def convert(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)

    return json.dumps(params, sort_keys=True, default=convert)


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


def _params_without_prefix(params: dict[str, Any]) -> dict[str, Any]:
    return {
        key.removeprefix("model__"): value
        for key, value in params.items()
    }


def _add_log_row(
    rows: list[dict[str, Any]],
    *,
    run_id: str,
    model: str,
    data_version: str,
    params: dict[str, Any],
    cv_rmse_mean: float | None,
    cv_rmse_std: float | None,
    val_rmse: float | None,
    notes: str,
    test_metrics: dict[str, float] | None = None,
) -> None:
    test_metrics = test_metrics or {}
    rows.append(
        {
            "run_id": run_id,
            "model": model,
            "data_version": data_version,
            "params_json": _as_json(params),
            "cv_rmse_mean": cv_rmse_mean,
            "cv_rmse_std": cv_rmse_std,
            "val_rmse": val_rmse,
            "test_rmse": test_metrics.get("test_rmse"),
            "test_mae": test_metrics.get("test_mae"),
            "test_r2": test_metrics.get("test_r2"),
            "notes": notes,
        }
    )


def _coefficient_meaning(
    feature_name: str, preprocessor: ColumnTransformer
) -> str:
    prefix = "categorical__"
    if feature_name.startswith(prefix):
        encoded_name = feature_name[len(prefix) :]
        encoder = preprocessor.named_transformers_["categorical"].named_steps[
            "onehot"
        ]
        for index, feature in enumerate(CATEGORICAL_FEATURES):
            feature_prefix = f"{feature}_"
            if encoded_name.startswith(feature_prefix):
                category = encoded_name[len(feature_prefix) :]
                baseline = encoder.categories_[index][0]
                return (
                    f"Difference for {feature}={category!r} relative to "
                    f"baseline {baseline!r}."
                )
        return "Difference from the dropped one-hot baseline category."
    raw_name = feature_name.removeprefix("numeric__")
    return f"Change per one-standard-deviation increase in {raw_name}."


def _write_report(report: str) -> None:
    REPORT_PATH.write_text(report, encoding="utf-8")


def run_stage1() -> None:
    train_path = DATA_DIR / "train.csv"
    if not train_path.is_file():
        raise FileNotFoundError(
            "Part A data/train.csv is missing; run scripts/partA_clean_and_audit.py first."
        )

    train = pd.read_csv(train_path)
    if TARGET not in train.columns:
        raise ValueError(f"{train_path} does not contain target {TARGET!r}.")
    data_version = hashlib.sha256(train_path.read_bytes()).hexdigest()
    assert len(data_version) == 64

    train_fit, validation = train_test_split(
        train,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )
    train_fit = train_fit.reset_index(drop=True)
    validation = validation.reset_index(drop=True)
    y_fit = train_fit[TARGET].astype(float)
    y_validation = validation[TARGET].astype(float)
    X_fit = train_fit.drop(columns=[TARGET])
    X_validation = validation.drop(columns=[TARGET])

    # Counts use training IDs only and contain no target information.
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    cv_folds = list(
        KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X_fit, y_fit)
    )
    log_rows: list[dict[str, Any]] = []
    model_candidates: list[dict[str, Any]] = []
    cv_result_rows: list[list[object]] = []

    baseline_pipeline = _make_pipeline(
        DummyRegressor(strategy="mean"),
        freq_counts=freq_counts,
        drop_first=False,
    )
    baseline_pipeline.fit(X_fit, y_fit)
    baseline_val_rmse = float(
        root_mean_squared_error(
            y_validation, baseline_pipeline.predict(X_validation)
        )
    )
    _add_log_row(
        log_rows,
        run_id="MEAN_BASELINE",
        model="Mean baseline",
        data_version=data_version,
        params={"strategy": "mean"},
        cv_rmse_mean=None,
        cv_rmse_std=None,
        val_rmse=baseline_val_rmse,
        notes="Predicts the mean of the ETA fitting portion; validation comparator.",
    )
    model_candidates.append(
        {
            "model": "Mean baseline",
            "family": "baseline",
            "params": {"strategy": "mean"},
            "val_rmse": baseline_val_rmse,
            "cv_rmse_mean": None,
            "cv_rmse_std": None,
        }
    )

    linear_pipeline = _make_pipeline(
        LinearRegression(), freq_counts=freq_counts, drop_first=True
    )
    linear_cv = cross_validate(
        linear_pipeline,
        X_fit,
        y_fit,
        cv=cv_folds,
        scoring=CV_SCORING,
        n_jobs=1,
        return_train_score=False,
    )
    linear_cv_scores = -linear_cv["test_score"]
    linear_cv_mean = float(linear_cv_scores.mean())
    linear_cv_std = float(linear_cv_scores.std(ddof=0))
    linear_pipeline.fit(X_fit, y_fit)
    linear_validation_prediction = linear_pipeline.predict(X_validation)
    linear_val_rmse = float(
        root_mean_squared_error(y_validation, linear_validation_prediction)
    )
    _add_log_row(
        log_rows,
        run_id="LINEAR_REGRESSION",
        model="Linear Regression",
        data_version=data_version,
        params={},
        cv_rmse_mean=linear_cv_mean,
        cv_rmse_std=linear_cv_std,
        val_rmse=linear_val_rmse,
        notes="5-fold CV on ETA fit split; validation RMSE on the fixed ETA split.",
    )
    model_candidates.append(
        {
            "model": "Linear Regression",
            "family": "linear",
            "params": {},
            "val_rmse": linear_val_rmse,
            "cv_rmse_mean": linear_cv_mean,
            "cv_rmse_std": linear_cv_std,
        }
    )

    linear_feature_rows: list[list[str]] = []
    linear_preprocessed = linear_pipeline.named_steps["preprocess"].transform(
        linear_pipeline.named_steps["features"].transform(X_fit)
    )
    linear_dense = _to_dense(linear_preprocessed)
    design_with_intercept = np.column_stack(
        [np.ones(len(linear_dense)), linear_dense]
    )
    design_rank = int(np.linalg.matrix_rank(design_with_intercept))
    expected_rank = int(linear_dense.shape[1] + 1)
    assert design_rank == expected_rank, (
        f"Linear design matrix is rank deficient: {design_rank} != {expected_rank}."
    )
    linear_feature_names = (
        linear_pipeline.named_steps["preprocess"].get_feature_names_out()
    )
    coefficients = linear_pipeline.named_steps["model"].coef_
    largest_coefficients = np.argsort(np.abs(coefficients))[::-1][:3]
    for index in largest_coefficients:
        name = str(linear_feature_names[index])
        linear_feature_rows.append(
            [
                name,
                f"{coefficients[index]:.6f}",
                _coefficient_meaning(name, linear_pipeline.named_steps["preprocess"]),
            ]
        )

    knn_search = GridSearchCV(
        estimator=_make_pipeline(
            KNeighborsRegressor(), freq_counts=freq_counts, drop_first=True
        ),
        param_grid={"model__n_neighbors": K_VALUES},
        scoring=CV_SCORING,
        cv=cv_folds,
        refit=False,
        n_jobs=1,
        return_train_score=False,
    )
    knn_search.fit(X_fit, y_fit)
    knn_cv = knn_search.cv_results_
    knn_best_index = int(np.argmin(-knn_cv["mean_test_score"]))
    knn_best_params = _params_without_prefix(knn_cv["params"][knn_best_index])
    knn_best_cv_mean = float(-knn_cv["mean_test_score"][knn_best_index])
    knn_best_cv_std = float(knn_cv["std_test_score"][knn_best_index])
    knn_best_val_rmse = float("nan")
    for index, params_with_prefix in enumerate(knn_cv["params"]):
        params = _params_without_prefix(params_with_prefix)
        pipeline = _make_pipeline(
            KNeighborsRegressor(**params),
            freq_counts=freq_counts,
            drop_first=True,
        )
        pipeline.fit(X_fit, y_fit)
        val_rmse = float(
            root_mean_squared_error(y_validation, pipeline.predict(X_validation))
        )
        cv_rmse = float(-knn_cv["mean_test_score"][index])
        cv_std = float(knn_cv["std_test_score"][index])
        k = int(params["n_neighbors"])
        cv_result_rows.append(
            [k, f"{cv_rmse:.6f}", f"{cv_std:.6f}", f"{val_rmse:.6f}"]
        )
        _add_log_row(
            log_rows,
            run_id=f"KNN_k{k:02d}",
            model="KNN Regressor",
            data_version=data_version,
            params=params,
            cv_rmse_mean=cv_rmse,
            cv_rmse_std=cv_std,
            val_rmse=val_rmse,
            notes="Exhaustive grid search; 5-fold CV and fixed ETA validation split.",
        )
        if index == knn_best_index:
            knn_best_val_rmse = val_rmse
    model_candidates.append(
        {
            "model": "KNN Regressor",
            "family": "knn",
            "params": knn_best_params,
            "val_rmse": knn_best_val_rmse,
            "cv_rmse_mean": knn_best_cv_mean,
            "cv_rmse_std": knn_best_cv_std,
        }
    )

    regularization_rows: list[list[object]] = []
    regularization_best: dict[str, dict[str, Any]] = {}
    regularization_estimators = {
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=20_000, tol=1e-4, random_state=RANDOM_STATE),
        "ElasticNet": ElasticNet(
            l1_ratio=0.5,
            max_iter=20_000,
            tol=1e-4,
            random_state=RANDOM_STATE,
        ),
    }
    for model_name, base_estimator in regularization_estimators.items():
        search = GridSearchCV(
            estimator=_make_pipeline(
                base_estimator, freq_counts=freq_counts, drop_first=True
            ),
            param_grid={"model__alpha": ALPHA_GRID.tolist()},
            scoring=CV_SCORING,
            cv=cv_folds,
            refit=False,
            n_jobs=1,
            return_train_score=False,
        )
        search.fit(X_fit, y_fit)
        results = search.cv_results_
        best_index = int(np.argmin(-results["mean_test_score"]))
        best_val_rmse = float("inf")
        best_pipeline: Pipeline | None = None
        best_params: dict[str, Any] = {}
        best_cv_mean = float(-results["mean_test_score"][best_index])
        best_cv_std = float(results["std_test_score"][best_index])
        for index, params_with_prefix in enumerate(results["params"]):
            params = _params_without_prefix(params_with_prefix)
            estimator = base_estimator.__class__(**base_estimator.get_params())
            estimator.set_params(**params)
            pipeline = _make_pipeline(
                estimator, freq_counts=freq_counts, drop_first=True
            )
            pipeline.fit(X_fit, y_fit)
            val_rmse = float(
                root_mean_squared_error(
                    y_validation, pipeline.predict(X_validation)
                )
            )
            cv_rmse = float(-results["mean_test_score"][index])
            cv_std = float(results["std_test_score"][index])
            alpha = float(params["alpha"])
            regularization_rows.append(
                [
                    model_name,
                    f"{alpha:.6g}",
                    f"{cv_rmse:.6f}",
                    f"{cv_std:.6f}",
                    f"{val_rmse:.6f}",
                ]
            )
            _add_log_row(
                log_rows,
                run_id=f"{model_name.upper()}_alpha_{alpha:.6g}",
                model=model_name,
                data_version=data_version,
                params=params,
                cv_rmse_mean=cv_rmse,
                cv_rmse_std=cv_std,
                val_rmse=val_rmse,
                notes="Log-spaced alpha grid; 5-fold CV and fixed ETA validation split.",
            )
            if index == best_index:
                best_val_rmse = val_rmse
                best_pipeline = pipeline
                best_params = params
        if best_pipeline is None:
            raise RuntimeError(f"No fitted validation model was produced for {model_name}.")
        regularization_best[model_name] = {
            "params": best_params,
            "val_rmse": best_val_rmse,
            "cv_rmse_mean": best_cv_mean,
            "cv_rmse_std": best_cv_std,
            "pipeline": best_pipeline,
        }
        model_candidates.append(
            {
                "model": model_name,
                "family": "regularized",
                "params": best_params,
                "val_rmse": best_val_rmse,
                "cv_rmse_mean": best_cv_mean,
                "cv_rmse_std": best_cv_std,
            }
        )

    lasso_pipeline = regularization_best["Lasso"]["pipeline"]
    lasso_coefficients = lasso_pipeline.named_steps["model"].coef_
    lasso_feature_names = lasso_pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out()
    lasso_zero_indices = np.flatnonzero(lasso_coefficients == 0.0)
    lasso_zeroed_features = [str(lasso_feature_names[index]) for index in lasso_zero_indices]

    rf_distributions = {
        "model__n_estimators": [40, 60, 80, 100],
        "model__max_depth": [4, 6, 8, 10],
        "model__min_samples_leaf": [2, 4, 8, 12],
        "model__max_features": ["sqrt", 0.7, 1.0],
    }
    rf_search = RandomizedSearchCV(
        estimator=_make_pipeline(
            RandomForestRegressor(
                random_state=RANDOM_STATE,
                bootstrap=True,
                n_jobs=1,
            ),
            freq_counts=freq_counts,
            drop_first=False,
        ),
        param_distributions=rf_distributions,
        n_iter=20,
        scoring=CV_SCORING,
        cv=cv_folds,
        refit=False,
        random_state=RANDOM_STATE,
        n_jobs=1,
        return_train_score=False,
    )
    rf_search.fit(X_fit, y_fit)
    rf_cv = rf_search.cv_results_
    if len(rf_cv["params"]) < 20:
        raise AssertionError("Randomized forest search sampled fewer than 20 configs.")
    rf_best_index = int(np.argmin(-rf_cv["mean_test_score"]))
    rf_best_params = _params_without_prefix(rf_cv["params"][rf_best_index])
    rf_best_cv_mean = float(-rf_cv["mean_test_score"][rf_best_index])
    rf_best_cv_std = float(rf_cv["std_test_score"][rf_best_index])
    rf_best_val_rmse = float("inf")
    rf_best_validation_pipeline: Pipeline | None = None
    rf_search_rows: list[list[object]] = []

    for index, params_with_prefix in enumerate(rf_cv["params"]):
        params = _params_without_prefix(params_with_prefix)
        pipeline = _make_pipeline(
            RandomForestRegressor(
                **params,
                random_state=RANDOM_STATE,
                bootstrap=True,
                n_jobs=1,
            ),
            freq_counts=freq_counts,
            drop_first=False,
        )
        pipeline.fit(X_fit, y_fit)
        val_rmse = float(
            root_mean_squared_error(y_validation, pipeline.predict(X_validation))
        )
        cv_rmse = float(-rf_cv["mean_test_score"][index])
        cv_std = float(rf_cv["std_test_score"][index])
        run_id = f"RF_RANDOM_{index + 1:02d}"
        rf_search_rows.append(
            [
                run_id,
                _as_json(params),
                f"{cv_rmse:.6f}",
                f"{cv_std:.6f}",
                f"{val_rmse:.6f}",
            ]
        )
        _add_log_row(
            log_rows,
            run_id=run_id,
            model="Random Forest",
            data_version=data_version,
            params=params,
            cv_rmse_mean=cv_rmse,
            cv_rmse_std=cv_std,
            val_rmse=val_rmse,
            notes="RandomizedSearchCV; 20 sampled configs; 5-fold CV.",
        )
        if index == rf_best_index:
            rf_best_val_rmse = val_rmse
            rf_best_validation_pipeline = pipeline

    if rf_best_validation_pipeline is None:
        raise RuntimeError("Randomized search did not produce its best RF validation fit.")
    rf_oob_pipeline = _make_pipeline(
        RandomForestRegressor(
            **rf_best_params,
            random_state=RANDOM_STATE,
            bootstrap=True,
            oob_score=True,
            n_jobs=1,
        ),
        freq_counts=freq_counts,
        drop_first=False,
    )
    rf_oob_pipeline.fit(X_fit, y_fit)
    rf_oob_r2 = float(rf_oob_pipeline.named_steps["model"].oob_score_)
    rf_validation_prediction = rf_oob_pipeline.predict(X_validation)
    rf_validation_r2 = float(r2_score(y_validation, rf_validation_prediction))
    rf_best_val_rmse = float(
        root_mean_squared_error(y_validation, rf_validation_prediction)
    )
    _add_log_row(
        log_rows,
        run_id="RF_OOB_VALIDATION",
        model="Random Forest",
        data_version=data_version,
        params=rf_best_params,
        cv_rmse_mean=rf_best_cv_mean,
        cv_rmse_std=rf_best_cv_std,
        val_rmse=rf_best_val_rmse,
        notes="Best randomized-search config refit on ETA fit split with OOB scoring.",
    )
    model_candidates.append(
        {
            "model": "Random Forest",
            "family": "random_forest",
            "params": rf_best_params,
            "val_rmse": rf_best_val_rmse,
            "cv_rmse_mean": rf_best_cv_mean,
            "cv_rmse_std": rf_best_cv_std,
        }
    )

    rf_feature_transformer = rf_oob_pipeline.named_steps["features"]
    rf_preprocessor = rf_oob_pipeline.named_steps["preprocess"]
    rf_X_validation_built = rf_feature_transformer.transform(X_validation)
    rf_X_validation_transformed = rf_preprocessor.transform(rf_X_validation_built)
    rf_feature_names = rf_preprocessor.get_feature_names_out()
    rf_estimator = rf_oob_pipeline.named_steps["model"]
    impurity_order = np.argsort(rf_estimator.feature_importances_)[::-1][:5]
    impurity_rows = [
        [
            str(rf_feature_names[index]),
            f"{rf_estimator.feature_importances_[index]:.6f}",
        ]
        for index in impurity_order
    ]
    permutation = permutation_importance(
        rf_estimator,
        rf_X_validation_transformed,
        y_validation,
        scoring=CV_SCORING,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    permutation_order = np.argsort(permutation.importances_mean)[::-1][:5]
    permutation_rows = [
        [
            str(rf_feature_names[index]),
            f"{permutation.importances_mean[index]:.6f}",
            f"{permutation.importances_std[index]:.6f}",
        ]
        for index in permutation_order
    ]

    feature_transformer = FunctionTransformer(
        build_features,
        kw_args={"freq_counts": freq_counts},
        validate=False,
    )
    xgb_preprocessor = _make_preprocessor(drop_first=False)
    X_fit_built = feature_transformer.fit_transform(X_fit, y_fit)
    X_validation_built = feature_transformer.transform(X_validation)
    X_fit_transformed = xgb_preprocessor.fit_transform(X_fit_built, y_fit)
    X_validation_transformed = xgb_preprocessor.transform(X_validation_built)
    xgb_es_params = {
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "early_stopping_rounds": 50,
        "random_state": RANDOM_STATE,
        "n_jobs": 4,
    }
    xgb_early = XGBRegressor(**xgb_es_params)
    xgb_early.fit(
        X_fit_transformed,
        y_fit,
        eval_set=[(X_validation_transformed, y_validation)],
        verbose=False,
    )
    xgb_best_iteration = int(xgb_early.best_iteration)
    xgb_validation_prediction = xgb_early.predict(X_validation_transformed)
    xgb_validation_rmse = float(
        root_mean_squared_error(y_validation, xgb_validation_prediction)
    )
    xgb_candidate_params = {
        key: value
        for key, value in xgb_es_params.items()
        if key != "early_stopping_rounds"
    }
    xgb_candidate_params["n_estimators"] = xgb_best_iteration + 1
    _add_log_row(
        log_rows,
        run_id="XGBOOST_EARLY_STOPPING",
        model="XGBoost Regressor",
        data_version=data_version,
        params={**xgb_es_params},
        cv_rmse_mean=None,
        cv_rmse_std=None,
        val_rmse=xgb_validation_rmse,
        notes=(
            "Validation-split early stopping only; no early stopping was used "
            "inside cross-validation."
        ),
    )
    model_candidates.append(
        {
            "model": "XGBoost Regressor",
            "family": "xgboost",
            "params": xgb_candidate_params,
            "val_rmse": xgb_validation_rmse,
            "cv_rmse_mean": None,
            "cv_rmse_std": None,
            "best_iteration": xgb_best_iteration,
        }
    )

    chosen = min(model_candidates, key=lambda candidate: candidate["val_rmse"])
    chosen_model = str(chosen["model"])
    chosen_params = dict(chosen["params"])
    chosen_drop_first = chosen["family"] in {"linear", "knn", "regularized"}

    if chosen["family"] == "baseline":
        final_estimator = DummyRegressor(strategy="mean")
    elif chosen["family"] == "linear":
        final_estimator = LinearRegression()
    elif chosen["family"] == "knn":
        final_estimator = KNeighborsRegressor(**chosen_params)
    elif chosen["family"] == "regularized":
        estimator_by_name = {
            "Ridge": Ridge,
            "Lasso": Lasso,
            "ElasticNet": ElasticNet,
        }
        if chosen_model == "Lasso":
            final_estimator = Lasso(
                **chosen_params,
                max_iter=20_000,
                tol=1e-4,
                random_state=RANDOM_STATE,
            )
        elif chosen_model == "ElasticNet":
            final_estimator = ElasticNet(
                **chosen_params,
                l1_ratio=0.5,
                max_iter=20_000,
                tol=1e-4,
                random_state=RANDOM_STATE,
            )
        else:
            final_estimator = estimator_by_name[chosen_model](**chosen_params)
    elif chosen["family"] == "random_forest":
        final_estimator = RandomForestRegressor(
            **chosen_params,
            random_state=RANDOM_STATE,
            bootstrap=True,
            n_jobs=1,
        )
    elif chosen["family"] == "xgboost":
        final_estimator = XGBRegressor(**chosen_params)
    else:
        raise ValueError(f"Unknown final model family: {chosen['family']}")

    final_pipeline = _make_pipeline(
        final_estimator, freq_counts=freq_counts, drop_first=chosen_drop_first
    )
    assert isinstance(final_pipeline.steps[0][1], FunctionTransformer)
    assert final_pipeline.steps[0][1].func is build_features
    assert final_pipeline.steps[0][1].kw_args == {"freq_counts": freq_counts}
    y_train_full = train[TARGET].astype(float)
    X_train_full = train.drop(columns=[TARGET])
    final_pipeline.fit(X_train_full, y_train_full)
    joblib.dump(final_pipeline, MODEL_PATH, compress=3)
    model_size_bytes = MODEL_PATH.stat().st_size
    model_hash = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
    assert model_size_bytes < 25_000_000, (
        f"ETA pipeline exceeds 25 MB: {model_size_bytes} bytes."
    )

    # Test data is first loaded after model selection and final refit.
    test = pd.read_csv(DATA_DIR / "test.csv")
    y_test = test[TARGET].astype(float)
    X_test = test.drop(columns=[TARGET])
    test_prediction = final_pipeline.predict(X_test)
    test_rmse = float(root_mean_squared_error(y_test, test_prediction))
    test_mae = float(mean_absolute_error(y_test, test_prediction))
    test_r2 = float(r2_score(y_test, test_prediction))
    assert np.isfinite(test_prediction).all()

    baseline_prediction = np.full(len(y_test), float(y_train_full.mean()))
    baseline_test_rmse = float(root_mean_squared_error(y_test, baseline_prediction))
    rf_test_r2 = float(r2_score(y_test, rf_oob_pipeline.predict(X_test)))
    rmse_reduction_percent = (
        1.0 - test_rmse / baseline_test_rmse
    ) * 100.0
    meets_rmse_target = rmse_reduction_percent >= 30.0

    residuals = y_test.to_numpy() - test_prediction
    residual_mean = float(residuals.mean())
    residual_std = float(residuals.std(ddof=1))
    test_segments = test.copy()
    test_segments["residual"] = residuals
    test_segments["squared_error"] = residuals**2

    city_rmse_rows: list[list[object]] = []
    city_rmse_values: dict[str, float] = {}
    for city, group in test_segments.groupby("city", sort=True):
        city_rmse = float(np.sqrt(group["squared_error"].mean()))
        city_rmse_values[str(city)] = city_rmse
        city_rmse_rows.append([city, len(group), f"{city_rmse:.6f}"])

    distance_labels = ["Short (<=2 km)", "Medium (>2-5 km)", "Long (>5 km)"]
    distance_band = pd.cut(
        test_segments["distance_km"],
        bins=[-np.inf, 2.0, 5.0, np.inf],
        labels=distance_labels,
        include_lowest=True,
    )
    distance_rmse_rows: list[list[object]] = []
    distance_rmse_values: dict[str, float] = {}
    distance_residual_stds: dict[str, float] = {}
    for label in distance_labels:
        mask = distance_band.eq(label)
        group_residuals = test_segments.loc[mask, "residual"].to_numpy()
        group_rmse = float(np.sqrt(np.mean(group_residuals**2)))
        group_residual_std = float(group_residuals.std(ddof=1))
        distance_rmse_values[label] = group_rmse
        distance_residual_stds[label] = group_residual_std
        distance_rmse_rows.append(
            [
                label,
                len(group_residuals),
                f"{group_rmse:.6f}",
                f"{group_residual_std:.6f}",
            ]
        )

    missing_distance_mask = test_segments["distance_km"].isna()
    missing_distance_residuals = test_segments.loc[
        missing_distance_mask, "residual"
    ].to_numpy()
    missing_distance_rmse = float(
        np.sqrt(np.mean(missing_distance_residuals**2))
    )
    missing_distance_residual_std = float(
        missing_distance_residuals.std(ddof=1)
    )
    distance_rmse_rows.append(
        [
            "Distance missing",
            len(missing_distance_residuals),
            f"{missing_distance_rmse:.6f}",
            f"{missing_distance_residual_std:.6f}",
        ]
    )

    if (
        distance_residual_stds[distance_labels[0]]
        <= distance_residual_stds[distance_labels[1]]
        <= distance_residual_stds[distance_labels[2]]
    ):
        distance_spread_summary = (
            "Residual spread widens monotonically across the three distance bands."
        )
    elif (
        distance_residual_stds[distance_labels[2]]
        > distance_residual_stds[distance_labels[0]]
    ):
        distance_spread_summary = (
            "Residual spread is greater in the long-distance band than the short "
            "band, but does not widen monotonically."
        )
    else:
        distance_spread_summary = (
            "Residual spread does not increase from the short-distance to the "
            "long-distance band."
        )

    loaded_pipeline = joblib.load(MODEL_PATH)
    assert isinstance(loaded_pipeline, Pipeline)
    assert loaded_pipeline.steps[0][0] == "features"
    assert isinstance(loaded_pipeline.steps[0][1], FunctionTransformer)
    assert loaded_pipeline.steps[0][1].func is build_features
    five_predictions = loaded_pipeline.predict(X_test.head(5))
    assert len(five_predictions) == 5
    assert np.allclose(five_predictions, test_prediction[:5], rtol=0.0, atol=1e-12)
    assert np.isfinite(five_predictions).all()

    chosen_cv_mean = chosen["cv_rmse_mean"]
    chosen_cv_std = chosen["cv_rmse_std"]
    _add_log_row(
        log_rows,
        run_id="FINAL",
        model=chosen_model,
        data_version=data_version,
        params=chosen_params,
        cv_rmse_mean=chosen_cv_mean,
        cv_rmse_std=chosen_cv_std,
        val_rmse=float(chosen["val_rmse"]),
        notes=(
            "Chosen by ETA validation RMSE; refit on all Part A training rows; "
            "test metrics are final reporting only."
        ),
        test_metrics={
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_r2": test_r2,
        },
    )
    experiment_log = pd.DataFrame(log_rows, columns=LOG_COLUMNS)
    experiment_log.to_csv(LOG_PATH, index=False)
    assert len(experiment_log) >= 12
    assert experiment_log["run_id"].eq("FINAL").sum() == 1
    assert experiment_log["data_version"].eq(data_version).all()
    non_final = experiment_log.loc[~experiment_log["run_id"].eq("FINAL")]
    assert non_final[["test_rmse", "test_mae", "test_r2"]].isna().all().all()

    best_city = max(city_rmse_values, key=city_rmse_values.get)
    worst_distance_band = max(distance_rmse_values, key=distance_rmse_values.get)
    typical_error = test_mae
    validation_comparison_rows = [
        [
            candidate["model"],
            f"{candidate['val_rmse']:.6f}",
            (
                ""
                if candidate["cv_rmse_mean"] is None
                else f"{candidate['cv_rmse_mean']:.6f}"
            ),
        ]
        for candidate in model_candidates
    ]
    regularization_best_rows = [
        [
            name,
            f"{result['params']['alpha']:.6g}",
            f"{result['cv_rmse_mean']:.6f}",
            f"{result['cv_rmse_std']:.6f}",
            f"{result['val_rmse']:.6f}",
        ]
        for name, result in regularization_best.items()
    ]
    regularization_rows.sort(key=lambda row: (str(row[0]), float(str(row[1]))))
    lasso_zero_summary = (
        ", ".join(lasso_zeroed_features)
        if lasso_zeroed_features
        else "None; no Lasso coefficient was exactly zero."
    )
    leakage_rows = [
        ["order_id", "Excluded", "Identifier; not a predictive input."],
        ["customer_id", "Excluded", "Identifier; avoids customer memorization."],
        [
            "restaurant_id",
            "Transformed",
            "Raw ID excluded; use training frequency plus joined restaurant attributes.",
        ],
        [
            "order_ts",
            "Transformed",
            "Raw timestamp excluded; use hour, peak flag, and cyclical hour features.",
        ],
        ["city", "Kept", "Known at order time; categorical location signal."],
        ["items", "Kept", "Known from the basket at order time."],
        ["order_value_inr", "Kept", "Known from the basket at order time."],
        ["distance_km", "Kept", "Known from restaurant and customer locations."],
        [
            "prep_time_min",
            "Excluded",
            (
                "Per-order realized preparation duration is not known when the ETA "
                "is shown; use restaurant_avg_prep_min from static restaurant data."
            ),
        ],
        [
            "rider_load",
            "Kept",
            (
                "Assumed available as a live dispatch snapshot when the ETA is "
                "served; if shown before rider assignment, remove it and retrain."
            ),
        ],
        ["weather", "Kept", "Current weather category; imputed inside the pipeline."],
        ["payment_mode", "Kept", "Selected payment mode is assumed known at checkout."],
        ["promo_used", "Kept", "Promotion selection is known at order time."],
        [TARGET, "Excluded", "Prediction target; never included as a feature."],
        ["cancelled", "Excluded", "Future outcome; not available for ETA prediction."],
        ["refund_issued", "Excluded", "Post-outcome field; direct target leakage."],
        [
            "is_value_outlier",
            "Excluded",
            "Part A quality flag; derived from order values and not a serving feature.",
        ],
    ]

    k_cv_rows = [
        [
            row[0],
            row[1],
            row[2],
            row[3],
        ]
        for row in sorted(cv_result_rows, key=lambda row: int(row[0]))
    ]
    report = f"""# Part B Stage 1 — Delivery-time prediction

## Problem framing and protocol

The product goal is to show customers a delivery time they can trust. This is a supervised regression problem with target `delivery_time_min`; RMSE is the primary success metric and is measured in minutes. The reporting baseline predicts the Part A training-set mean for every test order. Success is defined as a final test RMSE at least 30% below that baseline. The baseline and final test metrics were calculated only after the model was selected using the fixed validation split.

The source is the Part A `data/train.csv` / `data/test.csv` split. The ETA validation split is one 80/20 split of `data/train.csv` with `random_state=42`; all CV and validation model choices use its 80% fitting portion and 20% validation portion. The Part A test set is not used for model selection, tuning, feature selection, or early stopping. The random-forest and baseline test figures below are report-only figures explicitly required by the assignment.

Training CSV SHA-256 (`data_version` in every experiment row): `{data_version}`.

## Feature construction and leakage register

`src/features.py:build_features(df, freq_counts)` joins static restaurant data; extracts hour, a 19–21 peak flag, and sine/cosine hour encodings; maps restaurant frequency from `data/train.csv` (unseen IDs map to zero); adds distance × rain interaction; and bins distance as short (<=2 km), medium (>2–5 km), or long (>5 km). Frequency counts use no target and are computed once from the complete Part A training split, as permitted by the assignment. The saved pipeline embeds `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})` as its first step, so serving uses the same transformation and stored counts.

Model features: `{", ".join(NUMERIC_FEATURES + CATEGORICAL_FEATURES)}`. Numeric features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding with unknown values ignored. Linear-family encoders use `drop="first"`; tree-family encoders retain all categories.

{_markdown_table(["orders.csv column", "Decision", "Reason"], leakage_rows)}

`prep_time_min` is excluded because it is a realized per-order duration; the joined `restaurant_avg_prep_min` is used instead. `rider_load` is kept under the explicit serving assumption in the register: it is a live dispatch value available when ETA is generated. The Part E serving schema must provide this value, or the feature must be removed and the model retrained.

The linear-family encoded design matrix, including an intercept, had rank **{design_rank}** for **{expected_rank}** columns. The rank check used the dense form of the fitted training preprocessing matrix and passed.

## Validation results and model selection

All cross-validation uses the same shuffled five-fold `KFold` partitions (`random_state=42`) on the ETA fitting portion. Hyperparameters are selected by CV within a model family; the internal ETA validation RMSE selects among the resulting family candidates. The 20-configuration RandomizedSearchCV is the random-forest search. XGBoost early stopping is applied only to its dedicated ETA validation-split fit; no early-stopping estimator is used inside cross-validation.

Validation comparison (CV-best configuration per family; XGBoost is validation early-stopped):

{_markdown_table(["Model", "Validation RMSE (min)", "CV RMSE mean (min)"], validation_comparison_rows)}

Selected model: **{chosen_model}** with validation RMSE **{float(chosen["val_rmse"]):.6f} minutes**. The test set was not used for this choice.

### KNN: exhaustive 5-fold search

Odd neighbour counts from 3 through 31 were evaluated by exhaustive grid search:

{_markdown_table(["k", "Mean CV RMSE (min)", "Fold SD (min)", "Validation RMSE (min)"], k_cv_rows)}

Chosen KNN configuration: **k={knn_best_params["n_neighbors"]}**, selected by mean CV RMSE.

### Ridge, Lasso, and ElasticNet regularization

Each model used the same 13-value logarithmic alpha grid from 1e-4 to 1e2 and five-fold CV:

{_markdown_table(["Model", "Alpha", "Mean CV RMSE (min)", "Fold SD (min)", "Validation RMSE (min)"], regularization_rows)}

Chosen regularization strengths:

{_markdown_table(["Model", "Chosen alpha", "Mean CV RMSE (min)", "Fold SD (min)", "Validation RMSE (min)"], regularization_best_rows)}

The selected Lasso set **{len(lasso_zeroed_features)}** coefficients exactly to zero: {lasso_zero_summary}. Lasso can make coefficients exactly zero through its L1 penalty; Ridge's L2 penalty shrinks coefficients but generally does not set them exactly to zero.

### Linear regression

Linear Regression five-fold CV RMSE was **{linear_cv_mean:.6f} ± {linear_cv_std:.6f} minutes**; its ETA validation RMSE was **{linear_val_rmse:.6f} minutes**. The three largest absolute coefficients are interpreted on the standardized design scale:

{_markdown_table(["Encoded feature", "Coefficient (minutes)", "Interpretation"], linear_feature_rows)}

For one-hot terms, the coefficient is a difference from the dropped baseline category shown in the interpretation.

### Random Forest: randomized search and OOB check

RandomizedSearchCV sampled **{len(rf_cv["params"])}** configurations with five-fold CV. All sampled tree depths were capped at 10 and the final artifact is compressed to control size. The best configuration's out-of-bag R-squared on the ETA fitting portion was **{rf_oob_r2:.6f}**; its R-squared on the fixed ETA validation portion was **{rf_validation_r2:.6f}**. Its test R-squared (**{rf_test_r2:.6f}**) is report-only and was not used for selection.

{_markdown_table(["Run", "Parameters", "Mean CV RMSE (min)", "Fold SD (min)", "Validation RMSE (min)"], rf_search_rows)}

Impurity-based random-forest importance, top five:

{_markdown_table(["Feature", "Impurity importance"], impurity_rows)}

Permutation importance on the fixed validation split, top five (mean decrease in negative-RMSE score; standard deviation across five permutations):

{_markdown_table(["Feature", "Mean importance", "Permutation SD"], permutation_rows)}

The two rankings can disagree because impurity importance accumulates split gains and can favor features with many possible split points, while permutation importance measures validation-score sensitivity when a feature is shuffled and can be shared among correlated predictors.

### XGBoost early stopping

XGBoost was fitted on the ETA fitting portion with the fixed validation portion as its sole early-stopping set. Early stopping used patience 50 and selected zero-based best iteration **{xgb_best_iteration}** (equivalent to {xgb_best_iteration + 1} trees); validation RMSE was **{xgb_validation_rmse:.6f} minutes**. This configuration was not placed inside a cross-validation search.

## Final held-out test evaluation

The selected pipeline was refit on all Part A training rows and evaluated on the Part A test split only after selection. Baseline test RMSE was **{baseline_test_rmse:.6f} minutes**. The final model achieved RMSE **{test_rmse:.6f} minutes**, MAE **{test_mae:.6f} minutes**, and R-squared **{test_r2:.6f}**; this is a **{rmse_reduction_percent:.2f}%** RMSE reduction versus baseline, so the 30% target was **{"met" if meets_rmse_target else "not met"}**. In business terms, the test MAE means the estimate was typically off by about **{typical_error:.2f} minutes**.

Overall test residuals (actual minus predicted): mean **{residual_mean:.6f} minutes**, standard deviation **{residual_std:.6f} minutes**.

Test RMSE by city:

{_markdown_table(["City", "Orders", "RMSE (minutes)"], city_rmse_rows)}

Distance-band cut points are short (<=2 km), medium (>2 to <=5 km), and long (>5 km). Missing-distance rows are excluded from these bands and reported separately:

{_markdown_table(["Distance segment", "Orders", "RMSE (minutes)", "Residual SD (minutes)"], distance_rmse_rows)}

{distance_spread_summary} Short-, medium-, and long-band residual SDs were **{distance_residual_stds[distance_labels[0]]:.3f}**, **{distance_residual_stds[distance_labels[1]]:.3f}**, and **{distance_residual_stds[distance_labels[2]]:.3f} minutes**, respectively. This pattern supports presenting ETA as an estimate with an uncertainty caveat rather than a guarantee.

The least reliable city segment by RMSE was **{best_city}** ({city_rmse_values[best_city]:.3f} minutes); the least reliable distance band was **{worst_distance_band}** ({distance_rmse_values[worst_distance_band]:.3f} minutes). The model is trained on synthetic historical patterns and may not capture live traffic, restaurant workload changes, or other distribution shifts. The residual spread and missing-distance row show that estimate quality varies by segment, so monitoring and recalibration are needed before operational use.

## Saved artifact and verification

The complete pipeline was saved to `models/eta_pipeline.joblib` with `joblib` compression level 3. Its size is **{model_size_bytes:,} bytes ({model_size_bytes / 1_000_000:.3f} MB)** and SHA-256 is `{model_hash}`. It is below the 25 MB limit. Reloading the artifact succeeded, its first step is the `FunctionTransformer(build_features, kw_args=...)`, and its predictions for five test rows matched the in-memory pipeline (absolute tolerance 1e-12).

**Never load a joblib model file from an untrusted source.**

Experiment tracking contains **{len(experiment_log)}** rows. Test RMSE, MAE, and R-squared are populated only in the single `FINAL` row; baseline and random-forest test reporting figures are kept in this report only.
"""
    _write_report(report)

    print(f"ETA training rows: {len(train)}, fit rows: {len(train_fit)}, validation rows: {len(validation)}")
    print(f"Linear design rank: {design_rank}/{expected_rank}")
    print(f"KNN best k by 5-fold CV: {knn_best_params['n_neighbors']}")
    print(f"Randomized forest configurations: {len(rf_cv['params'])}")
    print(f"Random-forest OOB R2 / validation R2: {rf_oob_r2:.6f} / {rf_validation_r2:.6f}")
    print(f"XGBoost best iteration: {xgb_best_iteration}")
    print(f"Chosen model: {chosen_model}; validation RMSE={float(chosen['val_rmse']):.6f}")
    print(
        "Final test RMSE/MAE/R2: "
        f"{test_rmse:.6f} / {test_mae:.6f} / {test_r2:.6f}"
    )
    print(
        f"Artifact: {MODEL_PATH.relative_to(PROJECT_ROOT)} "
        f"({model_size_bytes} bytes), SHA-256 {model_hash}"
    )
    print(
        f"Experiment log rows: {len(experiment_log)}; "
        f"pandas outputs verified for test rows: {len(five_predictions)}"
    )
    print(f"Report written to {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_stage1()