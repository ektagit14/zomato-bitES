from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
STAGE2_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
STAGE2_THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
CHECKPOINT_PATH = MODEL_DIR / "cancel_mlp.pt"
REPORT_PATH = PROJECT_ROOT / "reports" / "partB_neural_challenger.md"
TARGET = "cancelled"
LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
RANDOM_STATE = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
INITIAL_LEARNING_RATE = 1e-3
FALSE_NEGATIVE_COST_INR = 120.0
FALSE_POSITIVE_COST_INR = 15.0


class CancellationMLP(nn.Module):
    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.input_layer = nn.Linear(input_features, 64)
        self.batch_norm_1 = nn.BatchNorm1d(64)
        self.relu_1 = nn.ReLU()
        self.hidden_layer = nn.Linear(64, 32)
        self.batch_norm_2 = nn.BatchNorm1d(32)
        self.relu_2 = nn.ReLU()
        self.output_layer = nn.Linear(32, 1)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                )
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm1d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.input_layer(inputs)
        hidden = self.relu_1(self.batch_norm_1(hidden))
        hidden = self.hidden_layer(hidden)
        hidden = self.relu_2(self.batch_norm_2(hidden))
        return self.output_layer(hidden)


def _dense_float32(values: Any) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    dense = np.asarray(values, dtype=np.float32)
    if not np.isfinite(dense).all():
        raise ValueError("Stage 2 preprocessing returned non-finite neural inputs.")
    return dense


def _make_loader(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    dataset = TensorDataset(
        torch.from_numpy(features),
        torch.from_numpy(labels.astype(np.float32).reshape(-1, 1)),
    )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def _predict_logits(
    model: CancellationMLP,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
) -> np.ndarray:
    model.eval()
    batches: list[np.ndarray] = []
    with torch.no_grad():
        for features, _ in loader:
            batches.append(model(features).cpu().numpy().reshape(-1))
    return np.concatenate(batches)


def _evaluate_binary(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype("int8")
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    cost_per_1000 = (
        FALSE_NEGATIVE_COST_INR * fn + FALSE_POSITIVE_COST_INR * fp
    ) / len(labels) * 1000.0
    return {
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "cost_per_1000": float(cost_per_1000),
        "confusion_matrix": matrix,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def _markdown_table(
    headers: list[str], rows: list[list[object]]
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


def run_neural_challenger() -> None:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            "Part A data/train.csv and data/test.csv are required; run Part A first."
        )
    if not STAGE2_MODEL_PATH.is_file() or not STAGE2_THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            "Run scripts/partB_cancel.py first to create the Stage 2 pipeline "
            "and threshold."
        )

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = torch.device("cpu")
    assert not torch.cuda.is_available() or device.type == "cpu"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    y_train = train[TARGET].to_numpy(dtype=np.int64)
    y_test = test[TARGET].to_numpy(dtype=np.int64)
    assert set(np.unique(y_train)) == {0, 1}
    assert set(np.unique(y_test)) == {0, 1}
    X_train = train.drop(columns=[TARGET, *LEAKAGE_COLUMNS])
    X_test = test.drop(columns=[TARGET, *LEAKAGE_COLUMNS])

    stage2_pipeline = joblib.load(STAGE2_MODEL_PATH)
    if not {"features", "preprocess", "model"}.issubset(stage2_pipeline.named_steps):
        raise ValueError("Stage 2 cancellation pipeline has an unexpected structure.")
    if stage2_pipeline.named_steps["model"].__class__.__name__ != "LogisticRegression":
        raise ValueError(
            "Stage 2 threshold report currently selects a LogisticRegression model; "
            "the saved pipeline does not match that expected model."
        )
    stage2_transformer = stage2_pipeline.named_steps["features"]
    stage2_preprocessor = stage2_pipeline.named_steps["preprocess"]
    train_built = stage2_transformer.transform(X_train)
    test_built = stage2_transformer.transform(X_test)
    X_train_all = _dense_float32(stage2_preprocessor.transform(train_built))
    X_test_all = _dense_float32(stage2_preprocessor.transform(test_built))
    assert len(X_train_all) == len(y_train)
    assert len(X_test_all) == len(y_test)
    assert X_train_all.shape[1] == X_test_all.shape[1]

    X_model_train, X_validation, y_model_train, y_validation = train_test_split(
        X_train_all,
        y_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )
    assert set(np.unique(y_model_train)) == {0, 1}
    assert set(np.unique(y_validation)) == {0, 1}
    validation_loader = _make_loader(
        X_validation,
        y_validation,
        shuffle=False,
    )
    train_loader_generator = torch.Generator().manual_seed(RANDOM_STATE)
    train_loader = _make_loader(
        X_model_train,
        y_model_train,
        shuffle=True,
        generator=train_loader_generator,
    )

    input_features = int(X_train_all.shape[1])
    model = CancellationMLP(input_features).to(device)
    manual_parameter_count = (
        (input_features * 64 + 64)
        + (2 * 64)
        + (64 * 32 + 32)
        + (2 * 32)
        + (32 * 1 + 1)
    )
    model_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert manual_parameter_count == model_parameter_count, (
        f"Parameter count mismatch: manual={manual_parameter_count}, "
        f"model={model_parameter_count}."
    )

    train_positive_count = int((y_model_train == 1).sum())
    train_negative_count = int((y_model_train == 0).sum())
    positive_weight_value = train_negative_count / train_positive_count
    positive_weight = torch.tensor([positive_weight_value], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=INITIAL_LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    )

    best_validation_pr_auc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    best_validation_logits: np.ndarray | None = None
    history: list[dict[str, Any]] = []
    stopped_early = False

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        examples_seen = 0
        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            batch_count = len(batch_labels)
            total_loss += float(loss.item()) * batch_count
            examples_seen += batch_count

        training_loss = total_loss / examples_seen
        validation_logits = _predict_logits(model, validation_loader)
        validation_probabilities = 1.0 / (
            1.0 + np.exp(-np.clip(validation_logits, -60.0, 60.0))
        )
        validation_pr_auc = float(
            average_precision_score(y_validation, validation_probabilities)
        )
        improved = validation_pr_auc > best_validation_pr_auc
        if improved:
            best_validation_pr_auc = validation_pr_auc
            best_epoch = epoch
            epochs_without_improvement = 0
            best_validation_logits = validation_logits.copy()
            torch.save(model.state_dict(), CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1

        scheduler.step(validation_pr_auc)
        learning_rate = float(optimizer.param_groups[0]["lr"])
        early_stop_now = epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        event = "Best checkpoint" if improved else ""
        if early_stop_now:
            event = "Early stopping"
            stopped_early = True
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_pr_auc": validation_pr_auc,
                "learning_rate": learning_rate,
                "event": event,
            }
        )
        if early_stop_now:
            break

    if best_validation_logits is None or best_epoch == 0:
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    assert CHECKPOINT_PATH.is_file()
    checkpoint_hash = hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest()
    checkpoint_size_bytes = CHECKPOINT_PATH.stat().st_size
    assert checkpoint_size_bytes < 25_000_000, (
        f"Cancellation MLP checkpoint exceeds 25 MB: {checkpoint_size_bytes} bytes."
    )

    fresh_model = CancellationMLP(input_features).to(device)
    best_state = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )
    fresh_model.load_state_dict(best_state)
    reloaded_validation_logits = _predict_logits(fresh_model, validation_loader)
    assert np.allclose(
        reloaded_validation_logits,
        best_validation_logits,
        rtol=0.0,
        atol=1e-6,
    ), "Reloaded neural checkpoint does not reproduce best validation logits."

    test_loader = _make_loader(X_test_all, y_test, shuffle=False)
    test_logits = _predict_logits(fresh_model, test_loader)
    neural_test_probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(test_logits, -60.0, 60.0))
    )

    threshold_data = json.loads(
        STAGE2_THRESHOLD_PATH.read_text(encoding="utf-8")
    )
    stage2_threshold = float(threshold_data["threshold"])
    assert 0.05 <= stage2_threshold <= 0.95
    assert threshold_data["positive_class"] == 1
    assert "out-of-fold" in threshold_data["selection_method"].lower()
    stage2_test_probabilities = stage2_pipeline.predict_proba(X_test)[:, 1]
    assert np.isfinite(stage2_test_probabilities).all()

    neural_metrics = _evaluate_binary(
        y_test,
        neural_test_probabilities,
        stage2_threshold,
    )
    stage2_metrics = _evaluate_binary(
        y_test,
        stage2_test_probabilities,
        stage2_threshold,
    )
    if neural_metrics["cost_per_1000"] < stage2_metrics["cost_per_1000"]:
        recommendation_model = "PyTorch neural network"
        recommendation_reason = (
            "it has the lower observed operating cost at the shared Stage 2 threshold"
        )
        recommendation_tradeoff = (
            f"Its test PR-AUC is {neural_metrics['pr_auc']:.6f} and its recall is "
            f"{neural_metrics['recall']:.6f}, versus "
            f"{stage2_metrics['pr_auc']:.6f} and {stage2_metrics['recall']:.6f} "
            "for logistic regression."
        )
    else:
        recommendation_model = "Stage 2 logistic-regression pipeline"
        recommendation_reason = (
            "it has the lower or tied observed operating cost at the shared threshold, "
            "and is simpler to explain and operate"
        )
        recommendation_tradeoff = (
            f"The MLP's recall is higher ({neural_metrics['recall']:.6f} versus "
            f"{stage2_metrics['recall']:.6f}), but its precision is lower "
            f"({neural_metrics['precision']:.6f} versus "
            f"{stage2_metrics['precision']:.6f}) and its test accuracy and PR-AUC "
            "are also lower."
        )

    epoch_rows = [
        [
            row["epoch"],
            f"{row['training_loss']:.6f}",
            f"{row['validation_pr_auc']:.6f}",
            f"{row['learning_rate']:.8g}",
            row["event"],
        ]
        for row in history
    ]
    comparison_rows = [
        [
            "Stage 2 logistic-regression pipeline",
            f"{stage2_metrics['pr_auc']:.6f}",
            f"{stage2_metrics['recall']:.6f}",
            f"{stage2_metrics['precision']:.6f}",
            f"{stage2_metrics['cost_per_1000']:.3f}",
            f"{stage2_metrics['accuracy']:.6f}",
        ],
        [
            "PyTorch neural network",
            f"{neural_metrics['pr_auc']:.6f}",
            f"{neural_metrics['recall']:.6f}",
            f"{neural_metrics['precision']:.6f}",
            f"{neural_metrics['cost_per_1000']:.3f}",
            f"{neural_metrics['accuracy']:.6f}",
        ],
    ]
    recommendation = (
        f"Recommend the **{recommendation_model}** for serving because "
        f"{recommendation_reason}. At the shared Stage 2 threshold of "
        f"{stage2_threshold:.2f}, its test cost is INR "
        f"{min(stage2_metrics['cost_per_1000'], neural_metrics['cost_per_1000']):.3f} "
        f"per 1,000 orders, compared with INR "
        f"{max(stage2_metrics['cost_per_1000'], neural_metrics['cost_per_1000']):.3f} "
        "for the other model. The MLP's test PR-AUC is "
        f"{neural_metrics['pr_auc']:.6f} versus "
        f"{stage2_metrics['pr_auc']:.6f} for logistic regression. "
        f"{recommendation_tradeoff} The logistic pipeline is easier to interpret "
        "and maintain. Reconsider the neural model only after further training-only "
        "threshold selection and validation, not by retuning against this test set. "
        "These comparisons are on one synthetic held-out test split and require "
        "production monitoring."
    )
    assert len(recommendation.split()) <= 150
    train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    validation_positive_count = int((y_validation == 1).sum())
    validation_negative_count = int((y_validation == 0).sum())
    test_positive_count = int((y_test == 1).sum())
    test_negative_count = int((y_test == 0).sum())
    stop_summary = (
        f"Early stopping triggered at epoch {len(history)} after "
        f"{EARLY_STOPPING_PATIENCE} consecutive validation-PR-AUC non-improvements."
        if stopped_early
        else f"Training reached the {MAX_EPOCHS}-epoch cap without triggering early stopping."
    )

    report = f"""# Part B Stage 3 — Neural network challenger

## Data and preprocessing

The network uses the Part A `data/train.csv` and `data/test.csv` splits. It reloads the fitted feature transformer and preprocessor from `models/cancel_pipeline.joblib`, transforms the leak-free inputs, and converts the resulting dense arrays to `float32`. The Stage 2 preprocessor was fitted on the full Part A training split only; no test rows were used to fit it. Neural training/validation split: **{len(y_model_train):,}/{len(y_validation):,}** rows, stratified, `random_state=42` (validation has {validation_negative_count:,} class-0 and {validation_positive_count:,} class-1 rows). The held-out Part A test set contains {test_negative_count:,} class-0 and {test_positive_count:,} class-1 rows.

The final model inputs exclude `refund_issued` and `delivery_time_min`; target `cancelled=1` is the positive class. The training CSV SHA-256 is `{train_hash}`. Training and validation use CPU tensors; test data is used only for final comparison.

## Architecture and parameter-count assertion

`CancellationMLP` subclasses `torch.nn.Module` and uses:

1. Input → Linear({input_features}, 64) → BatchNorm1d(64) → ReLU.
2. Linear(64, 32) → BatchNorm1d(32) → ReLU.
3. Linear(32, 1) logits output, with no output BatchNorm or activation.

All linear weights use He/Kaiming normal initialization; linear biases are zeroed. Batch-normalization scale and shift initialize to one and zero. The manual parameter formula is:

`({input_features} × 64 + 64) + (2 × 64) + (64 × 32 + 32) + (2 × 32) + (32 × 1 + 1) = {manual_parameter_count:,}`.

The model's `sum(p.numel() for p in model.parameters())` is **{model_parameter_count:,}**. The equality assertion passed.

## Training

Loss is `BCEWithLogitsLoss` with positive-class weight **{positive_weight_value:.6f}** (negative/positive count in the neural training partition). Optimization uses Adam with initial learning rate {INITIAL_LEARNING_RATE:g}; the DataLoader shuffles training mini-batches of {BATCH_SIZE}. The scheduler is `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` on validation PR-AUC. Early stopping monitors validation average precision (PR-AUC), patience {EARLY_STOPPING_PATIENCE}, maximum {MAX_EPOCHS} epochs. Validation predictions are evaluated under `torch.no_grad()`.

{_markdown_table(["Epoch", "Training BCE loss", "Validation PR-AUC", "Learning rate after scheduler", "Event"], epoch_rows)}

{stop_summary} Best validation PR-AUC was **{best_validation_pr_auc:.6f}** at epoch **{best_epoch}**. The learning-rate column is read from `optimizer.param_groups[0]["lr"]` after each scheduler step.

## Stage 2 comparison on the held-out test set

Both models use the Stage 2 threshold **{stage2_threshold:.2f}**, loaded from `models/cancel_threshold.json`; this threshold was selected on Stage 2 training out-of-fold probabilities, not on test data. Cost uses false-negative cost INR {FALSE_NEGATIVE_COST_INR:.0f} and false-positive cost INR {FALSE_POSITIVE_COST_INR:.0f}, scaled to INR per 1,000 orders.

{_markdown_table(["Model", "PR-AUC", "Recall", "Precision", "Cost (INR / 1,000)", "Accuracy"], comparison_rows)}

{recommendation}

## Checkpoint and verification

The best-validation weights were saved to `models/cancel_mlp.pt` using `torch.save(model.state_dict(), ...)`. A fresh model loaded the state dictionary; validation logits matched the stored best-checkpoint logits within 1e-6. Checkpoint size is **{checkpoint_size_bytes:,} bytes** and SHA-256 is `{checkpoint_hash}`.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(
        f"Parameters: formula={manual_parameter_count}, "
        f"model={model_parameter_count}; assertion passed."
    )
    print(
        f"Training split: {len(y_model_train)}; validation split: {len(y_validation)}; "
        f"positive weight={positive_weight_value:.6f}"
    )
    print(
        f"Best validation PR-AUC={best_validation_pr_auc:.6f} at epoch {best_epoch}; "
        f"{stop_summary}"
    )
    print(
        "Test PR-AUC/recall/precision/cost per 1000: "
        f"MLP={neural_metrics['pr_auc']:.6f}/"
        f"{neural_metrics['recall']:.6f}/"
        f"{neural_metrics['precision']:.6f}/"
        f"{neural_metrics['cost_per_1000']:.3f}; "
        f"Stage2={stage2_metrics['pr_auc']:.6f}/"
        f"{stage2_metrics['recall']:.6f}/"
        f"{stage2_metrics['precision']:.6f}/"
        f"{stage2_metrics['cost_per_1000']:.3f}"
    )
    print(
        f"Checkpoint reloaded; validation logits match within 1e-6; "
        f"size={checkpoint_size_bytes} bytes."
    )
    print(f"Report written to {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_neural_challenger()