# Part B Stage 3 — Neural network challenger

## Data and preprocessing

The network uses the Part A `data/train.csv` and `data/test.csv` splits. It reloads the fitted feature transformer and preprocessor from `models/cancel_pipeline.joblib`, transforms the leak-free inputs, and converts the resulting dense arrays to `float32`. The Stage 2 preprocessor was fitted on the full Part A training split only; no test rows were used to fit it. Neural training/validation split: **7,654/1,914** rows, stratified, `random_state=42` (validation has 1,789 class-0 and 125 class-1 rows). The held-out Part A test set contains 2,235 class-0 and 157 class-1 rows.

The final model inputs exclude `refund_issued` and `delivery_time_min`; target `cancelled=1` is the positive class. The training CSV SHA-256 is `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. Training and validation use CPU tensors; test data is used only for final comparison.

## Architecture and parameter-count assertion

`CancellationMLP` subclasses `torch.nn.Module` and uses:

1. Input → Linear(30, 64) → BatchNorm1d(64) → ReLU.
2. Linear(64, 32) → BatchNorm1d(32) → ReLU.
3. Linear(32, 1) logits output, with no output BatchNorm or activation.

All linear weights use He/Kaiming normal initialization; linear biases are zeroed. Batch-normalization scale and shift initialize to one and zero. The manual parameter formula is:

`(30 × 64 + 64) + (2 × 64) + (64 × 32 + 32) + (2 × 32) + (32 × 1 + 1) = 4,289`.

The model's `sum(p.numel() for p in model.parameters())` is **4,289**. The equality assertion passed.

## Training

Loss is `BCEWithLogitsLoss` with positive-class weight **14.277445** (negative/positive count in the neural training partition). Optimization uses Adam with initial learning rate 0.001; the DataLoader shuffles training mini-batches of 256. The scheduler is `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` on validation PR-AUC. Early stopping monitors validation average precision (PR-AUC), patience 8, maximum 60 epochs. Validation predictions are evaluated under `torch.no_grad()`.

| Epoch | Training BCE loss | Validation PR-AUC | Learning rate after scheduler | Event |
| --- | --- | --- | --- | --- |
| 1 | 1.339393 | 0.129154 | 0.001 | Best checkpoint |
| 2 | 1.181821 | 0.191849 | 0.001 | Best checkpoint |
| 3 | 1.114213 | 0.221283 | 0.001 | Best checkpoint |
| 4 | 1.073178 | 0.241999 | 0.001 | Best checkpoint |
| 5 | 1.040949 | 0.247638 | 0.001 | Best checkpoint |
| 6 | 1.019768 | 0.256623 | 0.001 | Best checkpoint |
| 7 | 0.999210 | 0.258374 | 0.001 | Best checkpoint |
| 8 | 0.975315 | 0.256741 | 0.001 |  |
| 9 | 0.963863 | 0.252829 | 0.001 |  |
| 10 | 0.951632 | 0.254940 | 0.0005 |  |
| 11 | 0.940995 | 0.255166 | 0.0005 |  |
| 12 | 0.930203 | 0.253331 | 0.0005 |  |
| 13 | 0.917571 | 0.252805 | 0.00025 |  |
| 14 | 0.915106 | 0.252572 | 0.00025 |  |
| 15 | 0.912010 | 0.252671 | 0.00025 | Early stopping |

Early stopping triggered at epoch 15 after 8 consecutive validation-PR-AUC non-improvements. Best validation PR-AUC was **0.258374** at epoch **7**. The learning-rate column is read from `optimizer.param_groups[0]["lr"]` after each scheduler step.

## Stage 2 comparison on the held-out test set

Both models use the Stage 2 threshold **0.10**, loaded from `models/cancel_threshold.json`; this threshold was selected on Stage 2 training out-of-fold probabilities, not on test data. Cost uses false-negative cost INR 120 and false-positive cost INR 15, scaled to INR per 1,000 orders.

| Model | PR-AUC | Recall | Precision | Cost (INR / 1,000) | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Stage 2 logistic-regression pipeline | 0.329298 | 0.579618 | 0.210162 | 5455.686 | 0.829431 |
| PyTorch neural network | 0.281606 | 0.993631 | 0.068692 | 13313.127 | 0.115385 |

Recommend the **Stage 2 logistic-regression pipeline** for serving because it has the lower or tied observed operating cost at the shared threshold, and is simpler to explain and operate. At the shared Stage 2 threshold of 0.10, its test cost is INR 5455.686 per 1,000 orders, compared with INR 13313.127 for the other model. The MLP's test PR-AUC is 0.281606 versus 0.329298 for logistic regression. The MLP's recall is higher (0.993631 versus 0.579618), but its precision is lower (0.068692 versus 0.210162) and its test accuracy and PR-AUC are also lower. The logistic pipeline is easier to interpret and maintain. Reconsider the neural model only after further training-only threshold selection and validation, not by retuning against this test set. These comparisons are on one synthetic held-out test split and require production monitoring.

## Checkpoint and verification

The best-validation weights were saved to `models/cancel_mlp.pt` using `torch.save(model.state_dict(), ...)`. A fresh model loaded the state dictionary; validation logits matched the stored best-checkpoint logits within 1e-6. Checkpoint size is **23,861 bytes** and SHA-256 is `2efe19dbdbaac7682d93fd81187aca80c13a959e20165f0c85d56a0b265a95a1`.
