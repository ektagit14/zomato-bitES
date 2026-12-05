# Part B Stage 2 — Cancellation-risk prediction

## Framing and class imbalance

The target is `cancelled`; positive class **1 means the order is cancelled**. False negatives cost INR 120 and false positives cost INR 15. The Part A training split has 8,942 completed and 626 cancelled orders (positive rate 6.5426%); the test split has 2,235 completed and 157 cancelled orders (positive rate 6.5635%).

The never-cancelled dummy classifier has test accuracy **0.934365**. The no-skill precision-recall AUC is the training positive rate, **0.065426**.

Accuracy is a poor headline metric because a classifier can appear highly accurate by predicting the majority non-cancelled class while missing most cancellations. ROC-AUC considers ranking across both classes and can look deceptively favorable under this class imbalance; precision-recall AUC focuses on positive-class retrieval and its baseline reflects cancellation prevalence.

## Leakage audit

As a deliberate leakage demonstration, a logistic regression using only `refund_issued` and `delivery_time_min` achieved test ROC-AUC **0.997499**. Both fields are unavailable when an order-time cancellation risk is scored: refund issuance follows an outcome, and delivery time is realized after fulfillment. They are explicitly removed from final-model inputs; all final models use the Stage 1 leak-free `build_features` feature set.

| orders.csv field | Decision | Availability reason |
| --- | --- | --- |
| order_id | Excluded | Identifier; not a serving feature. |
| customer_id | Excluded | Identifier; avoids memorizing customer identity. |
| restaurant_id | Transformed | Raw identifier is replaced by training frequency and joined restaurant attributes. |
| order_ts | Transformed | Use hour, peak, and cyclical time features. |
| city | Kept | Known at order time. |
| items | Kept | Known from the basket at order time. |
| order_value_inr | Kept | Known from the basket at order time. |
| distance_km | Kept | Known from the restaurant/customer locations; missing values are imputed in the pipeline. |
| prep_time_min | Excluded | Per-order realized preparation duration is not known at order time; use static restaurant_avg_prep_min instead. |
| rider_load | Kept with serving assumption | Assumed available as a live dispatch snapshot when the risk score is served; if unavailable before rider assignment, remove and retrain. |
| weather | Kept | Current weather category, imputed within the pipeline. |
| payment_mode | Kept | Selected payment mode is assumed known at checkout. |
| promo_used | Kept | Known when the order is placed. |
| delivery_time_min | Excluded | ETA/fulfillment outcome; unavailable at order time and directly leaks future information. |
| refund_issued | Excluded | Post-outcome field; used only in the isolated leakage demonstration. |
| cancelled | Target only | Never included in model features. |
| is_value_outlier | Excluded | Part A audit flag; not an order-time serving feature. |

The final model inputs omit both leakage-demonstration columns before fitting. The train CSV SHA-256 is `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`.

## Five-approach stratified cross-validation

All five approaches use the identical stratified five-fold splits (`shuffle=True`, `random_state=42`) on `data/train.csv`. Precision, recall, and F1 use the default 0.5 probability threshold; PR-AUC is average precision. The class-weighted logistic model uses `class_weight="balanced"`; the random forest also uses class weights. XGBoost uses `scale_pos_weight=14.284345` from the training-label negative-to-positive ratio.

SMOTE is placed after feature construction and preprocessing in an `imblearn.pipeline.Pipeline`; each CV fit resamples only its training fold. Validation folds and the test set are passed only through transform/predict and are never resampled.

| Approach | Precision | Recall | F1 | Mean PR-AUC | ROC-AUC | PR-AUC fold SD |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.504670 | 0.051098 | 0.092268 | 0.263709 | 0.779884 | 0.033602 |
| Class-weighted logistic regression | 0.153404 | 0.685346 | 0.250617 | 0.252563 | 0.777468 | 0.031175 |
| SMOTE + logistic regression | 0.153284 | 0.683797 | 0.250354 | 0.253084 | 0.774927 | 0.031411 |
| Class-weighted Random Forest | 0.331370 | 0.198159 | 0.247047 | 0.240653 | 0.761974 | 0.029761 |
| XGBoost (scale_pos_weight) | 0.194728 | 0.541625 | 0.286231 | 0.243361 | 0.762960 | 0.026640 |

Selected by mean cross-validated PR-AUC: **Logistic regression** (mean **0.263709**, fold SD **0.033602**). The runner-up was **SMOTE + logistic regression** (mean **0.253084**). The top two mean PR-AUC scores differ by 0.010625, less than the selected approach's fold standard deviation (0.033602); this is a near-tie. The selected approach is still the one with the highest mean PR-AUC.

The chosen pipeline's held-out test ranking metrics are shown for reporting only after model selection. Final test PR-AUC: **0.329298**; ROC-AUC: **0.804275**.

## Logistic-regression checks at threshold 0.5

The confusion matrix rows are actual class and columns are predicted class (0, 1). Manual precision, recall, and F1 were calculated directly from TN/FP/FN/TP and asserted equal to scikit-learn's metrics.

Unweighted logistic regression confusion matrix:

| Actual / predicted | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 2228 | 7 |
| Actual 1 | 144 | 13 |

Manual/library metrics: precision **0.650000** / **0.650000**, recall **0.082803** / **0.082803**, F1 **0.146893** / **0.146893**. Hand-calculation assertions passed.

Class-weighted logistic regression confusion matrix:

| Actual / predicted | Predicted 0 | Predicted 1 |
| --- | --- | --- |
| Actual 0 | 1653 | 582 |
| Actual 1 | 41 | 116 |

Manual/library metrics: precision **0.166189** / **0.166189**, recall **0.738854** / **0.738854**, F1 **0.271345** / **0.271345**. Hand-calculation assertions passed.

Five test orders show why a hard class decision loses probability information:

| Order ID | Actual | Predicted class at 0.5 | Cancellation probability |
| --- | --- | --- | --- |
| 100376 | 0 | 0 | 0.019098 |
| 105045 | 0 | 0 | 0.202777 |
| 105272 | 0 | 0 | 0.011658 |
| 104708 | 0 | 0 | 0.007705 |
| 101619 | 1 | 1 | 0.546730 |

## Interpretable decision trees and pruning

Unpruned Gini tree PR-AUC was **1.000000** on training and **0.088094** on test (train-minus-test gap **0.911906**). The depth-4, minimum-leaf-30 pruned tree achieved **0.213571** on training and **0.210186** on test (gap **0.003386**); the gap changed by **-0.908520**.

Manual root Gini: `1 - sum(class_proportion²)` = **0.122291609574**; library root impurity = **0.122291609574**. The absolute-difference assertion (<1e-9) passed.

Pruned tree rules (maximum printed depth 4):

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- numeric__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- numeric__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- numeric__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.27
|   |   |   |--- categorical__restaurant_cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__restaurant_cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## Cost-based threshold selection

Out-of-fold probabilities were generated on training data with the selected approach and the same stratified five-fold splits. Threshold sweep covers 0.05 through 0.95 inclusive in 0.01 steps. Per-1,000 cost is `((120 × FN) + (15 × FP)) / orders × 1,000`. The selected threshold is **0.10**, the lowest-cost threshold using training OOF predictions only; OOF cost was **INR 5673.599 per 1,000 orders**. There were 1 threshold(s) tied at the minimum; when tied, the lowest swept threshold is reported.

Full training OOF cost sweep:

| Threshold | Cost (INR / 1,000) | False negatives | False positives |
| --- | --- | --- | --- |
| 0.05 | 6846.258 | 144 | 3215 |
| 0.06 | 6377.508 | 177 | 2652 |
| 0.07 | 6051.421 | 207 | 2204 |
| 0.08 | 5844.482 | 230 | 1888 |
| 0.09 | 5720.631 | 253 | 1625 |
| 0.10 | 5673.599 | 278 | 1395 |
| 0.11 | 5684.574 | 302 | 1210 |
| 0.12 | 5704.954 | 323 | 1055 |
| 0.13 | 5714.360 | 340 | 925 |
| 0.14 | 5780.205 | 360 | 807 |
| 0.15 | 5855.456 | 375 | 735 |
| 0.16 | 5900.920 | 388 | 660 |
| 0.17 | 5973.035 | 402 | 594 |
| 0.18 | 6024.770 | 415 | 523 |
| 0.19 | 6065.531 | 425 | 469 |
| 0.20 | 6154.891 | 439 | 414 |
| 0.21 | 6252.090 | 451 | 380 |
| 0.22 | 6361.831 | 465 | 338 |
| 0.23 | 6407.295 | 474 | 295 |
| 0.24 | 6432.379 | 480 | 263 |
| 0.25 | 6449.624 | 485 | 234 |
| 0.26 | 6470.004 | 489 | 215 |
| 0.27 | 6548.390 | 498 | 193 |
| 0.28 | 6612.667 | 505 | 178 |
| 0.29 | 6628.344 | 509 | 156 |
| 0.30 | 6659.699 | 513 | 144 |
| 0.31 | 6723.976 | 520 | 129 |
| 0.32 | 6727.111 | 521 | 123 |
| 0.33 | 6799.227 | 528 | 113 |
| 0.34 | 6901.129 | 537 | 106 |
| 0.35 | 6935.619 | 541 | 96 |
| 0.36 | 7040.656 | 550 | 91 |
| 0.37 | 7108.069 | 556 | 86 |
| 0.38 | 7136.288 | 559 | 80 |
| 0.39 | 7153.533 | 561 | 75 |
| 0.40 | 7173.913 | 563 | 72 |
| 0.41 | 7216.242 | 567 | 67 |
| 0.42 | 7247.596 | 570 | 63 |
| 0.43 | 7274.247 | 573 | 56 |
| 0.44 | 7302.467 | 576 | 50 |
| 0.45 | 7321.279 | 578 | 46 |
| 0.46 | 7316.576 | 578 | 43 |
| 0.47 | 7351.066 | 581 | 41 |
| 0.48 | 7412.207 | 586 | 40 |
| 0.49 | 7460.807 | 590 | 39 |
| 0.50 | 7506.271 | 594 | 36 |
| 0.51 | 7528.219 | 596 | 34 |
| 0.52 | 7564.277 | 599 | 33 |
| 0.53 | 7586.225 | 601 | 31 |
| 0.54 | 7605.038 | 603 | 27 |
| 0.55 | 7601.902 | 603 | 25 |
| 0.56 | 7633.257 | 606 | 21 |
| 0.57 | 7645.798 | 607 | 21 |
| 0.58 | 7663.043 | 609 | 16 |
| 0.59 | 7686.559 | 611 | 15 |
| 0.60 | 7706.940 | 613 | 12 |
| 0.61 | 7703.804 | 613 | 10 |
| 0.62 | 7728.888 | 615 | 10 |
| 0.63 | 7764.946 | 618 | 9 |
| 0.64 | 7764.946 | 618 | 9 |
| 0.65 | 7763.378 | 618 | 8 |
| 0.66 | 7775.920 | 619 | 8 |
| 0.67 | 7799.436 | 621 | 7 |
| 0.68 | 7796.300 | 621 | 5 |
| 0.69 | 7794.732 | 621 | 4 |
| 0.70 | 7794.732 | 621 | 4 |
| 0.71 | 7807.274 | 622 | 4 |
| 0.72 | 7807.274 | 622 | 4 |
| 0.73 | 7807.274 | 622 | 4 |
| 0.74 | 7807.274 | 622 | 4 |
| 0.75 | 7807.274 | 622 | 4 |
| 0.76 | 7807.274 | 622 | 4 |
| 0.77 | 7805.707 | 622 | 3 |
| 0.78 | 7818.248 | 623 | 3 |
| 0.79 | 7815.113 | 623 | 1 |
| 0.80 | 7815.113 | 623 | 1 |
| 0.81 | 7815.113 | 623 | 1 |
| 0.82 | 7815.113 | 623 | 1 |
| 0.83 | 7815.113 | 623 | 1 |
| 0.84 | 7815.113 | 623 | 1 |
| 0.85 | 7813.545 | 623 | 0 |
| 0.86 | 7813.545 | 623 | 0 |
| 0.87 | 7826.087 | 624 | 0 |
| 0.88 | 7826.087 | 624 | 0 |
| 0.89 | 7826.087 | 624 | 0 |
| 0.90 | 7826.087 | 624 | 0 |
| 0.91 | 7851.171 | 626 | 0 |
| 0.92 | 7851.171 | 626 | 0 |
| 0.93 | 7851.171 | 626 | 0 |
| 0.94 | 7851.171 | 626 | 0 |
| 0.95 | 7851.171 | 626 | 0 |

Test evaluation at the selected threshold and the default 0.5 threshold:

| Threshold | Confusion matrix [[TN, FP], [FN, TP]] | Cost (INR / 1,000) | Precision | Recall |
| --- | --- | --- | --- | --- |
| 0.10 | [[1893, 342], [66, 91]] | 5455.686 | 0.210162 | 0.579618 |
| 0.50 | [[2228, 7], [144, 13]] | 7267.977 | 0.650000 | 0.082803 |

The threshold was fixed before test evaluation; test results did not influence threshold selection.

## SHAP explanations

Tree SHAP used an XGBoost model fitted on the training set for SHAP explanation because the CV-selected model was not XGBoost. Explanations use the model's raw log-odds margin. Global importance is mean absolute SHAP value over the test rows; the three local contributions for each case are the largest absolute contributions for that order.

| Feature | Mean absolute SHAP value (log-odds) |
| --- | --- |
| numeric__rider_load | 0.529059 |
| numeric__distance_km | 0.507861 |
| numeric__order_value_inr | 0.503550 |
| categorical__payment_mode_cod | 0.411033 |
| numeric__promo_used | 0.259664 |

| Test order selection | Order ID | Predicted cancellation risk | Base value | Raw margin | Top three signed contributions |
| --- | --- | --- | --- | --- | --- |
| Highest predicted risk | 106784 | 0.968039 | 0.206993 | 3.410760 | distance km +1.0744; payment mode cod +0.6520; rider load +0.4479 |
| Near-median predicted risk | 104812 | 0.213455 | 0.206993 | -1.304224 | weather heavy rain +0.8173; order value inr -0.7404; promo used -0.4826 |
| Lowest predicted risk | 108288 | 0.004194 | 0.206993 | -5.470008 | order value inr -1.6086; restaurant rating -1.1923; distance km -0.7603 |

For each displayed case, base value plus all feature SHAP values was asserted equal to the model raw margin within 1e-4.

- **Highest predicted risk:** The model estimates 96.8% cancellation risk; the strongest model signal is distance km, which raises the predicted cancellation log-odds (these are associations, not causes).
- **Near-median predicted risk:** The model estimates 21.3% cancellation risk; the strongest model signal is weather heavy rain, which raises the predicted cancellation log-odds (these are associations, not causes).
- **Lowest predicted risk:** The model estimates 0.4% cancellation risk; the strongest model signal is order value inr, which lowers the predicted cancellation log-odds (these are associations, not causes).

## Saved artifacts and verification

The complete fitted preprocessing/model pipeline is saved as `models/cancel_pipeline.joblib` with the Stage 1 feature transformer as its first step. Its size is **3,502 bytes (0.004 MB)** and SHA-256 is `a4b7e96da988c7176bd80df4836de8e0c3eb24ff7659338e94dc9d90e61e6ebe`; the 25 MB assertion passed. Reloading the model and comparing probabilities for five test orders passed at absolute tolerance 1e-12.

The training-only selected threshold and its business-cost metadata are saved to `models/cancel_threshold.json`.

**Never load a joblib model from an untrusted source.**
