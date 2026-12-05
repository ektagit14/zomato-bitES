# Model card: cancellation risk

## Summary and intended use

The classifier estimates the probability that an order will be cancelled (`cancelled = 1`). Its permitted use in this project is to prioritize a confirmation or human-support contact. It must not autonomously cancel an order, restrict an account, deny a refund, or assign blame.

## Model and training data

- Model: Logistic regression, selected by mean average precision (PR-AUC) on the shared stratified five-fold training CV.
- Pipeline: the same training-time `build_features` transformer used by the ETA model, fitted imputation/scaling/one-hot encoding, and the classifier.
- Source: the original seed-2026 generated orders, cleaned and split by Part A (9,568 training; 2,392 held-out test).
- The threshold of **0.10** was selected by minimum business cost using training-only out-of-fold probabilities; false negatives cost INR 120 and false positives INR 15 in the assignment's decision-cost calculation.
- `refund_issued` and `delivery_time_min` are excluded from the final model because they are post-outcome leakage.

## Performance

| Test metric | Result |
|---|---:|
| Positive prevalence | 0.065635 |
| PR-AUC (average precision) | 0.329298 |
| ROC-AUC | 0.804275 |
| Selected threshold | 0.10 |
| Precision at 0.10 | 0.210162 |
| Recall at 0.10 | 0.579618 |
| Cost at 0.10 (INR / 1,000) | 5,455.686 |
| Precision at 0.50 | 0.650000 |
| Recall at 0.50 | 0.082803 |
| Cost at 0.50 (INR / 1,000) | 7,267.977 |

### City segments at the selected threshold

| City | Test orders | Actual cancellations | Selection rate | True-positive rate | False-positive rate | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.187259 | 0.515152 | 0.164948 | 0.175258 |
| Delhi | 450 | 25 | 0.148889 | 0.520000 | 0.127059 | 0.194030 |
| Hyderabad | 426 | 29 | 0.176056 | 0.689655 | 0.138539 | 0.266667 |
| Mumbai | 525 | 29 | 0.222857 | 0.655172 | 0.197581 | 0.162393 |
| Pune | 473 | 41 | 0.162791 | 0.536585 | 0.127315 | 0.285714 |

Selection-rate difference is 0.073968, equal-opportunity difference is 0.174504, and the selection ratio is 0.668091 (below the 0.80 review flag). Per-city positive counts range from 25 to 41, so these rate estimates are imprecise and should not be read as conclusive evidence of disparity.

## Limitations

- Cancellation is rare, and a 0.10 threshold yields many false-positive interventions (test precision 0.210162).
- The threshold is based on the stated synthetic business costs; messaging, agent time, customer fatigue, and opportunity costs are not included.
- The model captures generator-specific patterns. Its probabilities are not established as calibrated for real orders or new operating conditions.
- City-level estimates use a single test sample with small numbers of positive cases.
- Feature association and SHAP explanations are not causal explanations.

## Ethical considerations and safeguards

False alarms can inconvenience customers; missed cancellations can incur cost or create a poor support experience. Make interventions lightweight, disclose that the contact is a check-in, allow customers to decline, and require a human to review high-risk cases. Monitor selection and error rates by city, investigate drift, and suspend automated interventions if data quality or subgroup performance degrades. Never use the score as an adverse decision or as evidence of customer intent.