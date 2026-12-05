## Part E Task 2 — Container verification

Docker build was not run because Docker is not installed in the environment. As a local serving fallback, Uvicorn started successfully and `GET /health` returned HTTP 200 with `{"status":"ok"}`. The verification server was stopped after the health check.

## Part E Task 3 — Release gates (actual run)

### data-quality: PASS

- PASS: engineered feature count/order is 19; expected 19
- PASS: preprocessed feature count is 30; expected 30
- PASS: non-finite values after fitted imputation: 0
- PASS: cancelled target is binary with both classes
- PASS: constant preprocessed features: 0
- PASS: minority-class share is 0.065426; minimum is 0.05

Metrics:
- `rows`: 9568
- `engineered_feature_count`: 19
- `preprocessed_feature_count`: 30
- `non_finite_after_imputation`: 0
- `constant_feature_count`: 0
- `minority_class_share`: 0.06542642140468227

### model-performance: PASS

- PASS: ETA RMSE is 5.579958 versus baseline 14.749624; improvement is 62.1688% (minimum 30%)
- PASS: cancellation PR-AUC is 0.329298 versus twice the positive rate 0.131271
- PASS: cancellation probabilities contain 0 non-finite values

Metrics:
- `eta_test_rmse`: 5.579958317667151
- `eta_baseline_rmse`: 14.749624085190185
- `eta_rmse_improvement`: 0.6216880996126619
- `cancel_test_pr_auc`: 0.3292977816676551
- `cancel_test_positive_rate`: 0.06563545150501672
- `cancel_probability_count`: 2392
- `cancel_probabilities_finite`: True

### output-validation: PASS

- PASS: cancellation labels are limited to 0/1: [0, 1]
- PASS: all ETA predictions are finite and positive: 0 non-positive values

Metrics:
- `test_rows`: 2392
- `threshold`: 0.1
- `cancel_label_counts`: {'0': 1959, '1': 433}
- `eta_min_prediction`: 21.923304223710964

## Part E Task 5 — Drift detection

Reference data are `data/train.csv`; unshifted comparison is `data/test.csv`. Numeric KS and PSI calculations ignore missing values. Numeric PSI uses reference deciles, duplicate edges removed, and 1e-4 substituted for empty-bin shares; weather PSI uses clear, rain, heavy_rain, and missing as four fixed categories.

The shifted copy adds 4 km to every observed `distance_km` and uses `numpy.random.default_rng(42)` to relabel non-heavy-rain weather rows, including missing-weather rows, until heavy_rain is 25% of 2,392 rows (598 total; 414 relabelled). The source CSVs are unchanged.

PSI labels: no drift <0.1; monitor 0.1–0.2 inclusive; significant drift >0.2. `prep_time_min` is monitored but is not a model feature; `rider_load` is a model feature under the Part B availability decision.

### Unshifted test comparison

| Feature | Model feature | N (reference / actual) | KS statistic | KS p-value | Bins | PSI | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| items | yes | 9568 / 2392 | 0.008048 | 0.99962 | 6 | 0.000744 | no drift |
| order_value_inr | yes | 9568 / 2392 | 0.013273 | 0.886114 | 10 | 0.001676 | no drift |
| distance_km | yes | 9180 / 2301 | 0.014177 | 0.847073 | 10 | 0.003085 | no drift |
| prep_time_min | no — not a model feature | 9282 / 2318 | 0.014361 | 0.832381 | 10 | 0.002971 | no drift |
| rider_load | yes | 9287 / 2314 | 0.004769 | 1 | 5 | 0.000899 | no drift |
| promo_used | yes | 9568 / 2392 | 0.008048 | 0.99962 | 1 | 0.000000 | no drift |
| weather | yes | 9568 / 2392 | n/a | n/a | 4 | 0.000682 | no drift |

### Deliberately shifted test comparison

| Feature | Model feature | N (reference / actual) | KS statistic | KS p-value | Bins | PSI | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| items | yes | 9568 / 2392 | 0.008048 | 0.99962 | 6 | 0.000744 | no drift |
| order_value_inr | yes | 9568 / 2392 | 0.013273 | 0.886114 | 10 | 0.001676 | no drift |
| distance_km | yes | 9180 / 2301 | 0.617845 | 3.40905e-321 | 10 | 4.894525 | significant drift |
| prep_time_min | no — not a model feature | 9282 / 2318 | 0.014361 | 0.832381 | 10 | 0.002971 | no drift |
| rider_load | yes | 9287 / 2314 | 0.004769 | 1 | 5 | 0.000899 | no drift |
| promo_used | yes | 9568 / 2392 | 0.008048 | 0.99962 | 1 | 0.000000 | no drift |
| weather | yes | 9568 / 2392 | n/a | n/a | 4 | 0.232559 | significant drift |

The unshifted comparison has no feature above PSI 0.2. The shifted `distance_km` PSI is 4.894525, meeting the significant-drift check.

## Part E Task 4 — Structured logging and monitoring

The API writes one allow-listed JSON object per ETA or cancellation prediction request to `logs/predictions.jsonl`; it never includes the request body, order/customer identifiers, city, timestamp input, or support question. ETA confidence is `null` because the regressor has no calibrated confidence estimate; cancellation confidence is `max(p, 1-p)`.

The test client sent 200 simulated requests (100 ETA and 100 cancellation-risk) using complete rows from `data/test.csv`.

| Metric | Observed value |
|---|---:|
| Successful predictions | 200 |
| Errors | 0 |
| Cancellation flags in last 100 | 0.4000 |
| Latency samples | 200 |
| P50 latency (ms) | 11.727750 |
| P95 latency (ms) | 18.318670 |
| P99 latency (ms) | 20.983744 |

P99 matters because it exposes slow tail requests that an average can hide and that can violate latency expectations for a portion of users.

### Twenty sample JSON log lines

```jsonl
{"timestamp":"2026-12-05T18:22:03.054414+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":50.08141087198813,"confidence":null,"latency_ms":13.619800098240376,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.079717+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.20277693840486305,"confidence":0.797223061595137,"latency_ms":11.584899853914976,"error":false,"cancel_flag":true}
{"timestamp":"2026-12-05T18:22:03.096776+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":57.50147171556688,"confidence":null,"latency_ms":11.743900133296847,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.111711+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.007705041656323225,"confidence":0.9922949583436768,"latency_ms":10.915999999269843,"error":false,"cancel_flag":false}
{"timestamp":"2026-12-05T18:22:03.126126+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":58.063798539805575,"confidence":null,"latency_ms":10.970999952405691,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.140179+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.019098046065496872,"confidence":0.9809019539345031,"latency_ms":11.568800080567598,"error":false,"cancel_flag":false}
{"timestamp":"2026-12-05T18:22:03.159736+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":58.96944786821996,"confidence":null,"latency_ms":16.700000036507845,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.180929+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.011658075232734667,"confidence":0.9883419247672653,"latency_ms":17.38749979995191,"error":false,"cancel_flag":false}
{"timestamp":"2026-12-05T18:22:03.213115+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":37.32512841966282,"confidence":null,"latency_ms":12.045899871736765,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.227036+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.5467302367301669,"confidence":0.5467302367301669,"latency_ms":10.952100157737732,"error":false,"cancel_flag":true}
{"timestamp":"2026-12-05T18:22:03.241307+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":50.08141087198813,"confidence":null,"latency_ms":11.43800001591444,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.254139+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.20277693840486305,"confidence":0.797223061595137,"latency_ms":10.257499990984797,"error":false,"cancel_flag":true}
{"timestamp":"2026-12-05T18:22:03.269176+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":57.50147171556688,"confidence":null,"latency_ms":11.861199978739023,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.282228+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.007705041656323225,"confidence":0.9922949583436768,"latency_ms":10.425099870190024,"error":false,"cancel_flag":false}
{"timestamp":"2026-12-05T18:22:03.296384+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":58.063798539805575,"confidence":null,"latency_ms":11.117599904537201,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.311051+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.019098046065496872,"confidence":0.9809019539345031,"latency_ms":11.707199970260262,"error":false,"cancel_flag":false}
{"timestamp":"2026-12-05T18:22:03.325828+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":58.96944786821996,"confidence":null,"latency_ms":11.921799974516034,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.342642+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.011658075232734667,"confidence":0.9883419247672653,"latency_ms":12.667600065469742,"error":false,"cancel_flag":false}
{"timestamp":"2026-12-05T18:22:03.357419+00:00","model_version":"eta-61683426e67d","endpoint":"/predict/eta","prediction":37.32512841966282,"confidence":null,"latency_ms":11.12710009329021,"error":false,"cancel_flag":null}
{"timestamp":"2026-12-05T18:22:03.373998+00:00","model_version":"cancel-a4b7e96da988","endpoint":"/predict/cancel-risk","prediction":0.5467302367301669,"confidence":0.5467302367301669,"latency_ms":12.022499926388264,"error":false,"cancel_flag":true}
```

## Part E Task 3 — Deliberate failing run

This invocation intentionally sets every training-row `items` value to 1 in memory; no dataset file is changed.

### data-quality: FAIL

- PASS: engineered feature count/order is 19; expected 19
- PASS: preprocessed feature count is 30; expected 30
- PASS: non-finite values after fitted imputation: 0
- PASS: cancelled target is binary with both classes
- FAIL: constant preprocessed features: 1
- PASS: minority-class share is 0.065426; minimum is 0.05

Metrics:
- `rows`: 9568
- `engineered_feature_count`: 19
- `preprocessed_feature_count`: 30
- `non_finite_after_imputation`: 0
- `constant_feature_count`: 1
- `minority_class_share`: 0.06542642140468227

Exit status: **1** (expected, because the data-quality gate failed).

## Part E Responsible AI — fairness and human oversight

Fairness is evaluated on the held-out `data/test.csv` at the threshold selected from training-only out-of-fold costs (**0.10**). A selection means the classifier flags an order for cancellation-risk intervention; it does not mean the customer or order is rejected.

### Per-city outcomes

| City | Test orders | Actual cancellations | Flagged | Selection rate | True-positive rate | False-positive rate | Precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 97 | 0.187259 | 0.515152 | 0.164948 | 0.175258 |
| Delhi | 450 | 25 | 67 | 0.148889 | 0.520000 | 0.127059 | 0.194030 |
| Hyderabad | 426 | 29 | 75 | 0.176056 | 0.689655 | 0.138539 | 0.266667 |
| Mumbai | 525 | 29 | 117 | 0.222857 | 0.655172 | 0.197581 | 0.162393 |
| Pune | 473 | 41 | 77 | 0.162791 | 0.536585 | 0.127315 | 0.285714 |

| Group fairness measure | Observed value | Calculation |
|---|---:|---|
| Demographic parity difference | 0.073968 | Maximum minus minimum city selection rate |
| Equal-opportunity difference | 0.174504 | Maximum minus minimum city true-positive rate |
| Selection ratio | 0.668091 | Minimum divided by maximum city selection rate; values below 0.80 are flagged |

These are descriptive estimates on one synthetic held-out sample, not proof of fairness or discrimination. Positive cancellation counts are limited in each city, so true-positive rates and their range are noisy; city is also a proxy for geography and may reflect synthetic generator patterns. The selection ratio is 0.668, below the 0.80 review threshold. A mitigation is to review city-stratified error counts and confidence intervals on a larger, representative, consented sample, then consider calibrated group-threshold adjustments only if policy and law permit; this can trade off global calibration and equal treatment of similarly scored orders, so do not deploy such adjustments based only on this sample.

### Human oversight policy

The low-risk boundary (**0.10**) is the Stage 2 cost-minimizing training OOF threshold. The upper boundary (**0.50**) is also in the Stage 2 sweep and is its reported default-threshold comparison point; it is an operational triage boundary, not a second cost-minimizing threshold. Volumes are projected from the held-out test probabilities to 1,000 orders. Cost implications apply the assignment's INR 120 false-negative and INR 15 false-positive costs; unpriced staff and messaging costs are excluded.

| Risk band | Probability range | Action | Expected orders / 1,000 | Test orders | TP | FP | FN | Decision cost (INR / 1,000) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Low | < 0.10 | No action | 819.0 | 1959 | 0 | 0 | 66 | 3311.04 |
| Moderate | 0.10 to < 0.50 | Proactive confirmation message | 172.7 | 413 | 78 | 335 | 0 | 2100.75 |
| High | >= 0.50 | Human support call | 8.4 | 20 | 13 | 7 | 0 | 43.90 |

Combined model decision cost at the selected threshold is **INR 5455.69 per 1,000 orders** on the test sample (the Stage 2 training-only OOF estimate used to select the threshold was INR 5673.60 per 1,000). Human review is an escalation recommendation, not an automated cancellation; agents must be able to override it and record a reason.

## Part E Responsible AI — privacy inventory

The inventory covers the eight original generated source files (six CSV files by column and two JSON files by key), not the Part A derived train/test files or the separately added retrieval-threshold fixture. “Direct identifier” includes a stable key that can single out or link a row/account; “quasi-identifier” includes attributes or free text that can become identifying when combined; “non-identifying” means the field does not identify a person in this synthetic dataset by itself. Although the values below are synthetic, free-text and linkage fields should be handled as potentially sensitive if the system is ever adapted to real customer data.

| Generated file | Column / key | Classification | Reason and handling |
|---|---|---|---|
| `orders.csv` | `order_id` | Direct identifier | Unique order key; do not emit in prediction logs. |
| `orders.csv` | `customer_id` | Direct identifier | Stable join key to a customer profile; do not emit in prediction logs. |
| `orders.csv` | `restaurant_id` | Non-identifying | Identifies a business record rather than a person; still omit from logs unless operationally necessary. |
| `orders.csv` | `order_ts` | Quasi-identifier | Precise activity time can be linked with other records. |
| `orders.csv` | `city` | Quasi-identifier | Location attribute that can narrow a person's profile when combined with other data. |
| `orders.csv` | `items` | Quasi-identifier | Basket attribute that may contribute to a distinctive order profile. |
| `orders.csv` | `order_value_inr` | Quasi-identifier | Transaction amount can help link an order when combined with time and place. |
| `orders.csv` | `distance_km` | Quasi-identifier | Location-derived measurement; potentially linkable in combination. |
| `orders.csv` | `prep_time_min` | Quasi-identifier | Order-specific operational measurement that can contribute to linkage. |
| `orders.csv` | `rider_load` | Non-identifying | Aggregate operational count, not a rider or customer key. |
| `orders.csv` | `weather` | Non-identifying | Broad environmental category with little identifying value alone. |
| `orders.csv` | `payment_mode` | Non-identifying | Broad payment category; no payment account details are present. |
| `orders.csv` | `promo_used` | Non-identifying | Binary promotion indicator. |
| `orders.csv` | `delivery_time_min` | Quasi-identifier | Order-specific outcome that can contribute to linkage with event time/location. |
| `orders.csv` | `cancelled` | Quasi-identifier | Sensitive behavioral outcome when linked to a customer/order. |
| `orders.csv` | `refund_issued` | Quasi-identifier | Transaction outcome that can reveal account activity when linked. |
| `restaurants.csv` | `restaurant_id` | Non-identifying | Business identifier, not a natural-person identifier. |
| `restaurants.csv` | `cuisine` | Non-identifying | Broad business category. |
| `restaurants.csv` | `rating` | Non-identifying | Synthetic restaurant-level score. |
| `restaurants.csv` | `avg_prep_min` | Non-identifying | Aggregate restaurant preparation statistic. |
| `restaurants.csv` | `price_tier` | Non-identifying | Broad business category. |
| `customers.csv` | `customer_id` | Direct identifier | Stable customer join key; do not emit in prediction logs. |
| `customers.csv` | `city` | Quasi-identifier | Location attribute. |
| `customers.csv` | `monthly_orders` | Quasi-identifier | Behavioral count that may contribute to a distinctive profile. |
| `customers.csv` | `avg_order_value_inr` | Quasi-identifier | Behavioral spending statistic. |
| `customers.csv` | `promo_share` | Quasi-identifier | Behavioral preference that can contribute to linkability. |
| `customers.csv` | `late_night_share` | Quasi-identifier | Behavioral timing preference that can contribute to linkability. |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Links anomaly labels to exact order rows. |
| `interactions.csv` | `user_id` | Direct identifier | Stable pseudonymous user key within the rating panel; linkable across interactions. |
| `interactions.csv` | `restaurant_id` | Non-identifying | Business record key. |
| `interactions.csv` | `rating` | Quasi-identifier | Preference/behavioral value that can contribute to a distinctive profile. |
| `tickets.csv` | `ticket_id` | Direct identifier | Unique ticket key; do not emit in prediction logs. |
| `tickets.csv` | `text` | Quasi-identifier | Free text can contain personal details in real use; the synthetic examples do not, but logging should still avoid it. |
| `tickets.csv` | `category` | Non-identifying | Broad issue category. |
| `help_center.json` | `doc_id` | Non-identifying | Static policy-document key; does not identify a person. |
| `help_center.json` | `text` | Non-identifying | Synthetic policy content, not customer-authored text. |
| `golden_set.json` | `question` | Quasi-identifier | Free text can disclose or imply personal context in real use; these are synthetic evaluation questions. |
| `golden_set.json` | `expected_doc_id` | Non-identifying | Static policy-document reference. |

**Logging decision:** Do not store order, customer, restaurant, rider, ticket, or user identifiers in prediction logs, even pseudonymised. The implemented prediction logger records only timestamp, model version, endpoint, prediction, confidence, latency, error status, and cancellation flag; it excludes request bodies and entity keys.

**Pseudonymisation** replaces direct identifiers with tokens while a separate key or dataset can still reconnect the token to a person. **Anonymisation** removes or transforms identifying information so that a person cannot reasonably be re-identified; in practice, this requires considering linkage and indirect identification, not merely deleting a name.
