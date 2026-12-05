## Part E Task 1 — Serving API

The API loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, and
`models/cancel_threshold.json` once in FastAPI's application lifespan. Startup
checks that both saved pipelines begin with the exact `src.features.build_features`
transformer and retain the saved training frequency counts. Model versions are
the first 12 hexadecimal characters of each saved pipeline's SHA-256 digest.
The support route applies the Part D input and content guards, retrieval
similarity threshold, and output sanitization to the answer and source text.

Command run from the repository root:

```powershell
.\.venv\Scripts\python.exe tests\api_checks.py
```

Run output:

```text
API checks passed
Valid endpoints: GET /, GET /health, GET /info, all three POST routes returned 200
Validation: items=0 and weather=storm returned HTTP 422
Offline parity: 5 test rows; max ETA error=0; max cancellation-probability error=0
Nullable imputation: both prediction endpoints accepted null distance and rider_load
Support: grounded answer returned with sources and guardrail decisions
Output guard: response and sources masked email and removed disallowed URLs
Prompt injection: refused with the exact refusal response
```

The five parity cases were selected from `data/test.csv` after excluding rows
with missing request/model input columns. Both endpoint predictions matched the
saved offline pipelines with absolute error 0 (within the required 1e-9).

## Container and local-server verification

Docker build was unavailable because Docker is not installed in the environment. As a fallback, Uvicorn started successfully and `GET /health` returned HTTP 200 with `{"status":"ok"}`. The local verification server was stopped after the check.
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

## Final responsible-AI and repository validation

The final dependency-ordered verification run reran Parts A–E without rerunning the raw-data generator. Every command in steps 2–15 of the README reproduction table exited 0; the deliberate gate demonstration exited 1 as expected. SHA-256 snapshots before and after the pipeline confirmed the eight original generated files (`orders.csv`, `restaurants.csv`, `customers.csv`, `anomaly_truth.csv`, `interactions.csv`, `tickets.csv`, `help_center.json`, and `golden_set.json`) were unchanged.

### Fairness and human oversight

`scripts/partE_responsible_ai.py` loaded the selected cancellation pipeline and saved training-OOF threshold 0.10, evaluated the 2,392 held-out test orders, and wrote the actual tables to `reports/partE_serving_and_responsible_ai.md`.

| Measure | Observed |
|---|---:|
| Demographic parity difference | 0.073968 |
| Equal-opportunity difference | 0.174504 |
| Selection ratio | 0.668091 (below the 0.80 review flag) |
| Test decision cost at 0.10 | INR 5,455.69 / 1,000 orders |

City cancellation-positive counts were 25–41, so the city TPR range is uncertain. The report proposes larger representative samples, uncertainty intervals, and policy review before considering group-specific thresholds. The 0.10 band edge is the training-OOF cost minimum; 0.50 is the Stage 2 swept/default comparison point. Observed volume projections are 819.0 low-risk, 172.7 moderate-risk, and 8.4 high-risk orders per 1,000; associated costs exclude unpriced support and messaging operations.

### Privacy, model documentation, and artifacts

- Privacy inventory coverage assertion: **38/38** columns/keys across the six original CSVs and two original JSON files; no missing or extra schema entries.
- Prediction-log decision: store no entity identifiers, including pseudonymised identifiers; logs omit request bodies and entity keys. Pseudonymisation/anonymisation definitions and per-field handling are in the Part E report.
- `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, and `docs/decisions.md` are populated with intended use, training data, overall/segment metrics, limitations, ethical safeguards, five decision records, and a risk register.
- Required reports: **7/7** present. Required model/document artifacts: **4/4** present.
- Model files are below the 25 MB limit: ETA pipeline 3,389 bytes; cancellation pipeline 3,502 bytes; cancellation threshold JSON 511 bytes; neural checkpoint 23,861 bytes. Both joblib pipelines were reloaded and asserted to start with `build_features`.
- README now contains architecture, all source dataset fields, setup instructions, the ordered reproduction command list with observed summaries, model fallback choices, and API startup instructions.

### Final acceptance status and environment limits

| Part / criterion | Status | Evidence |
|---|---|---|
| Part A — cleaning, split, imputation, audit, assertions | Complete | 11,960 cleaned; 9,568/2,392 split; zero imputed missing cells; pandas/NumPy agreement asserted. |
| Part B — ETA, cancellation, neural challenger | Complete | Reproduction scripts exited 0; held-out metrics and pipeline/checkpoint reload assertions recorded in the Part B reports. |
| Part C — segmentation, anomaly detection, recommender | Complete | Script exited 0; K=3, anomaly results, PCA, and held-out recommender comparison in the Part C report. |
| Part D — triage, retrieval, guardrails, judge | Complete with permitted local stubs | Scripts exited 0; deterministic triage/security/generation stubs are disclosed; local embedding and reranking models ran. |
| Part E — API, gates, logging, drift, fairness, privacy, oversight, model cards | Complete | API checks, passing/failing gates, 200-request monitoring, drift tables, fairness/privacy inventory, oversight policy, and model documentation verified. |
| Docker image build | Not run; fallback recorded | Docker is not installed; local Uvicorn `/health` returned HTTP 200. |
| Git history (`main`, 12 commits, 8 days) | Unmet / unverifiable | Workspace is not a Git repository; no commits or dates were invented. |
| Fresh Git checkout reproduction | Not possible here | No `.git` metadata or remote checkout is available; current workspace reproduction completed instead. |

- **Parts A–E implementation and executable checks:** passed in the current workspace. Part A NumPy/pandas maximum difference was `1.06581410364e-13`; Part B selected ETA test RMSE was `5.579958`, cancellation test PR-AUC `0.329298`, and the neural challenger checkpoint reload/logit assertion passed; Part C selected K=3; Part D triage, retrieval, guardrails, and judge scripts completed; Part E gates, drift, responsible-AI and API checks completed.
- **Container:** Docker is unavailable, so no Docker build was claimed. The local Uvicorn `/health` fallback returned HTTP 200 and is recorded above.
- **Version-control history:** Git 2.56.1 is installed, but `D:\MyCapstoneProject` has no `.git` directory; `git rev-parse --show-toplevel`, `git status`, and `git log` report “not a git repository.” Consequently, the required `main` branch, 12 meaningful commits, and 8 distinct commit days cannot be verified or satisfied from this workspace. No history or dates were fabricated.
- **Fresh checkout:** not possible from this directory because it has no repository metadata or remote checkout. The full pipeline was rerun from the current workspace instead; the raw generator was intentionally not rerun to preserve source files.
