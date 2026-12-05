# Responsible AI decision records

## Decision records

### DR-01 — Keep predictions at order time

- **Context:** The target data include `delivery_time_min` and `refund_issued`, which are known only after the outcome and would leak future information into cancellation-risk prediction.
- **Decision:** Exclude both from the final cancellation model; use the shared order-time feature builder for both serving and training.
- **Consequence:** The model uses only permitted order-time inputs, but its performance is lower than a post-outcome demonstration that is explicitly reported as leakage only.

### DR-02 — Select the cancellation threshold on training OOF data

- **Context:** False negatives cost INR 120 and false positives INR 15, and the positive class is rare.
- **Decision:** Select threshold 0.10 by the minimum cost across the specified 0.05–0.95 sweep of training out-of-fold probabilities; do not tune the threshold on the test set.
- **Consequence:** Test evaluation remains held out. The selected threshold prioritizes recall and has lower reported test cost than 0.50, but has low precision and therefore requires restrained interventions.

### DR-03 — Do not put request identifiers in prediction logs

- **Context:** Prediction telemetry is useful for service health, but raw request bodies and stable identifiers can expose customer activity.
- **Decision:** Log timestamp, model version, endpoint, output, confidence, latency, and error state only. Store no customer, order, or restaurant identifier, even in pseudonymised form.
- **Consequence:** Operational monitoring avoids a joinable identity trail; incident investigation relies on aggregate metrics and model version rather than replaying an individual's request.

### DR-04 — Keep cancellation actions human-overridable

- **Context:** At threshold 0.10, test precision is 0.210162, and false-positive interventions can burden customers.
- **Decision:** Use three risk bands: below 0.10 no action, 0.10 to below 0.50 a proactive confirmation, and at least 0.50 a human support call. A score never cancels an order.
- **Consequence:** The policy limits high-impact action to human review, but staffing and messaging costs are not included in the assignment's INR 120/INR 15 decision-cost model and must be measured before deployment.

### DR-05 — Treat fairness gaps as monitoring signals, not proof

- **Context:** At the selected threshold the city selection ratio is 0.668091, below the 0.80 review flag; city-level positive counts are small.
- **Decision:** Report the gap and investigate with larger representative samples and uncertainty intervals before changing thresholds. Do not apply group-specific thresholds from this test sample.
- **Consequence:** This avoids overfitting synthetic noise and preserves a common decision rule, but the observed difference remains unresolved pending better data and policy review.

## Risk register

| Risk | Likelihood | Impact | Current control | Residual risk / next action |
|---|---|---|---|---|
| Synthetic-to-live distribution shift | High | High | Training/test separation, KS/PSI demonstration, release gates | Validate on authorized representative live data before operational use; define retraining ownership. |
| Unequal cancellation interventions by city | Medium | High | Per-city rates and 0.80 selection-ratio flag; common threshold | Positive counts are small; collect more evidence and review with stakeholders before deployment. |
| False-positive confirmation contacts | High | Medium | Threshold/cost analysis, low-friction confirmation, no automatic cancellation | Add contact burden and opt-out measures to a future cost model. |
| False-negative cancellations | Medium | Medium | Cost-sensitive threshold selection and recall reporting | Monitor missed cases and recalibrate only on training/validation data. |
| ETA error concentrated in missing-distance orders | Medium | Medium | Missing-distance segment RMSE reported; median imputation | Improve input completeness and show an uncertainty caveat; do not treat imputed estimate as equally reliable. |
| Privacy exposure in telemetry | Low | High | No raw bodies or identifiers in prediction logs; output masking | Review schema changes and access/retention controls before deployment. |
| Human-review overreliance | Medium | High | Explicit agent override and no automated adverse action | Train agents to treat scores as fallible; audit overrides and outcomes. |