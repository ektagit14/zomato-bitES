# Model card: delivery-time estimate

## Summary and intended use

The ETA model predicts `delivery_time_min` for a single synthetic order using information intended to be available around order placement. It is intended for internal evaluation and as an approximate customer-facing estimate; it is not a delivery guarantee, a rider dispatch instruction, or a substitute for live traffic and operational systems.

## Model and training data

- Model: Lasso regression, selected on the Part B Stage 1 validation split.
- Pipeline: `build_features`, fitted numeric/categorical preprocessing, and the estimator; the restaurant frequency counts are learned from training data and stored in the feature transformer.
- Source: the original seed-2026 generated `data/orders.csv`, programmatically cleaned without changing the raw CSV, and split by Part A into 9,568 training and 2,392 test rows.
- Test use: the test split was held out from model selection. It was evaluated only after selection.
- Order-time features include basket value and size, distance, rider load, weather, payment mode, city, order hour, and restaurant attributes. Actual order-level preparation time is excluded; restaurant-average preparation time is a static restaurant attribute.

## Performance

| Evaluation set / segment | Orders | RMSE (minutes) | MAE (minutes) | R-squared |
|---|---:|---:|---:|---:|
| Test overall | 2,392 | 5.579958 | 4.148756 | 0.856869 |
| Test baseline (training-mean prediction) | 2,392 | 14.749624 | — | — |
| Bengaluru | 518 | 5.279518 | — | — |
| Delhi | 450 | 5.479074 | — | — |
| Hyderabad | 426 | 5.433181 | — | — |
| Mumbai | 525 | 5.421169 | — | — |
| Pune | 473 | 6.258207 | — | — |
| Distance <=2 km | 540 | 4.186555 | — | — |
| Distance >2 to <=5 km | 1,075 | 4.782823 | — | — |
| Distance >5 km | 686 | 5.683503 | — | — |
| Distance missing | 91 | 14.166237 | — | — |

The final test RMSE is 62.17% below the training-mean baseline. The distance-missing segment has substantially higher error than the other distance bands; the estimate should be treated with additional caution for that segment.

## Limitations

- Data are synthetic and reflect a fixed generator, not observed Zomato operations.
- The model has no live traffic, restaurant queue, rider location, route, or service disruption signal.
- Missing distance is imputed, but the missing-distance segment has markedly higher error.
- Performance differs by city and distance band; aggregate metrics conceal these differences.
- Distribution shifts can invalidate the reported test performance. The drift report is a demonstration, not production monitoring evidence.

## Ethical considerations and safeguards

An inaccurate ETA can undermine customer trust and unfairly set expectations across neighborhoods. Monitor error by city and distance, publish estimates as estimates rather than promises, and recalibrate only with representative, authorized operational data. Do not use this score to deny service or penalize a rider. The synthetic training data do not establish fairness on real customers or communities.