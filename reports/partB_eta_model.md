# Part B Stage 1 — Delivery-time prediction

## Problem framing and protocol

The product goal is to show customers a delivery time they can trust. This is a supervised regression problem with target `delivery_time_min`; RMSE is the primary success metric and is measured in minutes. The reporting baseline predicts the Part A training-set mean for every test order. Success is defined as a final test RMSE at least 30% below that baseline. The baseline and final test metrics were calculated only after the model was selected using the fixed validation split.

The source is the Part A `data/train.csv` / `data/test.csv` split. The ETA validation split is one 80/20 split of `data/train.csv` with `random_state=42`; all CV and validation model choices use its 80% fitting portion and 20% validation portion. The Part A test set is not used for model selection, tuning, feature selection, or early stopping. The random-forest and baseline test figures below are report-only figures explicitly required by the assignment.

Training CSV SHA-256 (`data_version` in every experiment row): `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`.

## Feature construction and leakage register

`src/features.py:build_features(df, freq_counts)` joins static restaurant data; extracts hour, a 19–21 peak flag, and sine/cosine hour encodings; maps restaurant frequency from `data/train.csv` (unseen IDs map to zero); adds distance × rain interaction; and bins distance as short (<=2 km), medium (>2–5 km), or long (>5 km). Frequency counts use no target and are computed once from the complete Part A training split, as permitted by the assignment. The saved pipeline embeds `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as its first step, so serving uses the same transformation and stored counts.

Model features: `items, order_value_inr, distance_km, rider_load, restaurant_rating, restaurant_avg_prep_min, restaurant_price_tier, restaurant_frequency, hour, is_peak_hour, hour_sin, hour_cos, distance_rain_interaction, promo_used, city, weather, payment_mode, restaurant_cuisine, distance_band`. Numeric features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding with unknown values ignored. Linear-family encoders use `drop="first"`; tree-family encoders retain all categories.

| orders.csv column | Decision | Reason |
| --- | --- | --- |
| order_id | Excluded | Identifier; not a predictive input. |
| customer_id | Excluded | Identifier; avoids customer memorization. |
| restaurant_id | Transformed | Raw ID excluded; use training frequency plus joined restaurant attributes. |
| order_ts | Transformed | Raw timestamp excluded; use hour, peak flag, and cyclical hour features. |
| city | Kept | Known at order time; categorical location signal. |
| items | Kept | Known from the basket at order time. |
| order_value_inr | Kept | Known from the basket at order time. |
| distance_km | Kept | Known from restaurant and customer locations. |
| prep_time_min | Excluded | Per-order realized preparation duration is not known when the ETA is shown; use restaurant_avg_prep_min from static restaurant data. |
| rider_load | Kept | Assumed available as a live dispatch snapshot when the ETA is served; if shown before rider assignment, remove it and retrain. |
| weather | Kept | Current weather category; imputed inside the pipeline. |
| payment_mode | Kept | Selected payment mode is assumed known at checkout. |
| promo_used | Kept | Promotion selection is known at order time. |
| delivery_time_min | Excluded | Prediction target; never included as a feature. |
| cancelled | Excluded | Future outcome; not available for ETA prediction. |
| refund_issued | Excluded | Post-outcome field; direct target leakage. |
| is_value_outlier | Excluded | Part A quality flag; derived from order values and not a serving feature. |

`prep_time_min` is excluded because it is a realized per-order duration; the joined `restaurant_avg_prep_min` is used instead. `rider_load` is kept under the explicit serving assumption in the register: it is a live dispatch value available when ETA is generated. The Part E serving schema must provide this value, or the feature must be removed and the model retrained.

The linear-family encoded design matrix, including an intercept, had rank **31** for **31** columns. The rank check used the dense form of the fitted training preprocessing matrix and passed.

## Validation results and model selection

All cross-validation uses the same shuffled five-fold `KFold` partitions (`random_state=42`) on the ETA fitting portion. Hyperparameters are selected by CV within a model family; the internal ETA validation RMSE selects among the resulting family candidates. The 20-configuration RandomizedSearchCV is the random-forest search. XGBoost early stopping is applied only to its dedicated ETA validation-split fit; no early-stopping estimator is used inside cross-validation.

Validation comparison (CV-best configuration per family; XGBoost is validation early-stopped):

| Model | Validation RMSE (min) | CV RMSE mean (min) |
| --- | --- | --- |
| Mean baseline | 14.309301 |  |
| Linear Regression | 5.415684 | 5.431583 |
| KNN Regressor | 7.323579 | 7.619027 |
| Ridge | 5.415028 | 5.431550 |
| Lasso | 5.408940 | 5.426564 |
| ElasticNet | 5.412792 | 5.431221 |
| Random Forest | 5.812671 | 5.947678 |
| XGBoost Regressor | 5.492524 |  |

Selected model: **Lasso** with validation RMSE **5.408940 minutes**. The test set was not used for this choice.

### KNN: exhaustive 5-fold search

Odd neighbour counts from 3 through 31 were evaluated by exhaustive grid search:

| k | Mean CV RMSE (min) | Fold SD (min) | Validation RMSE (min) |
| --- | --- | --- | --- |
| 3 | 8.275490 | 0.166769 | 8.080812 |
| 5 | 7.899773 | 0.192864 | 7.710818 |
| 7 | 7.711015 | 0.203403 | 7.487130 |
| 9 | 7.629594 | 0.197845 | 7.370797 |
| 11 | 7.626836 | 0.197763 | 7.331625 |
| 13 | 7.619961 | 0.188152 | 7.309439 |
| 15 | 7.619027 | 0.194217 | 7.323579 |
| 17 | 7.637191 | 0.216836 | 7.363155 |
| 19 | 7.663412 | 0.224930 | 7.387416 |
| 21 | 7.677363 | 0.208151 | 7.351044 |
| 23 | 7.695353 | 0.203943 | 7.381408 |
| 25 | 7.712625 | 0.208097 | 7.408809 |
| 27 | 7.733874 | 0.208081 | 7.431313 |
| 29 | 7.766083 | 0.212158 | 7.451484 |
| 31 | 7.783493 | 0.219028 | 7.471786 |

Chosen KNN configuration: **k=15**, selected by mean CV RMSE.

### Ridge, Lasso, and ElasticNet regularization

Each model used the same 13-value logarithmic alpha grid from 1e-4 to 1e2 and five-fold CV:

| Model | Alpha | Mean CV RMSE (min) | Fold SD (min) | Validation RMSE (min) |
| --- | --- | --- | --- | --- |
| ElasticNet | 0.0001 | 5.431529 | 0.178086 | 5.415366 |
| ElasticNet | 0.000316228 | 5.431426 | 0.178079 | 5.414701 |
| ElasticNet | 0.001 | 5.431221 | 0.178063 | 5.412792 |
| ElasticNet | 0.00316228 | 5.432045 | 0.177699 | 5.408778 |
| ElasticNet | 0.01 | 5.444212 | 0.176330 | 5.407770 |
| ElasticNet | 0.0316228 | 5.522991 | 0.171779 | 5.457160 |
| ElasticNet | 0.1 | 5.762559 | 0.169051 | 5.658189 |
| ElasticNet | 0.316228 | 6.244624 | 0.186380 | 6.107234 |
| ElasticNet | 1 | 7.665247 | 0.214448 | 7.485435 |
| ElasticNet | 3.16228 | 10.760038 | 0.205449 | 10.540105 |
| ElasticNet | 10 | 13.706124 | 0.180657 | 13.443621 |
| ElasticNet | 31.6228 | 14.619195 | 0.173419 | 14.309301 |
| ElasticNet | 100 | 14.619195 | 0.173419 | 14.309301 |
| Lasso | 0.0001 | 5.431504 | 0.178075 | 5.415557 |
| Lasso | 0.000316228 | 5.431330 | 0.178050 | 5.415287 |
| Lasso | 0.001 | 5.430782 | 0.177971 | 5.414471 |
| Lasso | 0.00316228 | 5.429063 | 0.177520 | 5.412374 |
| Lasso | 0.01 | 5.426564 | 0.175969 | 5.408940 |
| Lasso | 0.0316228 | 5.427529 | 0.174315 | 5.404213 |
| Lasso | 0.1 | 5.465566 | 0.172441 | 5.426370 |
| Lasso | 0.316228 | 5.799533 | 0.160883 | 5.711191 |
| Lasso | 1 | 6.505524 | 0.178358 | 6.451759 |
| Lasso | 3.16228 | 8.688773 | 0.181932 | 8.705545 |
| Lasso | 10 | 13.501908 | 0.203891 | 13.268822 |
| Lasso | 31.6228 | 14.619195 | 0.173419 | 14.309301 |
| Lasso | 100 | 14.619195 | 0.173419 | 14.309301 |
| Ridge | 0.0001 | 5.431583 | 0.178091 | 5.415684 |
| Ridge | 0.000316228 | 5.431583 | 0.178091 | 5.415684 |
| Ridge | 0.001 | 5.431583 | 0.178091 | 5.415683 |
| Ridge | 0.00316228 | 5.431583 | 0.178091 | 5.415682 |
| Ridge | 0.01 | 5.431582 | 0.178091 | 5.415677 |
| Ridge | 0.0316228 | 5.431581 | 0.178091 | 5.415663 |
| Ridge | 0.1 | 5.431578 | 0.178092 | 5.415617 |
| Ridge | 0.316228 | 5.431568 | 0.178094 | 5.415473 |
| Ridge | 1 | 5.431550 | 0.178099 | 5.415028 |
| Ridge | 3.16228 | 5.431624 | 0.178110 | 5.413720 |
| Ridge | 10 | 5.433039 | 0.178083 | 5.410518 |
| Ridge | 31.6228 | 5.446060 | 0.177594 | 5.407755 |
| Ridge | 100 | 5.519925 | 0.174987 | 5.436512 |

Chosen regularization strengths:

| Model | Chosen alpha | Mean CV RMSE (min) | Fold SD (min) | Validation RMSE (min) |
| --- | --- | --- | --- | --- |
| Ridge | 1 | 5.431550 | 0.178099 | 5.415028 |
| Lasso | 0.01 | 5.426564 | 0.175969 | 5.408940 |
| ElasticNet | 0.001 | 5.431221 | 0.178063 | 5.412792 |

The selected Lasso set **8** coefficients exactly to zero: numeric__items, numeric__restaurant_frequency, numeric__hour, numeric__hour_sin, categorical__city_Pune, categorical__payment_mode_cod, categorical__restaurant_cuisine_North Indian, categorical__restaurant_cuisine_Pizza. Lasso can make coefficients exactly zero through its L1 penalty; Ridge's L2 penalty shrinks coefficients but generally does not set them exactly to zero.

### Linear regression

Linear Regression five-fold CV RMSE was **5.431583 ± 0.178091 minutes**; its ETA validation RMSE was **5.415684 minutes**. The three largest absolute coefficients are interpreted on the standardized design scale:

| Encoded feature | Coefficient (minutes) | Interpretation |
| --- | --- | --- |
| categorical__weather_heavy_rain | 14.258885 | Difference for weather='heavy_rain' relative to baseline 'clear'. |
| numeric__distance_km | 11.464194 | Change per one-standard-deviation increase in distance_km. |
| categorical__weather_rain | 6.141352 | Difference for weather='rain' relative to baseline 'clear'. |

For one-hot terms, the coefficient is a difference from the dropped baseline category shown in the interpretation.

### Random Forest: randomized search and OOB check

RandomizedSearchCV sampled **20** configurations with five-fold CV. All sampled tree depths were capped at 10 and the final artifact is compressed to control size. The best configuration's out-of-bag R-squared on the ETA fitting portion was **0.835049**; its R-squared on the fixed ETA validation portion was **0.834957**. Its test R-squared (**0.833996**) is report-only and was not used for selection.

| Run | Parameters | Mean CV RMSE (min) | Fold SD (min) | Validation RMSE (min) |
| --- | --- | --- | --- | --- |
| RF_RANDOM_01 | {"max_depth": 4, "max_features": 1.0, "min_samples_leaf": 12, "n_estimators": 60} | 7.491992 | 0.122008 | 7.405761 |
| RF_RANDOM_02 | {"max_depth": 8, "max_features": 1.0, "min_samples_leaf": 8, "n_estimators": 40} | 6.036464 | 0.155763 | 5.873789 |
| RF_RANDOM_03 | {"max_depth": 6, "max_features": 0.7, "min_samples_leaf": 12, "n_estimators": 40} | 6.498926 | 0.133473 | 6.400785 |
| RF_RANDOM_04 | {"max_depth": 8, "max_features": 1.0, "min_samples_leaf": 12, "n_estimators": 100} | 6.049187 | 0.164286 | 5.903538 |
| RF_RANDOM_05 | {"max_depth": 8, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 60} | 6.021298 | 0.164684 | 5.895412 |
| RF_RANDOM_06 | {"max_depth": 10, "max_features": 1.0, "min_samples_leaf": 2, "n_estimators": 60} | 5.947678 | 0.160370 | 5.812671 |
| RF_RANDOM_07 | {"max_depth": 4, "max_features": "sqrt", "min_samples_leaf": 12, "n_estimators": 100} | 8.858134 | 0.153734 | 8.425376 |
| RF_RANDOM_08 | {"max_depth": 4, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 80} | 7.429818 | 0.131085 | 7.348615 |
| RF_RANDOM_09 | {"max_depth": 4, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 40} | 7.436840 | 0.109594 | 7.355533 |
| RF_RANDOM_10 | {"max_depth": 4, "max_features": "sqrt", "min_samples_leaf": 8, "n_estimators": 60} | 8.876521 | 0.187211 | 8.426893 |
| RF_RANDOM_11 | {"max_depth": 6, "max_features": 0.7, "min_samples_leaf": 12, "n_estimators": 80} | 6.477356 | 0.141924 | 6.379791 |
| RF_RANDOM_12 | {"max_depth": 8, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 40} | 6.038472 | 0.158498 | 5.919877 |
| RF_RANDOM_13 | {"max_depth": 6, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 80} | 6.478549 | 0.149249 | 6.385087 |
| RF_RANDOM_14 | {"max_depth": 6, "max_features": 0.7, "min_samples_leaf": 2, "n_estimators": 60} | 6.493268 | 0.144077 | 6.389991 |
| RF_RANDOM_15 | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 8, "n_estimators": 60} | 6.912910 | 0.113088 | 6.619738 |
| RF_RANDOM_16 | {"max_depth": 4, "max_features": 0.7, "min_samples_leaf": 12, "n_estimators": 80} | 7.427539 | 0.129914 | 7.341718 |
| RF_RANDOM_17 | {"max_depth": 10, "max_features": "sqrt", "min_samples_leaf": 2, "n_estimators": 60} | 6.832841 | 0.167404 | 6.484464 |
| RF_RANDOM_18 | {"max_depth": 6, "max_features": 0.7, "min_samples_leaf": 4, "n_estimators": 60} | 6.487424 | 0.141017 | 6.387319 |
| RF_RANDOM_19 | {"max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 12, "n_estimators": 100} | 7.268559 | 0.145919 | 6.934323 |
| RF_RANDOM_20 | {"max_depth": 6, "max_features": 0.7, "min_samples_leaf": 4, "n_estimators": 40} | 6.491931 | 0.137911 | 6.406291 |

Impurity-based random-forest importance, top five:

| Feature | Impurity importance |
| --- | --- |
| numeric__distance_km | 0.674643 |
| numeric__restaurant_avg_prep_min | 0.128944 |
| numeric__distance_rain_interaction | 0.059245 |
| numeric__rider_load | 0.029852 |
| numeric__is_peak_hour | 0.023568 |

Permutation importance on the fixed validation split, top five (mean decrease in negative-RMSE score; standard deviation across five permutations):

| Feature | Mean importance | Permutation SD |
| --- | --- | --- |
| numeric__distance_km | 9.844228 | 0.088048 |
| numeric__restaurant_avg_prep_min | 2.850705 | 0.071671 |
| numeric__distance_rain_interaction | 1.378198 | 0.056985 |
| numeric__rider_load | 0.694988 | 0.033800 |
| numeric__is_peak_hour | 0.687632 | 0.045540 |

The two rankings can disagree because impurity importance accumulates split gains and can favor features with many possible split points, while permutation importance measures validation-score sensitivity when a feature is shuffled and can be shared among correlated predictors.

### XGBoost early stopping

XGBoost was fitted on the ETA fitting portion with the fixed validation portion as its sole early-stopping set. Early stopping used patience 50 and selected zero-based best iteration **194** (equivalent to 195 trees); validation RMSE was **5.492524 minutes**. This configuration was not placed inside a cross-validation search.

## Final held-out test evaluation

The selected pipeline was refit on all Part A training rows and evaluated on the Part A test split only after selection. Baseline test RMSE was **14.749624 minutes**. The final model achieved RMSE **5.579958 minutes**, MAE **4.148756 minutes**, and R-squared **0.856869**; this is a **62.17%** RMSE reduction versus baseline, so the 30% target was **met**. In business terms, the test MAE means the estimate was typically off by about **4.15 minutes**.

Overall test residuals (actual minus predicted): mean **0.008155 minutes**, standard deviation **5.581119 minutes**.

Test RMSE by city:

| City | Orders | RMSE (minutes) |
| --- | --- | --- |
| Bengaluru | 518 | 5.279518 |
| Delhi | 450 | 5.479074 |
| Hyderabad | 426 | 5.433181 |
| Mumbai | 525 | 5.421169 |
| Pune | 473 | 6.258207 |

Distance-band cut points are short (<=2 km), medium (>2 to <=5 km), and long (>5 km). Missing-distance rows are excluded from these bands and reported separately:

| Distance segment | Orders | RMSE (minutes) | Residual SD (minutes) |
| --- | --- | --- | --- |
| Short (<=2 km) | 540 | 4.186555 | 4.188142 |
| Medium (>2-5 km) | 1075 | 4.782823 | 4.784311 |
| Long (>5 km) | 686 | 5.683503 | 5.685629 |
| Distance missing | 91 | 14.166237 | 14.161821 |

Residual spread widens monotonically across the three distance bands. Short-, medium-, and long-band residual SDs were **4.188**, **4.784**, and **5.686 minutes**, respectively. This pattern supports presenting ETA as an estimate with an uncertainty caveat rather than a guarantee.

The least reliable city segment by RMSE was **Pune** (6.258 minutes); the least reliable distance band was **Long (>5 km)** (5.684 minutes). The model is trained on synthetic historical patterns and may not capture live traffic, restaurant workload changes, or other distribution shifts. The residual spread and missing-distance row show that estimate quality varies by segment, so monitoring and recalibration are needed before operational use.

## Saved artifact and verification

The complete pipeline was saved to `models/eta_pipeline.joblib` with `joblib` compression level 3. Its size is **3,389 bytes (0.003 MB)** and SHA-256 is `61683426e67d7d509caa527968ef6ec0122fb247596c3a07ca28e8109a64be6c`. It is below the 25 MB limit. Reloading the artifact succeeded, its first step is the `FunctionTransformer(build_features, kw_args=...)`, and its predictions for five test rows matched the in-memory pipeline (absolute tolerance 1e-12).

**Never load a joblib model file from an untrusted source.**

Experiment tracking contains **79** rows. Test RMSE, MAE, and R-squared are populated only in the single `FINAL` row; baseline and random-forest test reporting figures are kept in this report only.
