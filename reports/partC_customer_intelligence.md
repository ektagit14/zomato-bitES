# Part C — Customer intelligence

## 1. Customer segmentation

The original `data/customers.csv` contains 1,800 customers. The four behavioral columns were standardized with `StandardScaler`; K-Means was fit separately for K=2 through K=7 using `n_init=10` and `random_state=42`. Dunn index is computed from its definition in standardized Euclidean space: minimum distance between any two points in different clusters divided by the maximum pairwise diameter of any one cluster.

The elbow score is the normalized vertical distance of each WCSS point from the line joining the K=2 and K=7 endpoints. For a transparent joint choice, the elbow score and Dunn index were ranked descending and their ranks summed; the smallest combined rank wins, with ties resolved by higher Dunn, then stronger elbow score, then smaller K.

| K | Within-cluster sum of squares | Dunn index | Elbow strength | Elbow rank | Dunn rank | Rank sum |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 3587.042519 | 0.174048 | 0.000000 | 5 | 2 | 7 |
| 3 | 900.642647 | 0.334182 | 0.720054 | 1 | 1 | 2 |
| 4 | 811.790502 | 0.010842 | 0.550484 | 2 | 6 | 8 |
| 5 | 741.751326 | 0.013770 | 0.374472 | 3 | 5 | 8 |
| 6 | 702.148664 | 0.028165 | 0.188035 | 4 | 3 | 7 |
| 7 | 667.213076 | 0.028165 | 0.000000 | 6 | 4 | 10 |

Selected **K=3** (elbow strongest at K=3; Dunn largest at K=3). Both metrics favor this value in this run; its elbow rank is 1 and Dunn rank is 1. The segment means below are calculated from original unscaled customer values.

| Segment ID | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Business segment | Recommended action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Frequent high-value regulars | Reward repeat orders with loyalty benefits and priority support. |
| 1 | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Late-night occasionals | Align late-night restaurant availability and rider capacity with demand. |
| 2 | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Promotion-responsive customers | Test targeted, margin-capped bundles instead of broad discounts. |

## 2. PCA

PCA was fit on the four standardized behavioral features. Ratios are shown per component; their sum is **1.00000000**. **3 components** are needed to retain at least 95% of the variance.

| Component | Explained variance ratio | Cumulative ratio |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Two-dimensional PCA coordinates of the selected K-Means centroids:

| Segment ID | Business segment | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Frequent high-value regulars | 1.433960 | 2.230463 |
| 1 | Late-night occasionals | -1.510578 | 0.039807 |
| 2 | Promotion-responsive customers | 1.269723 | -1.270023 |

PCA preserves directions of linear variance, not the behavioral meaning of clusters; a two-dimensional view can hide separation along later components. The segments are descriptive groups built from four synthetic features and should not be treated as causal or stable without validation on live customer behavior.

## 3. Anomaly detection

Anomaly evaluation uses the combined Part A cleaned train and test orders (11,960 rows) and `data/anomaly_truth.csv` (120 injected abnormal baskets). The supplied truth labels are used only for scoring. Missing numeric values are median-imputed across the combined cleaned orders; the z-score and IQR rules use the imputed `order_value_inr`, and Isolation Forest uses the five required features.

The z-score rule is `abs(z) > 3` on `order_value_inr` using the combined-set mean and population standard deviation. The IQR rule flags values below Q1−1.5×IQR or above Q3+1.5×IQR; its fences were INR -583.50 and INR 2052.50. Isolation Forest uses `items`, `order_value_inr`, `distance_km`, `prep_time_min`, and `rider_load`, with `random_state=42`.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score (\|z\| > 3) | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR (1.5 × IQR) | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.01) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

Isolation Forest contamination sensitivity:

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

Deployment recommendation: **Z-score (|z| > 3)** has the strongest F1 (precision/recall tie-breaks are used if needed) in the scored comparison. Yes: order_value_inr skewness is 10.457 and the |z|>3 rule recalls 1.000 of injected anomalies. The extreme upper tail distorts mean/standard-deviation cutoffs. The injected truth consists of large baskets and order values, so the selected detector is evidence for this synthetic anomaly pattern, not a general fraud detector.

## 4. Item-based restaurant recommendation

`data/interactions.csv` has 19,694 ratings from 2,996 users across 80 restaurants. Matrix sparsity is **91.7832%**, computed as `1 - observed ratings / (users × restaurants)`.

Ratings were randomly split 80/20 with `random_state=42` (15,755 training and 3,939 test ratings). User means and item-item cosine similarities were fit using training ratings only. User ratings were mean-centred; missing entries in the centered user-restaurant matrix were zero. For a user/item prediction, positive similarities to restaurants rated by that user were sorted by descending similarity with smaller `restaurant_id` breaking similarity ties; at most 10 neighbors contribute:

`prediction(u, i) = mean(u) + sum(sim(i, j) × (rating(u, j) - mean(u))) / sum(abs(sim(i, j)))`.

If there are no positive-similarity neighbors, the user's training mean is returned; if the user has no training ratings, the global training mean is used. RMSE is evaluated only on the held-out ratings:

| Predictor | Test RMSE |
| --- | --- |
| Global training mean | 1.175105 |
| Item-based collaborative filtering | 1.005450 |

The item-based recommender beats the global mean by 0.169655 RMSE points. Despite high sparsity, users who have rated similar restaurants provide a useful personalized signal; users with no positive-similarity neighbors fall back to their training mean.

For top-five lists, the recommender was refit on all ratings as specified. Restaurants already rated by each user anywhere in `interactions.csv` were excluded. Predicted ratings are ordered after rounding to six decimals; ties go to the smaller restaurant ID.

| User ID | Recommended restaurant ID | Predicted rating |
| --- | --- | --- |
| 1 | 71 | 2.469076 |
| 1 | 58 | 2.343936 |
| 1 | 56 | 2.288605 |
| 1 | 46 | 2.282392 |
| 1 | 6 | 2.278685 |
| 2 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 2 | 10 | 4.698831 |
| 2 | 8 | 4.680101 |
| 2 | 59 | 4.644614 |
| 3 | 1 | 4.000000 |
| 3 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 3 | 13 | 4.000000 |
| 3 | 14 | 4.000000 |
