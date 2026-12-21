# Modelling report (Part B)

Every number here is printed by `python -m src.segments` and `python -m src.train` (this report is written by `src/train.py`).

## 1. Customer segments (K-Means on standardised orders_last_90d, avg_order_value_inr, customer_tenure_days)

Customer-level table: **1048 rows** (one per customer_id), `random_state=42`.

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7000 |
|   4 |    362.45 |       0.5825 |
|   5 |    305.23 |       0.5777 |
|   6 |    260.35 |       0.4919 |

**Chosen K = 3.** The silhouette score peaks at K=3 (0.7000, against 0.5337 for K=2 and 0.5825 for K=4), so the three clusters are the best separated. The inertia curve has its elbow at K=3: inertia falls by 1007.7 from K=2 to K=3 but only by 103.5 from K=3 to K=4, so extra clusters buy little. Three segments are also easy for care managers to act on.

### Segment profile (customer-level means; refund rate over the segment's orders)

|   segment | name               |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   refund_rate_pct |
|----------:|:-------------------|------------:|------------------:|----------------------:|-----------------------:|------------------:|
|         0 | New occasional     |         366 |              2.22 |                 325.9 |                   61.0 |             11.41 |
|         1 | Loyal frequent     |         412 |             14.00 |                 278.6 |                  704.6 |              9.90 |
|         2 | Premium big-basket |         270 |              5.12 |                 740.0 |                  511.0 |             12.78 |

Names: *Loyal frequent* (many orders, long tenure, ordinary basket), *Premium big-basket* (fewer but expensive orders), *New occasional* (short tenure, few orders). The segment column is joined to the order table (`data/processed/orders_model.csv`), the mapping is in `data/processed/customer_segments.csv`, and the fitted scaler and K-Means are in `models/segmenter.pkl`.

## 2. Train/test split

`train_test_split(test_size=0.2, random_state=42, stratify=refund_requested)`. `segment` is one-hot encoded. 36 feature columns are used (identifiers, the date and the raw text categories are dropped; `distance_band` is left out because the continuous `delivery_distance_km` carries the same information).

|             |   rows |   refund=0 |   refund=1 |   refund_rate_pct |
|:------------|-------:|-----------:|-----------:|------------------:|
| train (80%) |   3200 |       2858 |        342 |            10.688 |
| test (20%)  |    800 |        715 |         85 |            10.625 |

Feature columns: `order_hour`, `items_count`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `restaurant_rating`, `customer_age`, `customer_tenure_days`, `orders_last_90d`, `avg_order_value_inr`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_min`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_Biryani`, `cuisine_category_Chinese`, `cuisine_category_Desserts`, `cuisine_category_Fast Food`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_UPI`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_0`, `segment_1`, `segment_2`

## 3. Baselines and the right metric

A model that always predicts "no refund" scores **accuracy 0.8938** on the test set. Because only about 10.7 percent of orders end in a refund, accuracy rewards a model that never flags anything, even though catching refunds is the whole point; precision, recall, F1 and ROC AUC on the positive class are the measures that show whether risky orders are actually found.

### Logistic regression (standardised features, scaler fitted on the training part only), threshold 0.5

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            67 |            18 |

Precision **0.9000**, recall **0.2118**, F1 **0.3429**, ROC AUC **0.7901**.

## 4. Ensembles and cross-validation

Test-set metrics at threshold 0.5; ROC AUC mean and standard deviation over 5-fold stratified CV on the training part; training-set AUC and the gap to the CV score.

| model               |   test_precision |   test_recall |   test_f1 |   test_roc_auc |   cv_auc_mean |   cv_auc_std |   train_auc |   train_minus_cv |
|:--------------------|-----------------:|--------------:|----------:|---------------:|--------------:|-------------:|------------:|-----------------:|
| logistic_regression |           0.9000 |        0.2118 |    0.3429 |         0.7901 |        0.7636 |       0.0245 |      0.7867 |           0.0230 |
| random_forest       |           0.9412 |        0.1882 |    0.3137 |         0.7375 |        0.7388 |       0.0199 |      1.0000 |           0.2612 |
| xgboost             |           0.7037 |        0.2235 |    0.3393 |         0.7055 |        0.7220 |       0.0164 |      0.9994 |           0.2774 |

- **logistic_regression**: train AUC 0.7867 vs CV AUC 0.7636, gap 0.0230, so it does not overfit.
- **random_forest**: train AUC 1.0000 vs CV AUC 0.7388, gap 0.2612, so it overfits strongly.
- **xgboost**: train AUC 0.9994 vs CV AUC 0.7220, gap 0.2774, so it overfits strongly.

## 5. Tuning

Scoring metric: **`roc_auc`**. With a 10.7 percent positive rate, accuracy barely moves between models; ROC AUC measures how well the model ranks risky orders above safe ones independent of any threshold, and the threshold is chosen separately with the cost model in section 6.

The grid evaluates **9 combinations** (every combination of {'max_depth': [4, 8, 12], 'min_samples_leaf': [1, 5, 20]}); the randomized search evaluates **20 combinations** sampled from a space of 900. Both use 5-fold stratified CV on the training part.

| search                       | best_params_                                                                                            |   cv_auc |   test_precision |   test_recall |   test_f1 |   test_roc_auc |
|:-----------------------------|:--------------------------------------------------------------------------------------------------------|---------:|-----------------:|--------------:|----------:|---------------:|
| random_forest (GridSearchCV) | {'max_depth': 8, 'min_samples_leaf': 20}                                                                |   0.7635 |           1.0000 |        0.1765 |    0.3000 |         0.7777 |
| xgboost (RandomizedSearchCV) | {'subsample': 0.85, 'n_estimators': 300, 'min_child_weight': 10, 'max_depth': 3, 'learning_rate': 0.01} |   0.7729 |           0.9444 |        0.2000 |    0.3301 |         0.7888 |

Candidates by **cross-validated** AUC (not test score): logistic_regression 0.7636, random_forest (tuned) 0.7635, xgboost (tuned) 0.7729. **Champion: xgboost (tuned).**

## 6. Decision threshold with a cost

Champion probabilities on the test set. Cost = INR 15 per false positive (a proactive check on an order that would not have been refunded) + INR 120 per false negative (a refund that was not prevented).

|   threshold |   TP |   FP |   FN |   TN |   precision |   recall |     f1 |   cost_inr |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-----------:|
|         0.2 |   40 |   66 |   45 |  649 |      0.3774 |   0.4706 | 0.4188 |       6390 |
|         0.3 |   26 |   19 |   59 |  696 |      0.5778 |   0.3059 | 0.4000 |       7365 |
|         0.4 |   20 |    3 |   65 |  712 |      0.8696 |   0.2353 | 0.3704 |       7845 |
|         0.5 |   17 |    1 |   68 |  714 |      0.9444 |   0.2000 | 0.3301 |       8175 |

**Cheapest threshold: 0.2** (total cost INR 6390). It is stored as `RISK_THRESHOLD = 0.2` in `src/predict.py`. This threshold is a decision made on the test set, so the cost at that threshold is slightly optimistic; a separate validation split would give an unbiased estimate.

## 7. Regularization and interpretation

Same standardised data and the same strength C=0.05. Solver `liblinear` is used for both because the default `lbfgs` does not support the L1 penalty.

| penalty   |      C | solver    |   coefficients_exactly_zero |   test_roc_auc |
|:----------|-------:|:----------|----------------------------:|---------------:|
| L2        | 0.0500 | liblinear |                           0 |         0.7949 |
| L1        | 0.0500 | liblinear |                          30 |         0.7965 |

L1 sets **30 of 36** coefficients exactly to zero, removing: `order_hour`, `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `avg_order_value_inr`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_Biryani`, `cuisine_category_Chinese`, `cuisine_category_Desserts`, `cuisine_category_Fast Food`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_0`, `segment_1`, `segment_2`.

Untuned random forest: **out-of-bag score 0.9041** (OOB accuracy). Ten most important features by impurity, next to their permutation importance on the test set (`scoring="roc_auc"`, 10 repeats; for reporting only, nothing is chosen from it):

|                      |   impurity_importance |   permutation_importance_test_auc |
|:---------------------|----------------------:|----------------------------------:|
| delay_ratio          |                0.1077 |                            0.0385 |
| delay_min            |                0.1031 |                            0.0373 |
| actual_delivery_min  |                0.0908 |                            0.0113 |
| value_per_item       |                0.0564 |                           -0.0081 |
| delivery_distance_km |                0.0556 |                           -0.0052 |
| order_value_inr      |                0.0554 |                           -0.0082 |
| customer_tenure_days |                0.0545 |                            0.0016 |
| avg_order_value_inr  |                0.0537 |                           -0.0054 |
| restaurant_rating    |                0.0531 |                            0.0202 |
| promised_eta_min     |                0.0468 |                           -0.0056 |

The top features make business sense: delay (`delay_min`, `delay_ratio`, `actual_delivery_min`) and `restaurant_rating` are exactly the drivers of refunds seen in the EDA. Features with near-zero or negative permutation importance carry no real signal even though impurity ranks them highly because they have many distinct values to split on: `value_per_item`, `delivery_distance_km`, `order_value_inr`, `customer_tenure_days`, `avg_order_value_inr`, `promised_eta_min`.

## 8. Fairness check (city_tier, champion at RISK_THRESHOLD)

| group   |   test_orders |   positives |   predicted_risky_share |   recall |   precision |
|:--------|--------------:|------------:|------------------------:|---------:|------------:|
| Metro   |           634 |          67 |                  0.1167 |   0.4478 |      0.4054 |
| Tier-2  |           166 |          18 |                  0.1928 |   0.5556 |      0.3125 |

Absolute gaps: demographic parity (share predicted risky) **0.0761**, recall **0.1078**, precision **0.0929**.

- Demographic parity gap 0.0761: Tier-2 orders are flagged more often, which follows their genuinely higher delay and refund rate (EDA). Acceptable, because the flag triggers a helpful proactive check, not a penalty.
- Recall gap 0.1078 (higher for Tier-2): not acceptable as it stands, it exceeds 0.10. Mitigation: pick a separate threshold per tier on a validation split so both tiers get the same recall (equal-opportunity post-processing), and re-check once more Tier-2 data is available.
- Precision gap 0.0929 (higher for Metro): acceptable, it is within 0.10.
- These gaps are **indicative only**: Tier-2 has 166 test orders and only 18 positives, so one or two orders move recall by several points.

## 9. Versioning

`models/model_v1.pkl` = best **untuned** baseline by CV AUC (logistic_regression); `models/model_v2.pkl` = champion (xgboost (tuned)). Saved with `joblib` together with the feature list. Registry (`models/model_registry.md`):

| version   | file                | training_data                                                           | model_type                             | key_hyperparameters                                                                                     |   test_roc_auc |   test_f1_at_0.5 | date       |
|:----------|:--------------------|:------------------------------------------------------------------------|:---------------------------------------|:--------------------------------------------------------------------------------------------------------|---------------:|-----------------:|:-----------|
| v1        | models/model_v1.pkl | data/processed/orders_model.csv (80% stratified split, random_state=42) | logistic_regression (untuned baseline) | {'clf__C': 1.0}                                                                                         |         0.7901 |           0.3429 | 2026-12-21 |
| v2        | models/model_v2.pkl | data/processed/orders_model.csv (80% stratified split, random_state=42) | xgboost (tuned) (champion)             | {'learning_rate': 0.01, 'max_depth': 3, 'min_child_weight': 10, 'n_estimators': 300, 'subsample': 0.85} |         0.7888 |           0.3301 | 2026-12-21 |

_Run time of `src/train.py`: 75.9 s._
