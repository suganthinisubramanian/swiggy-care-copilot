# Data audit (Part A)

All numbers below are produced by `python -m src.data` on the committed `data/raw/orders.csv`.

## Raw file

- Shape: **4080 rows x 21 columns**
- Fully duplicated rows: **80**
- Unique orders after removing duplicates: **4000**, distinct customers: **1048**
- Refund rate on unique orders: **10.675 percent** (427 of 4000)

## Data type and missing values per column

|                      | dtype   |   missing_raw |   missing_after_dedup |
|:---------------------|:--------|--------------:|----------------------:|
| order_id             | str     |             0 |                     0 |
| customer_id          | str     |             0 |                     0 |
| order_date           | str     |             0 |                     0 |
| order_hour           | int64   |             0 |                     0 |
| city                 | str     |             0 |                     0 |
| city_tier            | str     |             0 |                     0 |
| cuisine_category     | str     |             0 |                     0 |
| membership_level     | str     |             0 |                     0 |
| payment_mode         | str     |             0 |                     0 |
| weather              | str     |             0 |                     0 |
| items_count          | int64   |             0 |                     0 |
| order_value_inr      | int64   |             0 |                     0 |
| delivery_distance_km | float64 |             0 |                     0 |
| promised_eta_min     | int64   |             0 |                     0 |
| actual_delivery_min  | int64   |             0 |                     0 |
| restaurant_rating    | float64 |           169 |                   165 |
| customer_age         | float64 |           195 |                   189 |
| customer_tenure_days | int64   |             0 |                     0 |
| orders_last_90d      | int64   |             0 |                     0 |
| avg_order_value_inr  | int64   |             0 |                     0 |
| refund_requested     | int64   |             0 |                     0 |

## `df.describe()` of the numeric columns (raw file)

|                      |   count |   mean |    std |    min |    25% |    50% |    75% |     max |
|:---------------------|--------:|-------:|-------:|-------:|-------:|-------:|-------:|--------:|
| order_hour           | 4080.00 |  17.28 |   3.78 |  10.00 |  14.00 |  18.00 |  20.00 |   23.00 |
| items_count          | 4080.00 |   3.59 |   1.58 |   1.00 |   2.00 |   3.00 |   5.00 |    9.00 |
| order_value_inr      | 4080.00 | 397.34 | 370.40 |  95.00 | 244.75 | 312.00 | 430.00 | 8874.00 |
| delivery_distance_km | 4080.00 |   4.13 |   2.37 |   0.40 |   2.40 |   3.70 |   5.40 |   14.00 |
| promised_eta_min     | 4080.00 |  36.51 |   9.92 |  15.00 |  29.00 |  35.00 |  42.00 |   80.00 |
| actual_delivery_min  | 4080.00 |  50.96 |  18.84 |  13.00 |  39.00 |  49.00 |  59.00 |  290.00 |
| restaurant_rating    | 3911.00 |   4.08 |   0.49 |   2.50 |   3.70 |   4.10 |   4.40 |    5.00 |
| customer_age         | 3885.00 |  40.80 |  13.89 |  18.00 |  28.00 |  41.00 |  53.00 |   65.00 |
| customer_tenure_days | 4080.00 | 557.57 | 293.42 |   3.00 | 417.75 | 588.00 | 755.00 | 1309.00 |
| orders_last_90d      | 4080.00 |  10.91 |   5.78 |   1.00 |   5.00 |  13.00 |  15.00 |   22.00 |
| avg_order_value_inr  | 4080.00 | 370.72 | 184.17 | 156.00 | 262.00 | 298.50 | 355.00 |  963.00 |
| refund_requested     | 4080.00 |   0.11 |   0.31 |   0.00 |   0.00 |   0.00 |   0.00 |    1.00 |

## Cleaning choices

1. **Duplicates.** The 80 exact duplicate rows are removed with `drop_duplicates(keep='first')`. They are copies of the same order_id with identical values, so keeping them would double-count those orders in every statistic and could leak the same order into both train and test.
2. **Dates.** `order_date` is text in `DD-MM-YYYY` form. It is parsed with the explicit format `%d-%m-%Y`; letting pandas guess could swap day and month for days 1 to 12.
3. **restaurant_rating** (165 missing after de-duplication) is filled with the **median (4.1)**. Ratings are bounded (2.5 to 5.0) and clipped at both ends, so the median is robust to the pile-up at the bounds, and it is the value a typical restaurant has.
4. **customer_age** (189 missing after de-duplication) is filled with the **median (41)**. Age is a whole-number attribute that is roughly uniform from 18 to 65; the median keeps the fill inside the real range and is not pulled by extreme values. Age is only about 5 percent missing, so the choice has little influence on the models.
5. **Outliers in order_value_inr.** The IQR rule (Q1 - 1.5 x IQR = -31.0, Q3 + 1.5 x IQR = 705.0) marks **410** orders above the upper fence in the new boolean column `is_high_value_order`; none are below the lower fence. This is far more than the 8 injected extreme values, which is expected: order values are log-normal (right-skewed), so the IQR rule also flags genuine large orders from high-spending customers. Deleting them would be **wrong**, because they are real orders with real refund outcomes, and the model must score such orders in production. Flagging keeps the information and lets later models use it.

The cleaned table has **4000 rows**, **0 missing values** and unique order_id = **True**. It is saved to `data/processed/orders_clean.csv`.

## Feature engineering notes (`src/features.py`)

- **distance_band** edges (km): `[0.0, 2.0, 4.0, 7.0, 10.0, 15.0]` with labels `['very_near', 'near', 'medium', 'far', 'very_far']`. The raw distance is clipped to 0.4 to 14 km by the generator, so every row lands in a band (checked in code).
- **membership_level_code** uses the explicit mapping `{'Basic': 0, 'Silver': 1, 'Gold': 2}`. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which puts Gold *between* Basic and Silver. A model reading the code as a number would then learn a wrong order, so the mapping must follow the business order Basic < Silver < Gold.
- **No scaling in `build_features`.** Scaling is fitted later inside the Part B modelling pipeline on the training rows only, so the test rows never influence the scaler's mean and standard deviation and the test score stays honest.
- **Known simplification:** the cleaning statistics (medians, IQR fences) in Part A and the K-Means segmentation in Part B are computed on all rows by design, before the train/test split. This leaks a very small amount of information about the test rows into those features and is accepted as a known simplification.
