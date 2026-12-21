# EDA findings (Part A)

Computed by `python -m src.eda` on `data/processed/orders_clean.csv` (4,000 unique orders, missing values already filled with medians).

## (a) Five-number summary

|                      |   min |     Q1 |   median |     Q3 |     max |   skew |
|:---------------------|------:|-------:|---------:|-------:|--------:|-------:|
| order_value_inr      | 95.00 | 245.00 |   311.00 | 429.00 | 8874.00 |  12.59 |
| delivery_distance_km |  0.40 |   2.40 |     3.70 |   5.40 |   14.00 |   1.06 |
| actual_delivery_min  | 13.00 |  39.00 |    49.00 |  59.00 |  290.00 |   2.60 |
| restaurant_rating    |  2.50 |   3.80 |     4.10 |   4.40 |    5.00 |  -0.14 |

**Most skewed: `order_value_inr` (skewness 12.59).** A handful of very large values (including the injected outliers) form a long right tail that pulls the mean far above the median.

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.

|                      |   lower_fence |   upper_fence |   below |   above |   total_outliers |
|:---------------------|--------------:|--------------:|--------:|--------:|-----------------:|
| order_value_inr      |        -31.00 |        705.00 |       0 |     410 |              410 |
| delivery_distance_km |         -2.10 |          9.90 |       0 |     105 |              105 |
| actual_delivery_min  |          9.00 |         89.00 |       0 |     105 |              105 |
| restaurant_rating    |          2.90 |          5.30 |      23 |       0 |               23 |

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

|                      |   corr_with_refund |
|:---------------------|-------------------:|
| actual_delivery_min  |             0.3323 |
| restaurant_rating    |            -0.1200 |
| order_hour           |             0.0784 |
| items_count          |             0.0503 |
| avg_order_value_inr  |             0.0366 |
| orders_last_90d      |            -0.0364 |
| customer_tenure_days |            -0.0175 |
| delivery_distance_km |             0.0161 |
| promised_eta_min     |             0.0143 |
| customer_age         |            -0.0072 |
| order_value_inr      |             0.0032 |

The strongest linear relationship is with `actual_delivery_min` (0.332): late orders are the main driver of refund requests. Restaurant rating is negatively related (worse food, more refunds).

## (d) Refund rate by group (group-by aggregation)

### By city_tier

| city_tier   |   orders |   refunds |   refund_rate_pct |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.10 |

### By payment_mode

| payment_mode     |   orders |   refunds |   refund_rate_pct |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.10 |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

### By weather

| weather   |   orders |   refunds |   refund_rate_pct |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |

Tier-2 orders are refunded more often (13.10 percent vs 10.05 percent for Metro), and rainy orders more often than clear ones (14.68 vs 9.72 percent); both are consistent with longer delays in those groups. The highest payment-mode rate is `Cash on Delivery` (12.10 percent) and the lowest is `UPI` (10.06 percent); the spread is small, so payment mode is a weak signal on its own.
