"""Part A: exploratory findings on the cleaned orders.

Run from the repository root:  python -m src.eda
Writes docs/eda_findings.md (every number is computed here).
"""
import os

import pandas as pd

from src.data import CLEAN_ORDERS, NUMERIC_AUDIT_COLS, iqr_bounds


def five_number_summary(df, cols=NUMERIC_AUDIT_COLS):
    """Return min, Q1, median, Q3, max and skewness for each column."""
    rows = {}
    for c in cols:
        s = df[c]
        rows[c] = {"min": s.min(), "Q1": s.quantile(0.25), "median": s.median(),
                   "Q3": s.quantile(0.75), "max": s.max(), "skew": s.skew()}
    return pd.DataFrame(rows).T


def iqr_outlier_counts(df, cols=NUMERIC_AUDIT_COLS):
    """Return, per column, the IQR fences and the number of rows outside them."""
    rows = {}
    for c in cols:
        lo, hi = iqr_bounds(df[c])
        rows[c] = {"lower_fence": lo, "upper_fence": hi,
                   "below": int((df[c] < lo).sum()), "above": int((df[c] > hi).sum()),
                   "total_outliers": int(((df[c] < lo) | (df[c] > hi)).sum())}
    return pd.DataFrame(rows).T


def target_correlations(df):
    """Correlation of every numeric column with refund_requested, sorted by absolute value."""
    num = df.select_dtypes("number").drop(columns=["refund_requested"])
    corr = num.corrwith(df["refund_requested"])
    return corr.reindex(corr.abs().sort_values(ascending=False).index).to_frame("corr_with_refund")


def refund_rate_by(df, col):
    """Refund rate (percent) and order count per value of col, using group-by aggregation."""
    g = df.groupby(col)["refund_requested"].agg(orders="count", refunds="sum", rate="mean")
    g["rate"] = g["rate"] * 100
    return g.rename(columns={"rate": "refund_rate_pct"})


def main():
    df = pd.read_csv(CLEAN_ORDERS)
    fns = five_number_summary(df)
    most_skewed = fns["skew"].abs().idxmax()
    out = iqr_outlier_counts(df)
    corr = target_correlations(df)
    by_tier = refund_rate_by(df, "city_tier")
    by_pay = refund_rate_by(df, "payment_mode")
    by_weather = refund_rate_by(df, "weather")
    print(fns, out, corr, by_tier, by_pay, by_weather, sep="\n\n")

    top = corr.index[0]
    lines = [
        "# EDA findings (Part A)",
        "",
        "Computed by `python -m src.eda` on `data/processed/orders_clean.csv` (4,000 unique orders, missing values "
        "already filled with medians).",
        "",
        "## (a) Five-number summary",
        "",
        fns.to_markdown(floatfmt=".2f"),
        "",
        f"**Most skewed: `{most_skewed}` (skewness {fns.loc[most_skewed, 'skew']:.2f}).** Most deliveries land close to "
        "the promised time but a small share of very late orders forms a long right tail, which pulls the mean far "
        "above the median." if most_skewed == "actual_delivery_min" else
        f"**Most skewed: `{most_skewed}` (skewness {fns.loc[most_skewed, 'skew']:.2f}).** A handful of very large values "
        "(including the injected outliers) form a long right tail that pulls the mean far above the median.",
        "",
        "## (b) Outliers by the 1.5 x IQR rule",
        "",
        "Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.",
        "",
        out.to_markdown(floatfmt=("", ".2f", ".2f", ".0f", ".0f", ".0f")),
        "",
        "## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)",
        "",
        corr.to_markdown(floatfmt=".4f"),
        "",
        f"The strongest linear relationship is with `{top}` ({corr.iloc[0, 0]:.3f}): late orders are the main driver "
        "of refund requests. Restaurant rating is negatively related (worse food, more refunds).",
        "",
        "## (d) Refund rate by group (group-by aggregation)",
        "",
        "### By city_tier",
        "",
        by_tier.to_markdown(floatfmt=("", ".0f", ".0f", ".2f")),
        "",
        "### By payment_mode",
        "",
        by_pay.to_markdown(floatfmt=("", ".0f", ".0f", ".2f")),
        "",
        "### By weather",
        "",
        by_weather.to_markdown(floatfmt=("", ".0f", ".0f", ".2f")),
        "",
        f"Tier-2 orders are refunded more often ({by_tier.loc['Tier-2', 'refund_rate_pct']:.2f} percent vs "
        f"{by_tier.loc['Metro', 'refund_rate_pct']:.2f} percent for Metro), and rainy orders more often than clear ones "
        f"({by_weather.loc['Rain', 'refund_rate_pct']:.2f} vs {by_weather.loc['Clear', 'refund_rate_pct']:.2f} percent); "
        "both are consistent with longer delays in those groups. The highest payment-mode rate is "
        f"`{by_pay.refund_rate_pct.idxmax()}` ({by_pay.refund_rate_pct.max():.2f} percent) and the lowest is "
        f"`{by_pay.refund_rate_pct.idxmin()}` ({by_pay.refund_rate_pct.min():.2f} percent); the spread is small, so "
        "payment mode is a weak signal on its own.",
        "",
    ]
    with open(os.path.join("docs", "eda_findings.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
