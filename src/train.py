"""Part B tasks 2-9: split, baselines, ensembles, tuning, threshold, regularization,
fairness and versioning of the refund-risk model.

Run from the repository root (after python -m src.segments):  python -m src.train
Writes models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md and
docs/modelling_report.md. Every number in the report is printed by this script.
"""
import datetime as dt
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import segments
from src.data import iqr_bounds
from src.predict import RISK_THRESHOLD

RS = 42
TARGET = "refund_requested"
NON_FEATURES = ["order_id", "customer_id", TARGET, "order_date", "city", "city_tier", "cuisine_category",
                "membership_level", "payment_mode", "weather", "distance_band", "segment"]
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
COST_FP, COST_FN = 15, 120
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
SCORING = "roc_auc"


def load_model_table():
    """Read orders_model.csv and one-hot encode the segment column."""
    df = pd.read_csv(segments.ORDERS_MODEL_PATH)
    for k in sorted(df["segment"].unique()):
        df[f"segment_{k}"] = (df["segment"] == k).astype(int)
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]


def split(df):
    feats = feature_columns(df)
    X, y = df[feats].astype(float), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)


def make_models():
    """The three untuned models. Logistic regression is scaled inside a pipeline (fitted on train only)."""
    return {
        "logistic_regression": Pipeline([("scaler", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=2000, random_state=RS))]),
        "random_forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=4, eval_metric="logloss",
                                 random_state=RS, n_jobs=4),
    }


def test_metrics(model, X_te, y_te, threshold=0.5):
    p = model.predict_proba(X_te)[:, 1]
    pred = (p >= threshold).astype(int)
    return {"precision": precision_score(y_te, pred, zero_division=0), "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, p)}


def cm_table(y_true, pred):
    cm = confusion_matrix(y_true, pred)
    return pd.DataFrame(cm, index=["actual 0 (no refund)", "actual 1 (refund)"],
                        columns=["predicted 0", "predicted 1"])


def md(df, **kw):
    return df.to_markdown(**kw)


def main():
    t0 = time.time()
    seg = segments.run(write=True)
    df = load_model_table()
    feats = feature_columns(df)
    X_tr, X_te, y_tr, y_te = split(df)
    R = []  # report lines
    out = R.append

    # ---------------------------------------------------------------- 1 segments
    out("# Modelling report (Part B)\n")
    out("Every number here is printed by `python -m src.segments` and `python -m src.train` "
        "(this report is written by `src/train.py`).\n")
    out("## 1. Customer segments (K-Means on standardised orders_last_90d, avg_order_value_inr, "
        "customer_tenure_days)\n")
    out(f"Customer-level table: **{seg['n_customers']} rows** (one per customer_id), `random_state=42`.\n")
    out(md(seg["scan"], floatfmt=(".0f", ".2f", ".4f")) + "\n")
    scan = seg["scan"]
    out(f"**Chosen K = {segments.CHOSEN_K}.** The silhouette score peaks at K=3 "
        f"({scan.loc[3, 'silhouette']:.4f}, against {scan.loc[2, 'silhouette']:.4f} for K=2 and "
        f"{scan.loc[4, 'silhouette']:.4f} for K=4), so the three clusters are the best separated. The inertia curve has "
        f"its elbow at K=3: inertia falls by {scan.loc[2, 'inertia'] - scan.loc[3, 'inertia']:.1f} from K=2 to K=3 but "
        f"only by {scan.loc[3, 'inertia'] - scan.loc[4, 'inertia']:.1f} from K=3 to K=4, so extra clusters buy little. "
        "Three segments are also easy for care managers to act on.\n")
    out("### Segment profile (customer-level means; refund rate over the segment's orders)\n")
    out(md(seg["profile"], floatfmt=("", "", ".0f", ".2f", ".1f", ".1f", ".2f")) + "\n")
    out("Names: *Loyal frequent* (many orders, long tenure, ordinary basket), *Premium big-basket* "
        "(fewer but expensive orders), *New occasional* (short tenure, few orders). The segment column is joined to "
        "the order table (`data/processed/orders_model.csv`), the mapping is in "
        "`data/processed/customer_segments.csv`, and the fitted scaler and K-Means are in `models/segmenter.pkl`.\n")

    # ---------------------------------------------------------------- 2 split
    out("## 2. Train/test split\n")
    split_tbl = pd.DataFrame({"rows": [len(y_tr), len(y_te)], "refund=0": [(y_tr == 0).sum(), (y_te == 0).sum()],
                              "refund=1": [(y_tr == 1).sum(), (y_te == 1).sum()],
                              "refund_rate_pct": [y_tr.mean() * 100, y_te.mean() * 100]},
                             index=["train (80%)", "test (20%)"])
    out("`train_test_split(test_size=0.2, random_state=42, stratify=refund_requested)`. `segment` is one-hot "
        f"encoded. {len(feats)} feature columns are used (identifiers, the date and the raw text categories are "
        "dropped; `distance_band` is left out because the continuous `delivery_distance_km` carries the same "
        "information).\n")
    out(md(split_tbl, floatfmt=("", ".0f", ".0f", ".0f", ".3f")) + "\n")
    out("Feature columns: " + ", ".join(f"`{c}`" for c in feats) + "\n")

    # ---------------------------------------------------------------- 3 baselines
    always0 = accuracy_score(y_te, np.zeros_like(y_te))
    models = make_models()
    lr = models["logistic_regression"].fit(X_tr, y_tr)
    lr_pred = lr.predict(X_te)
    lr_m = test_metrics(lr, X_te, y_te)
    out("## 3. Baselines and the right metric\n")
    out(f"A model that always predicts \"no refund\" scores **accuracy {always0:.4f}** on the test set. "
        "Because only about 10.7 percent of orders end in a refund, accuracy rewards a model that never flags anything, "
        "even though catching refunds is the whole point; precision, recall, F1 and ROC AUC on the positive class "
        "are the measures that show whether risky orders are actually found.\n")
    out("### Logistic regression (standardised features, scaler fitted on the training part only), threshold 0.5\n")
    out(md(cm_table(y_te, lr_pred)) + "\n")
    out(f"Precision **{lr_m['precision']:.4f}**, recall **{lr_m['recall']:.4f}**, F1 **{lr_m['f1']:.4f}**, "
        f"ROC AUC **{lr_m['roc_auc']:.4f}**.\n")

    # ---------------------------------------------------------------- 4 ensembles + CV
    out("## 4. Ensembles and cross-validation\n")
    rows, fitted = [], {"logistic_regression": lr}
    for name, m in models.items():
        if name != "logistic_regression":
            m.fit(X_tr, y_tr)
            fitted[name] = m
        cv = cross_val_score(make_models()[name], X_tr, y_tr, cv=CV, scoring=SCORING)
        tm = test_metrics(fitted[name], X_te, y_te)
        train_auc = roc_auc_score(y_tr, fitted[name].predict_proba(X_tr)[:, 1])
        rows.append({"model": name, **{f"test_{k}": v for k, v in tm.items()},
                     "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std(), "train_auc": train_auc,
                     "train_minus_cv": train_auc - cv.mean()})
    base = pd.DataFrame(rows).set_index("model")
    out("Test-set metrics at threshold 0.5; ROC AUC mean and standard deviation over 5-fold stratified CV on the "
        "training part; training-set AUC and the gap to the CV score.\n")
    out(md(base, floatfmt=".4f") + "\n")
    for name, r in base.iterrows():
        verdict = "overfits strongly" if r.train_minus_cv > 0.15 else (
            "overfits mildly" if r.train_minus_cv > 0.05 else "does not overfit")
        out(f"- **{name}**: train AUC {r.train_auc:.4f} vs CV AUC {r.cv_auc_mean:.4f}, gap "
            f"{r.train_minus_cv:.4f}, so it {verdict}.")
    out("")
    rf = fitted["random_forest"]

    # ---------------------------------------------------------------- 5 tuning
    out("## 5. Tuning\n")
    out(f"Scoring metric: **`{SCORING}`**. With a 10.7 percent positive rate, accuracy barely moves between models; "
        "ROC AUC measures how well the model ranks risky orders above safe ones independent of any threshold, and "
        "the threshold is chosen separately with the cost model in section 6.\n")
    rf_grid = {"max_depth": [4, 8, 12], "min_samples_leaf": [1, 5, 20]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1, oob_score=True),
                      rf_grid, cv=CV, scoring=SCORING).fit(X_tr, y_tr)
    xgb_space = {"max_depth": [2, 3, 4, 5, 6], "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
                 "n_estimators": [100, 200, 300, 500], "subsample": [0.7, 0.85, 1.0],
                 "min_child_weight": [1, 5, 10]}
    N_ITER = 20
    rs = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=RS, n_jobs=4), xgb_space,
                            n_iter=N_ITER, cv=CV, scoring=SCORING, random_state=RS).fit(X_tr, y_tr)
    grid_n = int(np.prod([len(v) for v in rf_grid.values()]))
    space_n = int(np.prod([len(v) for v in xgb_space.values()]))
    tuned = {"random_forest (GridSearchCV)": gs, "xgboost (RandomizedSearchCV)": rs}
    trows = []
    for name, s in tuned.items():
        tm = test_metrics(s.best_estimator_, X_te, y_te)
        trows.append({"search": name, "best_params_": str(s.best_params_), "cv_auc": s.best_score_,
                      **{f"test_{k}": v for k, v in tm.items()}})
    tune = pd.DataFrame(trows).set_index("search")
    out(f"The grid evaluates **{grid_n} combinations** (every combination of {rf_grid}); the randomized search "
        f"evaluates **{N_ITER} combinations** sampled from a space of {space_n}. Both use 5-fold stratified CV on the "
        "training part.\n")
    out(md(tune, floatfmt=".4f") + "\n")
    cands = {"logistic_regression": (base.loc["logistic_regression", "cv_auc_mean"], lr),
             "random_forest (tuned)": (gs.best_score_, gs.best_estimator_),
             "xgboost (tuned)": (rs.best_score_, rs.best_estimator_)}
    champ_name = max(cands, key=lambda k: cands[k][0])
    champ = cands[champ_name][1]
    out("Candidates by **cross-validated** AUC (not test score): " +
        ", ".join(f"{k} {v[0]:.4f}" for k, v in cands.items()) +
        f". **Champion: {champ_name}.**\n")

    # ---------------------------------------------------------------- 6 threshold
    p_te = champ.predict_proba(X_te)[:, 1]
    th_rows = []
    for t in THRESHOLDS:
        pred = (p_te >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        th_rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                        "precision": precision_score(y_te, pred, zero_division=0),
                        "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
                        "cost_inr": COST_FP * fp + COST_FN * fn})
    th = pd.DataFrame(th_rows).set_index("threshold")
    best_t = float(th["cost_inr"].idxmin())
    out("## 6. Decision threshold with a cost\n")
    out(f"Champion probabilities on the test set. Cost = INR {COST_FP} per false positive (a proactive check on an "
        f"order that would not have been refunded) + INR {COST_FN} per false negative (a refund that was not "
        "prevented).\n")
    out(md(th, floatfmt=(".1f", ".0f", ".0f", ".0f", ".0f", ".4f", ".4f", ".4f", ".0f")) + "\n")
    out(f"**Cheapest threshold: {best_t}** (total cost INR {th.loc[best_t, 'cost_inr']:.0f}). It is stored as "
        f"`RISK_THRESHOLD = {best_t}` in `src/predict.py`. This threshold is a decision made on the test set, so the "
        "cost at that threshold is slightly optimistic; a separate validation split would give an unbiased estimate.\n")
    if abs(best_t - RISK_THRESHOLD) > 1e-12:
        print(f"WARNING: update RISK_THRESHOLD in src/predict.py to {best_t}")

    # ---------------------------------------------------------------- 7 regularization + importances
    out("## 7. Regularization and interpretation\n")
    C = 0.05
    l2 = Pipeline([("scaler", StandardScaler()),
                   ("clf", LogisticRegression(penalty="l2", C=C, solver="liblinear", max_iter=2000))]).fit(X_tr, y_tr)
    l1 = Pipeline([("scaler", StandardScaler()),
                   ("clf", LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=2000))]).fit(X_tr, y_tr)
    c1, c2 = l1["clf"].coef_[0], l2["clf"].coef_[0]
    removed = [f for f, c in zip(feats, c1) if c == 0]
    reg = pd.DataFrame({"penalty": ["L2", "L1"], "C": [C, C], "solver": ["liblinear", "liblinear"],
                        "coefficients_exactly_zero": [int((c2 == 0).sum()), int((c1 == 0).sum())],
                        "test_roc_auc": [roc_auc_score(y_te, l2.predict_proba(X_te)[:, 1]),
                                         roc_auc_score(y_te, l1.predict_proba(X_te)[:, 1])]}).set_index("penalty")
    out(f"Same standardised data and the same strength C={C}. Solver `liblinear` is used for both because the "
        "default `lbfgs` does not support the L1 penalty.\n")
    out(md(reg, floatfmt=".4f") + "\n")
    out(f"L1 sets **{len(removed)} of {len(feats)}** coefficients exactly to zero, removing: " +
        ", ".join(f"`{f}`" for f in removed) + ".\n")
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=RS, n_jobs=1)
    perm_s = pd.Series(perm.importances_mean, index=feats)
    imp_tbl = pd.DataFrame({"impurity_importance": imp, "permutation_importance_test_auc": perm_s[imp.index]})
    out(f"Untuned random forest: **out-of-bag score {rf.oob_score_:.4f}** (OOB accuracy). Ten most important "
        "features by impurity, next to their permutation importance on the test set "
        "(`scoring=\"roc_auc\"`, 10 repeats; for reporting only, nothing is chosen from it):\n")
    out(md(imp_tbl, floatfmt=".4f") + "\n")
    noise = [f for f in imp.index if perm_s[f] <= 0.002]
    out("The top features make business sense: delay (`delay_min`, `delay_ratio`, `actual_delivery_min`) and "
        "`restaurant_rating` are exactly the drivers of refunds seen in the EDA. Features with near-zero or negative "
        "permutation importance carry no real signal even though impurity ranks them highly because they have many "
        "distinct values to split on: " + (", ".join(f"`{f}`" for f in noise) if noise else "none") + ".\n")

    # ---------------------------------------------------------------- 8 fairness
    test_df = df.loc[X_te.index]
    pred_t = (p_te >= best_t).astype(int)
    frows = []
    for g in ["Metro", "Tier-2"]:
        m = (test_df["city_tier"] == g).to_numpy()
        frows.append({"group": g, "test_orders": int(m.sum()), "positives": int(y_te[m].sum()),
                      "predicted_risky_share": pred_t[m].mean(),
                      "recall": recall_score(y_te[m], pred_t[m]),
                      "precision": precision_score(y_te[m], pred_t[m], zero_division=0)})
    fair = pd.DataFrame(frows).set_index("group")
    gaps = (fair.loc["Metro"] - fair.loc["Tier-2"]).abs()
    out("## 8. Fairness check (city_tier, champion at RISK_THRESHOLD)\n")
    out(md(fair, floatfmt=(".0f", ".0f", ".0f", ".4f", ".4f", ".4f")) + "\n")
    out(f"Absolute gaps: demographic parity (share predicted risky) **{gaps.predicted_risky_share:.4f}**, "
        f"recall **{gaps.recall:.4f}**, precision **{gaps.precision:.4f}**.\n")
    out(f"- Demographic parity gap {gaps.predicted_risky_share:.4f}: Tier-2 orders are flagged more often, which "
        "follows their genuinely higher delay and refund rate (EDA). Acceptable, because the flag triggers a helpful "
        "proactive check, not a penalty.")
    for metric in ["recall", "precision"]:
        hi_grp = fair[metric].idxmax()
        ok = gaps[metric] <= 0.10
        out(f"- {metric.capitalize()} gap {gaps[metric]:.4f} (higher for {hi_grp}): "
            + ("acceptable, it is within 0.10." if ok else
               "not acceptable as it stands, it exceeds 0.10. Mitigation: pick a separate threshold per tier on a "
               "validation split so both tiers get the same recall (equal-opportunity post-processing), and "
               "re-check once more Tier-2 data is available."))
    out(f"- These gaps are **indicative only**: Tier-2 has {int(fair.loc['Tier-2', 'test_orders'])} test orders "
        f"and only {int(fair.loc['Tier-2', 'positives'])} positives, so one or two orders move recall by several "
        "points.\n")

    # ---------------------------------------------------------------- 9 versioning
    fence = float(iqr_bounds(pd.read_csv(segments.CLEAN_ORDERS)["order_value_inr"])[1])
    v1_name = base["cv_auc_mean"].idxmax()
    v1 = fitted[v1_name]
    today = dt.date.today().isoformat()
    reg_rows = []
    for ver, name, model in [("v1", f"{v1_name} (untuned baseline)", v1),
                             ("v2", f"{champ_name} (champion)", champ)]:
        tm = test_metrics(model, X_te, y_te)
        joblib.dump({"model": model, "features": feats, "version": ver, "name": name,
                     "high_value_fence": fence, "risk_threshold": best_t}, os.path.join("models", f"model_{ver}.pkl"))
        key = {k: v for k, v in model.get_params().items()
               if k in ("n_estimators", "max_depth", "min_samples_leaf", "learning_rate", "subsample",
                        "min_child_weight", "clf__C")}
        reg_rows.append({"version": ver, "file": f"models/model_{ver}.pkl",
                         "training_data": "data/processed/orders_model.csv (80% stratified split, random_state=42)",
                         "model_type": name, "key_hyperparameters": str(key),
                         "test_roc_auc": round(tm["roc_auc"], 4), "test_f1_at_0.5": round(tm["f1"], 4),
                         "date": today})
    registry = pd.DataFrame(reg_rows)
    with open(os.path.join("models", "model_registry.md"), "w", encoding="utf-8") as f:
        f.write("# Model registry\n\nOne row per saved refund-risk model version. Written by `python -m src.train`.\n\n")
        f.write(registry.to_markdown(index=False) + "\n")
    out("## 9. Versioning\n")
    out(f"`models/model_v1.pkl` = best **untuned** baseline by CV AUC ({v1_name}); `models/model_v2.pkl` = champion "
        f"({champ_name}). Saved with `joblib` together with the feature list. Registry (`models/model_registry.md`):\n")
    out(registry.to_markdown(index=False) + "\n")
    out(f"_Run time of `src/train.py`: {time.time() - t0:.1f} s._\n")

    with open(os.path.join("docs", "modelling_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R))
    print("\n".join(R))


if __name__ == "__main__":
    main()
