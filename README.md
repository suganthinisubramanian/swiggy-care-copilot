# Swiggy Care Copilot

Predict refund risk, triage care tickets and answer from policy, in one Python repository.

## Overview

The Swiggy Care Copilot is a single working system built in six connected Parts on **synthetic** data (it imitates
the structure of a food-delivery care operation; it is not Swiggy's data and contains no real customer information):

| Part | What it does | Main code | Report |
|:-----|:-------------|:----------|:-------|
| A | Audits, cleans and feature-engineers 4,080 raw orders into 4,000 clean ones | `src/data.py`, `src/features.py`, `src/eda.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Segments customers (K-Means) and trains, tunes, thresholds and versions a refund-risk model | `src/segments.py`, `src/train.py`, `src/predict.py` | `docs/modelling_report.md` |
| C | Cleans ticket text and trains two ticket classifiers (TF-IDF + logistic regression, embeddings + PyTorch) | `src/text.py` | `docs/text_report.md` |
| D | Retrieves the right care policy and answers only from it with a deterministic mock LLM | `src/rag.py`, `src/llm.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E | A tool-using care agent with conversation, key-fact and vector memory | `src/tools.py`, `src/memory.py`, `src/agent.py`, `src/agent_eval.py` | `docs/agent_report.md` |
| F | A FastAPI service (`/health`, `/predict-risk`, `/triage`, `/ask`), batch vs real-time scoring, this model card | `app.py`, `src/api_log.py` | `docs/api_log.md` |

Everything runs locally and for free: no API key, paid service or cloud account is used. The "LLM" is the
deterministic function `mock_llm` in `src/llm.py`.

## Setup

Python 3.13 (tested on 3.13.18), CPU only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2` is downloaded once from the public Hugging
Face hub on first use (free, no key) and then cached locally. On macOS, run `brew install libomp` before using
XGBoost.

## How to reproduce

Run these commands from the repository root, in this order. Each regenerates the files listed next to it.

```bash
python src/generate_data.py   # 1. data/raw/orders.csv, tickets.csv, policies.md (fixed seed)
python -m src.data            # 2. data/processed/orders_clean.csv, docs/data_audit.md
python -m src.features        # 3. data/processed/orders_features.csv
python -m src.eda             # 4. docs/eda_findings.md
python -m src.segments        # 5. data/processed/customer_segments.csv, orders_model.csv, models/segmenter.pkl
python -m src.train           # 6. models/model_v1.pkl, model_v2.pkl, model_registry.md, docs/modelling_report.md
python -m src.text            # 7. models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, docs/text_report.md
python -m src.rag             # 8. data/processed/policy_chunks_*.jsonl, docs/rag_report.md
python -m src.agent_eval      # 9. docs/agent_report.md
uvicorn app:app --host 127.0.0.1 --port 8000   # 10. start the API (leave running)
python -m src.api_log         # 11. in a second terminal: docs/api_log.md, data/processed/batch_predictions.csv
```

`python -m src.train` also runs the segmentation step, so step 5 is only needed on its own to inspect it.

## Repository layout

```text
README.md                 this file (overview, setup, results, model card)
requirements.txt          pinned third-party packages
app.py                    Part F: FastAPI app
data/raw/                 orders.csv, tickets.csv, policies.md exactly as the generator writes them (never edited)
data/processed/           every derived file (clean orders, features, segments, model table, policy chunk stores,
                          batch predictions)
notebooks/                optional exploration (not graded, empty)
src/generate_data.py      the given data generator, unchanged
src/data.py               Part A: read_orders, read_tickets, audit_orders, clean_orders, audit report
src/features.py           Part A: build_features
src/eda.py                Part A: EDA findings
src/segments.py           Part B: K-Means customer segments
src/train.py              Part B: split, baselines, ensembles, tuning, threshold, regularization, fairness, registry
src/predict.py            Parts B and F: load_model, predict_one, predict_batch, RISK_THRESHOLD
src/text.py               Part C: clean_text, preprocess, tfidf_manual, classifiers, classify_ticket, embeddings
src/rag.py                Part D: chunkers, cosine_sim, vector store, retrieve, keyword baseline, evaluation
src/llm.py                Part D: build_prompt, mock_llm, answer, MIN_SCORE
src/tools.py              Part E: get_order_details, check_delay_compensation, predict_refund_risk, search_policy
src/memory.py             Part E: Memory (buffer, key facts, vector memory, context-window guard)
src/agent.py              Part E: run_agent (Perceive, Reason, Act, Observe) and the rule table
src/agent_eval.py         Part E: scripted session and scenario evaluation
src/api_log.py            Part F: API request log and batch vs real-time timing
models/                   segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt,
                          model_registry.md
prompts/system_prompt.md  Part D: static part of the prompt
docs/                     data_audit, eda_findings, modelling_report, text_report, rag_report, agent_report, api_log
```

## Versions used

Python 3.13.18 on Linux (CPU). numpy 2.5.3, pandas 3.0.5, scikit-learn 1.7.2, xgboost 3.5.0, torch 2.16.0,
sentence-transformers 6.3.0, transformers 5.27.1, nltk 3.10.4, joblib 1.6.0, tabulate 0.10.0, fastapi 0.168.4,
pydantic 2.14.4, uvicorn 0.58.0, httpx 0.29.0 (all pinned in `requirements.txt`).

The brief's reference run used NumPy 2.5.5 and pandas 3.1.1. With the versions above the generator reproduces the
reference exactly: `orders.csv` has 4,080 rows x 21 columns with 80 exact duplicates (4,000 unique orders, 1,048
distinct customers), 427 refunds (10.675 percent), 169 missing `restaurant_rating` and 195 missing `customer_age`
in the raw file (165 and 189 after de-duplication); `tickets.csv` has 900 rows (150 per category); `policies.md`
has 12 policies. scikit-learn is pinned to 1.7.2 because later releases removed the `penalty` argument of
`LogisticRegression` that the L1/L2 comparison in Part B uses.

## Results summary

Copied from the reports (each report is written by the code that computes it).

| Part | Metric | Value | Source |
|:-----|:-------|:------|:-------|
| B | Champion | XGBoost tuned with RandomizedSearchCV (`models/model_v2.pkl`) | `docs/modelling_report.md` s.5 |
| B | Champion 5-fold CV ROC AUC (training part) | 0.7729 | s.5 |
| B | Champion test ROC AUC | 0.7888 | s.5, s.9 |
| B | Champion test precision / recall / F1 at 0.5 | 0.9444 / 0.2000 / 0.3301 | s.5 |
| B | `RISK_THRESHOLD` (cheapest in the cost table) | 0.2 | s.6 |
| B | Test precision / recall / F1 at 0.2 | 0.3774 / 0.4706 / 0.4188 | s.6 |
| B | Test cost at 0.2 (FP INR 15, FN INR 120) | INR 6,390 (vs INR 8,175 at 0.5) | s.6 |
| B | Always-"no refund" accuracy | 0.8938 | s.3 |
| C | Classifier 1 (TF-IDF + logistic regression) test macro-F1 | 0.9500 | `docs/text_report.md` s.4 |
| C | Classifier 2 (MiniLM embeddings + PyTorch MLP) test macro-F1 | 0.9722 (used for routing) | s.5, s.6 |
| D | hit@1 / hit@3, semantic on section chunks | 10/12 (83.3%) / 11/12 (91.7%) | `docs/rag_report.md` s.4 |
| D | hit@1 / hit@3, semantic on fixed-size chunks | 10/12 (83.3%) / 11/12 (91.7%) | s.4 |
| D | hit@1 / hit@3, keyword baseline | 5/12 (41.7%) / 8/12 (66.7%) | s.4 |
| D | Out-of-scope questions refused (`MIN_SCORE` = 0.2) | 3/3; in-scope wrongly refused: 0 | s.6 |
| E | Scenarios matching the expected result | 8/8 | `docs/agent_report.md` s.6 |

## Model card

**Model.** `models/model_v2.pkl`: an XGBoost classifier (max_depth 3, learning_rate 0.01, 300 trees,
subsample 0.85, min_child_weight 10) predicting `refund_requested` for a delivered order, with
`RISK_THRESHOLD = 0.2`. Baseline `models/model_v1.pkl` is an untuned logistic regression. Served by
`/predict-risk` and the agent tool `predict_refund_risk`.

**Intended use.** Rank delivered orders by the chance that the customer will ask for a refund, so care managers
can check high-risk orders proactively (nightly batch list) and the care agent can prioritise a live chat. It is a
decision-support score. It is **not** meant to deny refunds, judge customers or set compensation (compensation
follows policy P01 exactly, not the model).

**Data.** Entirely **synthetic**: 4,000 unique orders from `src/generate_data.py` (seed 2604), 1,048 customers in
10 Indian cities, January to June 2026, 10.675 percent refunds. Training uses an 80 percent stratified split
(3,200 orders), test 20 percent (800 orders, 85 refunds). Features: delivery delay and ETA, distance, order value
and items, restaurant rating, customer tenure, frequency and spend, membership, date-time, one-hot city tier,
cuisine, payment mode, weather and customer segment.

**Metrics.** Test ROC AUC 0.7888 (5-fold CV on the training part 0.7729). At the deployed threshold 0.2: precision 0.3774,
recall 0.4706, F1 0.4188, cost INR 6,390 on the 800 test orders. Delay (`delay_min`, `delay_ratio`) and restaurant
rating are the strongest signals (impurity and permutation importance agree).

**Fairness findings (Part B, city tier).** At the threshold the share of orders flagged risky is 0.1167 for Metro
and 0.1928 for Tier-2 (gap 0.0761), recall 0.4478 vs 0.5556 (gap 0.1078) and precision 0.4054 vs 0.3125 (gap
0.0929). The higher Tier-2 flag rate follows its genuinely higher delays and refund rate. The recall gap is above
0.10, so a per-tier threshold chosen on a validation split is the proposed mitigation. The Tier-2 test group has
only 166 orders and 18 refunds, so these gaps are indicative only.

**Known limitations.** Synthetic data with a known generating formula, so real-world performance will be lower
and different. Modest discrimination (AUC about 0.79): most refunds are still missed at 0.5, and 62 percent of
orders flagged at 0.2 are false alarms. The threshold was chosen on the test set (no separate validation set), so
the reported cost is slightly optimistic. Cleaning medians, IQR fences and K-Means segments are computed on all
rows before the split (a known simplification). The model uses `actual_delivery_min`, so it can only score an
order after delivery. Unknown customers are assigned a segment by the saved K-Means, which was never validated on
truly new customers.

**Human oversight rule.** The model never rejects or approves a refund by itself. Following policy P12, any order
flagged high risk is reviewed by a care executive before any automatic rejection, and any refund decision above
the P01 compensation must be made by a person. The agent only reports the score.

## Monitoring and retraining

| Signal | How it is measured | Trigger that starts retraining or review |
|:-------|:-------------------|:-----------------------------------------|
| Refund rate | weekly share of delivered orders with `refund_requested = 1` | moves outside 8 to 13.5 percent (training rate 10.675 percent) for two consecutive weeks |
| Delivery delay distribution | weekly median and 90th percentile of `delay_min`; population stability index (PSI) against training | PSI above 0.2, or the 90th percentile shifts by more than 10 minutes |
| Model quality on labelled orders | weekly ROC AUC and recall at `RISK_THRESHOLD` once refund outcomes are known | ROC AUC below 0.74 or recall below 0.40 on at least 500 new orders |
| Ticket category mix | weekly share of each `classify_ticket` category and mean confidence | any category share changes by more than 5 percentage points, or mean confidence drops below 0.80 |
| Fairness | monthly recall and flag-rate gaps between Metro and Tier-2 | recall gap above 0.10 for two months |
| Policy handbook | hash of `data/raw/policies.md` | any change: re-run `python -m src.rag` to rebuild the chunk store (no model retraining needed) |

## Versioning

**Under Git:** all code (`src/`, `app.py`), the prompt (`prompts/system_prompt.md`), the reports (`docs/`),
`requirements.txt`, the model registry (`models/model_registry.md`) and, for this small project, the raw and
processed data and the serialized models (they are small enough and the brief requires them to be in the
repository).

**Under a data-and-model version control system such as DVC (in a real deployment):** `data/raw/`,
`data/processed/`, and the binary models in `models/` (`*.pkl`, `*.pt`). Git would keep only the small `.dvc`
pointer files, which record the content hash of each data and model version, while the large files live in remote
storage.

**Why code alone cannot reproduce a model:** a trained model is a function of the code *and* the exact training
data (plus library versions and seeds). If the data changes, for example new orders arrive or the cleaning
medians move, rerunning the same code produces a different model. Recording the data version (hash) next to each
model version, as DVC does, is what makes `model_v2` reproducible later.

## Responsible AI checklist

| # | Item | Status | Evidence |
|:--|:-----|:-------|:---------|
| 1 | Data representativeness | **not met** | The data is synthetic (`src/generate_data.py`); it cannot represent real customers. Tier-2 cities are only 817 of 4,000 orders. A real deployment would need a sample of real orders. |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md`: 80 duplicates removed, `restaurant_rating` and `customer_age` median-filled with reasons, 410 high-value orders flagged with `is_high_value_order`, not deleted. |
| 3 | Bias evaluated on all groups | met (partly) | `docs/modelling_report.md` s.8: demographic parity, recall and precision for Metro and Tier-2, with a mitigation for the recall gap. Other groups (payment mode, membership) were not evaluated. |
| 4 | Stability under cross-validation | met | `docs/modelling_report.md` s.4-5: 5-fold stratified CV, ROC AUC standard deviation 0.016 to 0.025 for all models. |
| 5 | Explainability | met | `docs/modelling_report.md` s.7: impurity and permutation importance, L1 coefficients; the agent's trace records Thought, Action, Observation for every answer (`docs/agent_report.md`). |
| 6 | Privacy | met | No real personal data; customer IDs are synthetic; no secrets, keys or tokens are in the repository; the service runs on localhost only. |
| 7 | Human oversight for high-risk decisions | met | Model card "Human oversight rule" and policy P12: flagged orders are reviewed by a person; the model never rejects a refund. |
| 8 | Continuous monitoring | met (planned) | "Monitoring and retraining" above lists six signals with triggers; they are a plan, not yet automated. |
