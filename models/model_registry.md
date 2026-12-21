# Model registry

One row per saved refund-risk model version. Written by `python -m src.train`.

| version   | file                | training_data                                                           | model_type                             | key_hyperparameters                                                                                     |   test_roc_auc |   test_f1_at_0.5 | date       |
|:----------|:--------------------|:------------------------------------------------------------------------|:---------------------------------------|:--------------------------------------------------------------------------------------------------------|---------------:|-----------------:|:-----------|
| v1        | models/model_v1.pkl | data/processed/orders_model.csv (80% stratified split, random_state=42) | logistic_regression (untuned baseline) | {'clf__C': 1.0}                                                                                         |         0.7901 |           0.3429 | 2026-12-21 |
| v2        | models/model_v2.pkl | data/processed/orders_model.csv (80% stratified split, random_state=42) | xgboost (tuned) (champion)             | {'learning_rate': 0.01, 'max_depth': 3, 'min_child_weight': 10, 'n_estimators': 300, 'subsample': 0.85} |         0.7888 |           0.3301 | 2026-12-21 |
