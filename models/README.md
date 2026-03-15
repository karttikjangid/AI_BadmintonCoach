# models/

ML model definitions, training scripts, and evaluation utilities.

## Planned Contents

| File | Description |
|---|---|
| `logistic_regression.py` | Sklearn LogisticRegression wrapper + training entrypoint |
| `random_forest.py` | Sklearn RandomForestClassifier wrapper + feature importance |
| `lstm.py` | PyTorch LSTM for sequence classification |
| `evaluator.py` | Evaluation logic: metrics, confusion matrix, report serialization |
| `base.py` | Abstract base class / shared training interface |

## Rules

- Random seed must be read from experiment config, never hardcoded
- All hyperparameters declared in config before training begins
- Models are not implemented until the feature engineering pipeline (Stages 1–4) is validated
