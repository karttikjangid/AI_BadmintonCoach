# experiments/

Every ML training run writes its artifacts here under a unique run directory.

## Directory Structure

```
experiments/
└── <run_id>/              ← e.g. 20260313_142500_random_forest
    ├── config.json        ← hyperparameters + dataset version + random seed
    ├── model.pkl          ← serialized sklearn model (or model.pt for LSTM)
    ├── report.json        ← accuracy, precision, recall, F1, per-class metrics
    ├── confusion_matrix.png
    └── feature_importance.png  (classical models only)
```

## run_id Format

`YYYYMMDD_HHMMSS_<model_name>`

Example: `20260313_142500_random_forest`

## Rules

- Never overwrite or delete a completed run directory
- A run is only valid if `config.json` and `report.json` are both present
- Same `config.json` + same dataset version must reproduce the same `report.json`
