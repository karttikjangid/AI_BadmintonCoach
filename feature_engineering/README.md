# feature_engineering/

Offline feature extraction pipeline: pose extraction, temporal windowing,
biomechanical feature generation, class balancing, and group-aware splitting.

---

## Modules

| Module | Status | Responsibility |
|---|---|---|
| `pose_extractor.py` | stub planned | Run a 2D pose estimator on recorded video frames; cache per-frame keypoint sequences (COCO-17 schema). Pose model is a config choice — not hardcoded. |
| `window_builder.py` | stub ✓ | Slice frame sequences into **overlapping sliding windows** (default: size=60, stride=15). Labels each window by overlap ratio with stroke boundary annotations. |
| `feature_pipeline.py` | stub ✓ | Two-branch feature API: `build_flat_features` (classical) and `build_sequence_tensor` (temporal). |
| `dataset_analysis.py` | **implemented** | Report window label distribution, imbalance ratio, and suggested class weights. |
| `window_sampler.py` | **implemented** | Balanced sampling: undersample, oversample, and combined strategies. |
| `group_split.py` | **implemented** | Group-aware train/test splits: `GroupKFold`, leave-one-player-out, and video-level splits. |

---

## Two-Branch Feature API (`feature_pipeline.py`)

```
build_flat_features(window)
    → dict[str, float]                              # Branch A — Classical ML
    → stacks into (num_windows, num_features) DataFrame
    → feeds: LogisticRegression, RandomForest

build_sequence_tensor(windows)
    → np.ndarray (num_windows, timesteps, per_frame_features)  # Branch B — Temporal
    → preserves full temporal sequence — do NOT aggregate
    → feeds: LSTM, future transformer models
```

Do not mix branches. A classical model must never receive a sequence tensor as input.

---

## Class Imbalance Handling

Sliding windows produce severe class imbalance. The standard pipeline order is:

```python
from feature_engineering.window_builder    import build_windows
from feature_engineering.dataset_analysis  import print_distribution_report
from feature_engineering.window_sampler    import balance_windows

windows = build_windows(frame_seq, annotations)

# 1. Inspect imbalance before any training
print_distribution_report(windows)

# 2. Balance — combined strategy: undersample background, oversample minority strokes
balanced = balance_windows(windows, strategy="combined", seed=42)
```

Class weights for sklearn models are available from `dataset_analysis.report_label_distribution`
and are also exposed in `experiments/config_template.json` under `"class_weight"`.

---

## Group-Aware Splitting

**Never use random train/test splits** on window data — consecutive windows from the
same video will leak across the split boundary.

```python
import pandas as pd
from feature_engineering.group_split import (
    make_group_kfold_splits,
    leave_one_player_out_splits,
)

df = pd.read_parquet("dataset/features/classical_features.parquet")

# Cross-validation: shuffle at the video level to prevent leakage
for fold, (train_idx, val_idx) in enumerate(
    make_group_kfold_splits(df, group_col="video_id", n_splits=5)
):
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]

# Cross-subject generalization (leave-one-player-out)
for player_id, train_df, test_df in leave_one_player_out_splits(df):
    # train on all other players, evaluate on player_id
    ...
```

---

## Dependency on Legacy Runtime

Both branches of `feature_pipeline.py` import from `legacy_runtime/processors/`:

- `kinematics.py` → joint angles and angular velocities per frame
- `one_euro_filter.py` → temporal smoothing before angle computation
- `motion_state_machine.py` → phase timing features (phase state per frame)
- `rule_engine.py` → binary biomechanical ratio flags per frame

Legacy modules are imported as-is. Do not modify anything under `legacy_runtime/`.
