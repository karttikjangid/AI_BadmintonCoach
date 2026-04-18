# Learning Badminton Strokes from Pose Sequences: A Temporal ML Pipeline

## 1. Problem Statement

The goal is to classify badminton play into three classes: `smash`, `controlled`, and `background`.

This is a temporal classification problem, not a single-frame recognition problem. A stroke is a short event embedded in long continuous video, and most frames are not part of a target event. Event annotations are sparse and point-like, while model inputs are fixed-length windows. The core engineering task is to transform event supervision into stable, learnable temporal training data.

This project focuses on solving the data construction problem, not just the modeling problem.

## 2. Why This Problem Is Hard

Badminton stroke detection in long-form video is dominated by class imbalance and temporal ambiguity:

- Strokes are brief relative to video duration.
- Event boundaries are noisy at frame-level precision.
- Window models require interval-aware labels, not raw event points.
- A model can appear to train successfully while missing event coverage due to data construction bugs.

The challenge is less about choosing a complex model and more about building the correct temporal data contract.

## 3. Key Challenges

### Event sparsity

In long rally video, smash frames are rare compared with neutral motion and transitions. A naive frame-centric pipeline over-represents background and can collapse minority-class recall.

### Temporal misalignment between supervision and model input

Supervision arrives as event annotations, but training uses windows. If event-to-window mapping is weak, windows around true strokes are labeled as background, introducing systematic label noise.

### Sliding-window labeling failures

Early overlap rules failed to capture enough positive windows for short/high-speed events. Small changes in `window_size`, `stride`, and overlap threshold changed class coverage substantially.

### Event coverage bug during debugging

A key failure mode was seeing only a few smash windows even though many smash events existed in source supervision. Root cause was temporal indexing misalignment between extracted pose rows and original frame indices. After correcting frame-index mapping and window assignment, smash coverage matched supervision expectations.

### Geometry sensitivity

Correct choices for stride, interval padding, and global frame indexing were critical. Without these, the model consumed high-quality tensors but learned from incorrect labels.

## 4. Solution Approach

Pipeline:

`Video -> Pose Extraction (YOLO-Pose keypoints → (T, 51) tensor) -> Temporal Windows -> Feature Engineering -> Classification`

Key design decisions:

- Supervision parsing converts event annotations into intervals suitable for temporal learning.
- Pose extraction writes reproducible tensors and frame-index mappings.
- Sliding-window generation creates fixed-length samples from continuous pose sequences.
- Label assignment supports overlap- and center-based policies to handle short-event alignment.
- Quality gating removes weak windows using confidence and NaN-ratio constraints.

This decoupled design allows fast iteration on windowing/label policy without repeating heavy extraction.

## 5. Dataset Construction
This design avoids treating strokes as single frames and instead models them as short temporal patterns.

Canonical dataset summary:

- Total windows: `2008`
- Unique smash events in supervision: `39`
- Smash windows: `~317`

Multiple windows can represent one event by design. With stride-based sampling, an event interval may be captured by several adjacent windows, which improves coverage and gives the classifier temporal context around impact.

## 6. Modeling

Classical baselines are used to validate learnability before deeper temporal models:

- Logistic Regression
- Random Forest

Per-window features are flattened statistical descriptors over time:

- mean
- std
- max
- min

Train/test split is strictly time-ordered (`first 70% train`, `last 30% test`) to avoid leakage from temporal adjacency.

## 7. Results

Baseline performance on the current canonical dataset:

- Random Forest Accuracy: `~70%`
- Random Forest Macro F1: `~0.67`

Interpretation:

- The model captures discriminative motion patterns from pose sequences.
- Performance is significantly above random baseline, confirming valid supervision.
- Temporal data construction—not model complexity—was the primary driver of performance.

## 8. Visual Results

### Confusion Matrix (Random Forest)

![RF Confusion Matrix](data/results/rf_confusion_matrix.png)

### Feature Importance (Top Features)

![Feature Importance](data/results/rf_feature_importance.png)

## 9. Key Insights

- Temporal labeling strategy matters more than model choice at early stages.
- Correct window geometry and indexing can improve event coverage more than adding model complexity.
- Data quality and supervision alignment are the primary performance drivers.
- Strong debugging instrumentation (coverage audits, policy comparison, frame-index checks) is essential for temporal ML pipelines.

## 10. Future Work

- Scale to multi-video training and evaluation with robust group-aware splits.
- Add deep temporal models (LSTM, Temporal CNN).
- Extend biomechanical feature engineering beyond pose statistics.
- Prepare low-latency inference path for future real-time deployment.

## 11. How to Run

### Build dataset

```bash
python scripts/build_window_dataset.py \
  --pose-tensor data/pose_segments/match_001_pose_partial_pad80.npy \
  --pose-frame-indices data/pose_segments/pose_frame_indices.npy \
  --supervision-csv data/processed/stroke_intervals_match1.csv \
  --window-size 45 \
  --stride 5 \
  --label-policy center \
  --overlap-threshold 0.3 \
  --output-npz data/window_datasets/window_dataset.npz \
  --output-stats-json data/debug/dataset_stats.json
```

Note: do not type angle brackets such as <path> literally in the shell.

### Train baseline model

```bash
python scripts/train_classical_baseline.py
```

Optional references:

- Architecture details: `docs/architecture.md`
- Execution guide: `docs/pipeline_runbook.md`


## Inference (CLI)

A simple CLI tool is provided to run inference on a single window.

### Example

```bash
python scripts/predict_window.py --input-window sample_window.npy
```

## 12. Repository Structure

```text
data_layer/        # supervision parsing (event → interval)
temporal/          # sliding window dataset construction
scripts/           # pipeline entrypoints (extraction, dataset, training)
tests/             # unit tests for core components
data/              # local datasets (not versioned)
```

## Engineering Notes

- Fully deterministic pipeline with decoupled stages
- Heavy pose extraction separated from fast dataset iteration
- Unit-tested supervision parsing and window generation
- Designed for reproducibility and extensibility