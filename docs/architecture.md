# Offline Temporal ML Pipeline — Architecture

## System Goal

Process recorded badminton video to produce labeled feature datasets, train models
that understand **stroke dynamics and movement quality**, and generate reproducible
evaluation reports.

The pipeline supports multiple analysis tasks over the same feature representation:

| Task | Type | Status |
|---|---|---|
| Stroke type classification | Multi-class | primary |
| Power estimation | Regression / ordinal | planned |
| Technique quality scoring | Regression / ordinal | planned |

Stages 1–4 (data → features) are task-agnostic. Stage 5–6 (model → evaluation) is
instantiated once per task.

Data flow is strictly unidirectional and offline. There is no streaming, no WebRTC,
no realtime inference loop.

---

## High-Level Pipeline

```
Dataset
    ↓
Pose Extraction
    ↓
Temporal Window Builder
    ↓
Feature Engineering
    ↓
ML Model (RandomForest / LogisticRegression / LSTM)
    ↓
Evaluation
```

---

## Stage 1 — Dataset

**Location:** `dataset/`

**Responsibility:**
- Store raw input: recorded video files (.mp4, .avi) with corresponding stroke labels
- Maintain dataset versioning manifest (`dataset/manifest.json`)
- Provide train / validation / test split definitions

**Inputs:** Raw video files + annotation CSV/JSON (stroke boundaries + labels)

**Outputs:** A versioned dataset record consumable by the Pose Extraction stage

**Constraints:**
- Every dataset artifact must carry a version identifier
- Annotation schema supports multiple label columns:
  - `player_id` — required; enables leave-one-player-out cross-subject evaluation
  - `stroke_type` — multi-class categorical (smash, drop, clear, drive, net, serve, …)
  - `power_level` *(optional)* — ordinal 1–5 or continuous
  - `technique_score` *(optional)* — ordinal or continuous quality rating
- At minimum, `stroke_type` must be present; other columns are optional per dataset version
- No dataset mutation after versioning — create a new version instead

---

## Stage 2 — Pose Extraction

**Canonical entrypoint:** `scripts/extract_pose_tensor.py`

**Core implementation module:** `feature_engineering/pose_extractor.py`

**Responsibility:**
- Run a **2D pose estimator** on each frame of a recorded video to extract human
  skeletal keypoints (the specific model — YOLO-Pose, MediaPipe, ViTPose, OpenPose —
  is a configuration choice, not a pipeline constraint)
- Extract per-frame keypoint arrays (x, y, confidence) normalised to the COCO-17
  keypoint schema
- Write frame sequences to a structured intermediate format (e.g., `.npy` or `.parquet`)

**Inputs:** Video file path + dataset manifest entry

**Outputs (canonical artifacts):**
- Pose tensor: `.npy` with shape `(num_frames, 51)` and `float32`
- Global frame index mapping: `.npy` with shape `(num_frames,)` and integer frame ids
- Extraction metadata: `.json` summary (counts, confidence metrics, runtime, config)

**Constraints:**
- The `pose_model` field is recorded in the output so downstream artifacts are
  traceable to the exact estimator used
- Frames with all-zero or all-low-confidence keypoints are flagged, not discarded
  (downstream stages decide how to handle them)
- Pose extraction is run once per video and cached — do not re-run on each experiment

**Pose Tensor Contract (Frozen v1):**
- `pose_tensor.shape = (num_frames, 51)`
- `dtype = float32`
- `NaN allowed`
- `dominant_player_only`
- `0-based frame index`
- `pose_frame_indices.shape = (num_frames,)`
- Row alignment guarantee: `pose_tensor[i]` corresponds to original video frame `pose_frame_indices[i]`

---

## Stage 3 — Temporal Window Builder

**Canonical entrypoint:** `scripts/build_window_dataset.py`

**Core implementation module:** `temporal/window_builder.py`

**Responsibility:**
- Slice a frame sequence into overlapping fixed-length windows using a sliding window
  strategy (stroke-bounded windows are **not** used)
- Assign a label to each window based on overlap with stroke boundary annotations
- Produce a list of windows, each carrying a `labels` dict and its frame slice

**Windowing strategy:**
```
window_size = configurable
stride      = configurable
```

**Label policies:**
- `ratio`: positive when overlap ratio with interval exceeds threshold
- `absolute`: positive when minimum overlap frame count is reached
- `center`: label from center-frame containment using global frame index mapping

**Precedence rule:**
- If multiple intervals match a window center under `center` policy, `smash` takes precedence over `controlled`

**Quality gate (post-label, canonical):**
- Reject window when `NaN ratio > 0.1` or `mean confidence < 0.5`

**Inputs:** Frame sequence (Stage 2 output) + stroke boundary annotations

**Outputs:**
```json
{
  "window_id": "string",
  "player_id": "string",
  "labels": {
    "stroke_type": "smash | drop | clear | drive | net | serve | background",
    "power_level": "float | null",
    "technique_score": "float | null"
  },
  "frames": ["<subset of frame dicts>"]
}
```

---

## Stage 4 — Feature Engineering

**Location:** `feature_engineering/feature_pipeline.py` (to be implemented)

**Responsibility:**
- Take each temporal window and produce features for downstream ML models
- Reuse domain logic from `legacy_runtime/processors/` as read-only feature generators:
  - `kinematics.py` → joint angles and angular velocities per frame
  - `one_euro_filter.py` → temporal smoothing before angle computation
  - `motion_state_machine.py` → phase timing features (IDLE, PREP, BACKSWING, STRIKE durations)
  - `rule_engine.py` → biomechanical ratio flags as binary features
- Expose **two output branches** — the caller selects the branch based on model type:

**Branch A — Classical ML (`build_flat_features`)**
Aggregate temporal signals into per-window scalar statistics:
- Summary statistics: peak, mean, std, percentile range per joint signal
- Phase duration ratios: PREP / BACKSWING / STRIKE / FOLLOW-THROUGH proportions
- Velocity hierarchy indicators: proximal-to-distal ordering compliance
- Temporal relational features (relationships *between* joints over time):
  - `wrist_elbow_peak_lag_ms` — time lag between wrist and elbow velocity peaks
  - `elbow_shoulder_peak_lag_ms` — time lag between elbow and shoulder velocity peaks
  - `kinetic_chain_compliance_ratio` — fraction of frames where wrist > elbow > shoulder speed
  - Phase entry timing per joint (frame offset at 50% of peak velocity)
  - Peak velocity dispersion across the kinetic chain
- **Output shape:** `X_flat → (num_windows, num_features)` — one flat feature dict per window

**Branch B — Deep Learning / Temporal (`build_sequence_tensor`)**
Preserve the full frame-by-frame signal sequence without aggregation:
- Per-frame features: joint angles, angular velocities, phase state encoding, rule flags
- Temporal ordering is preserved — do **not** aggregate or flatten
- **Output shape:** `X_temporal → (num_windows, timesteps, per_frame_features)` — 3-D tensor

**Inputs:** Temporal window (Stage 3 output)

**Outputs:**
- Branch A: flat feature dict (one per window) → stackable into a `(num_windows, num_features)` DataFrame
- Branch B: 3-D `np.ndarray` of shape `(num_windows, timesteps, per_frame_features)`

**Constraints:**
- `feature_pipeline.py` exposes `build_flat_features` and `build_sequence_tensor` as
  separate functions — callers must not mix branches
- Branch A feature names must be human-readable scalars and stable across experiments
- Branch B must not aggregate across the time axis — models that need aggregation use Branch A
- No raw pixel data or frame image tensors enter this stage (keypoints only)

---

## Pipeline Utilities

Three utility modules support safe, reproducible experimentation between Stages 3–5.
All three are **fully implemented** and operate on window dicts or DataFrames.

### `dataset_analysis.py` — Label Distribution Analysis

Run before any model training to measure the class imbalance produced by sliding
windows.

```python
from feature_engineering.dataset_analysis import report_label_distribution, print_distribution_report

report = report_label_distribution(windows)
# report["imbalance_ratio"]  → float (max_stroke_count / min_stroke_count)
# report["class_weights"]    → dict suitable for sklearn class_weight parameter
print_distribution_report(windows)  # human-readable to stdout
```

### `window_sampler.py` — Balanced Sampling

Sliding windows produce far more `background` windows than stroke windows.
Use before feature extraction to balance the dataset.

```python
from feature_engineering.window_sampler import balance_windows

balanced = balance_windows(windows, strategy="combined", seed=42)
# strategies: "undersample" | "oversample" | "combined"
# "combined": undersample background to 2× largest stroke class,
#             then oversample minority strokes to largest stroke class
```

### `group_split.py` — Group-Aware Train/Test Splits

**Never use random splits on window data.** Consecutive windows from the same
video will leak across the split boundary. All splits must be grouped by
`video_id` or `player_id`.

```python
from feature_engineering.group_split import make_group_kfold_splits, leave_one_player_out_splits

# Cross-validation grouped by video — prevents within-video leakage
for fold, (train_idx, val_idx) in enumerate(
    make_group_kfold_splits(df, group_col="video_id", n_splits=5)
):
    ...

# Cross-subject generalization — leave-one-player-out
for player_id, train_df, test_df in leave_one_player_out_splits(df):
    ...
```

**Class weights** from `dataset_analysis` and split configuration are both declared in
`experiments/config_template.json` so they are part of the reproducible run record.

---

## Stage 5 — ML Model

**Location:** `models/` (to be implemented)

**Models (planned, in order of implementation):**

| Model | Rationale |
|---|---|
| `LogisticRegression` | Baseline; interpretable coefficients |
| `RandomForestClassifier` | Feature importance; handles nonlinearity |
| `LSTM` | Captures full temporal dynamics without manual aggregation |

**Inputs:**
- Classical models (LogisticRegression, RandomForest): `X_classical` DataFrame
  `(num_windows × num_features)` + target series `y`
- Temporal models (LSTM): `X_temporal` ndarray
  `(num_windows × timesteps × per_frame_features)` + target series `y`

**Outputs:**
- Trained model artifact (serialized to `experiments/<run_id>/model.pkl` or `.pt`)
- Training log with epoch/step metrics (for LSTM)

**Constraints:**
- Random seed fixed per experiment (configurable, defaults to 42)
- Hyperparameters declared in a manifest file — no magic numbers in code
- Models are not implemented until pipeline stages 1–4 are validated

---

## Stage 6 — Evaluation

**Location:** `experiments/` + `models/evaluator.py` (to be implemented)

**Responsibility:**
- Run held-out test set through trained model
- Compute: accuracy, precision, recall, F1 (per class + macro)
- Produce confusion matrix
- For LSTM: loss/accuracy curves
- For classical models: feature importance rankings
- **Cross-subject generalization:** re-evaluate on a leave-one-player-out split — a model
  trained on all-but-one player evaluated on the held-out player. This is the primary
  test against overfitting to individual movement style.
- **Error analysis:** collect all misclassified windows; log their
  `window_id`, true label, predicted label, and top-3 softmax probabilities. A sample
  of failures is manually reviewed per evaluation run and categorised (e.g., ambiguous
  boundary, occlusion, atypical technique) so errors inform the next feature iteration,
  not just a number on a leaderboard.
- Serialize full report to `experiments/<run_id>/report.json`

**Inputs:** Trained model + test split feature matrix

**Outputs:**
```
experiments/
  <run_id>/
    config.json                      ← hyperparameters + dataset version + pose model
    model.pkl / model.pt             ← serialized model
    report.json                      ← metrics (held-out + cross-subject)
    confusion_matrix.png             ← visualization
    cross_subject_results.json       ← per-player generalization metrics
    feature_importance.png           ← classical models only
    error_analysis.csv               ← misclassified windows + metadata
```

**Constraints:**
- Every evaluation run gets a unique `run_id` (timestamp + model name)
- Results must be reproducible: same config → same metrics
- No evaluation result is overwritten — old runs are archived
- Cross-subject split must be declared in the dataset manifest — not constructed ad-hoc
  inside the evaluator

---

## Experiment Tracking and Data Versioning

Two tools replace the manual `manifest.json`-only approach for production experiment
management. Neither is implemented yet — this section records the decision.

### DVC — Dataset and Artifact Versioning

[Data Version Control](https://dvc.org) tracks large binary artifacts that cannot live
in git:

- Raw video files (`dataset/videos/`)
- Cached pose arrays (`dataset/poses/`)
- Computed feature matrices (`dataset/features/`)

Each artifact gets a `.dvc` pointer file committed to git. Pipeline stages that produce
large outputs (Stage 2 → pose arrays, Stage 4 → feature matrices) will be declared as
DVC pipeline stages so that `dvc repro` can re-run only the changed steps.

> **TODO (Stage 2):** add `# TODO: dvc add <output_path>` after caching pose arrays
> **TODO (Stage 4):** add `# TODO: dvc run -n feature_engineering ...` declaration

### MLflow — Experiment Tracking

[MLflow](https://mlflow.org) logs every `experiments/<run_id>/` run:

- Hyperparameters → `mlflow.log_params(config)`
- Per-epoch metrics → `mlflow.log_metric("val_loss", ...)`
- Artifacts (confusion matrix, feature importance plots, report JSON, model file) →
  `mlflow.log_artifact(...)`

The `run_id` used for the `experiments/` folder is the MLflow `run_id` so that
artifacts on disk and MLflow records remain in sync.

> **TODO (Stage 6):** add `mlflow.start_run()` wrapper around the evaluator entrypoint

### Fallback

`dataset/manifest.json` continues to function as a lightweight fallback for runs that
do not have DVC or MLflow configured. It must remain a valid source of truth for
`video_id`, `dataset_version`, and player split definitions.

---

## Data Contracts Between Stages

```
Stage 1 → Stage 2 : video_path + supervision_csv
Stage 2 → Stage 3 : pose_tensor.npy + pose_frame_indices.npy + extraction_meta.json
Stage 3 → Stage 4 : window dataset artifact (npz) + stats json
Stage 4 → Stage 5 :
  Branch A (classical): X_flat DataFrame (num_windows × num_features) + player_id + target series
  Branch B (temporal):  X_temporal ndarray (num_windows × timesteps × per_frame_features) + player_id + target series
Stage 5 → Stage 6 : trained model + test dataset reference + task name + branch used
```

Each stage must read only from its defined input contract.
No stage reaches into a previous stage's internal state.

---

## Legacy Runtime Relationship

The `legacy_runtime/` folder contains the original realtime pipeline.
Stages 2–4 of this pipeline **reuse** the domain logic from
`legacy_runtime/processors/` as **pure function imports**.

Rules for legacy reuse:
- Import only — do not modify any file under `legacy_runtime/`
- Wrap legacy calls inside feature engineering functions — never expose them directly
- If a legacy module needs adaptation, copy and adapt into `feature_engineering/`

---

## Folder Map

```
AI_BadmintonCoach/
├── dataset/              ← raw videos + annotations + manifest
├── feature_engineering/  ← extraction internals + feature generation utilities
├── temporal/             ← canonical temporal window builder
├── scripts/              ← canonical stage entrypoints for extraction + window build
├── models/               ← model definitions and evaluator
├── experiments/          ← run artifacts (config, model, reports)
├── legacy_runtime/       ← archived realtime system (do not modify)
├── backend/              ← packaging only (pyproject.toml, weights)
├── frontend/             ← untouched React app
└── docs/                 ← this file + VISION.md + legacy docs
```
