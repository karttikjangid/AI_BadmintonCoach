# Temporal Badminton Stroke Intelligence — Project Vision

## Strategic Pivot

This project has transitioned from a **realtime Vision Agent coaching system** to an
**offline temporal ML research pipeline**.

The previous direction — live WebRTC streaming, deterministic FSM stroke detection, and
LLM coaching feedback — has served its purpose as a proof-of-concept for signal design.
That code is preserved under `legacy_runtime/` and must not be deleted or modified.

---

## New Project Goal

Build a rigorous, reproducible machine learning pipeline that **understands stroke
dynamics and movement quality** in badminton:

1. Extracts pose sequences from **recorded badminton video datasets**
2. Constructs **temporally-windowed feature representations** of each stroke
3. Generates **biomechanical temporal features** (joint angles, angular velocities,
   kinematic ratios, phase timing)
4. Trains and evaluates **classical and deep ML models** across multiple analysis tasks:
   - **Stroke classification** — multi-class (smash, drop, clear, drive, net, serve, …)
   - **Power estimation** — continuous or ordinal score derived from kinematic signals
   - **Technique scoring** — biomechanical quality metrics per stroke phase
5. Produces **scientifically reproducible** experiment results with versioned artifacts

Not all tasks need to be implemented at once. The pipeline must be structured so that
adding a new task (e.g., power estimation) requires only a new label column and a new
model — not a restructure of stages 1–4.

---

## What This Is

- An **offline research pipeline** operating on pre-recorded video files
- A **feature engineering platform** grounded in the biomechanical signal design
  developed during the realtime phase
- A **multi-task model evaluation framework**: stroke classification, power estimation,
  technique scoring — sharing the same feature pipeline
- A foundation for future publications, datasets, or production deployment

## What This Is Not

- Not a realtime system
- Not a WebRTC or streaming application
- Not a user-facing coaching product (at this stage)
- Not a replacement for the legacy system — the legacy system remains intact

---

## From Legacy to ML Pipeline

The deterministic modules built during the realtime phase
(`processors/kinematics.py`, `processors/motion_state_machine.py`,
`processors/rule_engine.py`, etc.) encode validated domain knowledge about
badminton biomechanics. In the new pipeline, these modules are repurposed as
**feature generators**: they are called once per recorded frame sequence to
produce the numerical feature vectors that feed ML models.

No changes are made to their internal logic. Their outputs become dataset columns.

---

## Pipeline Stages

```
Dataset (labeled video + annotations)
    ↓
Pose Extraction (2D pose estimator on recorded frames)
    ↓
Temporal Window Builder (overlapping sliding windows, stride 15, size 60)
    ↓
Feature Engineering (Branch A: statistics  |  Branch B: temporal tensor)
    ↓
ML Model Training (RandomForest / LogisticRegression / LSTM)
    ↓
Evaluation (accuracy, F1, confusion matrix, cross-subject generalization)
```

See `docs/architecture.md` for detailed stage specifications.

---

## Design Validity

Three principles ground the technical choices made in this pipeline:

1. **Sliding windows enable future realtime deployment.**
   A fixed-size sliding window (60 frames, stride 15) mirrors exactly what a realtime
   system would receive from a camera stream. Features computed on a 60-frame window
   can be replicated in a live context without architectural changes — the offline
   pipeline is a faithful rehearsal of a future production system.

2. **Temporal tensor learning enables deep motion understanding.**
   Preserving the full frame-by-frame sequence for LSTM and future transformer models
   allows learning temporal patterns that hand-crafted statistics cannot capture — e.g.,
   velocity onset ordering, inter-joint phase relationships, and stroke rhythm. Branch B
   of the feature pipeline is designed specifically for this.

3. **Deterministic biomechanical modules remain reusable.**
   The signal processing logic in `legacy_runtime/processors/` encodes validated domain
   knowledge about badminton biomechanics. It is imported as-is into both branches of
   the feature pipeline: as explicit named features in Branch A, and as per-frame input
   channels in Branch B. Expert knowledge is not discarded — it is re-expressed.

---

## Research Questions

**Stroke classification**
1. Can biomechanical temporal features alone reliably classify stroke type across a
   multi-class label set (smash, drop, clear, drive, …) on held-out video?
2. Which feature subset carries the most discriminative power per stroke class?
3. Does an LSTM capturing full temporal dynamics outperform hand-crafted windowed
   features fed to a RandomForest?
4. What is the minimum temporal window length needed for reliable classification?

**Power and movement quality**
5. Do the same kinematic features that separate stroke types also correlate with
   perceived stroke power (e.g., wrist angular velocity peak, shoulder rotation range)?
6. Can a regression or ordinal model estimate a technique quality score from
   biomechanical features alone, without video-level human annotation?

**Generalization**
7. Does a model trained on one player's strokes generalize to a held-out player?
   (Cross-subject generalization — the critical test against overfitting to individual
   movement style.)

---

## Success Criteria

- End-to-end pipeline runs deterministically from raw video to evaluation report
- All experiments are reproducible via fixed random seeds and versioned datasets
- Model evaluation uses proper train/validation/test splits with cross-validation
- Cross-subject generalization is measured via leave-one-player-out evaluation
- Misclassified windows are logged and manually categorised in `error_analysis.csv`
- Feature importance analysis is available for all classical models
- Results are logged to `experiments/` with timestamps and hyperparameter manifests
