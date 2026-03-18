# 🏸 Offline Temporal ML Pipeline — Badminton Stroke Classification

Note: If this roadmap conflicts with docs/architecture.md, architecture.md is the source of truth.

## Project Objective

Build a fully reproducible offline temporal machine learning pipeline that:

- Processes recorded badminton videos
- Extracts human pose keypoints using YOLO Pose
- Generates sliding overlapping temporal windows
- Performs biomechanical feature engineering
- Trains both classical ML and deep temporal models
- Tracks dataset versions and experiments rigorously

This is a **research pipeline**, not a realtime system.

---

# 🔒 Locked Architectural Contract

## Problem Formulation

We perform **continuous temporal classification using sliding windows.**

We do NOT use stroke-bounded windows.

Windows are overlapping and labeled:

- stroke classes (smash, drop, clear, drive, net, serve, ...)
- background

---

## Dataset Strategy

### Primary Dataset

- Use ShuttleSet for stroke supervision
- Convert impact frames into stroke intervals

Example:


impact_frame = 200
interval = [170, 230]


### Custom Dataset

- Collect 30–50 badminton clips via yt-dlp
- Annotate stroke intervals manually

Annotation format:


{
"video_id": "...",
"strokes": [
{"label": "smash", "start": 120, "end": 165}
]
}


---

## Pose Extraction Strategy

- Use YOLOv8-Pose / YOLO11-Pose
- Run **offline batch inference**
- NEVER run pose model during training

Pose output saved as:


Parquet frame table

Shape:
(num_frames, num_features)

Example columns:
frame
kp0_x kp0_y kp0_conf
...
kp16_x kp16_y kp16_conf


---

## Temporal Window Specification

Sliding overlapping windows:


window_size = 60 frames
stride = 15 frames


Deep model tensor:


(num_windows, window_size, feature_dim)


Classical ML:


(num_windows, aggregated_feature_dim)


---

## Window Label Resolution Rule

Let:


overlap_ratio =
intersection(window, stroke_interval) / window_size


If:


overlap_ratio ≥ threshold → stroke label
else → background


Threshold tracked as experiment parameter.

---

## Feature Engineering Strategy

Minimal biomechanical signals:

- elbow angle
- shoulder angle
- wrist velocity
- hip-center normalization
- temporal smoothing (simple filter)

Aggregations for classical ML:

- mean
- variance
- max amplitude
- energy

---

## Modeling Strategy

### Classical Baseline

- RandomForest
- LogisticRegression (optional)

Purpose:

- dataset validation
- leakage detection
- feature sanity check

---

### Deep Temporal Model

Primary:

- LSTM

Optional stretch:

- Temporal CNN

NOT required:

- Transformers
- ST-GCN

---

## MLOps Stack

- Git → code versioning
- DVC → dataset + parquet versioning
- MLflow → experiment tracking (local)

---

# 📅 Execution Roadmap (Realistic Timeline)

---

## Phase 0 — Project Bootstrap (2–3 Days)

### Tasks

- Initialize repo
- Setup Python environment
- Initialize DVC
- Create dataset directory structure


dataset/
videos/
annotations/


- Define annotation JSON schema
- Define pose parquet schema
- Write dataset_loader.py skeleton

Deliverable:

- Project compiles
- Dataset contract frozen

---

## Phase 1 — Annotation Infrastructure (4–5 Days)

### Tasks

- Build lightweight OpenCV annotation tool

Features:

- frame stepping
- mark stroke start
- mark stroke end
- save JSON

- Annotate ~30 clips

- Compute dataset metadata:


video_id
fps
duration
num_strokes


Deliverable:

- Annotated dataset_v0

---

## Phase 2 — Pose Extraction Pipeline (4–6 Days)

### Tasks

- Implement batch YOLO inference script
- Process videos sequentially
- Save frame keypoints to Parquet

VERY IMPORTANT:

- deterministic ordering
- handle missing detections
- log extraction stats

Deliverable:


pose_dataset_v1/
video_001.parquet
video_002.parquet


Tracked via DVC.

---

## Phase 3 — Sliding Window Dataset Builder (4 Days)

### Tasks

- Implement sliding window generator
- Implement overlap-based labeling
- Generate background windows explicitly

Create frozen dataset:


dataset_windows_v1/
windows.parquet
labels.parquet
metadata.json


Perform distribution analysis:

- class balance
- window counts
- overlap histogram

Deliverable:

- Training-ready dataset version

---

## Phase 4 — Feature Engineering (3–4 Days)

### Tasks

- Compute joint angles
- Compute velocities
- Normalize coordinates
- Build aggregation functions

Export:


features_flat.parquet
features_sequence.parquet


Deliverable:

- deterministic feature pipeline

---

## Phase 5 — Classical Baseline Modeling (3 Days)

### Tasks

- Implement GroupKFold split by video_id
- Train RandomForest
- Evaluate:

- accuracy
- balanced accuracy
- confusion matrix

Log experiment in MLflow.

Sanity Checks:

- accuracy too high → leakage
- accuracy too low → feature issue

Deliverable:

- baseline performance report

---

## Phase 6 — Deep Temporal Modeling (4–5 Days)

### Tasks

- Format tensors:


(N, T, F)


- Implement PyTorch Dataset + DataLoader
- Train LSTM

Add:

- early stopping
- class weighting
- validation curves

Compare with baseline.

Deliverable:

- temporal model metrics

---

## Phase 7 — Analysis + Documentation (3 Days)

### Tasks

- Error analysis
- Feature importance interpretation
- Model comparison
- Architecture diagram

Write README sections:

- pipeline overview
- dataset strategy
- temporal modeling design
- leakage prevention strategy
- experiment insights

Deliverable:

- Resume-ready ML research project

---

# ✅ Definition of Success

Project is successful if:

- Pipeline is fully reproducible
- Dataset versions tracked via DVC
- Window labeling mathematically defined
- Leakage prevented using Group splits
- Classical baseline established
- Temporal model improves performance
- Clear experiment insights documented

NOT required:

- SOTA accuracy
- transformer implementation
- massive dataset scale

Engineering rigor > model complexity.

