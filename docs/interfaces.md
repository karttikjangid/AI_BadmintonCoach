# Offline Pipeline Interfaces

This document defines canonical interfaces between extraction, window-building,
and downstream modeling. These contracts are implementation-facing and must remain
stable unless architecture documentation is updated first.

## 1. Extraction Outputs (Stage 2)

### Pose Tensor
- Path: configurable `.npy` output from `scripts/extract_pose_tensor.py`
- Shape: `(num_frames, 51)`
- Dtype: `float32`
- Layout: COCO-17 keypoints flattened as `(x, y, confidence)` triplets
- Missing detections: represented by `NaN` values

### Frame Index Mapping
- Path: configurable `.npy` output from `scripts/extract_pose_tensor.py`
- Shape: `(num_frames,)`
- Dtype: integer
- Contract: for each row `i`, `pose_tensor[i]` corresponds to global video frame
  `pose_frame_indices[i]`

### Extraction Metadata
- Path: configurable `.json` output from `scripts/extract_pose_tensor.py`
- Required fields include:
  - `tensor_shape`
  - `tensor_dtype`
  - `total_frames_processed`
  - `frame_indices_count`
  - `detected_frames`
  - `detection_ratio`
  - `mean_confidence`
  - `extraction_runtime_seconds`

## 2. Window Builder Inputs/Behavior (Stage 3)

Canonical entrypoint: `scripts/build_window_dataset.py`

Required inputs:
- `--pose-tensor`
- `--supervision-csv`

Optional input:
- `--pose-frame-indices` (required for global-index-correct `center` policy)

Quality gate defaults:
- reject if `NaN ratio > 0.1`
- reject if `mean confidence < 0.5`

Label policies:
- `ratio`: overlap-ratio thresholding against stroke intervals
- `absolute`: minimum overlap-frame thresholding
- `center`: center frame membership in interval using global frame mapping

Precedence rule:
- For `center` policy, if center frame matches both classes, `smash` overrides `controlled`

## 3. Window Dataset Artifact Contract

Output artifact:
- `.npz` dataset written by `scripts/build_window_dataset.py`

Contract requirements:
- Contains window tensor data and aligned labels
- Label space includes at minimum: `smash`, `controlled`, `background`
- Rows correspond only to windows that pass quality gate

Companion stats JSON:
- `num_windows`
- `class_distribution`
- `mean_nan_ratio_per_window`
- `build_runtime_seconds`
- `config` (window size, stride, policy, thresholds)

## 4. Legacy Runtime Metric Schema

The legacy realtime payload below is retained only as reference and is not the
canonical interface for the offline temporal dataset pipeline:

{
  "classified_shot_type": "smash" | "controlled",
  "peak_elbow_extension_deg": float,
  "wrist_angular_velocity": float,
  "biomechanical_critique": string
}