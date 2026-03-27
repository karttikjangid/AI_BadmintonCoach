# Offline Pipeline Runbook

This runbook defines the canonical, safe workflow for the offline temporal dataset pipeline.

## 1. Canonical Stage Entrypoints

- Stage A (extraction): `scripts/extract_pose_tensor.py`
- Stage B (window dataset build): `scripts/build_window_dataset.py`

## 2. When to Run Which Stage

Run Stage B only when:
- label policy logic changes
- window geometry changes (window size, stride, overlap threshold)
- quality gate thresholds change
- supervision CSV or sampling strategy changes

Run Stage A only when:
- extraction logic changes
- source video changes
- extraction model/device/confidence settings change
- interval padding for extraction changes

Rule: do not re-run extraction for window-only experimentation.

## 3. Canonical Commands

Extraction (example):

```bash
python scripts/extract_pose_tensor.py \
  --video-path data/videos/match_001.mp4 \
  --supervision-csv data/processed/stroke_intervals_match1.csv \
  --padding 80 \
  --output-pose-tensor data/pose_segments/match_001_pose_partial_pad80.npy \
  --output-frame-indices data/pose_segments/pose_frame_indices.npy \
  --output-meta data/pose_segments/match_001_pose_partial_pad80_meta.json
```

Window build (example):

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

Sanity test:

```bash
pytest -q
```

## 4. Runtime Expectations

- Stage A (CPU extraction): minutes-scale runtime on match-length video
- Stage B (window dataset build): seconds-scale runtime for iteration loops
- If Stage B becomes slow, investigate I/O paths and debug-only artifacts first

## 5. Artifact Governance

Canonical outputs:
- `data/pose_segments/` for extraction outputs
- `data/window_datasets/` for stable dataset artifacts
- `data/debug/dataset_stats.json` for canonical stats snapshot

Debug and exploratory outputs:
- must be moved to `data/debug_archive/`
- includes one-off audits, temporary plots, notebook exports, and benchmark scratch files

## 6. Invariants

- Do not modify files under `legacy_runtime/`
- Do not modify model logic during data-pipeline hygiene tasks
- Do not regenerate datasets unless the triggering condition in Section 2 is met
- Keep frame-index alignment contract intact: row `i` in pose tensor maps to row `i` in frame-index array
