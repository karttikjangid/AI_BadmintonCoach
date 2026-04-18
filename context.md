# Context: Implementation Rules for AI Coding Agents

This file captures implementation-level rules learned during development.
It supplements RULES.md (project-level) with code-level invariants.

Any AI agent working on this codebase MUST read this file before writing code.

---

## 0. Documentation Source-of-Truth Matrix

When documentation conflicts exist, use this order:

| Topic | Authoritative file |
|---|---|
| Scope and non-negotiable constraints | `RULES.md` |
| System architecture and stage contracts | `docs/architecture.md` |
| Execution sequence and milestones | `docs/Roadmap.md` |
| Operational commands and safe workflow | `docs/pipeline_runbook.md` |
| Historical and milestone log | `context.md` |

Deprecated planning docs must not be used for implementation decisions.

---

## 1. Module Separation

### _extract_right_arm() is PURE ACQUISITION
- Returns raw keypoint coordinates only.
- No filtering, no smoothing, no transformation.
- Reason: keeps acquisition separate from signal processing.

### Filtering happens in process_frame() ONLY
- process_frame() calls _extract_right_arm() → gets raw data.
- process_frame() then applies OneEuroFilter to raw data.
- This allows raw vs smoothed comparison for debugging.

---

## 2. Timestamp Discipline

### One timestamp per frame, shared across all filters
- Call `time.perf_counter()` ONCE at the start of process_frame().
- Pass the SAME timestamp to all filter instances for that frame.
- NEVER call perf_counter() per-keypoint or per-axis.
- Reason: prevents time drift between filters; keeps derivatives stable.

---

## 3. Missing Keypoint Safety

### Low-confidence keypoints must NOT enter the filter
- If confidence < MIN_KEYPOINT_CONF for any keypoint:
  - Do NOT pass it to the filter.
  - Do NOT pass None/zero to the filter.
  - Do NOT reset filter state.
  - Simply skip smoothing for that keypoint in that frame.
- Reason: garbage input corrupts filter memory and causes instability.

---

## 4. Data Flow Contract

```
process_frame(frame)
    │
    ├─ YOLO inference → result
    ├─ _extract_right_arm(result) → raw_pose_data (pure, unfiltered)
    ├─ _apply_smoothing(raw_pose_data, timestamp) → smoothed_pose_data
    ├─ _print_keypoints(raw_pose_data, smoothed_pose_data)
    └─ return (annotated_frame, smoothed_pose_data)
```

Each step is a separate method. No step may merge responsibilities.

---

## 5. OneEuroFilter Contract

- Input: `(value: float, timestamp: float)` → Output: `float`
- One filter instance per axis (x, y) per keypoint.
- 3 keypoints × 2 axes = 6 filter instances.
- Filter is stateful — holds previous value and derivative.
- Filter must NOT be called with fabricated or zero values.

---

## 6. File Ownership

| File | Responsibility | May NOT contain |
|---|---|---|
| `one_euro_filter.py` | Pure 1€ filter math | YOLO imports, keypoint logic |
| `motion_analyzer.py` | Frame orchestration | Filter math, angle math, FSM |
| `main.py` | Webcam loop only | Processing logic, filter logic |

---

## 7. Performance Constraints (from RULES.md)

- Target: 15 FPS
- Filter + angle computation: sub-millisecond
- No file I/O, database, or large logging inside frame loop
- No blocking operations in frame loop

---

## 8. Future Modules (NOT YET IMPLEMENTED)

These will be added as separate files. Do NOT merge them into existing files:

| Module | File | Purpose |
|---|---|---|
| KinematicsModule | `kinematics.py` | Joint angles + angular velocities |
| MotionStateMachine | `state_machine.py` | FSM for stroke phase detection |
| RuleEngine | `rule_engine.py` | Deterministic shot classification |
| LLMToolInterface | `llm_interface.py` | Structured JSON → Gemini |

---

## 9. Git Discipline

- Commit BEFORE starting a new phase.
- Commit AFTER phase works.
- If something breaks → revert immediately, do not stack fixes.

---

## 10. SDK Migration Invariants (Phase 3.5)

- Runtime orchestration now targets Vision Agents SDK architecture.
- `motion_analyzer.py` composes `YOLOPoseProcessor` from `vision_agents.plugins.ultralytics`.
- `one_euro_filter.py` and `kinematics.py` math must remain unchanged.
- Temporary local mode is allowed until Stream Edge wiring is enabled:
  - Agent is instantiated (`edge=None`, `llm=None`, `processors=[MotionAnalyzerProcessor]`)
  - Webcam frames are processed locally through SDK YOLO helper APIs.
- No FSM, RuleEngine, or LLM logic may be introduced during this migration stage.

---

## 11. Stage-2 Offline Pose Probe (Array-First)

### What the Stage-2 probe does
- Reads `data/videos/match_001.mp4`.
- Runs YOLO pose inference on the first 120 frames only (probe mode).
- Selects one `dominant_player_only` pose per frame.
- Writes probe artifacts:
  - `data/pose_samples/match_001_probe.npy`
  - `data/pose_samples/match_001_probe_meta.json`
  - `data/pose_samples/debug_frames/` (10 overlay images)

### Tensor schema produced by probe
- `pose_tensor.shape = (num_frames_processed, 51)`
- Layout: COCO-17 keypoints flattened as `(x, y, confidence)` for each keypoint index 0..16.
- `dtype = float32`
- Missing detections are represented as `NaN` values (no zero-filling).
- Frame indexing is 0-based and row-aligned with processed frame order.

### Next intended step
- Promote probe to configurable Stage-2 extraction over full videos while preserving the same tensor contract.
- Keep Stage-3/Stage-4 interfaces aligned to the array-first contract to avoid schema churn.

### Stroke-frame detectability update
- A stroke-centered probe was run using `data/processed/stroke_intervals_match1.csv` and the first `smash` interval center frame.
- Selected center frame: `8621` (derived from `start_frame/end_frame` interval center).
- Sampled 10 centered frames: `8616..8625`.
- Result: players are detectable at stroke frames (detections in all sampled frames).

### Recommended frame filtering strategy
- Keep the intro probe for smoke testing only; do not use early intro frames as quality signal.
- For Stage-2 validation and debugging, sample frames around supervision labels first:
  - Prefer `smash` centers (interval midpoint) and add symmetric context windows (e.g., 10 frames).
  - Track per-frame `number_of_detections` and `mean_keypoint_confidence` before tensor export.
- Gate tensor-writing runs with a precheck threshold:
  - Require a minimum detected-frame ratio in sampled stroke windows before large extraction runs.
  - If the ratio is below threshold, adjust sampling region/model settings before proceeding.

## 12. Stage-2 Supervision-Guided Partial Pose Dataset Slice

### What this extraction did
- Source supervision intervals: `data/processed/stroke_intervals_match1.csv`.
- Expansion rule: each interval expanded by `+-50` frames.
- Merge rule: overlapping or adjacent expanded intervals merged into contiguous spans.
- Frame processing scope: only merged-span frames were processed (not full-video extraction).

### Artifacts produced
- `data/pose_segments/match_001_pose_partial.npy`
- `data/pose_segments/match_001_pose_partial_meta.json`

### Tensor meaning (contract remains array-first)
- `pose_tensor.shape = (9708, 51)` and `dtype = float32`.
- Rows correspond to processed frame indices from merged supervision-guided spans, in ascending order.
- One dominant player pose per row, flattened as COCO-17 `(x, y, confidence)` triplets.
- Missing detections stay as all-`NaN` rows (no zero-filling).

### Run metrics (match_001 partial slice)
- `total_frames_processed = 9708`
- `detection_ratio = 0.997219` (9681 detected frames)
- `mean_confidence = 0.8268257355235318`
- `extraction_runtime_seconds = 797.519`

### Next step
- Run pose quality analysis on the partial tensor before scaling to full-match extraction:
  - inspect confidence distribution tails,
  - detect outlier keypoints/jitter windows,
  - verify label-aligned temporal coverage quality.

## 13. Pose Quality Report (Notebook Baseline)

### Notebook artifact
- `feature_engineering/pose_quality_report.ipynb` created for pre-windowing signal quality checks.

### Core findings on `match_001_pose_partial.npy`
- `total_frames = 9708`
- `overall_nan_ratio = 0.002781`
- `max_nan_block = 8` (longest consecutive all-NaN frame run)
- `mean_velocity = 56.091385` using `||pose[t] - pose[t-1]||` on NaN-filled vectors.

### Additional quality observations
- Frame-level mean confidence is strong (`~0.8268`), consistent with extraction meta.
- Confidence distribution is skewed high: median around `0.971`, 90th percentile around `0.9967`.
- Sliding window NaN ratio (`window=64`) has low average (`~0.0028`) with localized worst case up to `0.15625`.

### Recommendation for dataset construction
- The partial pose tensor is suitable to proceed to window dataset construction.
- Keep a lightweight quality gate during windowing:
  - track per-window NaN ratio,
  - optionally drop or flag windows near localized NaN spikes,
  - retain velocity sanity checks to catch abrupt artifacts.

## 14. First Real Temporal Window Dataset

### Build configuration used
- Pose tensor source: `data/pose_segments/match_001_pose_partial.npy`
- Supervision intervals: `data/processed/stroke_intervals_match1.csv`
- Sliding windows: `window_size=60`, `stride=15`
- Labeling: existing overlap logic from `temporal/window_builder.py` (`overlap_threshold=0.5`, ratio policy)
- Quality gate (post-label): reject window if `NaN ratio > 0.1` OR `mean confidence < 0.5`

### Artifact saved
- `data/window_datasets/match_001_windows_real.npz`

### Dataset scale and quality
- Pre-gate windows: `644`
- Post-gate windows: `610`
- Rejected by quality gate: `34`
- Post-gate tensor shape: `(610, 60, 51)`
- `mean_nan_ratio_per_window = 0.001967`

### Class balance observations (post-gate)
- `smash: 3` (`~0.49%`)
- `controlled: 25` (`~4.10%`)
- `background: 582` (`~95.41%`)
- The first real dataset is strongly background-dominant and rare-class sparse.

### Recommendation
- Dataset is valid for pipeline continuity and shape/IO integration tests.
- For training readiness, plan class rebalancing/sampling in a subsequent step (without changing feature definitions yet).

## 15. Window Dataset Diagnostics (Visualization Step)

### Diagnostics run on saved dataset
- Source dataset: `data/window_datasets/match_001_windows_real.npz`
- Timeline plot (`window_index` vs encoded label) confirms sparse positives concentrated in a narrow index region.
- Class counts:
  - `background: 582`
  - `controlled: 25`
  - `smash: 3`
- Class percentages:
  - `background: 95.41%`
  - `controlled: 4.10%`
  - `smash: 0.49%`
- Histogram of window mean confidence: bulk near high-confidence region (`~0.85–0.91`) with a low-confidence tail.
- Histogram of window NaN ratio: most windows near `0.0`, few windows near the gate boundary (`~0.1`).

### Class sparsity observations
- Positive classes are highly sparse, especially `smash`, and are temporally clustered.
- Current dataset is useful for integration testing but is class-imbalanced for robust supervised training.

### Tuning recommendation (windowing parameters)
- `window_size=60` with `overlap_threshold=0.5` is likely conservative for rare short events.
- For better positive coverage in the next iteration, likely tune one or both:
  - reduce `window_size` (for example to `45` or `30`) to reduce background dilution,
  - or reduce overlap threshold (for example toward `0.35–0.4`) to admit more borderline positive windows.
- Keep quality gate unchanged while tuning windowing parameters to preserve signal quality.

## 16. Window Geometry Sweep Report

### Sweep executed
- Parameters swept with fixed `stride=15`:
  - `window_size ∈ {30, 45, 60}`
  - `overlap_threshold ∈ {0.3, 0.4, 0.5}`
- Quality gate kept unchanged:
  - reject if `NaN ratio > 0.1` or `mean confidence < 0.5`
- Outputs generated per configuration under `data/window_datasets/` and consolidated report saved to:
  - `data/window_datasets/window_geometry_report.csv`

### Key report observations
- Best positive density (`positive_ratio`) occurs at:
  - `window_size=45`, `overlap_threshold=0.3`
  - `total_windows=604`, `smash=3`, `controlled=26`, `background=575`
  - `positive_ratio=0.048013`
- Highest window count is at `window_size=60` (`610` windows), but with lower/equal positive density for all overlap thresholds.
- For `window_size=30`, changing overlap threshold from `0.3` to `0.5` did not change class counts in this dataset slice.

### Best geometry candidate
- **Selected candidate:** `window_size=45`, `overlap_threshold=0.3`, `stride=15`.

### Tradeoff reasoning (positive density vs window count)
- `45/0.3` gives the highest positive density while keeping near-max dataset size.
- Compared with `60/0.3`, it achieves the same positive count (`29`) with fewer total windows (`604` vs `610`), reducing background-only dilution.
- This makes `45/0.3` the strongest current balance for downstream dataset construction without changing quality filtering.

## 17. Center-Policy Labeling Experiment (Match 001)

### Scope and constraints
- Added a new window labeling policy: `label_policy="center"`.
- Extraction pipeline was not changed.
- Quality gate was not changed (`NaN ratio <= 0.1`, `mean confidence >= 0.5`).
- No model training was run.

### Experiment configuration
- Shared geometry for both policies:
  - `window_size=45`, `stride=15`
- Ratio baseline setting:
  - `label_policy="ratio"`, `overlap_threshold=0.3`
- Center setting:
  - `label_policy="center"` using center-frame containment rule:
    - center in smash interval -> `smash`
    - else center in controlled interval -> `controlled`
    - else -> `background`

### Outputs
- Center dataset artifact:
  - `data/window_datasets/match_001_windows_center_policy.npz`
- Policy comparison summary:
  - `data/debug/label_policy_comparison_match1.csv`

### Label count comparison
- `ratio_pre_gate`: `smash=3`, `controlled=27`, `background=615`
- `ratio_post_gate`: `smash=3`, `controlled=26`, `background=575`
- `center_pre_gate`: `smash=6`, `controlled=22`, `background=617`
- `center_post_gate`: `smash=6`, `controlled=21`, `background=577`

### Effect on positive density
- Post-gate ratio positive density: `(3 + 26) / 604 = 0.048013`.
- Post-gate center positive density: `(6 + 21) / 604 = 0.044702`.
- Net effect: center policy doubled smash windows (`3 -> 6`) but reduced controlled windows enough that total positive density decreased slightly (`0.048013 -> 0.044702`).

## 18. Milestone Achieved — Temporal Dataset Ready for Modeling

### Dataset size (canonical build)
- Canonical dataset artifact: `data/window_datasets/window_dataset.npz`.
- Total windows: `2008`.
- Class distribution: `smash=317`, `controlled=993`, `background=698`.

### Smash event coverage
- Smash diversity audit (global-index corrected): `317` smash windows mapped across `39` unique smash events.
- Average smash windows per covered event: `8.13`.
- Coverage report artifact: `data/debug_archive/smash_event_diversity_v2.csv`.

### Decoupled pipeline design (canonical flow)
- Stage A (extraction only): `scripts/extract_pose_tensor.py` writes pose tensor + frame-index mapping.
- Stage B (window build only): `scripts/build_window_dataset.py` consumes saved extraction outputs and builds temporal windows.
- Iteration rule: run Stage B for window/labeling changes; rerun Stage A only when extraction inputs or extraction logic change.

## 19. Milestone Achieved — Temporal Dataset Ready

### Snapshot
- Dataset size: `2008` windows.
- Class distribution: `smash=317`, `controlled=993`, `background=698`.
- Smash event coverage: all `39` smash events represented in the window dataset.

### Pipeline status
- Pipeline is decoupled:
  - `scripts/extract_pose_tensor.py` (heavy extraction stage)
  - `scripts/build_window_dataset.py` (fast windowing stage)
- Pipeline is reproducible:
  - deterministic labeling and quality gate rules
  - stable dataset stats persisted in `data/debug/dataset_stats.json`
