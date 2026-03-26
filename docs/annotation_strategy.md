# Annotation Strategy

This document describes how raw badminton video is labeled for use in the offline ML
pipeline. Annotation produces the stroke boundary CSV consumed by Stage 1 (Dataset)
and Stage 3 (Temporal Window Builder).

---

## 1 — Stroke Boundary Labeling

A human annotator watches each recorded video and marks the frame range of every
observable stroke. The output is a CSV file with one row per stroke:

```
video_id, player_id, start_frame, end_frame, stroke_type
rally_01,  P1,        142,         198,        smash
rally_01,  P1,        220,         270,        drop
rally_01,  P2,        280,         330,        clear
```

**Column definitions:**

| Column | Type | Description |
|---|---|---|
| `video_id` | string | Unique identifier matching the video filename (without extension) |
| `player_id` | string | Identifies which player performed the stroke; required for cross-subject evaluation |
| `start_frame` | int | First frame of the stroke preparation phase |
| `end_frame` | int | Last frame of the follow-through phase |
| `stroke_type` | string | One of: `smash`, `drop`, `clear`, `drive`, `net`, `serve` |

**Annotation rules:**
- `start_frame` is the first frame where the player begins loading / preparing the stroke
- `end_frame` is the last frame of visible follow-through before body returns to neutral
- A stroke must be fully visible (no cut-off at video edges) to be included
- Ambiguous strokes (unclear stroke type, obscured racket, two players overlapping)
  are skipped — not labeled as a catch-all category
- Annotation files are versioned (`annotations_v1.csv`, `annotations_v2.csv`) and
  must not be modified in-place after a dataset version is locked

---

## 2 — Sliding Window Label Assignment

The stroke boundary CSV is consumed by `temporal/window_builder.py` (invoked via
`scripts/build_window_dataset.py`) which
applies overlapping sliding windows across the full frame sequence. Each window is
assigned a label using the following deterministic rule:

```
overlap_ratio = (frames in window that fall within a stroke boundary) / window_size

if   overlap_ratio >= 0.50  →  stroke_type = <that stroke's label>
elif overlap_ratio <  0.50  →  stroke_type = "background"
```

**Edge cases:**

| Situation | Outcome |
|---|---|
| Window overlaps exactly one stroke at ≥ 50% | Labeled with that stroke type |
| Window overlaps zero strokes | Labeled `background` |
| Window overlaps two or more strokes at ≥ 50% combined | Flagged `ambiguous`, excluded from training |
| Two strokes of same type overlap the same window at ≥ 50% combined | Labeled with that stroke type (no ambiguity) |

The `background` class is kept in the training set to give classifiers negative
examples. The `ambiguous` flag is written to the window output but excluded upstream
before the feature matrix is built.

**Window parameters** (configurable at build time via CLI arguments):
```json
"windowing": {
  "window_size": 60,
  "stride": 15
}
```

---

## 3 — Annotation Tool

A dedicated annotation script is planned at `tools/annotate.py`.

**Planned behavior:**
- Opens a video file frame-by-frame using OpenCV
- Displays the current frame with overlay showing frame index and any existing
  annotations for that video
- Keyboard shortcuts:
  - `[` — mark current frame as `start_frame`
  - `]` — mark current frame as `end_frame`
  - `1`–`6` — select stroke type (1=smash, 2=drop, 3=clear, 4=drive, 5=net, 6=serve)
  - `Enter` — commit current annotation and advance
  - `Del` — delete last annotation
  - `Space` — advance one frame; hold for playback
  - `q` — quit and save
- Writes completed annotations to the CSV format described in Section 1

> **TODO:** implement `tools/annotate.py`

Until the tool is built, annotations can be produced manually by stepping through the
video in any media player and recording frame numbers in a spreadsheet, then exporting
to the CSV schema above.
