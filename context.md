# Context: Implementation Rules for AI Coding Agents

This file captures implementation-level rules learned during development.
It supplements RULES.md (project-level) with code-level invariants.

Any AI agent working on this codebase MUST read this file before writing code.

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
