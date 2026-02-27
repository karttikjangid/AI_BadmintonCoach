# 🏸 Real-Time Badminton Shot Validator
## Architectural Blueprint

---

# 1️⃣ SYSTEM GOAL

Build a real-time system that:

- Detects overhead badminton strokes from live video
- Classifies stroke as:
  - "smash"
  - "controlled"
- Generates coaching feedback using Gemini via tool calling

Constraints:
- Deterministic motion detection
- No ML training
- Real-time capable
- Modular (SOLID principles)
- LLM used only for interpretation

---

# 2️⃣ HIGH-LEVEL PIPELINE

WebRTC Stream
    ↓
YOLO Pose Extraction
    ↓
Temporal Smoothing (One Euro Filter)
    ↓
Kinematic Module (Angles + Angular Velocities)
    ↓
Finite State Machine (Phase Detection)
    ↓
Deterministic Rule Engine (Shot Classification)
    ↓
Tool Call Payload (Structured JSON)
    ↓
Gemini LLM (Coaching Feedback)
    ↓
Frontend Display

Data flow is strictly unidirectional.

---

# 3️⃣ MODULE RESPONSIBILITIES

## 3.1 YOLOPoseProcessor (SDK Built-in)

Responsibility:

Receive video frames

Run YOLO pose inference

Extract human keypoints

Provide pose data to downstream processors

This processor is provided by Vision Agents SDK.
We do not implement custom pose detection.

Output:
Raw pose keypoints per frame.

No filtering.
No classification.
No modification of SDK processor.

## 3.2 MotionAnalyzerProcessor (Custom)

Responsibility:
- Receive pose data from YOLOPoseProcessor
- Apply temporal smoothing
- Compute joint angles and angular velocities
- Update finite state machine
- Trigger deterministic classification
- Call LLM tool on STRIKE completion

Internally uses:
- OneEuroFilter
- KinematicsModule
- MotionStateMachine
- RuleEngine

External interface:
- Receives pose keypoints
- Emits tool call payload
- Emits debug metrics for frontend

This is the only custom processor in the system.

All deterministic motion logic lives inside this processor.

This aligns with the Vision Agents SDK processor chaining pattern.

## 3.3 OneEuroFilter

Responsibility:
- Smooth x/y streams independently
- Reduce jitter
- Preserve fast motion

Input:
Raw coordinates

Output:
Filtered coordinates

Parameters:
- min_cutoff
- beta

---

## 3.4 KinematicsModule

Responsibility:
- Compute 2D joint angles using atan2 method
- Compute:
  - Shoulder flexion angle
  - Elbow flexion angle
  - Wrist proxy angle
- Compute angular velocities:
  ω = Δθ / Δt

Output:
{
  shoulder_angle,
  elbow_angle,
  wrist_angle,
  shoulder_velocity,
  elbow_velocity,
  wrist_velocity,
  timestamp
}

No classification logic.

---

## 3.5 MotionStateMachine

States:
- IDLE
- PREPARATION
- BACKSWING
- STRIKE
- FOLLOW_THROUGH

Transitions triggered by:
- Shoulder elevation threshold
- Elbow velocity sign change
- Wrist velocity peak
- Timeout or shoulder drop

Output:

{
  classified_shot_type: "smash" | "controlled",

  metrics: {
      peak_elbow_extension_deg: float,
      peak_wrist_velocity: float,
      follow_through_displacement: float
  },

  deviations: [string]
}

RuleEngine must evaluate biomechanical deviations
relative to predefined ideal thresholds.

Examples of deviation flags:
- low_elbow_extension
- weak_wrist_acceleration
- limited_follow_through
- early_shoulder_drop

LLM interprets deviations.
LLM does NOT detect deviations.

---

## 3.6 RuleEngine

Responsibility:
- Receive peak metrics from STRIKE phase
- Apply deterministic rules

SMASH if:
- High wrist velocity
- Wrist > Elbow > Shoulder velocity hierarchy
- Near max elbow extension
- Significant follow-through displacement

CONTROLLED otherwise.

Output:
{
  classified_shot_type,
  peak_elbow_extension_deg,
  peak_wrist_velocity,
  biomechanical_critique
}

No natural language generation.

Signal Priority Hierarchy:

1. Wrist angular velocity (primary indicator)
2. Elbow angular velocity (fallback if wrist unstable)
3. Shoulder rotation magnitude (secondary fallback)

If wrist signal reliability drops below confidence threshold,
RuleEngine must automatically fallback to elbow-based classification.

System must degrade gracefully to Smash vs Non-Smash
if fine-grained classification becomes unstable.

---

## 3.7 LLM Tool Interface

Tool name:
provide_coaching_feedback

Input schema:
{
  classified_shot_type: string,
  peak_elbow_extension_deg: number,
  wrist_angular_velocity: number,
  biomechanical_critique: string
}

LLM role:
- Interpret metrics
- Generate short coaching advice
- Never analyze raw video
- Never perform classification

---
LLM does NOT receive raw video frames.
LLM fps must be set low (3–5).
LLM only receives structured metrics via tool call.

# 4️⃣ DATA CONTRACTS

Each module must:
- Accept defined structured input
- Return structured output
- Avoid side effects

No module should:
- Reach into another module's internal state
- Modify global state directly

---

# 5️⃣ PERFORMANCE REQUIREMENTS

- Target processing: 15 FPS
- No blocking calls in frame loop
- State transitions must execute in O(1)
- Filter and angle computation sub-millisecond

---
YOLOPoseProcessor runs at ~15 FPS.
MotionAnalyzerProcessor runs per pose frame.
LLM realtime fps must remain low (≤5) since it does not process video.

# 6️⃣ FAILURE HANDLING

If keypoint confidence < threshold:
→ Discard frame

If FSM stuck > timeout:
→ Reset to IDLE

If velocity spikes beyond physical plausibility:
→ Ignore as noise

---

# 7️⃣ EXTENSIBILITY

Future enhancements (not implemented now):
- Separate clear vs drop classification
- Power scoring metric
- Session analytics
- Multi-shot statistics
- 3D pose upgrade

Architecture must allow:
- Swapping pose model
- Swapping filter implementation
- Swapping FSM library
- Adding new RuleEngine logic
Without modifying core pipeline

---

# 8️⃣ ENGINEERING PRINCIPLES

Perception layer:
- Deterministic
- Numeric
- Explainable

Reasoning layer:
- Interpretive only
- Text generation only
- No control logic

Separation of concerns is mandatory.