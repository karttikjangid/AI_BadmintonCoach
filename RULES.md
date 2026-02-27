# 🏸 Real-Time Badminton Shot Validator
## Development Rules & AI Usage Contract

This document defines the non-negotiable engineering, architectural,
and AI interaction rules for this project.

Any code that violates these rules must be reverted.

---

# 1️⃣ PROJECT IDENTITY

This project is:

- A real-time badminton stroke validator
- Deterministic in motion detection
- Modular (SOLID principles)
- Built using Vision Agents SDK
- Using YOLO Pose for keypoints
- Using Gemini ONLY for coaching feedback
- Not a research paper
- Not a ML training pipeline
- Not a full game analytics engine

---

# 2️⃣ SCOPE CONTROL (CRITICAL)

Allowed:
- Smash detection
- Controlled shot detection
- Upper body pose analysis
- Real-time processing
- Deterministic classification
- Tool calling
- Coaching feedback

Forbidden:
- Shuttle tracking
- Court detection
- Multi-player detection
- ML training (LSTM, CNN, Transformers)
- 3D pose reconstruction
- Database integration
- Microservices
- Over-optimizations

If a feature is not explicitly listed as allowed,
it is out of scope.

---

# 3️⃣ ARCHITECTURE RULES

Each module must follow Single Responsibility Principle.

## Modules:

PoseProcessor  
OneEuroFilter  
KinematicsModule  
MotionStateMachine  
RuleEngine  
LLMToolInterface  

No module may:
- Access another module’s internal state directly
- Modify global state
- Perform multiple responsibilities

All modules must:
- Accept structured input
- Return structured output
- Avoid side effects

---
We use the official ultralytics.YOLOPoseProcessor from Vision Agents SDK.
We do not reimplement pose detection manually.

# 4️⃣ DATA CONTRACT ENFORCEMENT

Each layer must pass structured JSON-like objects.

Never pass:
- Raw YOLO result objects across modules
- Full frame tensors
- Unfiltered coordinate arrays

Each interface must define:
- Expected input schema
- Expected output schema

If schema changes:
Update PROJECT_PLAN.md first.

---

# 5️⃣ AI INTERACTION RULES (CRITICAL)

Every Copilot / ChatGPT interaction must:

1. Define role:
   "You are a senior real-time computer vision engineer."

2. State constraints:
   - Deterministic classification only
   - No ML training
   - Real-time optimized
   - Modular architecture
   - No rewriting working modules

3. Ask for plan first:
   "Explain your approach before writing code."

4. Request simplest solution:
   "Provide the simplest working implementation."

Copilot must never:
- Rewrite entire files without request
- Merge modules
- Introduce new dependencies without approval
- Add logging libraries
- Add async frameworks
- Add threading unless explicitly requested

---

# 6️⃣ CHUNKING RULE

No AI request may exceed:

- One function
- One class
- One file modification

Each change must be testable independently
within 10–15 minutes.

If task cannot be tested independently,
it must be broken down further.

---

# 7️⃣ VERSION CONTROL DISCIPLINE

Before any new feature:
→ Commit current working state.

After feature works:
→ Commit immediately.

Commit message must describe:
- What was added
- Which module changed
- Why

If Copilot breaks working code:
→ Revert immediately.
→ Do not stack fixes on broken state.

---

# 8️⃣ PERFORMANCE RULES

- Target 15 FPS
- No blocking operations in frame loop
- No file I/O inside processor
- No database calls
- No large logging inside frame loop

Velocity spikes beyond human biomechanical plausibility
must be discarded.

---

# 9️⃣ STATE MACHINE SAFETY RULES

FSM must:
- Have timeout reset
- Prevent double STRIKE triggers
- Log state transitions for debugging

FSM must never:
- Trigger classification without STRIKE completion
- Stay stuck in intermediate states

---

# 🔟 CLASSIFICATION RULES

Classification must be:

- Deterministic
- Explainable
- Based on thresholds

Never:
- Use ML classifier
- Use probabilistic output
- Use LLM for classification

LLM only interprets metrics.

---
LLM must not receive raw video frames.

LLM must not perform classification.

LLM only interprets structured metrics sent via tool call.

RuleEngine must generate biomechanical deviation flags
based on deterministic thresholds.

LLM must not invent technique flaws.
All feedback must be grounded in provided deviation flags.

# 11️⃣ ERROR HANDLING STRATEGY

If:
- Keypoint confidence < threshold → ignore frame
- Frame drop detected → log warning
- Filter instability → adjust beta
- FSM misfires → inspect state transitions

Never:
- Patch errors blindly
- Add layered fixes without root cause

---

# 12️⃣ SECURITY RULES

- No API keys in code
- Use environment variables
- Do not expose backend secrets to frontend
- Do not log sensitive tokens

---

# 13️⃣ EXTENSIBILITY RULE

Future upgrades must not require:
- Modifying PoseProcessor
- Modifying FSM core
- Modifying data contracts

Extension must happen through:
- New RuleEngine logic
- New classifier thresholds
- New tool schemas

---

# 14️⃣ FINAL ENGINEERING PRINCIPLE

Perception Layer:
- Numeric
- Deterministic
- Explainable

Decision Layer:
- Deterministic
- Threshold-based

LLM Layer:
- Interpretive only
- Never control logic

If these responsibilities are blurred,
the architecture is broken.

---

# This document overrides convenience.

Correctness > speed.
Structure > features.
Determinism > AI magic.