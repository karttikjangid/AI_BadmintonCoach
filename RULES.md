# Temporal Badminton Stroke Intelligence
## Engineering Rules & AI Interaction Contract

This document defines the non-negotiable engineering, architectural,
and AI interaction rules for this project.

Any code that violates these rules must be reverted.

---

# 1. PROJECT IDENTITY

This project is:

- An offline temporal ML research pipeline for badminton stroke classification
- Reproducible and experiment-driven
- Grounded in biomechanical domain knowledge from the legacy realtime system
- Built for scientific evaluation, not live deployment

This project is NOT:

- A realtime coaching system
- A WebRTC or video streaming application
- A user-facing product (at this stage)

---

# 2. SCOPE CONTROL (CRITICAL)

Allowed:
- Offline pose extraction from recorded video
- Temporal windowing of stroke sequences
- Biomechanical feature engineering (angles, velocities, phase timing)
- ML model training: RandomForest, LogisticRegression, LSTM
- Experiment logging and evaluation reporting
- Reusing legacy processor logic as read-only feature generators

Forbidden:
- Realtime frame loop design
- WebRTC, Stream.io, or any streaming integration
- LLM / agent orchestration changes
- Modifying any file under `legacy_runtime/`
- Shuttle tracking, court detection, multi-player detection
- Adding new runtime dependencies without approval
- Overwriting or mutating versioned experiment artifacts

If a feature is not explicitly listed as allowed, it is out of scope.

---

# 3. LEGACY RUNTIME RULES

The `legacy_runtime/` folder is an archived snapshot of the previous realtime system.

Rules:
- Do NOT modify any file under `legacy_runtime/`
- Do NOT delete any file under `legacy_runtime/`
- DO import from `legacy_runtime/processors/` for domain logic reuse
- If a legacy module needs adaptation, COPY it into `feature_engineering/`
  and adapt the copy — never modify the original

---

# 4. ML EXPERIMENT REPRODUCIBILITY (MANDATORY)

Every ML experiment must:

- Fix a random seed. Default: `42`. Seed must be declared in the experiment config,
  not hardcoded in model code.
- Declare all hyperparameters in a `config.json` manifest before training
- Produce a unique `run_id` per experiment (format: `YYYYMMDD_HHMMSS_<model_name>`)
- Write all artifacts to `experiments/<run_id>/`:
  - `config.json` — hyperparameters + dataset version + seed
  - `model.pkl` / `model.pt` — serialized model
  - `report.json` — evaluation metrics
- Never overwrite a previous run directory

Same config + same dataset version must produce identical results.
If they do not, the pipeline is broken.

---

# 5. DATASET VERSIONING (MANDATORY)

- Every dataset artifact must carry a version identifier in `dataset/manifest.json`
- Dataset versions are immutable: once created, a version is never modified
- Train/val/test splits are defined in the manifest, not computed ad-hoc in notebooks
- Split definitions must be reproducible from the manifest alone

---

# 6. ARCHITECTURE RULES

Strictly follow the 6-stage pipeline defined in `docs/architecture.md`:

```
Dataset → Pose Extraction → Temporal Window Builder
       → Feature Engineering → ML Model → Evaluation
```

Each stage must:
- Accept a defined input contract
- Return a defined output contract
- Not reach into a previous stage's internal state

Deterministic processor modules from `legacy_runtime/processors/` serve as
**feature generators only**. They do not make realtime decisions. They do not
trigger events. They compute numbers from recorded frame sequences and return them.

---

# 7. AI INTERACTION RULES

Every AI (Copilot / Claude / ChatGPT) interaction must:

1. Define role:
   "You are a senior ML systems engineer specializing in temporal signal processing
   and sports biomechanics."

2. State constraints:
   - Offline pipeline only — no realtime design
   - No modifications to `legacy_runtime/`
   - Reproducibility is mandatory
   - Explain approach before writing code

3. Ask for plan first:
   "Explain your approach before writing code."

4. Request minimal solution:
   "Provide the simplest working implementation that satisfies the pipeline contract."

AI must never:
- Rewrite entire pipeline stages without request
- Introduce new dependencies without approval
- Hardcode hyperparameters or seeds
- Add async frameworks or threading unless explicitly requested
- Generate experiment results without running the actual pipeline

---

# 8. CHUNKING RULE

No AI request may exceed:

- One pipeline stage
- One module
- One file modification

Each change must be independently testable before the next begins.

---

# 9. VERSION CONTROL DISCIPLINE

Before any new feature:
→ Commit current working state.

After feature works:
→ Commit immediately.

Commit message must describe:
- What stage was modified
- What changed and why

If AI breaks working pipeline:
→ Revert immediately.
→ Do not stack fixes on broken state.

---

# 10. DATA CONTRACT ENFORCEMENT

Each pipeline stage must pass structured objects with named fields.

Never pass:
- Raw YOLO result objects across stage boundaries
- Full frame tensors into feature engineering
- Unlabeled NumPy arrays without accompanying metadata

If a schema changes:
→ Update `docs/architecture.md` first.
→ Update the manifest version.

---

# 11. FEATURE ENGINEERING RULES

- All features must be numeric scalars
- Feature names must be human-readable, stable, and documented
- Features derived from legacy processors must use the legacy module's
  output schema unchanged — do not redefine the same computation independently
- Aggregation statistics (peak, mean, std) are computed at the window level,
  not per-frame level, before entering the model

---

# 12. SECURITY RULES

- No API keys in code
- Use environment variables
- Do not expose backend secrets
- Do not log sensitive tokens

---

# 13. FINAL ENGINEERING PRINCIPLE

Feature Layer:
- Deterministic
- Numeric
- Explainable

Model Layer:
- Reproducible
- Evaluated on held-out data only
- Hyperparameters declared, not inferred

Evaluation Layer:
- Honest — no metric cherry-picking
- Reported on test split, not validation split

If these responsibilities are blurred, the pipeline is broken.

---

# This document overrides convenience.

Reproducibility > speed.
Correctness > cleverness.
Simplicity > premature abstraction.
