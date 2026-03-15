# legacy_runtime/

This folder contains the **archived realtime system** from the original
Real-Time Badminton Shot Validator project.

## Contents

| Path | Description |
|---|---|
| `main.py` | WebRTC stream server entry point |
| `config.py` | Realtime system configuration |
| `token_server.py` | Stream.io token issuer |
| `local_stubs.py` | Local Stream.io stubs for offline testing |
| `demo_backend_only.py` | Terminal demo (no webcam) |
| `coaching_agent.md` | LLM coaching agent design notes |
| `llm/` | Vision Agents SDK wiring + coaching tool |
| `processors/` | Deterministic signal processing modules |
| `tests/` | Test suite for the realtime pipeline |

## Status: ARCHIVED

This code is preserved for reference and for domain logic reuse.

**Do NOT modify any file in this folder.**

The `processors/` subfolder is reused as **read-only feature generators**
by the new ML pipeline under `feature_engineering/`. If a processor needs
adaptation, copy it into `feature_engineering/` and adapt the copy.

## Why It Is Kept

- Encodes validated biomechanical domain knowledge
- Documents the signal design decisions that inform new feature engineering
- Provides a working reference implementation for kinematics, FSM, and rule logic
