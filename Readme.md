# AI Badminton Coach (Offline Temporal ML Pipeline)

## Project Status

This repository has pivoted from a realtime coaching system to an offline temporal ML research pipeline.

Current focus:
- Offline processing of recorded badminton video
- Temporal windowing and biomechanical feature engineering
- Reproducible ML experiments and evaluation

Retained but out of active scope (must not be deleted):
- frontend/
- legacy_runtime/

These folders are preserved for reference and possible future reuse, but they are not the current delivery target.

## Source of Truth

When documentation conflicts exist:
- Use docs/architecture.md as the canonical architecture contract
- Follow RULES.md for scope and implementation constraints

Roadmap notes are planning guidance and must align to architecture.md.

## Offline Pipeline (High Level)

Dataset
-> Pose Extraction
-> Temporal Window Builder
-> Feature Engineering
-> ML Model
-> Evaluation

Details: docs/architecture.md

## Current Implementation Snapshot

Implemented in feature_engineering/:
- dataset_analysis.py: label distribution, imbalance ratio, class weights
- window_sampler.py: under/over/combined balancing strategies
- group_split.py: group-aware splitting (video/player), LOPO support

Planned or partial:
- pose extraction and window building workflow integration
- full feature pipeline implementation for both classical and temporal branches
- model training and evaluator modules

## Environment

Requirements:
- Python 3.11 or 3.12
- uv package manager

Install dependencies:
- uv sync

## Working Rules

- Do not modify files under legacy_runtime/
- Keep experiments reproducible (fixed seeds, config manifests, run artifacts)
- Keep pipeline stages modular with explicit input/output contracts

See:
- RULES.md
- docs/architecture.md
- docs/VISION.md

## Legacy Notes

Legacy realtime demos and Stream/Gemini runtime assets remain in the repo as archived references only.
Do not treat them as the active system architecture.