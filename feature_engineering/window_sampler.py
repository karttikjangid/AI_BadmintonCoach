"""
window_sampler.py — Balanced window sampling utilities.

Sliding windows produce severe class imbalance:
- 'background' class dominates (most frames are not strokes)
- Rare stroke types (drive, net) are underrepresented

This module provides three strategies to produce a balanced window list
before feature extraction:

    undersample  — randomly drop windows from over-represented classes
    oversample   — randomly duplicate windows from under-represented classes
    combined     — undersample majority first, then oversample minority to target

All strategies operate on the raw window list (before feature extraction).
They return a new list; the original is never mutated.

Typical usage:
    from feature_engineering.window_sampler import balance_windows

    windows = window_builder.build_windows(frame_seq, annotations)
    balanced = balance_windows(windows, strategy="undersample", seed=42)
"""

from __future__ import annotations

import random
from collections import defaultdict


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _group_by_label(windows: list[dict]) -> dict[str, list[dict]]:
    """Return a dict mapping stroke_type → list of windows with that label."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for w in windows:
        groups[w["labels"]["stroke_type"]].append(w)
    return dict(groups)


def _exclude_ambiguous(windows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split windows into (non-ambiguous, ambiguous). Ambiguous are never sampled."""
    clean = [w for w in windows if w["labels"]["stroke_type"] != "ambiguous"]
    ambiguous = [w for w in windows if w["labels"]["stroke_type"] == "ambiguous"]
    return clean, ambiguous


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def undersample_majority(
    windows: list[dict],
    target_count: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """
    Randomly drop windows from over-represented classes until every class
    has at most target_count windows.

    If target_count is None, the target is set to the size of the smallest
    non-ambiguous class (i.e., all classes are reduced to the minority size).

    Ambiguous windows are excluded from the result entirely.

    Args:
        windows: list of window dicts from window_builder.build_windows().
        target_count: maximum windows to keep per class. Defaults to
                      the size of the smallest class in the input.
        seed: random seed for reproducibility.

    Returns:
        New list of windows with balanced class sizes. Order is shuffled.
    """
    rng = random.Random(seed)
    clean, _ = _exclude_ambiguous(windows)
    groups = _group_by_label(clean)

    if target_count is None:
        target_count = min(len(v) for v in groups.values())

    sampled: list[dict] = []
    for label, group in sorted(groups.items()):
        if len(group) > target_count:
            sampled.extend(rng.sample(group, target_count))
        else:
            sampled.extend(group)

    rng.shuffle(sampled)
    return sampled


def oversample_minority(
    windows: list[dict],
    target_count: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """
    Randomly duplicate windows from under-represented classes until every
    class has at least target_count windows.

    If target_count is None, the target is set to the size of the largest
    non-ambiguous class (i.e., all classes are grown to the majority size).

    Note: oversampling duplicates existing windows verbatim (no synthesis).
    For synthesis-based oversampling (SMOTE), apply after feature extraction
    using imbalanced-learn on the feature DataFrame, not on raw windows.

    Ambiguous windows are excluded from the result entirely.

    Args:
        windows: list of window dicts from window_builder.build_windows().
        target_count: minimum windows to ensure per class. Defaults to
                      the size of the largest class in the input.
        seed: random seed for reproducibility.

    Returns:
        New list of windows with balanced class sizes. Order is shuffled.
    """
    rng = random.Random(seed)
    clean, _ = _exclude_ambiguous(windows)
    groups = _group_by_label(clean)

    if target_count is None:
        target_count = max(len(v) for v in groups.values())

    sampled: list[dict] = []
    for label, group in sorted(groups.items()):
        if len(group) < target_count:
            n_extra = target_count - len(group)
            # Sample with replacement from the minority class
            sampled.extend(group)
            sampled.extend(rng.choices(group, k=n_extra))
        else:
            sampled.extend(group)

    rng.shuffle(sampled)
    return sampled


def balance_windows(
    windows: list[dict],
    strategy: str = "undersample",
    target_count: int | None = None,
    seed: int = 42,
) -> list[dict]:
    """
    Balance window class distribution using the specified strategy.

    Strategies:
        "undersample" — reduce over-represented classes to target_count
                        (default target: size of smallest class)
        "oversample"  — duplicate under-represented classes to target_count
                        (default target: size of largest class)
        "combined"    — undersample background to 2× the largest stroke class,
                        then oversample minority stroke classes to match the
                        largest stroke class; target_count is ignored

    Ambiguous windows are always excluded from the output.

    Args:
        windows: list of window dicts from window_builder.build_windows().
        strategy: one of "undersample", "oversample", "combined".
        target_count: per-class target (ignored for "combined").
        seed: random seed for reproducibility.

    Returns:
        New balanced list of window dicts.

    Raises:
        ValueError: if strategy is not one of the supported values.
    """
    if strategy == "undersample":
        return undersample_majority(windows, target_count=target_count, seed=seed)

    if strategy == "oversample":
        return oversample_minority(windows, target_count=target_count, seed=seed)

    if strategy == "combined":
        clean, _ = _exclude_ambiguous(windows)
        groups = _group_by_label(clean)

        stroke_groups = {k: v for k, v in groups.items() if k != "background"}
        if not stroke_groups:
            return clean

        max_stroke_count = max(len(v) for v in stroke_groups.values())

        # Step 1: undersample background to 2× the largest stroke class
        background_target = min(
            len(groups.get("background", [])),
            2 * max_stroke_count,
        )
        step1 = undersample_majority(clean, target_count=background_target, seed=seed)

        # Step 2: oversample minority stroke classes to the largest stroke class
        step2 = oversample_minority(step1, target_count=max_stroke_count, seed=seed)
        return step2

    raise ValueError(
        f"Unknown strategy '{strategy}'. Choose from: 'undersample', 'oversample', 'combined'."
    )
