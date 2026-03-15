"""
group_split.py — Train/test splitting grouped by video_id or player_id.

Using random train/test splits on a window dataset will cause data leakage:
consecutive windows from the same video clip will appear in both train and test
sets. The model will learn clip-specific motion artefacts rather than generalising
to unseen video.

This module enforces group-based splitting:
    - GroupKFold splits — no video appears in both train and test within a fold
    - Leave-one-player-out — hardest generalization test: train on all players
      except one, evaluate on the held-out player

All functions operate on a pandas DataFrame where each row is one window and
the DataFrame includes a column for the group variable (default: "player_id").
To use video_id-level splits instead, pass group_col="video_id".

Typical usage:
    import pandas as pd
    from feature_engineering.group_split import (
        make_group_kfold_splits,
        leave_one_player_out_splits,
        train_test_group_split,
    )

    df = pd.read_parquet("dataset/features/classical_features.parquet")
    # Cross-validation: group by player to avoid leakage
    for fold, (train_idx, val_idx) in enumerate(make_group_kfold_splits(df)):
        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]
        ...

    # Cross-subject evaluation
    for player_id, train_df, test_df in leave_one_player_out_splits(df):
        ...
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def make_group_kfold_splits(
    df: pd.DataFrame,
    group_col: str = "player_id",
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Generate (train_indices, val_indices) pairs using sklearn GroupKFold.

    Each fold is guaranteed to have no group (player or video) appearing in
    both the train and validation sets.

    Args:
        df: DataFrame where each row is one window. Must contain group_col.
        group_col: column name to group by. Default "player_id". Use
                   "video_id" for video-level splits.
        n_splits: number of cross-validation folds. Must be ≤ number of
                  unique groups. Default 5.

    Returns:
        List of (train_indices, val_indices) tuples. Indices are integer
        positions into df (suitable for df.iloc[...]).

    Raises:
        ValueError: if n_splits > number of unique groups in group_col.
    """
    groups = df[group_col].values
    n_groups = len(np.unique(groups))
    if n_splits > n_groups:
        raise ValueError(
            f"n_splits={n_splits} cannot exceed the number of unique "
            f"groups ({n_groups}) in column '{group_col}'."
        )

    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X=df, y=None, groups=groups))


def train_test_group_split(
    df: pd.DataFrame,
    test_group: str,
    group_col: str = "player_id",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hard split: one group value is held out entirely as the test set.

    Used for leave-one-player-out cross-subject generalization evaluation.

    Args:
        df: DataFrame where each row is one window. Must contain group_col.
        test_group: the value of group_col to hold out (e.g., "P3").
        group_col: column name to split on. Default "player_id".

    Returns:
        (train_df, test_df) — copies of the DataFrame slices.

    Raises:
        ValueError: if test_group is not present in group_col.
    """
    if test_group not in df[group_col].values:
        raise ValueError(
            f"test_group '{test_group}' not found in column '{group_col}'. "
            f"Available groups: {sorted(df[group_col].unique())}"
        )

    test_mask = df[group_col] == test_group
    return df[~test_mask].copy(), df[test_mask].copy()


def leave_one_player_out_splits(
    df: pd.DataFrame,
    group_col: str = "player_id",
) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """
    Generate all leave-one-player-out (LOPO) splits.

    For N distinct players, this returns N (player_id, train_df, test_df) tuples
    where each player takes a turn as the held-out test subject.

    This is the primary cross-subject generalization evaluation protocol:
    a model that achieves high accuracy across all LOPO splits has learned
    stroke dynamics, not individual movement style.

    Args:
        df: DataFrame where each row is one window. Must contain group_col.
        group_col: column name for the player identifier. Default "player_id".

    Returns:
        List of (held_out_player, train_df, test_df) tuples, one per player,
        sorted by player id.
    """
    players = sorted(df[group_col].unique())
    splits = []
    for player in players:
        train_df, test_df = train_test_group_split(df, test_group=player, group_col=group_col)
        splits.append((player, train_df, test_df))
    return splits


def video_group_split(
    df: pd.DataFrame,
    test_fraction: float = 0.2,
    group_col: str = "video_id",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Random train/test split grouped at the video level.

    Randomly assigns whole videos to train or test such that approximately
    test_fraction of videos go to test. No window from a test video appears
    in the train set.

    Use this as the default split when player-level grouping is unavailable
    (e.g., single-player datasets).

    Args:
        df: DataFrame where each row is one window. Must contain group_col.
        test_fraction: fraction of unique videos to assign to test. Default 0.2.
        group_col: column name for video identifier. Default "video_id".
        seed: random seed for reproducibility.

    Returns:
        (train_df, test_df) — copies of the DataFrame slices.
    """
    rng = np.random.default_rng(seed)
    video_ids = np.array(sorted(df[group_col].unique()))
    n_test = max(1, int(len(video_ids) * test_fraction))

    test_videos = set(rng.choice(video_ids, size=n_test, replace=False))
    test_mask = df[group_col].isin(test_videos)
    return df[~test_mask].copy(), df[test_mask].copy()
