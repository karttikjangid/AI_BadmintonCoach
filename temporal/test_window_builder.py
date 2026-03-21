from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from temporal.window_builder import (
    build_sliding_windows,
    load_intervals,
    simulate_pose_sequence,
)


def test_simulate_pose_sequence_shape_and_dtype() -> None:
    tensor = simulate_pose_sequence(num_frames=120, feature_dim=8)
    assert tensor.shape == (120, 8)
    assert tensor.dtype == np.float32


def test_load_intervals_validates_schema(tmp_path) -> None:
    csv_path = tmp_path / "intervals.csv"
    pd.DataFrame(
        [
            {
                "match_id": "m1",
                "rally": 1,
                "start_frame": 10,
                "end_frame": 30,
                "label": "smash",
            }
        ]
    ).to_csv(csv_path, index=False)

    df = load_intervals(csv_path)
    assert list(df.columns) == ["match_id", "rally", "start_frame", "end_frame", "label"]
    assert int(df.iloc[0]["start_frame"]) == 10


def test_load_intervals_rejects_invalid_label(tmp_path) -> None:
    csv_path = tmp_path / "bad_intervals.csv"
    pd.DataFrame(
        [
            {
                "match_id": "m1",
                "rally": 1,
                "start_frame": 10,
                "end_frame": 30,
                "label": "background",
            }
        ]
    ).to_csv(csv_path, index=False)

    with pytest.raises(ValueError):
        load_intervals(csv_path)


def test_build_sliding_windows_assigns_background_when_no_overlap() -> None:
    pose = np.zeros((100, 4), dtype=np.float32)
    intervals = pd.DataFrame(
        [
            {"match_id": "m1", "rally": 1, "start_frame": 70, "end_frame": 80, "label": "smash"},
        ]
    )

    x, y = build_sliding_windows(
        pose_tensor=pose,
        intervals_df=intervals,
        window_size=20,
        stride=20,
        overlap_threshold=0.75,
    )

    assert x.shape == (5, 20, 4)
    assert y.tolist()[0] == "background"


def test_build_sliding_windows_uses_max_overlap_label() -> None:
    pose = np.zeros((120, 3), dtype=np.float32)
    intervals = pd.DataFrame(
        [
            {"match_id": "m1", "rally": 1, "start_frame": 10, "end_frame": 40, "label": "smash"},
            {"match_id": "m1", "rally": 1, "start_frame": 30, "end_frame": 70, "label": "controlled"},
        ]
    )

    x, y = build_sliding_windows(
        pose_tensor=pose,
        intervals_df=intervals,
        window_size=20,
        stride=10,
        overlap_threshold=0.5,
    )

    assert x.shape[0] == len(y)
    # start=20 window [20..39] => smash overlap 20, controlled overlap 10
    assert y.tolist()[2] == "smash"
    # start=30 window [30..49] => smash overlap 11, controlled overlap 20
    assert y.tolist()[3] == "controlled"


def test_build_sliding_windows_absolute_policy_labels_stroke_with_min_overlap() -> None:
    pose = np.zeros((500, 3), dtype=np.float32)
    intervals = pd.DataFrame(
        [
            {"match_id": "m1", "rally": 1, "start_frame": 100, "end_frame": 140, "label": "smash"},
        ]
    )

    _, y = build_sliding_windows(
        pose_tensor=pose,
        intervals_df=intervals,
        window_size=300,
        stride=50,
        overlap_threshold=0.5,
        label_policy="absolute",
        min_overlap_frames=15,
    )

    assert "smash" in y.tolist()


def test_build_sliding_windows_rejects_invalid_label_policy() -> None:
    pose = np.zeros((120, 3), dtype=np.float32)
    intervals = pd.DataFrame(
        [
            {"match_id": "m1", "rally": 1, "start_frame": 10, "end_frame": 40, "label": "smash"},
        ]
    )

    with pytest.raises(ValueError):
        build_sliding_windows(
            pose_tensor=pose,
            intervals_df=intervals,
            window_size=20,
            stride=10,
            overlap_threshold=0.5,
            label_policy="bad-policy",
        )
