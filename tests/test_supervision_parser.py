from __future__ import annotations

import csv
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_layer.supervision_parser import (
    OUTPUT_COLUMNS,
    build_and_save_match_intervals,
    impact_to_interval,
    load_stroke_events,
    map_stroke_label,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rally", "frame_num", "type"])
        writer.writeheader()
        writer.writerows(rows)


def test_map_stroke_label_supports_english_and_chinese() -> None:
    assert map_stroke_label("smash") == "smash"
    assert map_stroke_label("wrist smash") == "smash"
    assert map_stroke_label("殺球") == "smash"
    assert map_stroke_label("點扣") == "smash"
    assert map_stroke_label("放小球") == "controlled"
    assert map_stroke_label("long service 發長球") == "controlled"
    assert map_stroke_label("防守回挑") == "controlled"
    assert map_stroke_label("防守回抽") == "controlled"
    assert map_stroke_label("平球") == "controlled"
    assert map_stroke_label("小平球") == "controlled"
    assert map_stroke_label("撲球") == "controlled"
    assert map_stroke_label("過度切球") == "controlled"
    assert map_stroke_label("unknown") == "controlled"
    assert map_stroke_label("未知球種") is None


def test_impact_to_interval_clips_start_frame() -> None:
    assert impact_to_interval(frame_num=10, half_window=20) == (0, 30)


def test_load_stroke_events_skips_unmapped_rows(tmp_path: Path) -> None:
    csv_path = tmp_path / "set1.csv"
    _write_csv(
        csv_path,
        rows=[
            {"rally": 1, "frame_num": 100, "type": "smash"},
            {"rally": 1, "frame_num": 120, "type": "未知球種"},
            {"rally": 2, "frame_num": 130, "type": "放小球"},
        ],
    )

    events = load_stroke_events(csv_path)
    assert len(events) == 2
    assert events[0]["label"] == "smash"
    assert events[1]["label"] == "controlled"


def test_missing_required_columns_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    with bad_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rally", "type"])
        writer.writeheader()
        writer.writerow({"rally": 1, "type": "smash"})

    with pytest.raises(ValueError):
        load_stroke_events(bad_csv)


def test_build_and_save_match_intervals_contract(tmp_path: Path) -> None:
    match_dir = tmp_path / "VA_match_001"
    _write_csv(
        match_dir / "set1.csv",
        rows=[
            {"rally": 1, "frame_num": 100, "type": "smash"},
            {"rally": 1, "frame_num": 110, "type": "放小球"},
        ],
    )
    _write_csv(
        match_dir / "set2.csv",
        rows=[
            {"rally": 2, "frame_num": 200, "type": "wrist smash"},
            {"rally": 2, "frame_num": 220, "type": "發短球"},
        ],
    )

    out_csv = tmp_path / "out" / "stroke_intervals_match1.csv"
    build_and_save_match_intervals(match_dir=match_dir, output_csv_path=out_csv, half_window=20)

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    assert reader.fieldnames == OUTPUT_COLUMNS
    assert len(rows) == 4
    assert {row["label"] for row in rows} == {"smash", "controlled"}
    assert all(int(row["start_frame"]) >= 0 for row in rows)
    assert all(int(row["start_frame"]) <= int(row["end_frame"]) for row in rows)
    assert all(row["match_id"] == "VA_match_001" for row in rows)