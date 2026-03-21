"""Build simplified stroke supervision intervals from ShuttleSet event logs.

This module is intentionally limited to offline supervision extraction:
- Input: ShuttleSet stroke event CSV files (set1.csv, set2.csv, ...)
- Output: Interval supervision rows for downstream temporal modeling

It does not perform pose extraction, sliding-window generation, or tactical
feature engineering.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

DEFAULT_HALF_WINDOW = 20
DEFAULT_INPUT_FILES = ("set1.csv", "set2.csv")
REQUIRED_COLUMNS = {"frame_num", "type", "rally"}
OUTPUT_COLUMNS = ["match_id", "rally", "start_frame", "end_frame", "label"]

LOGGER = logging.getLogger(__name__)


def _normalize_stroke_type(raw_type: str) -> str:
    return " ".join(str(raw_type).strip().lower().split())


_SMASH_TYPES = {
    _normalize_stroke_type("smash"),
    _normalize_stroke_type("wrist smash"),
    _normalize_stroke_type("殺球"),
    _normalize_stroke_type("點扣"),
}

_SKIP_TYPES = {
    _normalize_stroke_type("未知球種"),
}


def map_stroke_label(raw_type: str | None) -> str | None:
    """Map ShuttleSet stroke type into {smash, controlled}.

    V1 policy:
    - 殺球, 點扣 => smash
    - 未知球種 => None (skip)
    - all other known stroke events => controlled
    """
    if raw_type is None:
        return None
    normalized = _normalize_stroke_type(raw_type)
    if normalized in _SKIP_TYPES:
        return None
    if normalized in _SMASH_TYPES:
        return "smash"
    return "controlled"


def impact_to_interval(frame_num: int, half_window: int = DEFAULT_HALF_WINDOW) -> tuple[int, int]:
    """Convert an impact frame into a fixed-width supervision interval."""
    if half_window < 0:
        raise ValueError("half_window must be >= 0")
    start_frame = max(0, frame_num - half_window)
    end_frame = frame_num + half_window
    return start_frame, end_frame


def load_stroke_events(csv_path: str | Path) -> list[dict]:
    """Load essential event-level supervision columns from one ShuttleSet CSV.

    Extracted columns:
      - frame_num
      - type
      - rally
    """
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        present_columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - present_columns
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

        events: list[dict] = []
        for row_index, row in enumerate(reader, start=2):
            try:
                frame_num = int(float(row["frame_num"]))
                rally = int(float(row["rally"]))
            except (TypeError, ValueError):
                LOGGER.warning(
                    "Skipping row %s in %s due to invalid frame_num/rally: %s",
                    row_index,
                    path,
                    row,
                )
                continue

            label = map_stroke_label(row.get("type"))
            if label is None:
                LOGGER.warning(
                    "Skipping row %s in %s due to unmapped type: %r",
                    row_index,
                    path,
                    row.get("type"),
                )
                continue

            events.append(
                {
                    "frame_num": frame_num,
                    "rally": rally,
                    "label": label,
                }
            )

    return events


def build_supervision_intervals(
    events: list[dict],
    match_id: str,
    half_window: int = DEFAULT_HALF_WINDOW,
) -> list[dict]:
    """Convert event rows into interval supervision rows."""
    intervals: list[dict] = []
    for event in events:
        start_frame, end_frame = impact_to_interval(event["frame_num"], half_window)
        intervals.append(
            {
                "match_id": match_id,
                "rally": event["rally"],
                "start_frame": start_frame,
                "end_frame": end_frame,
                "label": event["label"],
            }
        )

    intervals.sort(key=lambda row: (row["rally"], row["start_frame"], row["end_frame"]))
    return intervals


def parse_match_folder(
    match_dir: str | Path,
    half_window: int = DEFAULT_HALF_WINDOW,
    input_files: tuple[str, ...] = DEFAULT_INPUT_FILES,
) -> list[dict]:
    """Parse one match folder and return the simplified interval supervision rows."""
    folder = Path(match_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Match folder not found: {folder}")

    missing_inputs = [name for name in input_files if not (folder / name).exists()]
    if missing_inputs:
        raise FileNotFoundError(f"Missing expected input files in {folder}: {missing_inputs}")

    events: list[dict] = []
    for name in input_files:
        events.extend(load_stroke_events(folder / name))

    return build_supervision_intervals(events=events, match_id=folder.name, half_window=half_window)


def save_intervals_csv(intervals: list[dict], output_csv_path: str | Path) -> Path:
    """Save interval supervision rows to CSV with a stable schema."""
    output_path = Path(output_csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in intervals:
            writer.writerow({column: row[column] for column in OUTPUT_COLUMNS})

    return output_path


def build_and_save_match_intervals(
    match_dir: str | Path,
    output_csv_path: str | Path,
    half_window: int = DEFAULT_HALF_WINDOW,
    input_files: tuple[str, ...] = DEFAULT_INPUT_FILES,
) -> Path:
    """Convenience function for end-to-end match parsing + saving."""
    intervals = parse_match_folder(
        match_dir=match_dir,
        half_window=half_window,
        input_files=input_files,
    )
    return save_intervals_csv(intervals, output_csv_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build stroke supervision intervals from ShuttleSet CSV files.")
    parser.add_argument(
        "--match-dir",
        type=Path,
        default=Path("dataset/ShuttleSet/VA_match_001"),
        help="Path to a match folder containing set1.csv and set2.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/stroke_intervals_match1.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--half-window",
        type=int,
        default=DEFAULT_HALF_WINDOW,
        help="Half-window size in frames for interval expansion around each impact frame.",
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = _build_arg_parser().parse_args()

    output_path = build_and_save_match_intervals(
        match_dir=args.match_dir,
        output_csv_path=args.output,
        half_window=args.half_window,
    )
    LOGGER.info("Saved supervision intervals to %s", output_path)


if __name__ == "__main__":
    main()