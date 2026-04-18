from __future__ import annotations

import argparse
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Canonical entrypoint for classical baseline training (LogisticRegression/RandomForest)."
    )
    parser.add_argument(
        "--dataset-npz",
        type=Path,
        default=Path("data/window_datasets/window_dataset.npz"),
        help="Path to Stage-3 window dataset NPZ artifact.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments"),
        help="Directory for training outputs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    print("train_classical_baseline.py scaffold is in place.")
    print(f"  dataset_npz: {args.dataset_npz}")
    print(f"  output_dir: {args.output_dir}")
    print(f"  seed: {args.seed}")
    print("  status: not implemented yet (intentional scaffold)")


if __name__ == "__main__":
    main()
