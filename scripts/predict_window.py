from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from joblib import load

MODEL_PATH = Path("data/results/rf_model.joblib")
LABEL_MAP = {
    0: "background",
    1: "controlled",
    2: "smash",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict one window label using trained RandomForest model.")
    parser.add_argument("--input-window", type=Path, required=True, help="Path to a .npy file with shape (T, F).")
    return parser


def _load_window(window_path: Path) -> np.ndarray:
    if not window_path.exists():
        raise FileNotFoundError(f"Input window file not found: {window_path}")

    window = np.load(window_path)
    if window.ndim != 2:
        raise ValueError(f"Expected input shape (T, F), got {window.shape}")
    if window.shape[0] == 0 or window.shape[1] == 0:
        raise ValueError(f"Input window must have non-zero dimensions, got {window.shape}")

    return window.astype(np.float32)


def _build_window_features(window: np.ndarray) -> np.ndarray:
    mean_features = np.nanmean(window, axis=0)
    std_features = np.nanstd(window, axis=0)
    max_features = np.nanmax(window, axis=0)
    min_features = np.nanmin(window, axis=0)

    features = np.concatenate([mean_features, std_features, max_features, min_features], axis=0)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features.reshape(1, -1)


def _load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}. "
            "Expected trained RandomForest model at data/results/rf_model.joblib."
        )
    return load(model_path)


def main() -> None:
    args = _build_parser().parse_args()

    window = _load_window(args.input_window)
    features = _build_window_features(window)
    model = _load_model(MODEL_PATH)

    prediction_id = int(model.predict(features)[0])
    if prediction_id not in LABEL_MAP:
        raise ValueError(f"Unexpected predicted class id: {prediction_id}")

    print(f"Predicted label: {LABEL_MAP[prediction_id]}")


if __name__ == "__main__":
    main()