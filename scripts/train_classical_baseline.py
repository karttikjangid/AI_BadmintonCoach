from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import seaborn as sns
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABEL_TO_ID = {
    "background": 0,
    "controlled": 1,
    "smash": 2,
}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}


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
    parser.add_argument("--window-size", type=int, default=45)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _load_dataset(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with np.load(dataset_path, allow_pickle=True) as data:
        required_keys = {"X_windows", "y_labels"}
        missing = required_keys.difference(data.files)
        if missing:
            raise KeyError(f"Missing required keys in NPZ: {sorted(missing)}")

        x_windows = data["X_windows"]
        y_labels = data["y_labels"]

    if x_windows.ndim != 3:
        raise ValueError(f"Expected X_windows to be 3D (N, T, F), got shape {x_windows.shape}")
    if y_labels.ndim != 1:
        raise ValueError(f"Expected y_labels to be 1D (N,), got shape {y_labels.shape}")
    if x_windows.shape[0] != y_labels.shape[0]:
        raise ValueError(
            f"Mismatched sample counts: X_windows has {x_windows.shape[0]} and y_labels has {y_labels.shape[0]}"
        )

    return x_windows, y_labels


def _build_flat_features(x_windows: np.ndarray) -> np.ndarray:
    mean_features = np.nanmean(x_windows, axis=1)
    std_features = np.nanstd(x_windows, axis=1)
    max_features = np.nanmax(x_windows, axis=1)
    min_features = np.nanmin(x_windows, axis=1)

    flat_features = np.concatenate(
        [mean_features, std_features, max_features, min_features],
        axis=1,
    )
    return np.nan_to_num(flat_features, nan=0.0, posinf=0.0, neginf=0.0)


def _encode_labels(y_labels: np.ndarray) -> np.ndarray:
    encoded = []
    for label in y_labels:
        label_str = str(label)
        if label_str not in LABEL_TO_ID:
            raise ValueError(f"Unknown label '{label_str}'. Expected one of {sorted(LABEL_TO_ID)}")
        encoded.append(LABEL_TO_ID[label_str])
    return np.asarray(encoded, dtype=np.int64)


def _split_time_ordered(x: np.ndarray, y: np.ndarray, train_ratio: float = 0.7) -> tuple[np.ndarray, ...]:
    if x.shape[0] < 2:
        raise ValueError("Need at least 2 samples for train/test split.")

    split_idx = int(x.shape[0] * train_ratio)
    split_idx = max(1, min(split_idx, x.shape[0] - 1))

    x_train = x[:split_idx]
    y_train = y[:split_idx]
    x_test = x[split_idx:]
    y_test = y[split_idx:]
    return x_train, x_test, y_train, y_test


def _evaluate_model(
    model_name: str,
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    label_ids = [0, 1, 2]
    label_names = [ID_TO_LABEL[idx] for idx in label_ids]

    print("=" * 80)
    print(f"Model: {model_name}")
    print("-" * 80)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=label_ids,
            target_names=label_names,
            zero_division=0,
        )
    )
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred, labels=label_ids)
    print(cm)
    print()

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
    }
    return metrics, cm


def _plot_confusion_matrix(cm: np.ndarray, label_names: list[str], title: str, output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _build_feature_names(feature_dim: int) -> list[str]:
    feature_names = []
    for stat in ("mean", "std", "max", "min"):
        feature_names.extend([f"{stat}_f{i}" for i in range(feature_dim)])
    return feature_names


def _plot_rf_feature_importance(
    model: RandomForestClassifier,
    feature_names: list[str],
    output_path: Path,
    top_k: int = 15,
) -> None:
    importances = model.feature_importances_
    top_indices = np.argsort(importances)[-top_k:][::-1]

    top_names = [feature_names[idx] for idx in top_indices]
    top_values = importances[top_indices]

    plt.figure(figsize=(10, 6))
    plt.barh(top_names[::-1], top_values[::-1], color="tab:green")
    plt.title("RandomForest Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _log_to_mlflow(
    model_type: str,
    window_size: int,
    stride: int,
    metrics: dict[str, float],
    artifacts: list[Path],
) -> None:
    with mlflow.start_run(run_name=f"classical_baseline_{model_type}"):
        mlflow.log_param("window_size", window_size)
        mlflow.log_param("stride", stride)
        mlflow.log_param("model_type", model_type)
        mlflow.log_metric("accuracy", metrics["accuracy"])
        mlflow.log_metric("macro_f1", metrics["macro_f1"])
        for artifact_path in artifacts:
            mlflow.log_artifact(str(artifact_path))


def main() -> None:
    args = _build_parser().parse_args()

    x_windows, y_labels = _load_dataset(args.dataset_npz)
    x_features = _build_flat_features(x_windows)
    y_encoded = _encode_labels(y_labels)
    x_train, x_test, y_train, y_test = _split_time_ordered(x_features, y_encoded, train_ratio=0.7)

    print("Loaded dataset")
    print(f"  X_windows shape: {x_windows.shape}")
    print(f"  y_labels shape: {y_labels.shape}")
    print(f"  Flat feature shape: {x_features.shape}")
    print(f"  Train size: {x_train.shape[0]}")
    print(f"  Test size: {x_test.shape[0]}")
    print()

    logistic_regression = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    random_forest = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=args.seed,
        n_jobs=-1,
    )

    lr_metrics, lr_cm = _evaluate_model(
        model_name="LogisticRegression",
        model=logistic_regression,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    rf_metrics, rf_cm = _evaluate_model(
        model_name="RandomForestClassifier",
        model=random_forest,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )

    results_dir = Path("data/results")
    results_dir.mkdir(parents=True, exist_ok=True)

    label_names = [ID_TO_LABEL[idx] for idx in [0, 1, 2]]
    lr_cm_path = results_dir / "lr_confusion_matrix.png"
    rf_cm_path = results_dir / "rf_confusion_matrix.png"
    rf_importance_path = results_dir / "rf_feature_importance.png"
    rf_model_path = results_dir / "rf_model.joblib"
    metrics_path = results_dir / "metrics.json"

    _plot_confusion_matrix(
        cm=lr_cm,
        label_names=label_names,
        title="Logistic Regression Confusion Matrix",
        output_path=lr_cm_path,
    )
    _plot_confusion_matrix(
        cm=rf_cm,
        label_names=label_names,
        title="Random Forest Confusion Matrix",
        output_path=rf_cm_path,
    )

    feature_names = _build_feature_names(feature_dim=x_windows.shape[2])
    _plot_rf_feature_importance(
        model=random_forest,
        feature_names=feature_names,
        output_path=rf_importance_path,
        top_k=15,
    )

    metrics_payload = {
        "logistic_regression": lr_metrics,
        "random_forest": rf_metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    dump(random_forest, rf_model_path)

    _log_to_mlflow(
        model_type="logreg",
        window_size=args.window_size,
        stride=args.stride,
        metrics=lr_metrics,
        artifacts=[metrics_path, lr_cm_path],
    )
    _log_to_mlflow(
        model_type="rf",
        window_size=args.window_size,
        stride=args.stride,
        metrics=rf_metrics,
        artifacts=[metrics_path, lr_cm_path, rf_cm_path, rf_importance_path, rf_model_path],
    )

    print(f"Saved RandomForest model: {rf_model_path}")


if __name__ == "__main__":
    main()
