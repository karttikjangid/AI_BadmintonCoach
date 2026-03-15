"""
dataset_analysis.py — Window label distribution analysis.

Run this before any model training to understand class imbalance produced by
the sliding window strategy. Sliding windows against a continuous rally will
generate far more 'background' windows than stroke windows, and strokes that
appear less frequently (e.g., drive, net) will be underrepresented relative
to common strokes (e.g., smash, clear).

Typical usage:
    from feature_engineering.dataset_analysis import report_label_distribution

    windows = window_builder.build_windows(frame_seq, annotations)
    report = report_label_distribution(windows)
    print_distribution_report(windows)
"""

from __future__ import annotations

from collections import Counter


def report_label_distribution(windows: list[dict]) -> dict:
    """
    Count windows per stroke_type label and compute imbalance metrics.

    Args:
        windows: list of window dicts from window_builder.build_windows().
                 Each window must have windows[i]["labels"]["stroke_type"].
                 Windows flagged "ambiguous" are counted separately and
                 excluded from the imbalance ratio calculation.

    Returns:
        dict with keys:
          "total_windows"       — int, total windows including ambiguous
          "class_distribution"  — dict mapping label → {"count": int, "fraction": float}
                                  fractions are relative to non-ambiguous windows only
          "imbalance_ratio"     — float, max_class_count / min_class_count
                                  (excluding "ambiguous"; 1.0 if only one class)
          "class_weights"       — dict mapping label → float inverse-frequency weight
                                  suitable for use in sklearn class_weight parameter
                                  (excludes "background" and "ambiguous")
    """
    all_labels = [w["labels"]["stroke_type"] for w in windows]
    counts = Counter(all_labels)
    total = len(windows)

    ambiguous_count = counts.pop("ambiguous", 0)
    non_ambiguous_total = total - ambiguous_count

    distribution: dict[str, dict] = {}
    for label, count in sorted(counts.items()):
        distribution[label] = {
            "count": count,
            "fraction": count / non_ambiguous_total if non_ambiguous_total > 0 else 0.0,
        }

    if ambiguous_count:
        distribution["ambiguous"] = {
            "count": ambiguous_count,
            "fraction": ambiguous_count / total if total > 0 else 0.0,
        }

    stroke_counts = {
        label: c for label, c in counts.items() if label != "background"
    }
    if len(stroke_counts) >= 2:
        imbalance_ratio = max(stroke_counts.values()) / min(stroke_counts.values())
    elif len(stroke_counts) == 1:
        imbalance_ratio = 1.0
    else:
        imbalance_ratio = float("nan")

    # Inverse-frequency weights for stroke classes only (matches sklearn convention).
    # background windows should be handled via sampling, not class weighting.
    n_stroke_samples = sum(stroke_counts.values())
    n_stroke_classes = len(stroke_counts)
    class_weights: dict[str, float] = {}
    if n_stroke_samples > 0 and n_stroke_classes > 0:
        for label, count in stroke_counts.items():
            class_weights[label] = n_stroke_samples / (n_stroke_classes * count)

    return {
        "total_windows": total,
        "class_distribution": distribution,
        "imbalance_ratio": round(imbalance_ratio, 2),
        "class_weights": class_weights,
    }


def print_distribution_report(windows: list[dict]) -> None:
    """
    Pretty-print the label distribution to stdout.

    Args:
        windows: list of window dicts from window_builder.build_windows().
    """
    report = report_label_distribution(windows)
    bar_width = 40

    print(f"\nWindow label distribution")
    print(f"  Total windows : {report['total_windows']}")
    print(f"  Imbalance ratio (max stroke / min stroke) : {report['imbalance_ratio']:.2f}")
    print()
    print(f"  {'Label':<22} {'Count':>6}  {'Fraction':>8}  Distribution")
    print(f"  {'-'*22} {'-'*6}  {'-'*8}  {'-'*bar_width}")

    for label, stats in report["class_distribution"].items():
        bar = "\u2588" * int(stats["fraction"] * bar_width)
        print(
            f"  {label:<22} {stats['count']:>6}  {stats['fraction']:>7.1%}  {bar}"
        )

    if report["class_weights"]:
        print()
        print("  Suggested class_weights (stroke classes only, for sklearn):")
        for label, weight in sorted(report["class_weights"].items()):
            print(f"    {label:<22} {weight:.4f}")
    print()
