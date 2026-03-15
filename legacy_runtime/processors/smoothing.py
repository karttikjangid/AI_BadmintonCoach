"""SmoothingBank — OneEuroFilter bank for keypoint smoothing.

Manages one (x, y) filter pair per tracked keypoint and applies them in bulk.
"""

from processors.one_euro_filter import OneEuroFilter


class SmoothingBank:
    """Adaptive low-pass filtering for a set of named keypoints."""

    def __init__(
        self,
        keypoint_names: tuple[str, ...],
        min_cutoff: float = 1.0,
        beta: float = 0.007,
    ) -> None:
        self._filters: dict[str, dict[str, OneEuroFilter]] = {}
        for name in keypoint_names:
            self._filters[name] = {
                "x": OneEuroFilter(min_cutoff=min_cutoff, beta=beta),
                "y": OneEuroFilter(min_cutoff=min_cutoff, beta=beta),
            }

    def apply(self, raw_pose: dict, timestamp: float) -> dict:
        """Apply OneEuroFilter to raw keypoint coordinates.

        Args:
            raw_pose: Output from PoseAdapter — raw coords only.
            timestamp: Shared per-frame timestamp (context.md #2).

        Returns:
            Dict with same structure, but x/y replaced with smoothed values.
            Keypoints missing from raw_pose are excluded (context.md #3).
        """
        smoothed = {}
        for name, coords in raw_pose.items():
            if name not in self._filters:
                continue

            fx = self._filters[name]["x"]
            fy = self._filters[name]["y"]

            smoothed[name] = {
                "x": round(fx(coords["x"], timestamp), 1),
                "y": round(fy(coords["y"], timestamp), 1),
                "conf": coords["conf"],
            }

        return smoothed

    def reset(self) -> None:
        """Reset all filter state (call when tracking is lost)."""
        for per_joint in self._filters.values():
            per_joint["x"].reset()
            per_joint["y"].reset()
