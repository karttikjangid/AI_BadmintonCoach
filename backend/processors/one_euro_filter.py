"""
OneEuroFilter — Temporal smoothing for noisy signals.

Implements the 1€ Filter algorithm:
    https://gery.casiez.net/1euro/

Used to smooth raw (x, y) keypoint coordinates from YOLO pose detection.
One instance per axis per keypoint (6 total for right arm).

No external dependencies — pure math only.
"""

import math


class OneEuroFilter:
    """
    1€ Filter: low-pass filter with adaptive cutoff frequency.

    At low speeds → aggressive smoothing (reduces jitter).
    At high speeds → less smoothing (preserves fast motion).

    Args:
        min_cutoff: Minimum cutoff frequency (Hz). Lower = more smoothing.
        beta: Speed coefficient. Higher = less lag during fast motion.
        d_cutoff: Cutoff frequency for derivative smoothing (Hz).
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        # Internal state
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _smoothing_factor(t_e: float, cutoff: float) -> float:
        """Compute exponential smoothing factor alpha."""
        r = 2.0 * math.pi * cutoff * t_e
        return r / (r + 1.0)

    def __call__(self, x: float, t: float) -> float:
        """
        Filter a single value at a given timestamp.

        Args:
            x: Raw input value (one axis of one keypoint).
            t: Timestamp in seconds (from time.perf_counter()).

        Returns:
            Smoothed value.
        """
        if self._t_prev is None:
            # First sample — no filtering possible, initialize state
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = t
            return x

        # Time delta
        t_e = t - self._t_prev
        if t_e <= 0.0:
            # Duplicate or out-of-order timestamp — return previous
            return self._x_prev if self._x_prev is not None else x

        # Type narrowing for static checkers: _x_prev is initialized after first-sample guard
        x_prev = self._x_prev if self._x_prev is not None else x

        # Smooth the derivative (velocity estimate)
        a_d = self._smoothing_factor(t_e, self.d_cutoff)
        dx = (x - x_prev) / t_e
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        # Adaptive cutoff: faster motion → higher cutoff → less smoothing
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # Smooth the signal
        a = self._smoothing_factor(t_e, cutoff)
        x_hat = a * x + (1.0 - a) * x_prev

        # Update state
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t

        return x_hat

    def reset(self) -> None:
        """Clear filter state. Use when tracking is lost."""
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None
