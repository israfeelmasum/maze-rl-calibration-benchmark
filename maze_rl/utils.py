"""Plotting and statistics helpers used by the experiment script."""

from __future__ import annotations

import numpy as np
from typing import Iterable


def smooth(x: Iterable[float], k: int = 20) -> np.ndarray:
    """Simple symmetric moving average for visualisation only."""
    x = np.asarray(list(x), dtype=np.float64)
    if len(x) == 0:
        return x
    k = max(1, int(k))
    pad = np.concatenate([np.full(k - 1, x[0]), x])
    cumsum = np.cumsum(pad)
    return (cumsum[k - 1:] - np.concatenate([[0], cumsum[:-k]])) / k


def mean_std_curves(curves):
    """Stack a list of equal-length curves and return (mean, std)."""
    arr = np.asarray([list(c) for c in curves], dtype=np.float64)
    return arr.mean(axis=0), arr.std(axis=0)


def auc(curve, dx: float = 1.0) -> float:
    """Trapezoidal area under curve for sample efficiency comparisons."""
    return float(np.trapz(np.asarray(curve, dtype=np.float64), dx=dx))


def first_threshold_step(steps, values, threshold: float) -> int:
    """Return the first step index where ``value >= threshold``; -1 if never."""
    for s, v in zip(steps, values):
        if v >= threshold:
            return int(s)
    return -1
