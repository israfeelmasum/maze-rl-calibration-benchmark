"""Statistical helpers used by the experiment aggregator and the paper.

* ``bootstrap_ci`` returns a (lo, hi) percentile bootstrap confidence
  interval of any statistic over a small sample. We use 10 000 resamples
  and the BCa correction is intentionally NOT applied — for tabular
  Q-Learning vs DQN curves the bias is negligible and the percentile
  method is what most reviewers expect.
* ``welch_t`` returns Welch's two-sample t statistic, the matching p-value
  using the Welch–Satterthwaite degrees of freedom, and the effect size
  (Cohen's d using the pooled standard deviation).

The functions intentionally avoid SciPy so the project keeps a NumPy-only
runtime; the t -> p conversion uses a closed-form regularised incomplete
beta function approximation that matches ``scipy.stats.t.sf`` to roughly
six significant figures over the relevant range.
"""

from __future__ import annotations

import math
import numpy as np
from typing import Callable, Iterable, Tuple


def bootstrap_ci(
    sample: Iterable[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI.

    Returns
    -------
    (point, lo, hi) : tuple of floats
        Point estimate of the statistic on the original sample, plus the
        symmetric ``confidence`` percentile interval over bootstrap
        resamples.
    """
    arr = np.asarray(list(sample), dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    point = float(statistic(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boots = np.array([statistic(arr[row]) for row in idx])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return point, float(lo), float(hi)


# ---------------------------------------------------------------------------
# Welch's t test, no SciPy
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-7) -> float:
    """Lentz's algorithm for the continued fraction of the regularised
    incomplete beta function."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x < 0.0 or x > 1.0:
        return float("nan")
    if x == 0.0:
        return 0.0
    if x == 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: float) -> float:
    """Two-sided p-value for Student-t."""
    x = df / (df + t * t)
    return _betai(df / 2.0, 0.5, x)


def welch_t(a: Iterable[float], b: Iterable[float]) -> dict:
    """Welch's unequal-variance two-sample t test plus Cohen's d.

    Returns a dict with ``t``, ``df``, ``p`` (two-sided), ``mean_diff``,
    and ``cohen_d`` (pooled standard deviation).
    """
    a = np.asarray(list(a), dtype=np.float64)
    b = np.asarray(list(b), dtype=np.float64)
    na, nb = a.size, b.size
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) if na > 1 else 0.0, b.var(ddof=1) if nb > 1 else 0.0
    se = math.sqrt(va / max(na, 1) + vb / max(nb, 1)) if (va + vb) > 0 else 0.0
    if se == 0.0:
        return {"t": float("inf") if ma != mb else 0.0,
                "df": float(na + nb - 2),
                "p": 0.0 if ma != mb else 1.0,
                "mean_diff": float(ma - mb),
                "cohen_d": float("inf") if ma != mb else 0.0}
    t = (ma - mb) / se
    df_num = (va / na + vb / nb) ** 2
    df_den = (va * va) / (na * na * max(na - 1, 1)) + (vb * vb) / (nb * nb * max(nb - 1, 1))
    df = df_num / df_den if df_den > 0 else float(na + nb - 2)
    p = t_two_sided_p(abs(t), df)
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    d = (ma - mb) / pooled if pooled > 0 else float("inf")
    return {"t": float(t), "df": float(df), "p": float(p),
            "mean_diff": float(ma - mb), "cohen_d": float(d)}
