"""Shared AUC uncertainty helpers (bootstrap CI, permutation p-value).

Used by the clean benchmark and Stage B. ``lsi_vlm/eval_stage_a.py`` keeps its own
``bootstrap_auc_ci``/``permutation_auc_pvalue``: they return ``(lo, hi)``/``None``
instead of ``(mean, lo, hi)``/NaN and draw permutations differently, so routing
Stage A through these would change already-reported Stage A numbers.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the ROC-AUC. Returns ``(mean, lo, hi)`` of the CI.

    Pairs ``(y_true, y_score)`` are resampled with replacement. Draws that
    contain only one class are skipped. If fewer than two valid draws remain,
    ``(nan, nan, nan)`` is returned.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, y_score[idx])))

    if len(aucs) < 2:
        return float("nan"), float("nan"), float("nan")

    arr = np.asarray(aucs, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(arr, alpha))
    hi = float(np.quantile(arr, 1.0 - alpha))
    return float(arr.mean()), lo, hi


def permutation_auc_pvalue(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_perm: int = 2000,
    seed: int = 0,
) -> float:
    """One-sided permutation p-value: P(AUC_perm >= AUC_obs).

    Uses the ``(count + 1) / (n_perm + 1)`` correction. Returns NaN when AUC
    is undefined (single class).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return float("nan")

    observed = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(n_perm)):
        yt = rng.permutation(y_true)
        if len(np.unique(yt)) < 2:
            continue
        if float(roc_auc_score(yt, y_score)) >= observed:
            count += 1
    return float(count + 1) / float(int(n_perm) + 1)
