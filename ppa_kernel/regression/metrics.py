"""Regression metrics: PCC, Spearman, R^2, MAE, MAPE (numpy only).

Every run reports them per target on the original scale (after undoing the target transform), plus PCC and
R^2 on the transformed scale (``*_t``, e.g. log10), where the model was fitted. ``METRICS`` is the column
order of the result files.
"""
from __future__ import annotations

import numpy as np

METRICS = ("pcc", "spearman", "r2", "mae", "mape", "pcc_t", "r2_t")


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return sums[inv] / counts[inv]


def pcc(y: np.ndarray, p: np.ndarray) -> float:
    """Pearson correlation; NaN when either side is constant."""
    if np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def spearman(y, p) -> float:
    """Spearman rank correlation (Pearson of ranks, ties averaged)."""
    return pcc(_ranks(np.asarray(y)), _ranks(np.asarray(p)))


def r2(y, p) -> float:
    """Coefficient of determination 1 - SS_res / SS_tot; NaN for constant y."""
    ss = float(((y - np.mean(y)) ** 2).sum())
    return float("nan") if ss == 0 else 1.0 - float(((y - p) ** 2).sum()) / ss


def mae(y, p) -> float:
    """Mean absolute error."""
    return float(np.abs(y - p).mean())


def mape(y, p, eps: float) -> float:
    """Mean of |y - p| / max(|y|, eps), in percent."""
    return float((np.abs(y - p) / np.maximum(np.abs(y), eps)).mean() * 100)


def all_metrics(y: np.ndarray, p: np.ndarray, y_t: np.ndarray, p_t: np.ndarray, eps: float) -> dict:
    """Original-scale metrics plus PCC and R^2 on the transformed scale (``*_t``)."""
    return {"pcc": pcc(y, p), "spearman": spearman(y, p), "r2": r2(y, p), "mae": mae(y, p),
            "mape": mape(y, p, eps), "pcc_t": pcc(y_t, p_t), "r2_t": r2(y_t, p_t), "n": int(len(y))}
