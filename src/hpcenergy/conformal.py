"""Rolling conformal correction for the P90 bound, using only jobs finished before submission."""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.partition(scores, k - 1)[k - 1])


def rolling_offsets(cal_end: np.ndarray, cal_score: np.ndarray, query_time: np.ndarray,
                    alpha: float = 0.1, window: int = 2000, min_n: int = 200) -> np.ndarray:
    order = np.argsort(cal_end, kind="stable")
    end = np.asarray(cal_end)[order]
    score = np.asarray(cal_score, dtype=float)[order]
    n_before = np.searchsorted(end, np.asarray(query_time), side="left")

    out = np.zeros(len(n_before))
    for n in np.unique(n_before):
        if n < min_n:
            continue
        out[n_before == n] = conformal_quantile(score[max(0, n - window):n], alpha)
    return out
