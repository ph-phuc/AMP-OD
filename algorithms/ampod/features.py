"""
Descriptor z of a dataset (25 dims), computed from the scores of the three anchors (HBOS, LODA,
IForest) and the raw data X. Each anchor score vector is min-max normalized first, and s_base is
the mean of the three normalized anchor scores.

    dim  1      log(1 + n)
    dims 2-13   mean, std, skewness, excess kurtosis of each normalized anchor score
    dims 14-16  Spearman correlation of each pair of anchors
    dims 17-20  mean, std, entropy (50 bins on [0, 1]) and Gini coefficient of s_base
    dims 21-22  AUMV and AUEM of s_base on X (10 random 5-dim subspaces, 101 grid points)
    dims 23-25  log(1 + d), log(1 + n / d), mean feature std of X (first 500 rows)

The selector standardizes z over the training datasets before use.
"""

from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.stats import entropy, kurtosis, skew, spearmanr


def _normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.nan_to_num(scores, nan=0.0, posinf=1e9, neginf=0.0).astype(np.float64)
    lo, hi = scores.min(), scores.max()
    if hi - lo > 1e-9:
        return (scores - lo) / (hi - lo)
    return np.zeros_like(scores)


def _entropy(scores: np.ndarray, n_bins: int = 50) -> float:
    hist, _ = np.histogram(_normalize(scores), bins=n_bins, range=(0.0, 1.0))
    probs = hist / (hist.sum() + 1e-10)
    return float(entropy(probs + 1e-10))


def _gini(scores: np.ndarray) -> float:
    s = np.sort(np.abs(scores).astype(np.float64))
    n = len(s)
    if n == 0 or s.sum() < 1e-10:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * s) / (n * s.sum())) - (n + 1.0) / n)


def anchor_block(score_mat: np.ndarray, anchor_cols: List[int]) -> np.ndarray:
    """Dims 1-20."""
    n = score_mat.shape[0]
    feats: List[float] = [np.log1p(n)]
    anchors = [_normalize(score_mat[:, c]) for c in anchor_cols]
    for s in anchors:
        feats.extend([float(np.mean(s)), float(np.std(s)), float(skew(s)), float(kurtosis(s))])
    for i in range(len(anchors)):
        for j in range(i + 1, len(anchors)):
            if np.std(anchors[i]) > 1e-10 and np.std(anchors[j]) > 1e-10:
                corr, _ = spearmanr(anchors[i], anchors[j])
                feats.append(float(np.clip(corr, -1.0, 1.0)))
            else:
                feats.append(0.0)
    s_base = np.mean(anchors, axis=0)
    feats.extend([float(np.mean(s_base)), float(np.std(s_base)), _entropy(s_base), _gini(s_base)])
    return np.array(feats, dtype=np.float32)


def base_score(score_mat: np.ndarray, anchor_cols: List[int]) -> np.ndarray:
    """s_base: mean of the normalized anchor scores."""
    return np.mean([_normalize(score_mat[:, c]) for c in anchor_cols], axis=0).astype(np.float64)


def geometry_block(X: np.ndarray, s_base: np.ndarray, k: int = 100, J: int = 10,
                   subspace_dim: int = 5, seed: int = 42) -> np.ndarray:
    """Dims 21-22: area under the mass-volume curve (AUMV) and the excess-mass curve (AUEM).

    X is min-max normalized per column. The volume of a point set is the volume of its bounding box,
    averaged over J random subspaces of subspace_dim features. MV(alpha) is the log-volume of the
    top-alpha fraction of points by s_base; EM(t) = mass(s_base >= t) - t * volume(s_base >= t).
    Both curves use k + 1 grid points on [0, 1] and the trapezoidal rule.
    """
    n, d = X.shape
    if n < 2 or d < 1:
        return np.zeros(2, dtype=np.float32)
    rng = np.random.RandomState(seed)
    sub_d = min(d, subspace_dim)

    X_norm = np.zeros_like(X, dtype=np.float64)
    for j in range(d):
        lo, hi = X[:, j].min(), X[:, j].max()
        if hi - lo > 1e-10:
            X_norm[:, j] = (X[:, j] - lo) / (hi - lo)
    subspaces = [rng.choice(d, size=sub_d, replace=False) if d > sub_d else np.arange(d) for _ in range(J)]

    def avg_log_volume(P: np.ndarray) -> float:
        if P.shape[0] <= 1:
            return -50.0
        return float(np.mean([float(np.sum(np.log(np.maximum(P[:, f].max(axis=0) - P[:, f].min(axis=0), 1e-10))))
                              for f in subspaces]))

    def avg_volume(P: np.ndarray) -> float:
        if P.shape[0] <= 1:
            return 0.0
        return float(np.mean([float(np.prod(np.maximum(P[:, f].max(axis=0) - P[:, f].min(axis=0), 1e-10)))
                              for f in subspaces]))

    X_sorted = X_norm[np.argsort(-s_base)]
    alphas = np.linspace(0, 1, k + 1)
    mv = np.zeros(k + 1)
    for i, alpha in enumerate(alphas):
        mv[i] = avg_log_volume(X_sorted[:max(1, min(int(np.ceil(alpha * n)), n))])
    aumv = float(np.trapezoid(mv, alphas))

    thresholds = np.linspace(0, 1, k + 1)
    em = np.zeros(k + 1)
    for i, t in enumerate(thresholds):
        mask = s_base >= t
        n_above = int(mask.sum())
        em[i] = n_above / n - t * (avg_volume(X_norm[mask]) if n_above > 1 else 0.0)
    auem = float(np.trapezoid(em, thresholds))
    return np.array([aumv, auem], dtype=np.float32)


def data_block(X_raw: Optional[pd.DataFrame], n: int) -> np.ndarray:
    """Dims 23-25, from the raw feature table (zeros if X is missing)."""
    if X_raw is None:
        return np.zeros(3, dtype=np.float32)
    d = X_raw.shape[1]
    mean_std = X_raw.head(500).select_dtypes(include=[np.number]).std().mean()
    return np.array([np.log1p(d), np.log1p(n / max(d, 1)), float(np.nan_to_num(mean_std, nan=0.0))],
                    dtype=np.float32)


def descriptor(score_mat: np.ndarray, X_raw: Optional[pd.DataFrame], anchor_cols: List[int]) -> np.ndarray:
    """The 25-dim descriptor z of one dataset."""
    n = score_mat.shape[0]
    z_anchor = anchor_block(score_mat, anchor_cols)
    if X_raw is not None and X_raw.shape[0] == n:
        X = np.nan_to_num(X_raw.to_numpy(dtype=np.float64), nan=0.0, posinf=1e9, neginf=0.0)
        z_geo = geometry_block(X, base_score(score_mat, anchor_cols))
    else:
        z_geo = np.zeros(2, dtype=np.float32)
    return np.concatenate([z_anchor, z_geo, data_block(X_raw, n)])
