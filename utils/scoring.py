"""Standardize features, fit PyOD detectors, and return their outlier scores."""

import ast as ast_module
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler


def build_pyod_model(model_str: str, n_samples: int):
    """
    Parse one model-pool line (Python tuple literal) and return a
    ready-to-fit PyOD instance.

    n_samples is used to cap n_neighbors for distance-based detectors so
    that n_neighbors < n_samples (a hard PyOD requirement).
    """
    from pyod.models.hbos import HBOS
    from pyod.models.loda import LODA
    from pyod.models.iforest import IForest
    from pyod.models.knn import KNN
    from pyod.models.lof import LOF
    from pyod.models.ocsvm import OCSVM
    from pyod.models.abod import ABOD
    from pyod.models.cof import COF

    spec = ast_module.literal_eval(model_str)
    name, params = spec[0], spec[1]

    def _cap_k(k):
        return max(1, min(int(k), n_samples - 2))

    if name == "HBOS":
        n_bins, tol = params
        return HBOS(n_bins=int(n_bins), tol=float(tol))
    elif name == "LODA":
        n_cuts, n_bins = params
        return LODA(n_bins=int(n_bins), n_random_cuts=int(n_cuts))
    elif name == "IForest":
        n_est, max_samp = params
        return IForest(n_estimators=int(n_est), max_samples=float(max_samp),
                       random_state=42)
    elif name == "kNN":
        method, k = params
        return KNN(method=str(method), n_neighbors=_cap_k(k))
    elif name == "LOF":
        metric, k = params
        return LOF(metric=str(metric), n_neighbors=_cap_k(k))
    elif name == "OCSVM":
        kernel, nu = params
        # max_iter=1000 bounds the SVM solver: on features with very large
        # standardized values the dual solver may not converge with the
        # default max_iter=-1.
        return OCSVM(kernel=str(kernel), nu=float(nu), max_iter=1000)
    elif name == "ABOD":
        k = params
        return ABOD(n_neighbors=_cap_k(k))
    elif name == "COF":
        k = params
        return COF(n_neighbors=_cap_k(k))
    else:
        raise ValueError(f"Unknown model family: {name}")


def score_one_model(model_str: str, X: np.ndarray) -> np.ndarray:
    """Standardize X and return one finite float32 outlier score per row."""
    n = X.shape[0]
    try:
        np.random.seed(42)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_fit = StandardScaler().fit_transform(X.astype(np.float64))
            model = build_pyod_model(model_str, n)
            model.fit(X_fit)
            scores = model.decision_scores_.astype(np.float32)
            if scores.shape != (n,) or not np.isfinite(scores).all():
                raise ValueError("expected one finite outlier score per row")
            return scores
    except Exception as exc:
        raise ValueError(f"detector {model_str} failed: {exc}") from exc


def run_all_models(X: np.ndarray, models: list, n_jobs: int = 4) -> np.ndarray:
    """
    Score X with every model in the pool using joblib Parallel.

    Returns an (n_samples, n_models) float32 array.
    Column j corresponds to models[j] (same order as the pool file).
    """
    X32 = X.astype(np.float32)
    score_cols = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(score_one_model)(m, X32) for m in models
    )
    return np.column_stack(score_cols)
