"""Select an outlier detector for an unlabeled target using a small synthetic history."""

from ast import literal_eval
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from algorithms.ampod import AMPODConfig, AMPODSelector
from utils.scoring import run_all_models, score_one_model


def make_dataset(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(84, 5)).astype(np.float32)
    y = np.zeros(len(X), dtype=int)
    outliers = rng.choice(len(X), size=8, replace=False)
    X[outliers, :2] += 3
    y[outliers] = 1
    return X, y


def main():
    probes = AMPODConfig().probe_model_names
    candidates = [*probes, "('kNN', ('median', 10))"]
    models = [literal_eval(candidate) for candidate in candidates]
    with TemporaryDirectory() as directory:
        root = Path(directory)
        data_dir = root / "data"
        score_dir = root / "standard_pool" / "scores"
        data_dir.mkdir()
        score_dir.mkdir(parents=True)

        history = []
        for seed in range(3):
            name = f"history_{seed}"
            X, y = make_dataset(seed)
            scores = run_all_models(X, candidates, n_jobs=1)
            np.savetxt(data_dir / f"{name}_X.csv", X, delimiter=",")
            np.savetxt(score_dir / f"{name}.csv", scores, delimiter=",")
            for model, column in zip(models, scores.T):
                history.append((name, model, average_precision_score(y, column)))

        ap = pd.DataFrame(history, columns=["dataset", "model", "ap"])
        selector = AMPODSelector(directory).fit(ap, models)
        target, _ = make_dataset(3)
        probe_scores = run_all_models(target, probes, n_jobs=1)
        selected = selector.select_from_probes(probe_scores, target)
        scores = score_one_model(str(selected), target)
        print(f"Selected detector: {selected}")
        print(f"Selection route: {selector.last_selection['route']}")
        print(f"Highest-scoring target rows (zero-based): {np.argsort(-scores)[:5].tolist()}")


if __name__ == "__main__":
    main()
