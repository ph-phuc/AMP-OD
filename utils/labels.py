"""Read binary outlier labels without rounding fractional values."""

import numpy as np
import pandas as pd


def binary_labels(values):
    labels = pd.to_numeric(np.asarray(values).ravel(), errors="raise")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("expected binary labels (0 or 1)")
    return labels.astype(int)
