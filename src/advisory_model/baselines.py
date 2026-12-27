"""Baselines the model must beat. Each returns a score per row (higher = riskier).

* prior       - constant training positive rate (what "no information" achieves)
* history     - advisory groups published so far
* persistence - at least one advisory group in the last 182 days (the most recent
                fully observed outcome at the snapshot)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def prior_scores(y_train: np.ndarray, n: int) -> np.ndarray:
    return np.full(n, float(np.mean(y_train)))


def history_scores(X: pd.DataFrame) -> np.ndarray:
    return X["adv_groups_total"].to_numpy(dtype=float)


def persistence_scores(X: pd.DataFrame) -> np.ndarray:
    return (X["adv_groups_last_182d"].to_numpy() > 0).astype(float)


BASELINES = {
    "history (advisory groups so far)": history_scores,
    "persistence (advisory in last 182 days)": persistence_scores,
}
