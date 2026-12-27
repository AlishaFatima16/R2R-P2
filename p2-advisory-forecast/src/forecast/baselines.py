"""Baselines the model must beat. Each returns a score per row (higher = riskier).

* prior       - constant training positive rate (what "no information" achieves)
* history     - number of past advisories; "packages with a history keep getting them"
* persistence - did the package get an advisory in the last 6 months (the most recent
                label that is fully observed at time t)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def prior_scores(y_train: np.ndarray, n: int) -> np.ndarray:
    return np.full(n, float(np.mean(y_train)))


def history_scores(X: pd.DataFrame) -> np.ndarray:
    return X["adv_total"].to_numpy(dtype=float)


def persistence_scores(X: pd.DataFrame) -> np.ndarray:
    return (X["adv_6m"].to_numpy() > 0).astype(float)


BASELINES = {"history (past advisory count)": history_scores,
             "persistence (advisory in last 6 months)": persistence_scores}
