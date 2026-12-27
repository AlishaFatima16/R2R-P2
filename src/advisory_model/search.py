"""Cross-validated hyperparameter search on the training pool only.

The search swaps the whole `model` step, so one RandomizedSearchCV compares regularised
logistic regression and histogram gradient boosting under identical folds and scoring.
The test set is never passed to this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV

from .pipeline import build_pipeline


def param_distributions(random_state: int = 42) -> list[dict]:
    return [
        {
            "model": [
                LogisticRegression(
                    class_weight="balanced",
                    solver="saga",
                    max_iter=20000,
                    random_state=random_state,
                )
            ],
            "model__alpha": loguniform(1e-1, 1e3),  # regularisation strength (= 1/C)
            "model__l1_ratio": [0.0, 0.5, 1.0],  # 0 = L2, 1 = L1, 0.5 = elastic net
        },
        {
            "model": [
                HistGradientBoostingClassifier(class_weight="balanced", random_state=random_state)
            ],
            "model__learning_rate": loguniform(1e-2, 3e-1),
            "model__max_depth": [2, 3, 4, None],
            "model__max_leaf_nodes": [7, 15, 31],
            "model__min_samples_leaf": [10, 20, 50, 100],
            "model__l2_regularization": loguniform(1e-4, 10),
            "model__max_iter": [100, 200, 400],
        },
    ]


def run_search(
    X: pd.DataFrame,
    y: np.ndarray,
    features: list[str],
    cv,
    n_iter: int,
    scoring: str = "average_precision",
    random_state: int = 42,
) -> RandomizedSearchCV:
    search = RandomizedSearchCV(
        build_pipeline(features, random_state=random_state),
        param_distributions(random_state),
        n_iter=n_iter,
        scoring=scoring,
        cv=list(cv.split(X)),
        refit=True,
        random_state=random_state,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X[features], y)
    return search


def out_of_fold_scores(estimator, X: pd.DataFrame, y: np.ndarray, features: list[str], cv):
    """Re-fit the chosen configuration on each CV fold and score that fold's validation rows.
    These predictions (never the test set) are used to choose the decision threshold."""
    idx_all, p_all = [], []
    for tr, va in cv.split(X):
        est = clone(estimator).fit(X.iloc[tr][features], y[tr])
        idx_all.append(va)
        p_all.append(est.predict_proba(X.iloc[va][features])[:, 1])
    idx = np.concatenate(idx_all)
    return idx, np.concatenate(p_all)


def f1_optimal_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[int(np.argmax(f1[:-1]))])
