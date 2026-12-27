"""The scikit-learn Pipeline: preprocessing + model in one object.

Imputation, the log transform and standardisation live INSIDE the Pipeline, so
cross-validation re-fits them on each training fold only.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def signed_log1p(x):
    """log(1 + |x|) with the sign kept: compresses skewed counts and day gaps, and also
    works for releases_change_365d, which can be negative."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = Pipeline(
        [
            # median of the TRAINING fold; add_indicator keeps "was missing" as a signal
            # (e.g. days_since_last_advisory is empty when there has never been an advisory)
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, features)], remainder="drop", verbose_feature_names_out=False
    )


def build_pipeline(features: list[str], model=None, random_state: int = 42) -> Pipeline:
    model = model or LogisticRegression(
        class_weight="balanced", solver="saga", max_iter=20000, random_state=random_state
    )
    return Pipeline([("prep", build_preprocessor(features)), ("model", model)])
