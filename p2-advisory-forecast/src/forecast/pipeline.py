"""The scikit-learn Pipeline: preprocessing + model in one object.

Because imputation, log-scaling, standardisation and one-hot encoding live INSIDE the
Pipeline, cross-validation re-fits them on each training fold only. Nothing is ever
fitted on validation or test rows.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import CATEGORICAL_FEATURES, SEVERITY_ORDER


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [f for f in features if f not in CATEGORICAL_FEATURES]
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            # median of the TRAINING fold; add_indicator keeps "was missing" as a signal
            # (e.g. days_since_last_adv is missing when there has never been an advisory)
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),  # counts/days are >= 0 and skewed
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", OneHotEncoder(categories=[SEVERITY_ORDER] * len(categorical),
                                                  handle_unknown="ignore"), categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_pipeline(features: list[str], model=None, random_state: int = 42) -> Pipeline:
    model = model or LogisticRegression(class_weight="balanced", solver="saga",
                                        max_iter=20000, random_state=random_state)
    return Pipeline([("prep", build_preprocessor(features)), ("model", model)])
