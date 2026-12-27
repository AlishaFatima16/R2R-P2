"""Preprocessing is fitted inside each training fold; metrics behave as defined."""

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from advisory_model.evaluate import at_k, package_bootstrap_ci, threshold_metrics
from advisory_model.pipeline import build_pipeline, signed_log1p
from advisory_model.search import f1_optimal_threshold, run_search
from advisory_model.splits import PurgedExpandingWindowSplit, temporal_masks
from advisory_panel import feature_columns

FEATS = feature_columns()
SPLITS = {
    "train_end": "2023-07-01",
    "test_start": "2024-01-01",
    "test_end": "2025-04-01",
    "stress_start": "2025-07-01",
    "stress_end": "2026-04-01",
}


def synthetic_panel(seed=0, n_pkg=30):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pkg):
        risk = rng.uniform()
        for t in pd.date_range("2016-01-01", "2025-04-01", freq="QS"):
            row = {f: float(rng.gamma(2, 2)) for f in FEATS}
            row["adv_groups_total"] = float(rng.poisson(risk * 10))
            row["releases_change_365d"] = float(rng.integers(-20, 20))
            row["days_since_last_advisory"] = np.nan if row["adv_groups_total"] == 0 else 30.0
            row.update(
                package=f"p{p}",
                snapshot=t,
                label_window_end=t + pd.DateOffset(months=6),
                label=int(rng.uniform() < 0.05 + 0.4 * risk),
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _train_cv(panel):
    train = panel[temporal_masks(panel, SPLITS)["train"]].reset_index(drop=True)
    cv = PurgedExpandingWindowSplit(
        train["snapshot"], train["label_window_end"], ["2021-01-01", "2022-01-01"], "2023-07-01"
    )
    return train, cv


def test_scaler_is_fitted_on_training_fold_only():
    train, cv = _train_cv(synthetic_panel())
    out = cross_validate(
        build_pipeline(FEATS),
        train[FEATS],
        train["label"],
        cv=list(cv.split(train)),
        return_estimator=True,
    )
    for est, (tr, _) in zip(out["estimator"], cv.split(train), strict=False):
        num = est.named_steps["prep"].named_transformers_["num"]
        z = num.named_steps["log"].transform(
            num.named_steps["impute"].transform(train.iloc[tr][FEATS])
        )
        assert np.allclose(num.named_steps["scale"].mean_, z.mean(axis=0))  # fold mean, not global


def test_search_only_sees_pre_test_rows():
    train, cv = _train_cv(synthetic_panel())
    search = run_search(train, train["label"].to_numpy(), FEATS, cv, n_iter=3)
    used = np.unique(np.concatenate([np.concatenate([a, b]) for a, b in cv.split(train)]))
    assert train["snapshot"].iloc[used].max() < pd.Timestamp(SPLITS["test_start"])
    assert search.n_features_in_ == len(FEATS) and 0 <= search.best_score_ <= 1


def test_negative_and_missing_values_are_handled():
    assert signed_log1p(np.array([-3.0, 0.0, 3.0])).tolist() == [-np.log1p(3), 0.0, np.log1p(3)]
    panel = synthetic_panel(n_pkg=8)
    pipe = build_pipeline(FEATS).fit(panel[FEATS], panel["label"])
    new = panel[FEATS].head(3).copy()
    new["median_release_gap_days_730d"] = np.nan
    assert np.isfinite(pipe.predict_proba(new)).all()


def test_precision_at_k_by_hand():
    s, y = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.3]), np.array([1, 0, 1, 1, 0, 0])
    m = at_k(s, y, ["q1"] * 3 + ["q2"] * 3, list("abcdef"), k=2)
    assert np.isclose(m["precision_at_2"], 0.5) and np.isclose(m["recall_at_2"], 0.75)


def test_threshold_metrics_and_bootstrap():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([0.1, 0.4, 0.8, 0.6, 0.2, 0.9, 0.7, 0.3])
    assert threshold_metrics(y, p, 0.5)["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 0, "tp": 3}
    assert 0 < f1_optimal_threshold(y, p) <= 0.9
    ci = package_bootstrap_ci(y, p, list("aabbccdd"), n_boot=200, random_state=0)
    assert ci["pr_auc_ci95"][0] <= ci["pr_auc_ci95"][1]
