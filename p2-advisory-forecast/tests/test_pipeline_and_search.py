"""Preprocessing is fitted inside each training fold; the test set never reaches the search."""
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from forecast.evaluate import at_k, package_bootstrap_ci, threshold_metrics
from forecast.features import FEATURE_SETS, NUMERIC_FEATURES, SEVERITY_ORDER
from forecast.pipeline import build_pipeline
from forecast.search import f1_optimal_threshold, run_search
from forecast.splits import PurgedExpandingWindowSplit, temporal_masks


def synthetic_panel(seed=0, n_pkg=30):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2016-01-01", "2025-04-01", freq="QS", tz="UTC")
    rows = []
    for p in range(n_pkg):
        risk = rng.uniform(0, 1)
        for t in times:
            row = {f: rng.gamma(2, 2) for f in NUMERIC_FEATURES}
            row["adv_total"] = rng.poisson(risk * 10)
            row["days_since_last_adv"] = np.nan if row["adv_total"] == 0 else rng.uniform(1, 900)
            row.update(package=f"p{p}", tier="A", snapshot_t=t,
                       worst_past_severity=rng.choice(SEVERITY_ORDER),
                       y=int(rng.uniform() < 0.05 + 0.4 * risk))
            rows.append(row)
    return pd.DataFrame(rows)


SPLITS = {"train_end": "2023-07-01", "test_start": "2024-01-01", "test_end": "2025-04-01",
          "stress_start": "2025-07-01", "stress_end": "2026-04-01"}


def test_scaler_is_fitted_on_training_fold_only():
    panel = synthetic_panel()
    train = panel[temporal_masks(panel.snapshot_t, SPLITS, 6)["train"]].reset_index(drop=True)
    cv = PurgedExpandingWindowSplit(train.snapshot_t, ["2021-01-01", "2022-01-01"], 6, "2023-07-01")
    feats = FEATURE_SETS["all"]
    out = cross_validate(build_pipeline(feats), train[feats], train.y, cv=list(cv.split(train)),
                         return_estimator=True)
    for est, (tr, _) in zip(out["estimator"], cv.split(train)):
        num = est.named_steps["prep"].named_transformers_["num"]
        Z = num.named_steps["log1p"].transform(num.named_steps["impute"].transform(
            train.iloc[tr][[f for f in feats if f in NUMERIC_FEATURES]]))
        assert np.allclose(num.named_steps["scale"].mean_, Z.mean(axis=0))   # fold mean, not global


def test_search_only_sees_training_rows():
    panel = synthetic_panel()
    m = temporal_masks(panel.snapshot_t, SPLITS, 6)
    train = panel[m["train"]].reset_index(drop=True)
    cv = PurgedExpandingWindowSplit(train.snapshot_t, ["2021-01-01", "2022-01-01"], 6, "2023-07-01")
    search = run_search(train, train.y.to_numpy(), FEATURE_SETS["all"], cv, n_iter=3)
    assert search.n_features_in_ == len(FEATURE_SETS["all"])
    used = np.unique(np.concatenate([np.concatenate([a, b]) for a, b in cv.split(train)]))
    assert train.snapshot_t.iloc[used].max() < pd.Timestamp(SPLITS["test_start"], tz="UTC")
    assert 0 <= search.best_score_ <= 1


def test_pipeline_handles_missing_values_and_unseen_category():
    panel = synthetic_panel(n_pkg=8)
    feats = FEATURE_SETS["all"]
    pipe = build_pipeline(feats).fit(panel[feats], panel.y)
    new = panel[feats].head(3).copy()
    new.loc[:, "releases_365d"] = np.nan
    new.loc[:, "worst_past_severity"] = "unknown-level"
    assert pipe.predict_proba(new).shape == (3, 2)


def test_precision_at_k_by_hand():
    s = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.3])
    y = np.array([1, 0, 1, 1, 0, 0])
    t = ["q1", "q1", "q1", "q2", "q2", "q2"]
    p = list("abcdef")
    m = at_k(s, y, t, p, k=2)
    assert np.isclose(m["precision_at_2"], (0.5 + 0.5) / 2)
    assert np.isclose(m["recall_at_2"], (0.5 + 1.0) / 2)


def test_threshold_metrics_and_bootstrap():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([.1, .4, .8, .6, .2, .9, .7, .3])
    m = threshold_metrics(y, p, 0.5)
    assert m["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 0, "tp": 3}
    assert 0 < f1_optimal_threshold(y, p) <= 0.9
    ci = package_bootstrap_ci(y, p, list("aabbccdd"), n_boot=200, random_state=0)
    assert ci["pr_auc_ci95"][0] <= ci["pr_auc_ci95"][1]
