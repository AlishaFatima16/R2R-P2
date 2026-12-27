import numpy as np
import pandas as pd
import pytest

from forecast.splits import PurgedExpandingWindowSplit, temporal_masks

TIMES = pd.Series(np.repeat(pd.date_range("2015-01-01", "2026-04-01", freq="QS", tz="UTC"), 3))
SPLITS = {"train_end": "2023-07-01", "test_start": "2024-01-01", "test_end": "2025-04-01",
          "stress_start": "2025-07-01", "stress_end": "2026-04-01"}


def _cv(times):
    return PurgedExpandingWindowSplit(times, ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"],
                                      6, "2023-07-01")


def test_no_training_label_window_overlaps_validation():
    train_times = TIMES[TIMES <= pd.Timestamp("2023-07-01", tz="UTC")].reset_index(drop=True)
    for tr, va in _cv(train_times).split(train_times):
        t_tr, t_va = train_times.iloc[tr], train_times.iloc[va]
        assert (t_tr + pd.DateOffset(months=6)).max() <= t_va.min()
        assert t_tr.max() < t_va.min()


def test_purge_drops_exactly_one_quarter():
    train_times = TIMES[TIMES <= pd.Timestamp("2023-07-01", tz="UTC")].reset_index(drop=True)
    tr, va = next(_cv(train_times).split(train_times))
    assert train_times.iloc[tr].max() == pd.Timestamp("2019-07-01", tz="UTC")   # 2019-Q4 purged
    assert train_times.iloc[va].min() == pd.Timestamp("2020-01-01", tz="UTC")


def test_validation_blocks_are_disjoint_and_ordered():
    train_times = TIMES[TIMES <= pd.Timestamp("2023-07-01", tz="UTC")].reset_index(drop=True)
    vals = [va for _, va in _cv(train_times).split(train_times)]
    assert all(len(np.intersect1d(a, b)) == 0 for i, a in enumerate(vals) for b in vals[i + 1:])
    assert [train_times.iloc[v].min() for v in vals] == sorted(train_times.iloc[v].min() for v in vals)


def test_test_and_stress_never_overlap_training():
    m = temporal_masks(TIMES, SPLITS, 6)
    assert not (m["train"] & m["test"]).any() and not (m["test"] & m["stress"]).any()
    last_train = TIMES[m["train"]].max()
    assert last_train + pd.DateOffset(months=6) <= TIMES[m["test"]].min()   # 2023-Q4 purged


def test_overlapping_config_is_refused():
    bad = dict(SPLITS, train_end="2023-10-01")
    with pytest.raises(ValueError, match="overlap"):
        temporal_masks(TIMES, bad, 6)
