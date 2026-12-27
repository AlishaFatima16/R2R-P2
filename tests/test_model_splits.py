"""Purged temporal splits for the modelling stage."""

import numpy as np
import pandas as pd
import pytest

from advisory_model.splits import PurgedExpandingWindowSplit, temporal_masks

SNAPS = pd.Series(np.repeat(pd.date_range("2016-01-01", "2026-04-01", freq="QS"), 3))
FRAME = pd.DataFrame({"snapshot": SNAPS, "label_window_end": SNAPS + pd.DateOffset(months=6)})
SPLITS = {
    "train_end": "2023-07-01",
    "test_start": "2024-01-01",
    "test_end": "2025-04-01",
    "stress_start": "2025-07-01",
    "stress_end": "2026-04-01",
}
VAL_STARTS = ["2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01"]


def _train():
    return FRAME[temporal_masks(FRAME, SPLITS)["train"]].reset_index(drop=True)


def _cv(df):
    return PurgedExpandingWindowSplit(
        df["snapshot"], df["label_window_end"], VAL_STARTS, "2023-07-01"
    )


def test_no_training_label_window_reaches_validation():
    df = _train()
    for tr, va in _cv(df).split(df):
        assert df["label_window_end"].iloc[tr].max() <= df["snapshot"].iloc[va].min()


def test_purge_drops_exactly_one_quarter():
    df = _train()
    tr, va = next(_cv(df).split(df))
    assert df["snapshot"].iloc[tr].max() == pd.Timestamp("2019-07-01")  # 2019-Q4 purged
    assert df["snapshot"].iloc[va].min() == pd.Timestamp("2020-01-01")


def test_validation_blocks_are_disjoint_and_cover_the_pool_end():
    df = _train()
    vals = [va for _, va in _cv(df).split(df)]
    assert all(len(np.intersect1d(a, b)) == 0 for i, a in enumerate(vals) for b in vals[i + 1 :])
    assert df["snapshot"].iloc[vals[-1]].max() == pd.Timestamp("2023-07-01")


def test_test_and_stress_never_overlap_training():
    m = temporal_masks(FRAME, SPLITS)
    assert not (m["train"] & m["test"]).any() and not (m["test"] & m["stress"]).any()
    assert FRAME["label_window_end"][m["train"]].max() <= FRAME["snapshot"][m["test"]].min()


def test_overlapping_config_is_refused():
    with pytest.raises(ValueError, match="overlap"):
        temporal_masks(FRAME, dict(SPLITS, train_end="2023-10-01"))
