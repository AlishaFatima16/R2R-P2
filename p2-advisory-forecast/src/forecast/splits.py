"""Leakage-safe temporal splits.

Why purging is needed: the label at snapshot t looks 6 months ahead, (t, t+6m].
A training row at t' = val_start - 3 months has a label window that runs 3 months INTO
the validation period, so it carries information about validation outcomes.
Rule used everywhere: a row may be used for training only if

    t' + horizon <= first time being evaluated

With quarterly snapshots and a 6-month horizon this drops exactly one quarter
before each validation/test block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t


class PurgedExpandingWindowSplit:
    """scikit-learn compatible CV splitter over snapshot times.

    Fold i validates on [val_starts[i], val_starts[i+1]) (last fold: up to final_val_end,
    inclusive) and trains on every earlier row whose label window ends by val_starts[i].
    """

    def __init__(self, times, val_starts, horizon_months: int, final_val_end):
        self.times = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
        self.val_starts = [_ts(v) for v in val_starts]
        self.horizon = pd.DateOffset(months=horizon_months)
        self.final_val_end = _ts(final_val_end)
        if any(b <= a for a, b in zip(self.val_starts, self.val_starts[1:])):
            raise ValueError("val_starts must be strictly increasing")

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self.val_starts)

    def split(self, X=None, y=None, groups=None):
        if X is not None and len(X) != len(self.times):
            raise ValueError("X and times have different lengths")
        t = self.times
        label_end = t + self.horizon
        for i, start in enumerate(self.val_starts):
            if i + 1 < len(self.val_starts):
                val = (t >= start) & (t < self.val_starts[i + 1])
            else:
                val = (t >= start) & (t <= self.final_val_end)
            train = (t < start) & (label_end <= start)
            if not train.any() or not val.any():
                raise ValueError(f"fold starting {start.date()} has an empty train or validation set")
            yield np.flatnonzero(train), np.flatnonzero(val)


def temporal_masks(times, cfg_splits: dict, horizon_months: int) -> dict[str, np.ndarray]:
    """Boolean masks for the training pool, the held-out test set and the stress test."""
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    train_end, test_start = _ts(cfg_splits["train_end"]), _ts(cfg_splits["test_start"])
    if train_end + pd.DateOffset(months=horizon_months) > test_start:
        raise ValueError("training labels would overlap the test period: move train_end back")
    return {
        "train": np.asarray(t <= train_end),
        "test": np.asarray((t >= test_start) & (t <= _ts(cfg_splits["test_end"]))),
        "stress": np.asarray((t >= _ts(cfg_splits["stress_start"])) & (t <= _ts(cfg_splits["stress_end"]))),
    }
