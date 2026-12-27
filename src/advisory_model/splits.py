"""Leakage-safe temporal splits on the advisory_panel panel.

Each label covers [snapshot, label_window_end), six months ahead. A training row is only
allowed if its label window has closed before the evaluated period starts:

    label_window_end <= first evaluated snapshot

This is the purging rule from docs/panel_and_feature_spec.md, section 8. With quarterly
snapshots it removes exactly one quarter before every validation or test block.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ts(x) -> pd.Timestamp:
    return pd.Timestamp(x)


class PurgedExpandingWindowSplit:
    """scikit-learn compatible CV splitter.

    Fold i validates on snapshots in [val_starts[i], val_starts[i+1]) (the last fold up to
    final_val_end, inclusive) and trains on earlier rows whose label window ends by
    val_starts[i].
    """

    def __init__(self, snapshots, label_window_ends, val_starts, final_val_end):
        self.snapshots = pd.DatetimeIndex(pd.to_datetime(snapshots))
        self.window_ends = pd.DatetimeIndex(pd.to_datetime(label_window_ends))
        if len(self.snapshots) != len(self.window_ends):
            raise ValueError("snapshots and label_window_ends have different lengths")
        self.val_starts = [_ts(v) for v in val_starts]
        self.final_val_end = _ts(final_val_end)
        if any(b <= a for a, b in zip(self.val_starts, self.val_starts[1:], strict=False)):
            raise ValueError("val_starts must be strictly increasing")

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self.val_starts)

    def split(self, X=None, y=None, groups=None):
        if X is not None and len(X) != len(self.snapshots):
            raise ValueError("X and the split's snapshots have different lengths")
        t, end = self.snapshots, self.window_ends
        for i, start in enumerate(self.val_starts):
            if i + 1 < len(self.val_starts):
                val = (t >= start) & (t < self.val_starts[i + 1])
            else:
                val = (t >= start) & (t <= self.final_val_end)
            train = (t < start) & (end <= start)
            if not train.any() or not val.any():
                raise ValueError(
                    f"fold starting {start.date()} has an empty train or validation set"
                )
            yield np.flatnonzero(train), np.flatnonzero(val)


def temporal_masks(panel: pd.DataFrame, s: dict) -> dict[str, np.ndarray]:
    """Boolean masks for the training pool, the held-out test set and the stress test."""
    t = pd.DatetimeIndex(panel["snapshot"])
    end = pd.DatetimeIndex(panel["label_window_end"])
    test_start = _ts(s["test_start"])
    train = t <= _ts(s["train_end"])
    if (end[train] > test_start).any():
        raise ValueError("training labels would overlap the test period: move train_end back")
    return {
        "train": np.asarray(train),
        "test": np.asarray((t >= test_start) & (t <= _ts(s["test_end"]))),
        "stress": np.asarray((t >= _ts(s["stress_start"])) & (t <= _ts(s["stress_end"]))),
    }
