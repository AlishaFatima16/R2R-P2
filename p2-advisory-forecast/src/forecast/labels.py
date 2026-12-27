"""Label: does the package get at least one NEW advisory group in (t, t + horizon]?

The window is open at t (an advisory published exactly at t is already history and is a
feature) and closed at t + horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import utc64


def future_advisory_counts(published: pd.Series, snapshots: list[pd.Timestamp],
                           horizon_months: int) -> np.ndarray:
    a_t = np.sort(utc64(published)) if len(published) else np.array([], dtype="datetime64[ns]")
    out = []
    for t in snapshots:
        lo = np.searchsorted(a_t, utc64(t), side="right")
        hi = np.searchsorted(a_t, utc64(t + pd.DateOffset(months=horizon_months)), side="right")
        out.append(int(hi - lo))
    return np.array(out, dtype=int)
