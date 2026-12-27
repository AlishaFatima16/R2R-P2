"""Point-in-time features for one package at one snapshot time t.

Rule: every feature uses only events dated at or before t. Releases and advisories
after t are invisible. tests/test_features.py checks this by adding future events and
asserting that nothing changes.

Deliberately NOT used (see README, "Leakage controls"):
* package name and seed tier (identity; Tier B was selected on the outcome);
* release `yanked` flags (the yank may have happened after t, and the export has no date);
* anything from the export's `stats` block (computed on the export date);
* resolved dependency graphs (current-only in Project 1);
* calendar year (would extrapolate the rising base rate instead of learning risk).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from packaging.version import InvalidVersion, Version

SEVERITY_ORDER = ["none", "unrated", "low", "medium", "high", "critical"]

HISTORY_FEATURES = ["adv_total", "adv_6m", "adv_365d", "adv_730d",
                    "days_since_last_adv", "share_high_critical"]
ACTIVITY_FEATURES = ["pkg_age_days", "days_since_last_release", "releases_total",
                     "releases_90d", "releases_365d", "prerelease_share_365d",
                     "major_bumps_365d"]
CATEGORICAL_FEATURES = ["worst_past_severity"]          # part of the history group
NUMERIC_FEATURES = HISTORY_FEATURES + ACTIVITY_FEATURES

FEATURE_SETS = {
    "history": HISTORY_FEATURES + CATEGORICAL_FEATURES,
    "activity": ACTIVITY_FEATURES,
    "all": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
}

DAY = pd.Timedelta(days=1)


def utc64(x):
    """UTC timestamps -> tz-naive numpy datetime64 (needed for np.searchsorted)."""
    if isinstance(x, pd.Timestamp):
        return x.tz_convert("UTC").tz_localize(None).to_datetime64()
    if len(x) == 0:
        return np.array([], dtype="datetime64[ns]")
    return pd.DatetimeIndex(x).tz_convert("UTC").tz_localize(None).to_numpy()


def _major(version: str) -> int | None:
    try:
        return Version(version).major
    except InvalidVersion:
        return None


def package_feature_rows(releases: pd.DataFrame, advisories: pd.DataFrame,
                         snapshots: list[pd.Timestamp]) -> list[dict]:
    """Features for one package at each snapshot. Inputs are that package's rows only."""
    rel = releases.sort_values(["uploaded_at", "version"]).reset_index(drop=True)
    adv = advisories.sort_values(["published_at", "advisory_id"]).reset_index(drop=True)
    r_t = utc64(rel["uploaded_at"])
    a_t = utc64(adv["published_at"])

    # A release is a "major bump" if its major version is higher than every earlier one.
    majors = rel["version"].map(_major)
    is_bump, best = [], None
    for m in majors:
        bump = m is not None and best is not None and m > best
        is_bump.append(bump)
        if m is not None:
            best = m if best is None else max(best, m)
    is_bump = np.array(is_bump, dtype=bool)
    is_pre = rel["is_prerelease"].to_numpy(dtype=bool)
    sev_rank = adv["level"].map(SEVERITY_ORDER.index).to_numpy() if len(adv) else np.array([])
    high_crit = adv["level"].isin(["high", "critical"]).to_numpy()

    rows = []
    for t in snapshots:
        tn = utc64(t)
        n_rel = int(np.searchsorted(r_t, tn, side="right"))   # releases with uploaded_at <= t
        n_adv = int(np.searchsorted(a_t, tn, side="right"))   # advisories with published_at <= t

        def rel_since(delta):
            return n_rel - int(np.searchsorted(r_t, utc64(t - delta), side="right"))

        def adv_since(start):
            return n_adv - int(np.searchsorted(a_t, utc64(start), side="right"))

        r365 = rel_since(365 * DAY)
        lo365 = n_rel - r365
        row = {
            "pkg_age_days": (t - rel["uploaded_at"].iloc[0]) / DAY if n_rel else np.nan,
            "days_since_last_release": (t - rel["uploaded_at"].iloc[n_rel - 1]) / DAY if n_rel else np.nan,
            "releases_total": n_rel,
            "releases_90d": rel_since(90 * DAY),
            "releases_365d": r365,
            "prerelease_share_365d": is_pre[lo365:n_rel].mean() if r365 else np.nan,
            "major_bumps_365d": int(is_bump[lo365:n_rel].sum()),
            "adv_total": n_adv,
            "adv_6m": adv_since(t - pd.DateOffset(months=6)),
            "adv_365d": adv_since(t - 365 * DAY),
            "adv_730d": adv_since(t - 730 * DAY),
            "days_since_last_adv": (t - adv["published_at"].iloc[n_adv - 1]) / DAY if n_adv else np.nan,
            "share_high_critical": high_crit[:n_adv].mean() if n_adv else np.nan,
            "worst_past_severity": SEVERITY_ORDER[int(sev_rank[:n_adv].max())] if n_adv else "none",
        }
        rows.append(row)
    return rows
