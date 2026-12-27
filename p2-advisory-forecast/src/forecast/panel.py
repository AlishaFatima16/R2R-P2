"""Build the package x quarter panel and write it idempotently.

One row = (package, snapshot_t). A package enters the panel at the first quarter start
after its first known release. Output is sorted and written atomically (temp file, then
rename), so re-running produces the same file and never appends duplicates.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .features import FEATURE_SETS, package_feature_rows
from .labels import future_advisory_counts
from .load import LoadResult

ID_COLUMNS = ["package", "tier", "snapshot_t"]
LABEL_COLUMNS = ["n_future_advisories", "y"]


def quarter_starts(first: str, last: str) -> list[pd.Timestamp]:
    return list(pd.date_range(first, last, freq="QS", tz="UTC"))


def build_panel(data: LoadResult, first: str, last: str, horizon_months: int,
                label_cutoff: str | None = None) -> pd.DataFrame:
    snapshots = quarter_starts(first, last)
    if label_cutoff is not None:
        cutoff = pd.Timestamp(label_cutoff, tz="UTC")
        late = [t for t in snapshots if t + pd.DateOffset(months=horizon_months) > cutoff]
        if late:
            raise ValueError(f"snapshot {late[0].date()} has an incomplete label window "
                             f"(data ends {cutoff.date()})")

    rels = data.releases.groupby("package")
    advs = data.advisories.groupby("package")
    empty_adv = data.advisories.iloc[0:0]
    frames = []
    for pkg, tier in data.packages.sort_values("package").itertuples(index=False):
        if pkg not in rels.groups:
            continue
        r = rels.get_group(pkg)
        a = advs.get_group(pkg) if pkg in advs.groups else empty_adv
        first_release = r["uploaded_at"].min()
        snaps = [t for t in snapshots if t >= first_release]
        if not snaps:
            continue
        feats = pd.DataFrame(package_feature_rows(r, a, snaps))
        feats.insert(0, "snapshot_t", snaps)
        feats.insert(0, "tier", tier)
        feats.insert(0, "package", pkg)
        feats["n_future_advisories"] = future_advisory_counts(a["published_at"], snaps, horizon_months)
        feats["y"] = (feats["n_future_advisories"] > 0).astype(int)
        frames.append(feats)

    panel = pd.concat(frames, ignore_index=True)
    cols = ID_COLUMNS + FEATURE_SETS["all"] + LABEL_COLUMNS
    return panel[cols].sort_values(["snapshot_t", "package"]).reset_index(drop=True)


def write_atomic(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path
