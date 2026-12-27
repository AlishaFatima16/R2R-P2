"""Turn package histories into the package-quarter panel."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from .config import PanelConfig
from .export import Advisory, Export, PackageHistory
from .features import compute_features
from .spec import COLUMNS

CVE_YEAR = re.compile(r"CVE-(\d{4})-")


class PanelError(Exception):
    """The finished panel breaks one of its own rules."""


@dataclass
class Panel:
    labelled: pd.DataFrame
    # Snapshots whose label window was still open on export day: features only, for forecasting.
    unlabelled: pd.DataFrame


def add_months(moment: datetime, months: int) -> datetime:
    years, month = divmod(moment.month - 1 + months, 12)
    return moment.replace(year=moment.year + years, month=month + 1)


def snapshots(first: datetime, last: datetime) -> list[datetime]:
    found = []
    while first <= last:
        found.append(first)
        first = add_months(first, 3)
    return found


def is_backfilled(advisory: Advisory, years: int) -> bool:
    match = CVE_YEAR.match(advisory.group_id)
    return bool(match) and advisory.published.year - int(match[1]) >= years


def _row(package: PackageHistory, snapshot: datetime, window_end: datetime,
         config: PanelConfig) -> dict:
    new = [a for a in package.advisories if snapshot <= a.published < window_end]
    return {
        "package": package.name,
        "snapshot": snapshot.date().isoformat(),
        "tier": package.tier,
        "selection_biased": int(package.tier == "B"),
        "package_entry": package.entry.date().isoformat(),
        "label_window_end": window_end.date().isoformat(),
        "label": int(bool(new)),
        "new_groups_in_window": len(new),
        "new_groups_backfilled": sum(is_backfilled(a, config.backfill_years) for a in new),
        **compute_features(package, snapshot),
    }


def build_panel(export: Export, config: PanelConfig) -> Panel:
    labelled, unlabelled = [], []
    for snapshot in snapshots(config.first_snapshot, export.generated_at):
        window_end = add_months(snapshot, config.horizon_months)
        rows = labelled if window_end <= export.generated_at else unlabelled
        rows.extend(_row(package, snapshot, window_end, config)
                    for package in sorted(export.packages, key=lambda p: p.name)
                    if package.entry < snapshot)
    dtypes = {c.name: c.dtype for c in COLUMNS}
    targets = [c.name for c in COLUMNS if c.role == "target"]
    return Panel(
        pd.DataFrame(labelled, columns=list(dtypes)).astype(dtypes),
        pd.DataFrame(unlabelled, columns=list(dtypes)).astype(dtypes).drop(columns=targets))


def validate_panel(frame: pd.DataFrame, *, labelled: bool = True) -> None:
    """Check the rules every consumer relies on. Raises PanelError at the first broken one."""
    columns = [c for c in COLUMNS if labelled or c.role != "target"]
    if list(frame.columns) != [c.name for c in columns]:
        raise PanelError("columns differ from the specification: "
                         f"{sorted(set(frame.columns) ^ {c.name for c in columns})}")
    if frame.duplicated(["package", "snapshot"]).any():
        raise PanelError("duplicate package-snapshot rows")
    for column in columns:
        values = frame[column.name]
        if not column.nullable and values.isna().any():
            raise PanelError(f"{column.name}: empty values in a column that must be filled")
        # Counts, ages and shares cannot be negative; only the year-on-year change can.
        if (column.dtype != "string" and column.name != "releases_change_365d"
                and (values.dropna() < 0).any()):
            raise PanelError(f"{column.name}: negative values")
    if (frame["package_entry"] >= frame["snapshot"]).any():
        raise PanelError("rows exist before the package's entry date")
    if labelled and not (frame["label"] == (frame["new_groups_in_window"] > 0)).all():
        raise PanelError("label does not match new_groups_in_window")
