"""Settings that change what the panel contains."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime
from pathlib import Path


@dataclass(frozen=True)
class PanelConfig:
    first_snapshot: datetime
    horizon_months: int = 6
    # A group counts as backfilled when it is published this many calendar years, or more, after
    # the year in its CVE id.
    backfill_years: int = 2
    # The build stops when the rejection report grows past these limits.
    max_rejected_packages: int = 0
    max_rejected_record_share: float = 0.01

    def __post_init__(self):
        start = self.first_snapshot
        if (start.month - 1) % 3 or start != datetime(start.year, start.month, 1, tzinfo=UTC):
            raise ValueError("first_snapshot must be the first day of a quarter")
        if self.horizon_months < 1:
            raise ValueError("horizon_months must be at least 1")


def load_config(path: Path) -> PanelConfig:
    values = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    unknown = values.keys() - {f.name for f in fields(PanelConfig)}
    if unknown:
        raise ValueError(f"{path}: unknown settings: {', '.join(sorted(unknown))}")
    start = values.get("first_snapshot")
    if type(start) is not date:
        raise ValueError(f"{path}: first_snapshot must be a date such as 2016-01-01")
    values["first_snapshot"] = datetime(start.year, start.month, start.day, tzinfo=UTC)
    return PanelConfig(**values)
