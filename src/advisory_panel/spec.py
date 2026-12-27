"""The panel's columns: the single definition used to build, validate and document it."""

from __future__ import annotations

from dataclasses import dataclass

ADVISORY = "advisory_history"
RELEASE = "release_maintenance"


@dataclass(frozen=True)
class Column:
    name: str
    role: str  # key | meta | target | feature
    dtype: str  # string | Int64 | Float64
    description: str
    group: str | None = None
    nullable: bool = False


COLUMNS: tuple[Column, ...] = (
    Column("package", "key", "string", "Canonical (PEP 503) package name."),
    Column("snapshot", "key", "string",
           "Quarter start, 00:00 UTC. Features use events strictly before it."),
    Column("tier", "meta", "string", "A = most downloaded; B = chosen for many advisories."),
    Column("selection_biased", "meta", "Int64", "1 for every Tier B row, 0 for Tier A."),
    Column("package_entry", "meta", "string", "Date of the first dated PyPI upload."),
    Column("label_window_end", "meta", "string",
           "End of the label window (exclusive). Use it to purge training rows."),
    Column("label", "target", "Int64",
           "1 if at least one new advisory group is published in [snapshot, label_window_end)."),
    Column("new_groups_in_window", "target", "Int64", "How many groups the label is based on."),
    Column("new_groups_backfilled", "target", "Int64",
           "How many of those were published 2+ calendar years after their CVE year."),

    Column("adv_groups_total", "feature", "Int64", "Advisory groups published so far.", ADVISORY),
    Column("adv_groups_last_182d", "feature", "Int64",
           "Advisory groups published in the last 182 days.", ADVISORY),
    Column("adv_groups_last_365d", "feature", "Int64",
           "Advisory groups published in the last 365 days.", ADVISORY),
    Column("adv_groups_last_730d", "feature", "Int64",
           "Advisory groups published in the last 730 days.", ADVISORY),
    Column("has_prior_advisory", "feature", "Int64", "1 if adv_groups_total > 0.", ADVISORY),
    Column("days_since_last_advisory", "feature", "Int64",
           "Whole days since the latest group. Empty if there has never been one.",
           ADVISORY, nullable=True),
    Column("adv_groups_per_year", "feature", "Float64",
           "adv_groups_total / package age in years, with age floored at one year.", ADVISORY),

    Column("package_age_days", "feature", "Int64", "Whole days since package_entry.", RELEASE),
    Column("releases_total", "feature", "Int64", "Releases uploaded so far.", RELEASE),
    Column("releases_last_90d", "feature", "Int64", "Releases in the last 90 days.", RELEASE),
    Column("releases_last_365d", "feature", "Int64", "Releases in the last 365 days.", RELEASE),
    Column("releases_change_365d", "feature", "Int64",
           "Releases in the last 365 days minus the 365 days before that. Empty if the package is "
           "under 730 days old.", RELEASE, nullable=True),
    Column("days_since_last_release", "feature", "Int64", "Whole days since the latest release.",
           RELEASE),
    Column("median_release_gap_days_730d", "feature", "Float64",
           "Median days between distinct release dates in the last 730 days. Empty with fewer "
           "than two dates.", RELEASE, nullable=True),
    Column("prerelease_share_365d", "feature", "Float64",
           "Share of the last 365 days' releases that are pre- or dev-releases. Empty if there "
           "were none.", RELEASE, nullable=True),
    Column("new_major_versions_730d", "feature", "Int64",
           "Final releases in the last 730 days that raised the highest major version.", RELEASE),
    Column("backport_releases_365d", "feature", "Int64",
           "Final releases in the last 365 days numbered below the highest version already out "
           "(maintenance of an older branch).", RELEASE),
)

FEATURE_GROUPS = (ADVISORY, RELEASE)


def feature_columns(group: str | None = None) -> list[str]:
    """Model inputs, in panel order; pass a group name to get one side of the ablation."""
    if group is not None and group not in FEATURE_GROUPS:
        raise ValueError(f"unknown feature group {group!r}; expected one of {FEATURE_GROUPS}")
    return [c.name for c in COLUMNS if c.role == "feature" and group in (None, c.group)]
