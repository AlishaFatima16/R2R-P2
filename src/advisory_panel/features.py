"""Features of one package at one snapshot.

compute_features drops everything dated at or after the snapshot before it calculates anything,
so no feature can depend on the future.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from itertools import pairwise
from statistics import median

from packaging.version import InvalidVersion, Version

from .export import PackageHistory, Release

DAYS_PER_YEAR = 365.25


def _version(text: str) -> Version | None:
    try:
        return Version(text)
    except InvalidVersion:
        return None


def _branch_events(releases: list[Release]) -> tuple[list[datetime], list[datetime]]:
    """Times of final releases that raised the major version, and of those behind the newest."""
    majors, backports = [], []
    newest: Version | None = None
    for release in releases:
        version = _version(release.version)
        if release.is_prerelease or version is None:
            continue
        if newest is not None and version.major > newest.major:
            majors.append(release.time)
        if newest is not None and version < newest:
            backports.append(release.time)
        else:
            newest = version
    return majors, backports


def compute_features(package: PackageHistory, snapshot: datetime) -> dict[str, float | int | None]:
    releases = [r for r in package.releases if r.time < snapshot]
    advisories = [a.published for a in package.advisories if a.published < snapshot]
    uploads = [r.time for r in releases]

    def days_since(moment: datetime) -> int:
        return (snapshot - moment).days

    def recent(times: list[datetime], days: int) -> int:
        return sum(t >= snapshot - timedelta(days=days) for t in times)

    age = days_since(uploads[0])
    last_year = recent(uploads, 365)
    dates = sorted({t.date() for t in uploads if t >= snapshot - timedelta(days=730)})
    gaps = [(later - earlier).days for earlier, later in pairwise(dates)]
    prereleases = [r.time for r in releases if r.is_prerelease]
    majors, backports = _branch_events(releases)

    return {
        "adv_groups_total": len(advisories),
        "adv_groups_last_182d": recent(advisories, 182),
        "adv_groups_last_365d": recent(advisories, 365),
        "adv_groups_last_730d": recent(advisories, 730),
        "has_prior_advisory": int(bool(advisories)),
        "days_since_last_advisory": days_since(advisories[-1]) if advisories else None,
        "adv_groups_per_year": len(advisories) / max(age / DAYS_PER_YEAR, 1.0),
        "package_age_days": age,
        "releases_total": len(releases),
        "releases_last_90d": recent(uploads, 90),
        "releases_last_365d": last_year,
        "releases_change_365d": (2 * last_year - recent(uploads, 730)) if age >= 730 else None,
        "days_since_last_release": days_since(uploads[-1]),
        "median_release_gap_days_730d": float(median(gaps)) if gaps else None,
        "prerelease_share_365d": recent(prereleases, 365) / last_year if last_year else None,
        "new_major_versions_730d": recent(majors, 730),
        "backport_releases_365d": recent(backports, 365),
    }
