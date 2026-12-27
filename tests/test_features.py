from datetime import UTC, datetime

import pytest

from advisory_panel.export import Advisory, PackageHistory, Release
from advisory_panel.features import compute_features


def day(text):
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def history(releases, advisories=()):
    return PackageHistory(
        "pkg", "A",
        tuple(Release(day(t), v, "rc" in v) for v, t in releases),
        tuple(Advisory(day(t), f"CVE-{i}") for i, t in enumerate(advisories)))


ALPHA = history(
    [("1.0", "2018-02-10"), ("1.1", "2019-06-01"), ("2.0rc1", "2019-12-01"),
     ("2.0", "2020-01-15"), ("1.2", "2020-03-01")],
    ["2019-07-01", "2020-08-20"])


def test_hand_computed_values():
    # Worked out by hand from ALPHA's dates; 2020 is a leap year.
    assert compute_features(ALPHA, day("2020-04-01")) == {
        "adv_groups_total": 1,
        "adv_groups_last_182d": 0,
        "adv_groups_last_365d": 1,
        "adv_groups_last_730d": 1,
        "has_prior_advisory": 1,
        "days_since_last_advisory": 275,
        "adv_groups_per_year": pytest.approx(365.25 / 781),
        "package_age_days": 781,
        "releases_total": 5,
        "releases_last_90d": 2,
        "releases_last_365d": 4,
        "releases_change_365d": 4,
        "days_since_last_release": 31,
        "median_release_gap_days_730d": 46.0,
        "prerelease_share_365d": 0.25,
        "new_major_versions_730d": 1,
        "backport_releases_365d": 1,
    }


def test_event_exactly_at_the_snapshot_is_not_history():
    at = day("2020-04-01")
    package = history([("1.0", "2019-01-01"), ("1.1", "2020-04-01")], ["2020-04-01"])
    features = compute_features(package, at)
    assert (features["releases_total"], features["adv_groups_total"]) == (1, 0)


def test_lookback_window_includes_its_first_instant_only():
    package = history([("1.0", "2019-01-01"), ("1.1", "2020-01-02"), ("1.2", "2020-01-01")])
    # 90 days before 2020-04-01 is 2020-01-02.
    assert compute_features(package, day("2020-04-01"))["releases_last_90d"] == 1


def test_undefined_values_are_none_not_zero():
    features = compute_features(history([("1.0", "2018-01-01")]), day("2019-06-01"))
    assert features["days_since_last_advisory"] is None  # never had one
    assert features["median_release_gap_days_730d"] is None  # one release has no gap
    assert features["prerelease_share_365d"] is None  # nothing released in the window
    assert features["releases_change_365d"] is None  # under two years old, no full prior year
    assert features["has_prior_advisory"] == 0


def test_advisory_rate_of_a_young_package_is_not_inflated():
    package = history([("1.0", "2020-03-31")], ["2020-03-31"])
    assert compute_features(package, day("2020-04-01"))["adv_groups_per_year"] == 1.0


def test_same_day_releases_count_as_one_step_in_the_release_rhythm():
    package = history([("1.0", "2020-01-01"), ("1.1", "2020-01-11"), ("0.9", "2020-01-11"),
                       ("1.2", "2020-01-31")])
    features = compute_features(package, day("2020-04-01"))
    assert features["median_release_gap_days_730d"] == 15.0


def test_prereleases_are_neither_new_majors_nor_backports():
    package = history([("1.0", "2020-01-01"), ("2.0rc1", "2020-01-05"), ("1.1rc1", "2020-01-06"),
                       ("1.1", "2020-01-07")])
    features = compute_features(package, day("2020-04-01"))
    assert (features["new_major_versions_730d"], features["backport_releases_365d"]) == (0, 0)


def test_version_that_is_not_pep440_still_counts_as_a_release():
    package = history([("1.0", "2020-01-01"), ("banana", "2020-01-05"), ("2.0", "2020-01-09")])
    features = compute_features(package, day("2020-04-01"))
    assert (features["releases_total"], features["new_major_versions_730d"]) == (3, 1)


def test_removing_the_future_changes_nothing():
    for snapshot in ("2018-04-01", "2019-07-01", "2020-01-01", "2020-04-01", "2020-10-01"):
        at = day(snapshot)
        past = PackageHistory(
            "pkg", "A", tuple(r for r in ALPHA.releases if r.time < at),
            tuple(a for a in ALPHA.advisories if a.published < at))
        assert compute_features(ALPHA, at) == compute_features(past, at)
