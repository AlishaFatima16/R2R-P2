"""Point-in-time correctness and label boundaries."""
import numpy as np
import pandas as pd

from forecast.features import FEATURE_SETS, package_feature_rows
from forecast.labels import future_advisory_counts
from forecast.load import load_export
from forecast.panel import build_panel
from conftest import package_doc, write_export

T = pd.Timestamp("2020-01-01", tz="UTC")


def _frames(doc, tmp_path):
    m = write_export(tmp_path / "pk", {"p.json": doc})
    res = load_export(tmp_path / "pk", m)
    return res.releases, res.advisories


def test_future_events_do_not_change_features(tmp_path):
    base = package_doc("p", releases=[("1.0", "2018-01-01T00:00:00Z", 0), ("2.0", "2019-06-01T00:00:00Z", 0)],
                       advisories=[("A1", "2019-01-01T00:00:00Z", "high")])
    future = package_doc("p", releases=[("1.0", "2018-01-01T00:00:00Z", 0), ("2.0", "2019-06-01T00:00:00Z", 0),
                                                 ("9.0", "2020-01-02T00:00:00Z", 1)],
                         advisories=[("A1", "2019-01-01T00:00:00Z", "high"),
                                     ("A2", "2020-02-01T00:00:00Z", "critical")])
    r1, a1 = _frames(base, tmp_path / "a")
    r2, a2 = _frames(future, tmp_path / "b")
    f1 = package_feature_rows(r1, a1, [T])[0]
    f2 = package_feature_rows(r2, a2, [T])[0]
    for k in f1:
        assert (f1[k] == f2[k]) or (pd.isna(f1[k]) and pd.isna(f2[k])), k


def test_feature_values_by_hand(tmp_path):
    doc = package_doc("p", releases=[("1.0", "2018-01-01T00:00:00Z", 0), ("2.0", "2019-06-01T00:00:00Z", 0),
                                     ("2.1b1", "2019-11-01T00:00:00Z", 1)],
                      advisories=[("A1", "2018-03-01T00:00:00Z", "low"), ("A2", "2019-09-01T00:00:00Z", "critical")])
    f = package_feature_rows(*_frames(doc, tmp_path), [T])[0]
    assert f["releases_total"] == 3 and f["releases_365d"] == 2 and f["releases_90d"] == 1
    assert f["major_bumps_365d"] == 1                 # 1.x -> 2.0 inside the last year
    assert np.isclose(f["prerelease_share_365d"], 0.5)
    assert f["adv_total"] == 2 and f["adv_6m"] == 1 and f["adv_365d"] == 1
    assert f["worst_past_severity"] == "critical" and np.isclose(f["share_high_critical"], 0.5)
    assert f["days_since_last_adv"] == (T - pd.Timestamp("2019-09-01", tz="UTC")).days


def test_no_history_gives_missing_not_zero(tmp_path):
    doc = package_doc("p", releases=[("1.0", "2019-01-01T00:00:00Z", 0)])
    f = package_feature_rows(*_frames(doc, tmp_path), [T])[0]
    assert f["adv_total"] == 0 and np.isnan(f["days_since_last_adv"]) and f["worst_past_severity"] == "none"


def test_label_window_is_open_at_t_and_closed_at_t_plus_6m():
    pub = pd.Series(pd.to_datetime(["2020-01-01T00:00:00Z",     # exactly t: history, not label
                                    "2020-07-01T00:00:00Z"]))   # exactly t+6m: inside the label
    assert future_advisory_counts(pub, [T], 6).tolist() == [1]
    pub2 = pd.Series(pd.to_datetime(["2020-07-01T00:00:01Z"]))   # just after: outside
    assert future_advisory_counts(pub2, [T], 6).tolist() == [0]


def test_panel_has_no_banned_columns_as_features(tmp_path, two_packages):
    m = write_export(tmp_path / "pk", two_packages)
    panel = build_panel(load_export(tmp_path / "pk", m), "2018-01-01", "2020-01-01", 6)
    banned = {"package", "tier", "snapshot_t", "y", "n_future_advisories", "share_affected",
              "median_fix_days", "yanked", "year"}
    for feats in FEATURE_SETS.values():
        assert not banned & set(feats)
    assert panel.snapshot_t.min() >= pd.Timestamp("2018-04-01", tz="UTC") or \
        panel.groupby("package").snapshot_t.min().loc["risky"] == pd.Timestamp("2018-04-01", tz="UTC")


def test_incomplete_label_window_is_refused(tmp_path, two_packages):
    m = write_export(tmp_path / "pk", two_packages)
    import pytest
    with pytest.raises(ValueError, match="incomplete label window"):
        build_panel(load_export(tmp_path / "pk", m), "2018-01-01", "2020-01-01", 6, label_cutoff="2020-03-01")
