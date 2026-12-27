from datetime import UTC, datetime

import pandas as pd
import pytest

from advisory_panel.config import PanelConfig
from advisory_panel.export import Advisory, Export, PackageHistory, Release, load_export
from advisory_panel.panel import PanelError, add_months, build_panel, snapshots, validate_panel
from advisory_panel.provenance import verify_export
from advisory_panel.spec import COLUMNS, feature_columns

CONFIG = PanelConfig(first_snapshot=datetime(2019, 1, 1, tzinfo=UTC))


def ts(text):
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


@pytest.fixture
def panel(make_export):
    export = make_export()
    return build_panel(load_export(export.path, verify_export(export.path, export.manifest_path)),
                       CONFIG)


def row(frame, package, snapshot):
    found = frame[(frame["package"] == package) & (frame["snapshot"] == snapshot)]
    assert len(found) == 1
    return found.iloc[0]


def test_snapshots_are_quarter_starts_up_to_the_export():
    got = snapshots(ts("2020-07-01"), ts("2021-02-15"))
    assert [s.date().isoformat() for s in got] == ["2020-07-01", "2020-10-01", "2021-01-01"]


def test_first_snapshot_must_be_a_quarter_start():
    with pytest.raises(ValueError, match="quarter"):
        PanelConfig(first_snapshot=ts("2020-02-01"))


def test_add_months_crosses_the_year():
    assert add_months(ts("2020-10-01"), 6) == ts("2021-04-01")


def test_package_enters_at_the_first_snapshot_after_its_first_release(panel):
    beta = panel.labelled[panel.labelled["package"] == "beta"]
    assert beta["snapshot"].min() == "2020-01-01"  # first upload was 2019-11-20
    assert row(panel.labelled, "beta", "2020-01-01")["package_entry"] == "2019-11-20"


def test_only_fully_observed_windows_are_labelled(panel):
    # Export made 2021-02-15: the 2020-07-01 window closes 2021-01-01, the next one 2021-04-01.
    assert panel.labelled["snapshot"].max() == "2020-07-01"
    assert sorted(panel.unlabelled["snapshot"].unique()) == ["2020-10-01", "2021-01-01"]
    assert not {"label", "new_groups_in_window", "new_groups_backfilled"} & set(
        panel.unlabelled.columns)


def test_label_counts_new_groups_in_the_next_six_months(panel):
    assert row(panel.labelled, "alpha", "2020-04-01")["label"] == 1
    assert row(panel.labelled, "alpha", "2020-04-01")["label_window_end"] == "2020-10-01"
    assert row(panel.labelled, "alpha", "2020-01-01")["label"] == 0


def test_advisory_for_an_old_cve_is_marked_as_backfill(panel):
    beta = row(panel.labelled, "beta", "2020-04-01")  # CVE-2017-9, published 2020
    assert (beta["label"], beta["new_groups_in_window"], beta["new_groups_backfilled"]) == (1, 1, 1)
    assert row(panel.labelled, "alpha", "2020-04-01")["new_groups_backfilled"] == 0


def test_window_boundaries_partition_time():
    package = PackageHistory(
        "p", "A", (Release(ts("2018-01-01"), "1", False),),
        (Advisory(ts("2020-01-01"), "CVE-2020-1"), Advisory(ts("2020-07-01"), "CVE-2020-2")))
    frame = build_panel(Export(ts("2021-02-15"), [package]), CONFIG).labelled
    first, later = row(frame, "p", "2020-01-01"), row(frame, "p", "2020-07-01")
    assert (first["adv_groups_total"], first["new_groups_in_window"]) == (0, 1)
    assert (later["adv_groups_total"], later["new_groups_in_window"]) == (1, 1)


def test_tier_b_is_marked_selection_biased(panel):
    flags = panel.labelled.groupby("tier")["selection_biased"].unique()
    assert (list(flags["A"]), list(flags["B"])) == ([0], [1])


def test_columns_are_exactly_the_specified_ones(panel):
    assert list(panel.labelled.columns) == [c.name for c in COLUMNS]


def test_feature_groups_support_the_ablation():
    history, activity = feature_columns("advisory_history"), feature_columns("release_maintenance")
    assert history and activity and not set(history) & set(activity)
    assert feature_columns() == history + activity
    with pytest.raises(ValueError, match="group"):
        feature_columns("typo")


@pytest.mark.parametrize(("damage", "message"), [
    (lambda f: f.assign(yanked=0), "columns"),
    (lambda f: pd.concat([f, f.head(1)]), "duplicate"),
    (lambda f: f.assign(label=2), "label"),
    (lambda f: f.assign(releases_total=pd.NA), "releases_total"),
    (lambda f: f.assign(releases_total=-1), "releases_total"),
    (lambda f: f.assign(package_entry=f["snapshot"]), "entry"),
])
def test_validation_refuses_a_damaged_panel(panel, damage, message):
    validate_panel(panel.labelled)
    with pytest.raises(PanelError, match=message):
        validate_panel(damage(panel.labelled))
