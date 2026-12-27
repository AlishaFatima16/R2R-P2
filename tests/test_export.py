import pytest

from advisory_panel.export import ExportError, load_export
from advisory_panel.provenance import verify_export

from .conftest import advisory, default_packages, release


def load(export):
    return load_export(export.path, verify_export(export.path, export.manifest_path))


def reasons(loaded):
    return [(r.package, r.record_type, r.reason_code, r.field) for r in loaded.rejections]


def test_clean_export_loads_every_record(make_export):
    loaded = load(make_export())
    alpha, beta = loaded.packages
    assert (alpha.name, alpha.tier, len(alpha.releases), len(alpha.advisories)) == (
        "alpha", "A", 5, 2)
    assert beta.tier == "B"
    assert loaded.rejections == []
    assert loaded.records_seen == 9


def test_histories_are_sorted_by_time(make_export):
    alpha = load(make_export()).packages[0]
    assert [r.version for r in alpha.releases] == ["1.0", "1.1", "2.0rc1", "2.0", "1.2"]


@pytest.mark.parametrize(("bad", "reason", "field"), [
    (release("9", None), "missing_field", "t"),
    (release(None, "2020-01-01T00:00:00Z"), "missing_field", "v"),
    (release("9", "yesterday"), "invalid_timestamp", "t"),
    (release("9", 20200101), "type_error", "t"),
    (release("9", "2021-02-15T00:00:01Z"), "future_timestamp", "t"),
    (release("9", "2020-01-01T00:00:00Z", pre="maybe"), "type_error", "p"),
    ("not a release", "unexpected_structure", None),
])
def test_bad_release_is_rejected_with_a_reason_and_the_rest_survive(
        make_export, bad, reason, field):
    packages = default_packages()
    packages["alpha"]["releases"].append(bad)
    loaded = load(make_export(packages))
    assert len(loaded.packages[0].releases) == 5
    assert reasons(loaded) == [("alpha", "release", reason, field)]


@pytest.mark.parametrize(("bad", "reason", "field"), [
    (advisory("CVE-2020-9", None), "missing_field", "published"),
    (advisory("CVE-2020-9", "2020-13-01T00:00:00Z"), "invalid_timestamp", "published"),
    (advisory(None, "2020-01-01T00:00:00Z"), "missing_field", "id"),
])
def test_bad_advisory_is_rejected_with_a_reason(make_export, bad, reason, field):
    packages = default_packages()
    packages["alpha"]["advisories"].append(bad)
    loaded = load(make_export(packages))
    assert len(loaded.packages[0].advisories) == 2
    assert ("alpha", "advisory", reason, field) in reasons(loaded)


def test_duplicate_version_keeps_the_earliest_upload_whatever_the_order(make_export):
    for position in (0, 5):
        packages = default_packages()
        packages["alpha"]["releases"].insert(position, release("1.0", "2020-06-01T00:00:00Z"))
        loaded = load(make_export(packages))
        assert loaded.packages[0].releases[0].time.year == 2018
        assert reasons(loaded) == [("alpha", "release", "duplicate_conflict", "v")]


def test_unreadable_package_file_rejects_that_package_only(make_export):
    export = make_export()
    (export.path / "packages" / "beta.json").write_bytes(b"{not json")
    export.sign()
    loaded = load(export)
    assert [p.name for p in loaded.packages] == ["alpha"]
    assert reasons(loaded) == [("beta", "package", "unexpected_structure", None)]


def test_unknown_tier_rejects_the_package(make_export):
    export = make_export()
    export.edit("packages/beta.json", lambda p: p["package"].update(tier="C"))
    assert reasons(load(export)) == [("beta", "package", "invalid_value", "tier")]


def test_package_without_a_dated_release_has_no_entry_date_and_is_rejected(make_export):
    packages = default_packages()
    packages["beta"]["releases"] = [release("0.1", None)]
    loaded = load(make_export(packages))
    assert ("beta", "package", "no_entry_date", None) in reasons(loaded)
    assert [p.name for p in loaded.packages] == ["alpha"]


def test_sample_export_is_refused(make_export):
    export = make_export()
    export.edit("packages.json", lambda p: p.update(is_sample=True))
    with pytest.raises(ExportError, match="is_sample"):
        load(export)


def test_files_from_different_runs_are_refused(make_export):
    export = make_export()
    export.edit("packages/beta.json", lambda p: p.update(run_id=8))
    with pytest.raises(ExportError, match="packages/beta.json.*run_id"):
        load(export)


def test_truncated_release_list_fails_the_control_total(make_export):
    export = make_export()
    export.edit("packages/alpha.json", lambda p: p["releases"].pop())
    with pytest.raises(ExportError, match="alpha: 4 releases.*says 5"):
        load(export)


def test_package_listed_in_index_but_without_a_file_is_refused(make_export):
    export = make_export()
    (export.path / "packages" / "beta.json").unlink()
    export.sign()
    with pytest.raises(ExportError, match="beta"):
        load(export)


def test_group_date_that_disagrees_with_the_record_index_is_refused(make_export):
    export = make_export()
    export.edit("advisories.json",
                lambda p: p["advisories"][0].update(p="2016-01-01T00:00:00Z"))
    with pytest.raises(ExportError, match="alpha CVE-2019-1"):
        load(export)
