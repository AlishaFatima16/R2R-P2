import json
from pathlib import Path

import pandas as pd
import pytest

from advisory_panel import feature_columns, load_panel, output
from advisory_panel.cli import main
from advisory_panel.output import OutputError, replace_directory

from .conftest import default_packages, release

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def build(tmp_path):
    config = tmp_path / "panel.toml"
    config.write_text("first_snapshot = 2019-01-01\nmax_rejected_record_share = 0.2\n")

    def run(export, name="panel"):
        out = tmp_path / "outputs" / name
        code = main(["build", "--export", str(export.path), "--manifest",
                     str(export.manifest_path), "--config", str(config), "--out", str(out)])
        return code, out
    return run


def contents(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def test_two_builds_are_byte_identical(make_export, build):
    export = make_export()
    first, second = build(export, "one")[1], build(export, "two")[1]
    assert contents(first) == contents(second)
    assert all(b"\r" not in data for data in contents(first).values())


def test_hindsight_fields_cannot_change_the_panel(make_export, build):
    export = make_export()
    before = contents(build(export)[1])

    def rewrite_hindsight(payload):
        payload["stats"] = {"advisories": 0}
        for item in payload["releases"]:
            item.update(y=1, a=50, s=None)
        for item in payload["advisories"]:
            item.update(level="critical", score=10.0, windows=[{"days": 1}], exposed=[])

    export.edit("packages/alpha.json", rewrite_hindsight)
    after = contents(build(export)[1])
    for name in before.keys() - {"build_manifest.json"}:
        assert before[name] == after[name], name


def test_load_panel_returns_tier_a_unless_asked(make_export, build):
    out = build(make_export())[1]
    assert set(load_panel(out)["tier"]) == {"A"}
    assert set(load_panel(out, tier="B")["selection_biased"]) == {1}


def test_load_panel_restores_types_and_missing_values(make_export, build):
    frame = load_panel(build(make_export())[1])
    assert str(frame["snapshot"].dtype).startswith("datetime64")
    assert frame["days_since_last_advisory"].isna().any()
    assert all(pd.api.types.is_numeric_dtype(frame[name]) for name in feature_columns())


def test_load_panel_can_read_the_open_snapshots(make_export, build):
    frame = load_panel(build(make_export())[1], labelled=False)
    assert "label" not in frame and frame["snapshot"].min() == pd.Timestamp("2020-10-01")


def test_load_panel_detects_an_edited_file(make_export, build):
    out = build(make_export())[1]
    path = out / "panel_tier_a.csv"
    path.write_bytes(path.read_bytes().replace(b"alpha", b"alphb", 1))
    with pytest.raises(OutputError, match="panel_tier_a.csv"):
        load_panel(out)


def test_rejection_report_lists_the_bad_record(make_export, build):
    packages = default_packages()
    packages["alpha"]["releases"].append(release("9", None))
    code, out = build(make_export(packages))
    report = pd.read_csv(out / "rejections.csv", dtype=str)
    assert code == 0
    assert report[["package", "record_id", "reason_code", "field"]].values.tolist() == [
        ["alpha", "9", "missing_field", "t"]]


def test_too_many_rejections_stop_the_build_and_keep_the_old_output(make_export, build, capsys):
    before = contents(build(make_export())[1])
    packages = default_packages()
    packages["alpha"]["releases"] += [release(f"9.{i}", None) for i in range(5)]
    code, out = build(make_export(packages))
    assert code == 1
    assert "5 of 14 records" in capsys.readouterr().err
    assert contents(out) == before


def test_rejected_package_stops_the_build(make_export, build, capsys):
    export = make_export()
    export.edit("packages/beta.json", lambda p: p["package"].update(tier="C"))
    assert build(export)[0] == 1
    assert "beta" in capsys.readouterr().err


def test_tampered_export_stops_the_build(make_export, build, capsys):
    export = make_export()
    (export.path / "packages.json").write_text("{}")
    code, out = build(export)
    assert code == 1 and not out.exists()
    assert "packages.json: sha256" in capsys.readouterr().err


def test_manifest_ties_the_output_to_its_input(make_export, build):
    manifest = json.loads((build(make_export())[1] / "build_manifest.json").read_text())
    assert manifest["source"]["commit"] == "a" * 40
    assert manifest["config"]["first_snapshot"] == "2019-01-01"
    assert manifest["summary"]["panel_tier_a.csv"] == {
        "rows": 7, "packages": 1, "snapshots": 7, "positives": 4}


def test_failed_swap_restores_the_previous_output(tmp_path, monkeypatch):
    out = tmp_path / "panel"
    replace_directory(out, {"build_manifest.json": b"old"})
    real, calls = output.os.rename, []

    def rename(source, target):
        calls.append(source)
        if len(calls) == 2:  # old output is already moved away, the new one is about to land
            raise PermissionError("locked")
        real(source, target)

    monkeypatch.setattr(output.os, "rename", rename)
    with pytest.raises(OutputError, match="locked"):
        replace_directory(out, {"build_manifest.json": b"new"})
    assert contents(out) == {"build_manifest.json": b"old"}
    assert [p.name for p in tmp_path.iterdir()] == ["panel"]


def test_output_lost_in_a_killed_build_is_restored(tmp_path):
    (tmp_path / ".panel.old").mkdir()
    (tmp_path / ".panel.old" / "build_manifest.json").write_bytes(b"old")
    output.recover(tmp_path / "panel")
    assert contents(tmp_path / "panel") == {"build_manifest.json": b"old"}


def test_directory_with_other_files_is_never_replaced(tmp_path):
    out = tmp_path / "homework"
    out.mkdir()
    (out / "essay.txt").write_text("mine")
    with pytest.raises(OutputError, match="not a panel output"):
        replace_directory(out, {"build_manifest.json": b"new"})
    assert (out / "essay.txt").read_text() == "mine"


def test_every_column_is_documented():
    text = (ROOT / "docs" / "panel_and_feature_spec.md").read_text(encoding="utf-8")
    from advisory_panel.spec import COLUMNS
    assert [c.name for c in COLUMNS if f"`{c.name}`" not in text] == []


def test_committed_output_matches_a_fresh_build(tmp_path):
    out = tmp_path / "panel"
    assert main(["build", "--export", str(ROOT / "data/r2r_export"), "--manifest",
                 str(ROOT / "data/r2r_export.manifest.json"), "--config",
                 str(ROOT / "config/panel.toml"), "--out", str(out)]) == 0
    assert contents(out) == contents(ROOT / "outputs" / "panel")
