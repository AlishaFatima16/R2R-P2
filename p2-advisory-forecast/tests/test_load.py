import pytest

from forecast.load import ManifestError, load_export
from conftest import package_doc, write_export


def test_valid_export_loads_and_drops_hindsight_fields(tmp_path, two_packages):
    m = write_export(tmp_path / "pk", two_packages)
    res = load_export(tmp_path / "pk", m)
    assert res.stats["packages_loaded"] == 2 and not res.rejects
    assert res.stats["releases_without_upload_time"] == 1          # quiet 0.2 has no time
    # nothing from `stats` or per-release a/s/y survives loading
    assert set(res.releases.columns) == {"package", "version", "uploaded_at", "is_prerelease"}
    assert set(res.advisories.columns) == {"package", "advisory_id", "published_at", "level"}
    assert res.advisories.set_index("advisory_id").loc["ADV-3", "level"] == "unrated"


def test_bad_records_are_rejected_not_fatal(tmp_path, two_packages):
    docs = dict(two_packages)
    docs["broken.json"] = "{ not json"
    docs["nofield.json"] = {"package": {"name": "x", "tier": "A"}}            # no releases key
    docs["badtier.json"] = package_doc("y", tier="Z")
    docs["badlevel.json"] = package_doc("z", advisories=[("A", "2020-01-01T00:00:00Z", "extreme")])
    m = write_export(tmp_path / "pk", docs)
    res = load_export(tmp_path / "pk", m)
    reasons = {r["file"]: r["reason"] for r in res.rejects}
    assert reasons == {"broken.json": "invalid_json", "nofield.json": "missing_field",
                       "badtier.json": "invalid_value", "badlevel.json": "invalid_value"}
    assert res.stats["packages_loaded"] == 2                       # good files still loaded


def test_checksum_mismatch_raises(tmp_path, two_packages):
    m = write_export(tmp_path / "pk", two_packages)
    (tmp_path / "pk" / "risky.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ManifestError, match="checksum"):
        load_export(tmp_path / "pk", m)


def test_missing_file_raises(tmp_path, two_packages):
    m = write_export(tmp_path / "pk", two_packages)
    (tmp_path / "pk" / "quiet.json").unlink()
    with pytest.raises(ManifestError, match="missing"):
        load_export(tmp_path / "pk", m)
