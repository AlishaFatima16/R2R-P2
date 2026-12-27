import json
import subprocess

import pytest

from advisory_panel.provenance import (
    ProvenanceError,
    git_blob_sha1,
    vendor_export,
    verify_export,
)


def test_untouched_export_verifies(make_export):
    export = make_export()
    manifest = verify_export(export.path, export.manifest_path)
    assert manifest["source"]["commit"] == "a" * 40


def test_changed_byte_is_detected_and_named(make_export):
    export = make_export()
    target = export.path / "packages" / "alpha.json"
    target.write_bytes(target.read_bytes().replace(b"2019", b"2018", 1))
    with pytest.raises(ProvenanceError, match="packages/alpha.json: sha256"):
        verify_export(export.path, export.manifest_path)


def test_line_ending_rewrite_gets_a_specific_explanation(make_export):
    export = make_export()
    target = export.path / "packages.json"
    target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ProvenanceError, match="line endings"):
        verify_export(export.path, export.manifest_path)


def test_every_problem_is_reported_at_once(make_export):
    export = make_export()
    (export.path / "packages" / "alpha.json").unlink()
    (export.path / "packages" / "stray.json").write_text("{}")
    with pytest.raises(ProvenanceError) as caught:
        verify_export(export.path, export.manifest_path)
    assert "packages/alpha.json: listed in the manifest but missing" in str(caught.value)
    assert "packages/stray.json: not listed in the manifest" in str(caught.value)


def test_missing_manifest_is_a_provenance_error(make_export):
    export = make_export()
    export.manifest_path.unlink()
    with pytest.raises(ProvenanceError, match="manifest"):
        verify_export(export.path, export.manifest_path)


def test_manifest_without_source_commit_is_refused(make_export):
    export = make_export()
    manifest = json.loads(export.manifest_path.read_text())
    del manifest["source"]["commit"]
    export.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ProvenanceError, match="commit"):
        verify_export(export.path, export.manifest_path)


def test_git_blob_sha1_matches_git():
    # Known value: `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_vendor_copies_committed_bytes_not_the_working_copy(make_export, tmp_path):
    export = make_export()
    repo = tmp_path / "upstream"
    (repo / "dashboard").mkdir(parents=True)
    export.path.rename(repo / "dashboard" / "data")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.test",
             "-c", "core.autocrlf=false", *args],
            cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "export")
    committed = (repo / "dashboard/data/packages.json").read_bytes()
    (repo / "dashboard/data/packages.json").write_bytes(committed.replace(b"\n", b"\r\n"))

    out, manifest_path = tmp_path / "vendored", tmp_path / "vendored.manifest.json"
    vendor_export(repo, "HEAD", "dashboard/data", "https://example.test/r2r", out, manifest_path)

    assert (out / "packages.json").read_bytes() == committed
    source = verify_export(out, manifest_path)["source"]
    assert source["commit"] == git("rev-parse", "HEAD")
    assert source["export_run_id"] == 7
