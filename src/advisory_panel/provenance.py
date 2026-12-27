"""Pin the R2R export to an upstream commit and prove the local copy has not changed.

The manifest stores, per file, a SHA-256 (integrity) and the git blob id (provenance: it can be
compared with `git ls-tree` in the upstream repository without trusting this project).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

MANIFEST_VERSION = 1
SOURCE_FIELDS = ("repo_url", "commit", "path", "export_generated_at", "export_run_id")


class ProvenanceError(Exception):
    """The export on disk is not the export described by the manifest."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _files(export_dir: Path) -> dict[str, Path]:
    found = (p for p in Path(export_dir).rglob("*") if p.is_file())
    return {p.relative_to(export_dir).as_posix(): p for p in sorted(found)}


def build_manifest(export_dir: Path, source: dict) -> dict:
    entries = []
    for name, path in _files(export_dir).items():
        data = path.read_bytes()
        entries.append({"path": name, "bytes": len(data), "sha256": sha256(data),
                        "git_blob_sha1": git_blob_sha1(data)})
    return {"manifest_version": MANIFEST_VERSION, "source": source, "files": entries}


def _read_manifest(manifest_path: Path) -> dict:
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        expected = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        source = manifest["source"]
        missing = [name for name in SOURCE_FIELDS if source.get(name) is None]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ProvenanceError(f"cannot read the manifest {manifest_path}: {error!r}") from error
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise ProvenanceError(f"{manifest_path}: unsupported manifest_version")
    if missing:
        raise ProvenanceError(f"{manifest_path}: source is missing {', '.join(missing)}")
    if not expected:
        raise ProvenanceError(f"{manifest_path}: lists no files")
    return manifest


def verify_export(export_dir: Path, manifest_path: Path) -> dict:
    """Return the manifest if every file matches it; otherwise raise, listing every problem."""
    manifest = _read_manifest(manifest_path)
    expected = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    actual = _files(export_dir)
    problems = []
    for name in sorted(expected.keys() | actual.keys()):
        if name not in actual:
            problems.append(f"{name}: listed in the manifest but missing")
        elif name not in expected:
            problems.append(f"{name}: not listed in the manifest")
        else:
            data = actual[name].read_bytes()
            if sha256(data) == expected[name]:
                continue
            if sha256(data.replace(b"\r\n", b"\n")) == expected[name]:
                problems.append(f"{name}: sha256 differs only because line endings were rewritten "
                                "to CRLF (check that .gitattributes is present, then restore it)")
            else:
                problems.append(f"{name}: sha256 does not match the manifest")
    if problems:
        raise ProvenanceError("the export failed verification:\n  " + "\n  ".join(problems))
    return manifest


def vendor_export(repo: Path, ref: str, subdir: str, repo_url: str, out_dir: Path,
                  manifest_path: Path) -> dict:
    """Copy the export from a commit of a local R2R clone and write its manifest.

    Bytes come from git objects, not from the working copy, which on Windows usually has
    rewritten line endings and possibly local edits.
    """
    def git(*args: str) -> bytes:
        done = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)
        if done.returncode:
            raise ProvenanceError(f"git {args[0]} failed: {done.stderr.decode().strip()}")
        return done.stdout

    out_dir = Path(out_dir)
    if out_dir.exists():
        raise ProvenanceError(f"{out_dir} already exists; remove it to vendor a new export")
    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    prefix = subdir.strip("/") + "/"
    listing = git("ls-tree", "-r", "-z", "--name-only", commit, "--", prefix).decode()
    names = [name for name in listing.split("\0") if name]
    if not names:
        raise ProvenanceError(f"{subdir} does not exist in {commit}")
    for name in names:
        target = out_dir / name.removeprefix(prefix)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(git("cat-file", "blob", f"{commit}:{name}"))

    meta = json.loads((out_dir / "packages.json").read_text(encoding="utf-8"))
    manifest = build_manifest(out_dir, {
        "repo_url": repo_url, "commit": commit, "path": subdir,
        "export_generated_at": meta["generated_at"], "export_run_id": meta["run_id"]})
    Path(manifest_path).write_bytes((json.dumps(manifest, indent=1) + "\n").encode())
    return manifest
