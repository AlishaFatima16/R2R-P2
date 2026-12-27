"""Load the vendored R2R export (one JSON file per package).

Lessons kept from Project 1:
* every file is checked against MANIFEST.json (sha256), so silently changed data is caught;
* a malformed record is written to the rejects list with a reason and skipped:
  one bad file never crashes the run.

Only fields that are valid *historically* are kept. The export's `stats` block
(share_affected, median_fix_days, latest_affected, ...) and per-release `a`/`s`/`y`
fields describe the state of the world on the export date, so they are dropped here and
can never reach the features.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

LEVELS = ("low", "medium", "high", "critical")


class ManifestError(RuntimeError):
    """The data on disk does not match the manifest (integrity failure, not a bad record)."""


@dataclass
class LoadResult:
    packages: pd.DataFrame          # package, tier
    releases: pd.DataFrame          # package, version, uploaded_at, is_prerelease
    advisories: pd.DataFrame        # package, advisory_id, published_at, level
    rejects: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(export_dir: Path, manifest_path: Path) -> dict[str, str]:
    """Raise ManifestError if any listed file is missing or changed."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    files: dict[str, str] = manifest["files"]
    for name, expected in files.items():
        path = Path(export_dir) / name
        if not path.exists():
            raise ManifestError(f"missing file listed in manifest: {name}")
        actual = sha256_file(path)
        if actual != expected:
            raise ManifestError(f"checksum mismatch for {name}: {actual} != {expected}")
    return files


def _parse_ts(value) -> pd.Timestamp | None:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def parse_package(doc: dict) -> tuple[dict, list[dict], list[dict], int]:
    """Parse one package document. Raises ValueError/KeyError/TypeError on bad structure."""
    pkg = doc["package"]
    name = pkg["name"]
    tier = pkg["tier"]
    if not isinstance(name, str) or not name:
        raise ValueError("package.name must be a non-empty string")
    if tier not in ("A", "B"):
        raise ValueError(f"unknown tier {tier!r}")

    releases, missing_time = [], 0
    for r in doc["releases"]:
        ts = _parse_ts(r["t"])
        if ts is None:                       # unknown upload time: cannot be placed in time
            missing_time += 1
            continue
        releases.append({"package": name, "version": str(r["v"]),
                         "uploaded_at": ts, "is_prerelease": bool(r["p"])})

    advisories = []
    for a in doc["advisories"]:
        ts = _parse_ts(a.get("published"))
        if ts is None:
            raise ValueError(f"advisory {a.get('id')} has no published date")
        level = a.get("level")
        if level is not None and level not in LEVELS:
            raise ValueError(f"advisory {a['id']} has unknown level {level!r}")
        advisories.append({"package": name, "advisory_id": str(a["id"]),
                           "published_at": ts, "level": level or "unrated"})
    return {"package": name, "tier": tier}, releases, advisories, missing_time


def load_export(export_dir: str | Path, manifest_path: str | Path | None = None) -> LoadResult:
    export_dir = Path(export_dir)
    names = (sorted(verify_manifest(export_dir, manifest_path))
             if manifest_path else sorted(p.name for p in export_dir.glob("*.json")))

    pkgs, rels, advs, rejects = [], [], [], []
    missing_time = 0
    for name in names:
        path = export_dir / name
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            p, r, a, m = parse_package(doc)
        except json.JSONDecodeError as exc:
            rejects.append({"file": name, "reason": "invalid_json", "detail": str(exc)[:200]})
            continue
        except KeyError as exc:
            rejects.append({"file": name, "reason": "missing_field", "detail": str(exc)})
            continue
        except (ValueError, TypeError) as exc:
            rejects.append({"file": name, "reason": "invalid_value", "detail": str(exc)[:200]})
            continue
        pkgs.append(p)
        rels.extend(r)
        advs.extend(a)
        missing_time += m

    packages = pd.DataFrame(pkgs, columns=["package", "tier"])
    releases = pd.DataFrame(rels, columns=["package", "version", "uploaded_at", "is_prerelease"])
    advisories = pd.DataFrame(advs, columns=["package", "advisory_id", "published_at", "level"])
    # One advisory group can be listed once per package; keep one row per (package, group).
    advisories = advisories.drop_duplicates(["package", "advisory_id"])
    stats = {"files": len(names), "packages_loaded": len(packages), "rejected_files": len(rejects),
             "releases": len(releases), "releases_without_upload_time": missing_time,
             "advisory_package_rows": len(advisories)}
    return LoadResult(packages, releases, advisories, rejects, stats)
