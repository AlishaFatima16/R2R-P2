"""Small synthetic package documents in the same shape as the R2R export.
Tests never need the real data or the network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest


def package_doc(name, tier="A", releases=(), advisories=()):
    """releases: (version, iso_time_or_None, is_prerelease); advisories: (id, iso_time, level)."""
    return {
        "package": {"name": name, "tier": tier},
        "stats": {"share_affected": 0.99, "median_fix_days": 1.0},   # must never be used
        "releases": [{"v": v, "t": t, "y": 1, "p": int(p), "a": 9, "s": "critical"} for v, t, p in releases],
        "advisories": [{"id": i, "published": t, "level": lvl} for i, t, lvl in advisories],
    }


def write_export(dirpath: Path, docs: dict[str, object]) -> Path:
    """Write docs (dict or raw string) as JSON files plus a MANIFEST.json; return manifest path."""
    dirpath.mkdir(parents=True, exist_ok=True)
    files = {}
    for fname, doc in docs.items():
        raw = doc if isinstance(doc, str) else json.dumps(doc)
        (dirpath / fname).write_text(raw, encoding="utf-8")
        files[fname] = hashlib.sha256(raw.encode()).hexdigest()
    manifest = dirpath.parent / "MANIFEST.json"
    manifest.write_text(json.dumps({"files": files}), encoding="utf-8")
    return manifest


@pytest.fixture
def two_packages():
    risky = package_doc(
        "risky", "A",
        releases=[("1.0", "2018-01-10T00:00:00Z", 0), ("2.0", "2019-03-01T00:00:00Z", 0),
                  ("2.1rc1", "2019-06-01T00:00:00Z", 1), ("2.1", "2019-07-01T00:00:00Z", 0)],
        advisories=[("ADV-1", "2018-06-01T00:00:00Z", "high"),
                    ("ADV-2", "2019-04-01T00:00:00Z", "critical"),
                    ("ADV-3", "2019-12-15T00:00:00Z", None)])
    quiet = package_doc("quiet", "A", releases=[("0.1", "2018-02-01T00:00:00Z", 0),
                                               ("0.2", None, 0)])
    return {"risky.json": risky, "quiet.json": quiet}
