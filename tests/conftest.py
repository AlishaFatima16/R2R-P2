"""A small, valid R2R export that tests can damage in specific ways."""

import json

import pytest

from advisory_panel.provenance import build_manifest

META = {"schema": 1, "generated_at": "2021-02-15T00:00:00Z", "run_id": 7, "is_sample": False}
SOURCE = {
    "repo_url": "https://example.test/r2r",
    "commit": "a" * 40,
    "path": "dashboard/data",
    "export_generated_at": META["generated_at"],
    "export_run_id": META["run_id"],
}


def release(version, time, pre=0):
    # y, a and s are hindsight fields in the real export; they are here so tests can prove
    # that changing them changes nothing.
    return {"v": version, "t": time, "y": 0, "p": pre, "a": 1, "s": "high"}


def advisory(group, published, ids=None):
    return {"id": group, "ids": ids or [f"GHSA-{group}"], "published": published,
            "level": "high", "score": 7.5, "windows": [], "exposed": [[0, 0]]}


def default_packages():
    return {
        "alpha": {
            "tier": "A",
            "releases": [
                release("1.0", "2018-02-10T00:00:00Z"),
                release("1.1", "2019-06-01T00:00:00Z"),
                release("2.0rc1", "2019-12-01T00:00:00Z", pre=1),
                release("2.0", "2020-01-15T00:00:00Z"),
                release("1.2", "2020-03-01T00:00:00Z"),
            ],
            "advisories": [
                advisory("CVE-2019-1", "2019-07-01T00:00:00Z"),
                advisory("CVE-2020-2", "2020-08-20T00:00:00Z"),
            ],
        },
        "beta": {
            "tier": "B",
            "releases": [release("0.1", "2019-11-20T00:00:00Z")],
            "advisories": [advisory("CVE-2017-9", "2020-05-05T00:00:00Z")],
        },
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload) + "\n").encode())


class ExportDir:
    def __init__(self, root):
        self.path = root / "r2r_export"
        self.manifest_path = root / "r2r_export.manifest.json"

    def write(self, packages):
        """Write a self-consistent export: index files agree with the package files."""
        index, records = [], {}
        for name, data in packages.items():
            write_json(self.path / "packages" / f"{name}.json", {
                **META, "package": {"name": name, "tier": data["tier"]},
                "stats": {"advisories": 99}, "releases": data["releases"],
                "advisories": data["advisories"], "dependencies": {},
            })
            index.append({"n": name, "tier": data["tier"], "releases": len(data["releases"]),
                          "advisories": len(data["advisories"])})
            for item in data["advisories"]:
                if not isinstance(item, dict):
                    continue
                for vid in item.get("ids") or []:
                    record = records.setdefault(vid, {
                        "id": vid, "g": item.get("id"), "aliases": [], "p": item.get("published"),
                        "pk": []})
                    record["pk"].append(name)
        write_json(self.path / "packages.json", {**META, "packages": index})
        write_json(self.path / "advisories.json", {**META, "advisories": list(records.values())})
        self.sign()
        return self

    def edit(self, relative, change):
        """Apply change(payload) to one JSON file and re-sign, as if upstream had shipped it."""
        path = self.path / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        change(payload)
        write_json(path, payload)
        self.sign()

    def sign(self):
        write_json(self.manifest_path, build_manifest(self.path, SOURCE))


@pytest.fixture
def make_export(tmp_path):
    def make(packages=None):
        return ExportDir(tmp_path).write(packages or default_packages())
    return make
