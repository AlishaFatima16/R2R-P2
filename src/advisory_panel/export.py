"""Load the R2R export into package histories.

Only point-in-time-safe fields are read: package name and tier; release version, upload time and
pre-release flag; advisory group id and publication time. Everything else in the export (yanked,
severity, affected ranges, fix windows, stats, dependencies, ...) describes the package as it was
on export day, so it is never read and cannot leak into a feature.

Two kinds of problem are kept apart:
  * one bad record      -> left out and written to the rejection report with a reason;
  * inconsistent export -> ExportError, because no panel built from it could be trusted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

SUPPORTED_SCHEMA = 1
TIERS = ("A", "B")


class ExportError(Exception):
    """The export contradicts itself or is not usable as a whole."""


@dataclass(frozen=True)
class Release:
    time: datetime
    version: str
    is_prerelease: bool


@dataclass(frozen=True)
class Advisory:
    """One alias group (the CVE, GHSA and PYSEC records of a single issue), dated at its earliest
    record that affects this package."""

    published: datetime
    group_id: str


@dataclass(frozen=True)
class PackageHistory:
    name: str
    tier: str
    releases: tuple[Release, ...]
    advisories: tuple[Advisory, ...]

    @property
    def entry(self) -> datetime:
        """First dated upload: the moment the package starts to exist for the panel."""
        return self.releases[0].time


@dataclass(frozen=True)
class Rejection:
    source_file: str
    package: str
    record_type: str  # package | release | advisory | advisory_index
    record_id: str
    reason_code: str
    field: str | None
    detail: str


@dataclass
class Export:
    generated_at: datetime
    packages: list[PackageHistory] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    records_seen: int = 0


class _Invalid(Exception):
    def __init__(self, reason: str, field_name: str | None, detail: str):
        super().__init__(detail)
        self.reason, self.field, self.detail = reason, field_name, detail


def parse_time(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _text(record: dict, name: str) -> str:
    value = record.get(name)
    if value is None or value == "":
        raise _Invalid("missing_field", name, f"{name} is missing")
    if not isinstance(value, str):
        raise _Invalid("type_error", name, f"{name} is {type(value).__name__}, expected text")
    return value


def _time(record: dict, name: str, generated_at: datetime) -> datetime:
    value = _text(record, name)
    try:
        moment = parse_time(value)
    except ValueError:
        raise _Invalid("invalid_timestamp", name, f"{name}={value!r}") from None
    if moment > generated_at:
        raise _Invalid("future_timestamp", name, f"{name}={value} is after the export was made")
    return moment


def _release(record, generated_at: datetime) -> Release:
    version = _text(record, "v")
    moment = _time(record, "t", generated_at)
    flag = record.get("p")
    if flag not in (0, 1):
        raise _Invalid("type_error", "p", f"p={flag!r}, expected 0 or 1")
    return Release(moment, version, bool(flag))


def _advisory(record, generated_at: datetime) -> Advisory:
    group = _text(record, "id")
    return Advisory(_time(record, "published", generated_at), group)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ExportError(f"{path.name}: cannot be read as JSON: {error}") from error


def _check_meta(payload, name: str, source: dict) -> None:
    if not isinstance(payload, dict):
        raise ExportError(f"{name}: expected a JSON object")
    expected = {"schema": SUPPORTED_SCHEMA, "is_sample": False,
                "run_id": source["export_run_id"], "generated_at": source["export_generated_at"]}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ExportError(f"{name}: {key} is {payload.get(key)!r}, expected {value!r}")


def _parse_records(records, parse, record_type, id_field, key, export, source_file, package):
    """Parse a list of records, sending bad ones and duplicates to the rejection report."""
    parsed = []
    for position, record in enumerate(records):
        export.records_seen += 1
        record_id = f"#{position}"
        try:
            if not isinstance(record, dict):
                raise _Invalid("unexpected_structure", None,
                               f"record is {type(record).__name__}, expected an object")
            record_id = str(record.get(id_field) or record_id)
            parsed.append(parse(record, export.generated_at))
        except _Invalid as bad:
            export.rejections.append(Rejection(source_file, package, record_type, record_id,
                                               bad.reason, bad.field, bad.detail))
    kept, seen = [], {}
    # Sorting first makes the survivor of a duplicate the earliest one, whatever the file order.
    for item in sorted(parsed, key=lambda i: tuple(vars(i).values())):
        identity = getattr(item, key)
        if identity in seen:
            export.rejections.append(Rejection(
                source_file, package, record_type, identity, "duplicate_conflict", id_field,
                "a record with this id was already kept (the earliest one)"))
            continue
        seen[identity] = item
        kept.append(item)
    return tuple(kept)


def _record_index(payload: dict, export: Export) -> dict[tuple[str, str], datetime]:
    """(package, group) -> earliest publication, from the separate per-record index."""
    earliest: dict[tuple[str, str], datetime] = {}
    for position, record in enumerate(payload.get("advisories") or []):
        try:
            if not isinstance(record, dict) or not isinstance(record.get("pk"), list):
                raise _Invalid("unexpected_structure", "pk", "expected an object with a pk list")
            group = _text(record, "g")
            moment = _time(record, "p", export.generated_at)
        except _Invalid as bad:
            record_id = str(record.get("id")) if isinstance(record, dict) else f"#{position}"
            export.rejections.append(Rejection("advisories.json", "", "advisory_index", record_id,
                                               bad.reason, bad.field, bad.detail))
            continue
        for package in record["pk"]:
            pair = (package, group)
            earliest[pair] = min(moment, earliest.get(pair, moment))
    return earliest


def load_export(export_dir: Path, manifest: dict) -> Export:
    """Read a verified export (see provenance.verify_export) into package histories."""
    export_dir, source = Path(export_dir), manifest["source"]
    export = Export(generated_at=parse_time(source["export_generated_at"]))

    index_file = _read_json(export_dir / "packages.json")
    _check_meta(index_file, "packages.json", source)
    index = {row["n"]: row for row in index_file["packages"]}
    record_file = _read_json(export_dir / "advisories.json")
    _check_meta(record_file, "advisories.json", source)
    recorded = _record_index(record_file, export)
    index_is_complete = not export.rejections

    on_disk = {path.stem for path in (export_dir / "packages").glob("*.json")}
    if on_disk != index.keys():
        raise ExportError("packages.json and packages/ list different packages: "
                          + ", ".join(sorted(on_disk ^ index.keys())))

    for name in sorted(index):
        source_file = f"packages/{name}.json"

        def reject(reason, field_name, detail, name=name, source_file=source_file):
            export.rejections.append(
                Rejection(source_file, name, "package", name, reason, field_name, detail))

        try:
            payload = json.loads((export_dir / source_file).read_text(encoding="utf-8"))
        except ValueError as error:
            reject("unexpected_structure", None, f"not valid JSON: {error}")
            continue
        _check_meta(payload, source_file, source)
        package = payload.get("package")
        raw = {key: payload.get(key) for key in ("releases", "advisories")}
        if not isinstance(package, dict) or not all(isinstance(v, list) for v in raw.values()):
            reject("unexpected_structure", None, "package, releases or advisories is malformed")
            continue
        if package.get("name") != name:
            reject("malformed_identifier", "name", f"file is for {package.get('name')!r}")
            continue
        if package.get("tier") not in TIERS or package["tier"] != index[name].get("tier"):
            reject("invalid_value", "tier", f"tier={package.get('tier')!r}, "
                                            f"packages.json says {index[name].get('tier')!r}")
            continue
        for key, records in raw.items():
            if len(records) != index[name].get(key):
                raise ExportError(f"{name}: {len(records)} {key} in its file, but packages.json "
                                  f"says {index[name].get(key)}")

        releases = _parse_records(raw["releases"], _release, "release", "v", "version",
                                  export, source_file, name)
        advisories = _parse_records(raw["advisories"], _advisory, "advisory", "id", "group_id",
                                    export, source_file, name)
        for item in advisories:
            other = recorded.get((name, item.group_id))
            if other != item.published and (other is not None or index_is_complete):
                raise ExportError(f"{name} {item.group_id}: published {item.published} in its "
                                  f"package file but {other} in advisories.json")
        if not releases:
            reject("no_entry_date", None, "no release has a usable upload time")
            continue
        export.packages.append(PackageHistory(name, package["tier"], releases, advisories))
    return export
