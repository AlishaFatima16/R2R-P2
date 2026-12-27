"""Write the panel as one all-or-nothing directory, and read it back.

The same export, config and code always give the same bytes: rows and columns have a fixed order,
floats a fixed format, line endings are LF, and no clock time is recorded.
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from .config import PanelConfig
from .export import TIERS, Export
from .panel import Panel, is_backfilled
from .provenance import sha256
from .spec import COLUMNS

MANIFEST_NAME = "build_manifest.json"


class OutputError(Exception):
    """The output directory cannot be written or no longer matches its manifest."""


def _csv(header: list[str], rows) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def render(export: Export, panel: Panel, config: PanelConfig, input_manifest: dict,
           version: str) -> dict[str, bytes]:
    """All output files as bytes, keyed by file name."""
    files, summary = {}, {}
    for kind, frame in (("panel", panel.labelled), ("unlabelled", panel.unlabelled)):
        for tier in TIERS:
            part, name = frame[frame["tier"] == tier], f"{kind}_tier_{tier.lower()}.csv"
            files[name] = part.to_csv(index=False, lineterminator="\n",
                                      float_format="%.6f").encode("utf-8")
            summary[name] = {"rows": len(part), "packages": int(part["package"].nunique()),
                             "snapshots": int(part["snapshot"].nunique())}
            if kind == "panel":
                summary[name]["positives"] = int(part["label"].sum())

    files["packages.csv"] = _csv(
        ["package", "tier", "package_entry", "releases", "advisory_groups"],
        [[p.name, p.tier, p.entry.date().isoformat(), len(p.releases), len(p.advisories)]
         for p in sorted(export.packages, key=lambda p: p.name)])
    files["advisory_groups.csv"] = _csv(
        ["package", "tier", "group_id", "published", "backfilled"],
        [[p.name, p.tier, a.group_id, a.published.strftime("%Y-%m-%dT%H:%M:%SZ"),
          int(is_backfilled(a, config.backfill_years))]
         for p in sorted(export.packages, key=lambda p: p.name) for a in p.advisories])
    header = ["source_file", "package", "record_type", "record_id", "reason_code", "field",
              "detail"]
    files["rejections.csv"] = _csv(
        header, sorted([getattr(r, name) or "" for name in header] for r in export.rejections))
    files["columns.csv"] = _csv(
        ["name", "role", "group", "dtype", "nullable", "description"],
        [[c.name, c.role, c.group or "", c.dtype, int(c.nullable), c.description]
         for c in COLUMNS])

    manifest = {
        "pipeline_version": version,
        "source": input_manifest["source"],
        "input_files": {f["path"]: f["sha256"] for f in input_manifest["files"]},
        "config": {**vars(config), "first_snapshot": config.first_snapshot.date().isoformat()},
        "records_seen": export.records_seen,
        "records_rejected": len(export.rejections),
        "summary": summary,
        "output_files": {name: sha256(data) for name, data in sorted(files.items())},
    }
    files[MANIFEST_NAME] = (json.dumps(manifest, indent=1) + "\n").encode("utf-8")
    return files


def _sibling(out_dir: Path, suffix: str) -> Path:
    return out_dir.with_name(f".{out_dir.name}.{suffix}")


def recover(out_dir: Path) -> None:
    """Undo a build that was killed half way: put the old output back, drop leftovers."""
    old, new = _sibling(out_dir, "old"), _sibling(out_dir, "new")
    if old.exists() and not out_dir.exists():
        os.rename(old, out_dir)
    for leftover in (old, new):
        if leftover.exists():
            shutil.rmtree(leftover)


def replace_directory(out_dir: Path, files: dict[str, bytes]) -> None:
    """Replace out_dir with these files. On any failure the previous output is left in place."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not (out_dir / MANIFEST_NAME).exists():
        raise OutputError(f"{out_dir} has files but no {MANIFEST_NAME}: not a panel output, "
                          "refusing to replace it")
    old, new = _sibling(out_dir, "old"), _sibling(out_dir, "new")
    try:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        recover(out_dir)
        new.mkdir()
        for name, data in files.items():
            with open(new / name, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        if out_dir.exists():
            os.rename(out_dir, old)
        os.rename(new, out_dir)
    except OSError as error:
        recover(out_dir)
        raise OutputError(f"could not write {out_dir}, previous output kept (is one of its files "
                          f"open in another program?): {error}") from error
    shutil.rmtree(old, ignore_errors=True)


def load_panel(directory: Path = Path("outputs/panel"), *, tier: str = "A",
               labelled: bool = True) -> pd.DataFrame:
    """Read one tier of the panel, after checking the file against the build manifest.

    Tier A is the default on purpose: Tier B is selection-biased and must be asked for.
    labelled=False gives the latest snapshots, whose outcome is not known yet.
    """
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, not {tier!r}")
    name = f"{'panel' if labelled else 'unlabelled'}_tier_{tier.lower()}.csv"
    try:
        data = (Path(directory) / name).read_bytes()
        manifest = json.loads((Path(directory) / MANIFEST_NAME).read_text(encoding="utf-8"))
    except OSError as error:
        raise OutputError(f"no complete panel in {directory}: {error}") from error
    if sha256(data) != manifest["output_files"].get(name):
        raise OutputError(f"{name} was changed after the build; run the build again")
    dates = ["snapshot", "package_entry", "label_window_end"]
    columns = [c for c in COLUMNS if labelled or c.role != "target"]
    # Plain float64 for optional columns: scikit-learn expects NaN, not pandas' NA.
    dtypes = {c.name: "string" if c.dtype == "string"
              else "float64" if c.nullable or c.dtype == "Float64" else "int64"
              for c in columns if c.name not in dates}
    return pd.read_csv(io.BytesIO(data), dtype=dtypes, parse_dates=dates)
