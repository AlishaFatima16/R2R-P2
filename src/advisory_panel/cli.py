"""Command line: verify the export, build the panel, or vendor a newer export."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import PanelConfig, load_config
from .export import Export, ExportError, load_export
from .output import OutputError, render, replace_directory
from .panel import PanelError, build_panel, validate_panel
from .provenance import ProvenanceError, vendor_export, verify_export


class RejectionLimitError(Exception):
    """Too much of the export was rejected for the panel to be trusted."""


def check_rejections(export: Export, config: PanelConfig) -> None:
    packages = [r for r in export.rejections if r.record_type == "package"]
    records = len(export.rejections) - len(packages)
    problems = []
    if len(packages) > config.max_rejected_packages:
        problems.append(f"{len(packages)} packages rejected, limit "
                        f"{config.max_rejected_packages}")
    if records > config.max_rejected_record_share * export.records_seen:
        problems.append(f"{records} of {export.records_seen} records rejected, limit "
                        f"{config.max_rejected_record_share:.1%}")
    if problems:
        # Packages first: they are the more serious loss.
        shown = sorted(export.rejections, key=lambda r: r.record_type != "package")[:20]
        lines = [f"  {r.source_file} {r.record_id}: {r.reason_code}: {r.detail}" for r in shown]
        raise RejectionLimitError("; ".join(problems) + "\n" + "\n".join(lines))


def build(args) -> None:
    config = load_config(args.config)
    manifest = verify_export(args.export, args.manifest)
    export = load_export(args.export, manifest)
    check_rejections(export, config)
    panel = build_panel(export, config)
    validate_panel(panel.labelled)
    validate_panel(panel.unlabelled, labelled=False)
    replace_directory(args.out, render(export, panel, config, manifest, __version__))

    print(f"export verified: {len(manifest['files'])} files, commit "
          f"{manifest['source']['commit'][:7]}")
    print(f"records: {export.records_seen} read, {len(export.rejections)} rejected "
          f"(see {args.out / 'rejections.csv'})")
    for tier, part in panel.labelled.groupby("tier"):
        print(f"tier {tier}: {len(part)} rows, {part['package'].nunique()} packages, "
              f"{part['snapshot'].min()} to {part['snapshot'].max()}, "
              f"{part['label'].mean():.1%} positive")


def verify(args) -> None:
    manifest = verify_export(args.export, args.manifest)
    print(f"{len(manifest['files'])} files match commit {manifest['source']['commit']}")


def vendor(args) -> None:
    manifest = vendor_export(args.repo, args.ref, args.subdir, args.repo_url, args.export,
                             args.manifest)
    print(f"vendored {len(manifest['files'])} files from {manifest['source']['commit']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="advisory_panel", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, run, text):
        sub = commands.add_parser(name, help=text)
        sub.set_defaults(run=run)
        sub.add_argument("--export", type=Path, default=Path("data/r2r_export"))
        sub.add_argument("--manifest", type=Path, default=Path("data/r2r_export.manifest.json"))
        return sub

    sub = command("build", build, "verify the export and build the panel")
    sub.add_argument("--config", type=Path, default=Path("config/panel.toml"))
    sub.add_argument("--out", type=Path, default=Path("outputs/panel"))
    command("verify", verify, "check the export against its manifest")
    sub = command("vendor", vendor, "copy the export from a commit of a local R2R clone")
    sub.add_argument("--repo", type=Path, required=True)
    sub.add_argument("--ref", default="origin/main")
    sub.add_argument("--subdir", default="dashboard/data")
    sub.add_argument("--repo-url", default="https://github.com/AlishaFatima16/R2R")

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ProvenanceError, ExportError, RejectionLimitError, PanelError, OutputError,
            OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
