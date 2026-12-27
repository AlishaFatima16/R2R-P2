# R2R Project 2: Data Pipeline and Panel Construction

Contribution by [MuhammadSubhan404x](https://github.com/MuhammadSubhan404x) (Member B) to
**Project 2: Forecasting Future Security Advisories**.

Which popular PyPI packages are more likely to receive a new security advisory in the next six
months?

This repository contains **Member B's component**. It turns the data export committed in the
[R2R project](https://github.com/AlishaFatima16/R2R) into a package-quarter dataset for modelling
(Member C) and evaluation (Member D).

**Start here:** [docs/panel_and_feature_spec.md](docs/panel_and_feature_spec.md) defines every
column, the label, the leakage controls, how to use the panel, and its limits.

## Run it

Requires Python 3.11 or newer. From this folder, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m advisory_panel build
python -m pytest
```

The build takes a few seconds, needs no network or database, and writes `outputs/panel/`. The
result is already included, so you can load it without building:

```python
from advisory_panel import feature_columns, load_panel
panel = load_panel()   # Tier A
```

## Layout

| Path | Purpose |
|---|---|
| `config/panel.toml` | First snapshot, label horizon, rejection limits |
| `data/r2r_export/` and its manifest | Checksummed copy of the R2R export. Do not edit |
| `src/advisory_panel/provenance.py` | Checksums, manifest, copying a new export |
| `src/advisory_panel/export.py` | Loading, record checks, rejection report |
| `src/advisory_panel/features.py` | Features of one package at one snapshot |
| `src/advisory_panel/panel.py` | Snapshots, entry dates, labels, final checks |
| `src/advisory_panel/spec.py` | Column definitions and feature groups |
| `src/advisory_panel/output.py` | Deterministic, all-or-nothing writing; `load_panel` |
| `outputs/panel/` | The built panel |

## Using a newer R2R export

Delete `data/r2r_export/`, then copy the export from a commit of a local R2R clone:

```powershell
python -m advisory_panel vendor --repo ..\R2R --ref origin/main
python -m advisory_panel build
```

Run `git fetch` in the R2R clone first. The figures in the specification describe the current
export and need updating after a change.
