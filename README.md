# R2R Project 2: Forecasting Future Security Advisories

Which popular PyPI packages are more likely to receive a new security advisory in the next six
months? This project uses each package's advisory history and release activity to prioritise
packages for security review. Its data comes from the
[R2R project](https://github.com/AlishaFatima16/R2R).

## Team and ownership

| Component | Owner | Status |
|---|---|---|
| Research design, data audit and leakage specification | Alisha | To be added |
| **Data pipeline and panel construction** | [MuhammadSubhan404x](https://github.com/MuhammadSubhan404x) (Member B) | Complete |
| Modelling, baselines and model selection (`advisory_model`) | Alisha (shared pipeline) and Member C (validation benchmark) | Complete |
| Evaluation, interpretation and project reporting | Alisha (implementation); Member D to confirm | Complete |

**Start here:** [docs/panel_and_feature_spec.md](docs/panel_and_feature_spec.md) defines every
column, the label, the leakage controls, how to use the panel, and its limits.
[docs/modelling_and_evaluation.md](docs/modelling_and_evaluation.md) explains the model stage,
and [outputs/evaluation/results.md](outputs/evaluation/results.md) holds the generated results.

## Headline result

On held-out snapshots 2024-Q1 to 2025-Q2 (Tier A, base rate 12.5%), the selected model reaches
PR-AUC 0.435 [95% CI 0.277, 0.577], ROC-AUC 0.842 and precision@10 of 0.50: about half of each
quarter's top 10 packages receive a new advisory. The cross-validated search chose an L1
logistic regression that keeps only `adv_groups_total`, so the model **equals the "count past
advisories" baseline**: release activity adds no measurable signal beyond advisory history.

## Validation-only comparison

Run `python -m advisory_model.benchmark` after installation to compare a fixed
grid against five historical rules on the shared training folds. See the
[Member C benchmark](docs/model_selection.md) for results and tests.
This writes to `outputs/validation/` and leaves the held-out evaluation untouched.

## Working together

- Work on your own branch and open a pull request into `main`.
- Do not edit `data/r2r_export/`: every build checks it against its checksums.
- Do not save files in `outputs/panel/`: each build replaces the whole folder. Use another folder,
  such as `outputs/models/` or `outputs/evaluation/`.
- Add the libraries you need to `pyproject.toml`.

## Build the panel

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

## Run the model stage

After building the panel (above), from this folder:

```powershell
python -m advisory_model run
```

About 30 seconds. It reads the panel through `load_panel()` (checked against the build
manifest), runs the cross-validated search on the training snapshots only, evaluates the chosen
model once on the test snapshots, and writes `outputs/evaluation/` (`results.md`,
`metrics.json`, `cv_results.csv`, `forecast_latest.csv`, `figures/`) and
`outputs/models/model.joblib` (not committed). Runs are deterministic.

| Path | Purpose |
|---|---|
| `config/model.toml` | Split dates, search size, seeds, top-k |
| `src/advisory_model/splits.py` | Purged expanding-window CV and the train/test/stress masks |
| `src/advisory_model/pipeline.py` | Imputer + signed log + scaler, then the model, in one Pipeline |
| `src/advisory_model/search.py` | `RandomizedSearchCV`, out-of-fold threshold |
| `src/advisory_model/baselines.py` | Prior, history and persistence baselines |
| `src/advisory_model/evaluate.py` | PR-AUC, precision@k, threshold metrics, package bootstrap |
| `src/advisory_model/cli.py`, `figures.py` | Orchestration, report and figures |
| `tests/test_model_*.py` | Leakage, purging, fold-only fitting and metric tests |

## Layout of the data pipeline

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
