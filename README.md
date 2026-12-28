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
| Modelling, baselines and model selection (`advisory_model`) | Alisha (implementation); Member C to confirm | Complete |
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

## Member D · Evaluation and reporting — Muhammad Talha Tahir

Run from the repository root with the virtual environment above active. The committed panel is
sufficient for the demo. Final requires frozen Member C inputs.

```powershell
python -m pip install -e ".[dev]"
python -m advisory_evaluation --demo    # synthetic only, outputs/evaluation_demo/
python -m pytest
python -m advisory_evaluation --check   # readiness only, exits 1 for missing or invalid inputs
python -m advisory_evaluation --final   # once, after team approval of the freeze
python -m advisory_evaluation --report  # rebuild figures and results from saved tables
```

### Member C handoff

The merged pipeline has already published results for this test period. This second analysis uses
the frozen benchmark choice and does not create a new independent test. Existing results stay in
place. Member D writes under `outputs/evaluation/member_d/`.

**Local benchmark.** Use the reviewed Member C branch with the evaluation files installed.
Member C's `python -m advisory_model.benchmark` produces `outputs/validation/selection.json`,
`splits.csv`, `validation_predictions.csv`, `logistic.joblib` and `hist.joblib`. Generate them
locally in the active environment. Joblib can execute code. Only use trusted local fits.
The adapter verifies the fold audit and selection metadata, uses the team's validation F1 rule
and scores both family winners plus training prior, cumulative count and persistence at final.
The prior decision cutoff is 0.5 and both ranking baselines use 1. The fitted files are absent
from Git. Check mode validates metadata and file availability. Final verifies fitted classes
and feature order. Use the score handoff below for portable exchange or matched ablations.

**Portable scores (takes precedence).**

Place two UTF-8 files in `outputs/models/`. **predictions.csv** has this header:

```csv
tier,snapshot,package,experiment_id,split,score
```

Supply exactly one row per labelled panel key per experiment for both A and B in the inclusive
test period and any declared stress period. Use quarter starts (YYYY-MM-DD), canonical names, split `test` or `stress` and finite numeric
scores (higher means greater risk). Omit targets. Optional binary `label` is checked against
`load_panel` only during final execution. Use a proper CSV writer. No training or validation rows.

**manifest.json** follows this example. Replace the dates, model details and hash with the approved
values. Use the SHA-256 of the raw `outputs/panel/build_manifest.json` bytes (PowerShell
`(Get-FileHash outputs/panel/build_manifest.json).Hash.ToLower()`). Dates reflect config/model.toml. Omit stress and its rows only when unavailable.

```json
{
  "panel_sha256": "<64 lowercase hex digits>",
  "selection_complete": true, "thresholds_frozen": true, "test_frozen": true,
  "split": "purged_expanding",
  "folds": [["2019-07-01","2020-01-01","2020-10-01"],
            ["2020-07-01","2021-01-01","2021-10-01"],
            ["2021-07-01","2022-01-01","2022-10-01"],
            ["2022-07-01","2023-01-01","2023-07-01"]],
  "train_last": "2023-07-01", "test": ["2024-01-01","2025-04-01"],
  "stress": ["2025-07-01","2026-04-01"],
  "selected": "lr_both",
  "models": [
    {"id":"lr_hist","model_name":"LogisticRegression","feature_group":"history",
     "features":["adv_groups_total"],"kind":"probability","policy":"predefined","threshold":0.5},
    {"id":"lr_both","model_name":"LogisticRegression","feature_group":"combined",
     "features":["adv_groups_total","releases_total"],"kind":"probability",
     "policy":"validation","threshold":0.2}
  ]
}
```

- Each fold lists last training snapshot, first and last validation snapshots. Training expands
  from panel entry. Purge training labels past each block start and validation outcomes past test
  start. Use the same fixed final training cutoff and test period for every model.
  Fit preprocessing inside folds. Freeze selection on A, then score B separately.
- Include historical baselines, LogisticRegression and HistGradientBoosting variants. Use unique
  IDs and one variant per model name and group. Use short ASCII identifiers starting with a letter
  or digit, then letters, digits, dots, underscores or hyphens. List actual panel inputs.
  Groups are `history` (advisory_history), `release` (release_maintenance) and `combined` (both).
  For matched pairs keep history inputs and modelling procedure fixed. Use `probability` for
  probabilities in [0,1] or `score` for ranks. Freeze one threshold per experiment in those units
  before test, either `predefined` or from `validation`. Metadata cannot prove how fitting occurred.

Use the portable handoff for the research comparison. Send both winners and their matched
history-only runs using identical folds, hyperparameters and preprocessing rules. Include
release-only variants where available. The standard benchmark saves the two combined fits
and historical rules. Without matched fits the release contribution remains unresolved.

### Interpretation and safeguards

- AP (PR-AUC) sums precision weighted by recall increments. Lift divides AP by tier prevalence.
  ROC AUC needs both classes. Rank within each quarter by descending score, then package name.
  Average precision@10 over available slots and recall@10 over quarters with positives.
  Tables include valid counts, @5/@20, yearly and prior-history subsets, and exclusion of positives
  where all new advisory groups were backfilled. Undefined values are blank or null.
- Decisions use score ≥ frozen cutoff. Reliability uses ten equal-width bins, Brier loss and
  quarterly mean probabilities only for probability outputs. Paired differences are combined
  minus history within family. Lower Brier is better. Percentile intervals resample packages
  with replacement, keeping every quarter and repeated copy together across experiments.
  See `config/evaluation.toml` for seed and draw counts. Few packages, rare outcomes, overlapping
  windows and shared time shocks limit precision. Intervals condition on fitted predictions.
- Model card — prioritise review of package-quarters for new disclosures over six months.
  Tier A reflects retrospective popularity. Tier B was chosen for advisory volume and cannot
  represent PyPI. Publication dates can be backfilled and recent labels incomplete. Absence of
  disclosure gives no security guarantee.
- Archive `outputs/evaluation/member_d/` with the README. It contains tables, figures, metrics JSON and
  a manifest with settings, software, input fingerprints and table checksums. Repeated final runs
  reuse that local archive even if inputs change. Keep it intact across clones. An interrupted
  run before publication may need a retry. Check for active processes before removing a stale
  lock. Keep the demo and fitted pipelines local.

Submit the evaluator source, tests and settings along with this section and the
`threadpoolctl` dependency. When merging Member C, retain their README additions and
development dependencies. Keep the demo, validation pipelines and local locks out of Git.

<!-- member-d:start -->
Member D follow-up pending frozen inputs.
<!-- member-d:end -->
