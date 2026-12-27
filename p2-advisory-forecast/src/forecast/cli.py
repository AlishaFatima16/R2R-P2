"""Command line entry point.

    python -m forecast.cli panel   # load export -> data/processed/panel_v1.parquet
    python -m forecast.cli run     # search (train pool only) -> single test evaluation -> reports/
    python -m forecast.cli all     # both
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from . import figures
from .baselines import BASELINES, prior_scores
from .config import load_config, resolve
from .evaluate import package_bootstrap_ci, ranking_metrics, threshold_metrics
from .features import FEATURE_SETS
from .load import load_export
from .panel import build_panel, write_atomic
from .search import f1_optimal_threshold, out_of_fold_scores, run_search
from .splits import PurgedExpandingWindowSplit, temporal_masks


def _write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def cmd_panel(cfg: dict) -> pd.DataFrame:
    d, p = cfg["data"], cfg["panel"]
    data = load_export(resolve(d["export_dir"]), resolve(d["manifest"]))
    reports = resolve(cfg["outputs"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data.rejects, columns=["file", "reason", "detail"]).to_csv(
        reports / "rejected_records.csv", index=False)
    panel = build_panel(data, p["first_snapshot"], p["last_snapshot"], p["horizon_months"],
                        label_cutoff=d["export_date"])
    write_atomic(panel, resolve(d["panel_path"]))
    by_year = (panel.assign(year=panel.snapshot_t.dt.year)
               .groupby(["tier", "year"]).y.agg(["size", "sum", "mean"]).round(4).reset_index())
    _write_json({"load": data.stats,
                 "panel": {"rows": len(panel), "positives": int(panel.y.sum()),
                           "packages": int(panel.package.nunique()),
                           "by_tier": panel.groupby("tier").y.agg(["size", "sum", "mean"]).round(4)
                           .to_dict(orient="index")},
                 "by_tier_year": by_year.to_dict(orient="records")},
                reports / "data_summary.json")
    print(f"panel: {len(panel)} rows, {int(panel.y.sum())} positives -> {d['panel_path']}")
    return panel


def cmd_run(cfg: dict) -> dict:
    s, ev, horizon = cfg["splits"], cfg["evaluation"], cfg["panel"]["horizon_months"]
    reports = resolve(cfg["outputs"]["reports_dir"])
    figdir = reports / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(resolve(cfg["data"]["panel_path"]))
    pop = panel[panel.tier == s["population"]].reset_index(drop=True)
    masks = temporal_masks(pop.snapshot_t, s, horizon)
    train = pop[masks["train"]].reset_index(drop=True)
    test = pop[masks["test"]].reset_index(drop=True)
    stress = pop[masks["stress"]].reset_index(drop=True)
    y_tr, y_te = train.y.to_numpy(), test.y.to_numpy()
    cv = PurgedExpandingWindowSplit(train.snapshot_t, s["cv_val_starts"], horizon, s["train_end"])
    k = ev["top_k"]

    # ---- 1. model selection: cross-validated search on the training pool ONLY ----------
    searches = {}
    for name, feats in FEATURE_SETS.items():
        searches[name] = run_search(train, y_tr, feats, cv, cfg["search"]["n_iter"],
                                    cfg["search"]["scoring"], cfg["search"]["random_state"])
        print(f"search[{name}]: best CV PR-AUC {searches[name].best_score_:.3f}")
    main = searches["all"]
    feats = FEATURE_SETS["all"]
    cv_table = pd.DataFrame(main.cv_results_)
    cv_table["model_type"] = cv_table["param_model"].map(lambda m: type(m).__name__)
    cv_table = cv_table.drop(columns=["param_model", "params"]).sort_values("rank_test_score")
    cv_table.to_csv(reports / "cv_results.csv", index=False)

    # Threshold from out-of-fold CV predictions (never from the test set).
    oof_idx, oof_p = out_of_fold_scores(main.best_estimator_, train, y_tr, feats, cv)
    threshold = f1_optimal_threshold(y_tr[oof_idx], oof_p)

    model = main.best_estimator_
    resolve(cfg["outputs"]["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, resolve(cfg["outputs"]["model_path"]))

    # ---- 2. held-out test: evaluated once ----------------------------------------------
    def evaluate_block(df, est, f):
        y = df.y.to_numpy()
        p = est.predict_proba(df[f])[:, 1]
        m = ranking_metrics(y, p, df.snapshot_t, df.package, k, probabilistic=True)
        m.update(package_bootstrap_ci(y, p, df.package, ev["n_bootstrap"], ev["random_state"]))
        return m, p

    test_m, p_test = evaluate_block(test, model, feats)
    test_m["at_threshold"] = threshold_metrics(y_te, p_test, threshold)

    baselines = {"prior (constant)": ranking_metrics(
        y_te, prior_scores(y_tr, len(test)), test.snapshot_t, test.package, k, probabilistic=True)}
    baseline_scores = {}
    for name, fn in BASELINES.items():
        sc = fn(test)
        baseline_scores[name] = sc
        baselines[name] = ranking_metrics(y_te, sc, test.snapshot_t, test.package, k, probabilistic=False)
        baselines[name].update(package_bootstrap_ci(y_te, sc, test.package, ev["n_bootstrap"], ev["random_state"]))

    ablation = {}
    for name, srch in searches.items():
        m, _ = evaluate_block(test, srch.best_estimator_, FEATURE_SETS[name])
        ablation[name] = {"cv_pr_auc": float(srch.best_score_),
                          "best_model": type(srch.best_estimator_.named_steps["model"]).__name__,
                          "test_pr_auc": m.get("pr_auc"), "test_pr_auc_ci95": m["pr_auc_ci95"],
                          "test_roc_auc": m.get("roc_auc"), f"test_precision_at_{k}": m[f"precision_at_{k}"]}

    stress_m, _ = evaluate_block(stress, model, feats)
    stress_m["at_threshold"] = threshold_metrics(stress.y.to_numpy(),
                                                 model.predict_proba(stress[feats])[:, 1], threshold)

    tier_b = panel[(panel.tier != s["population"])].reset_index(drop=True)
    tb = tier_b[temporal_masks(tier_b.snapshot_t, s, horizon)["test"]].reset_index(drop=True)
    tier_b_m, _ = evaluate_block(tb, model, feats) if len(tb) and 0 < tb.y.sum() < len(tb) else ({}, None)

    # ---- 3. interpretation (not used for any decision) ---------------------------------
    pi = permutation_importance(model, test[feats], y_te, scoring="average_precision",
                                n_repeats=10, random_state=ev["random_state"], n_jobs=-1)

    best_params = {k2: (type(v).__name__ if k2 == "model" else v) for k2, v in main.best_params_.items()}
    results = {
        "population": f"Tier {s['population']}",
        "splits": {"train_rows": len(train), "train_positives": int(y_tr.sum()),
                   "train_snapshots": [str(train.snapshot_t.min().date()), str(train.snapshot_t.max().date())],
                   "test_rows": len(test), "test_positives": int(y_te.sum()),
                   "test_snapshots": [str(test.snapshot_t.min().date()), str(test.snapshot_t.max().date())],
                   "cv_folds": [{"train_rows": int(len(a)), "val_rows": int(len(b)),
                                 "train_last": str(train.snapshot_t.iloc[a].max().date()),
                                 "val": [str(train.snapshot_t.iloc[b].min().date()),
                                         str(train.snapshot_t.iloc[b].max().date())]}
                                for a, b in cv.split(train)]},
        "best_model": {"cv_pr_auc": float(main.best_score_), "params": best_params,
                       "threshold_from_oof_f1": threshold},
        "test": test_m, "baselines_test": baselines, "ablation": ablation,
        "stress_test_2025Q3_2026Q2": stress_m, "tier_b_test_biased": tier_b_m,
        "permutation_importance": dict(sorted(
            {f: {"mean": float(m_), "std": float(sd)} for f, m_, sd in
             zip(feats, pi.importances_mean, pi.importances_std)}.items(),
            key=lambda kv: -kv[1]["mean"])),
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__},
    }
    _write_json(results, reports / "metrics.json")

    figures.pr_curves(y_te, {"model (all features)": p_test, **baseline_scores},
                      float(y_te.mean()), figdir / "pr_curves_test.png")
    figures.calibration(y_te, p_test, figdir / "calibration_test.png")
    imp = results["permutation_importance"]
    figures.importance(list(imp), [v["mean"] for v in imp.values()], [v["std"] for v in imp.values()],
                       figdir / "permutation_importance.png")
    yr = pop.assign(year=pop.snapshot_t.dt.year).groupby("year").y.mean()
    figures.base_rate_by_year(yr.index.to_numpy(), yr.to_numpy(), figdir / "positive_rate_by_year.png")
    write_results_md(results, k, reports / "results.md")
    print(f"test PR-AUC {test_m['pr_auc']:.3f} (base rate {test_m['base_rate']:.3f}) -> reports/")
    return results


def _f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_results_md(r: dict, k: int, path: Path):
    t = r["test"]
    lines = ["# Results (generated by `make run`; do not edit by hand)", "",
             f"Population: {r['population']}. Train snapshots {r['splits']['train_snapshots'][0]} to "
             f"{r['splits']['train_snapshots'][1]} ({r['splits']['train_rows']} rows, "
             f"{r['splits']['train_positives']} positive). Test snapshots {r['splits']['test_snapshots'][0]} to "
             f"{r['splits']['test_snapshots'][1]} ({r['splits']['test_rows']} rows, {r['splits']['test_positives']} positive).",
             "", f"Selected model: `{r['best_model']['params']['model']}`, CV PR-AUC "
             f"{_f(r['best_model']['cv_pr_auc'])}, threshold {_f(r['best_model']['threshold_from_oof_f1'])} "
             "(chosen on out-of-fold CV predictions).", "",
             "## Held-out test vs baselines", "",
             f"| Scorer | PR-AUC [95% CI] | ROC-AUC | Brier | P@{k} | R@{k} |", "|---|---|---|---|---|---|"]
    rows = [("**Model (all features)**", t)] + list(r["baselines_test"].items())
    for name, m in rows:
        ci = m.get("pr_auc_ci95")
        ci_s = f" [{_f(ci[0])}, {_f(ci[1])}]" if ci else ""
        lines.append(f"| {name} | {_f(m.get('pr_auc'))}{ci_s} | {_f(m.get('roc_auc'))} | "
                     f"{_f(m.get('brier'))} | {_f(m[f'precision_at_{k}'])} | {_f(m[f'recall_at_{k}'])} |")
    lines += ["", f"Base rate on test: {_f(t['base_rate'])} (the PR-AUC of a random ranking).", "",
              "## At the chosen threshold (test)", ""]
    a = t["at_threshold"]
    cm = a["confusion_matrix"]
    lines += ["| Precision | Recall | F1 | Balanced acc. | Accuracy | TP | FP | FN | TN |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| {_f(a['precision'])} | {_f(a['recall'])} | {_f(a['f1'])} | {_f(a['balanced_accuracy'])} | "
              f"{_f(a['accuracy'])} | {cm['tp']} | {cm['fp']} | {cm['fn']} | {cm['tn']} |", "",
              "## Ablation: does activity add signal beyond advisory history?", "",
              f"| Feature set | Best model | CV PR-AUC | Test PR-AUC [95% CI] | Test ROC-AUC | Test P@{k} |",
              "|---|---|---|---|---|---|"]
    for name, m in r["ablation"].items():
        ci = m["test_pr_auc_ci95"]
        lines.append(f"| {name} | {m['best_model']} | {_f(m['cv_pr_auc'])} | {_f(m['test_pr_auc'])} "
                     f"[{_f(ci[0])}, {_f(ci[1])}] | {_f(m['test_roc_auc'])} | {_f(m[f'test_precision_at_{k}'])} |")
    s = r["stress_test_2025Q3_2026Q2"]
    lines += ["", "## Stress test 2025-Q3 to 2026-Q2 (labels include the 2026 advisory spike)", "",
              f"Rows {s['n']}, base rate {_f(s['base_rate'])}, PR-AUC {_f(s.get('pr_auc'))} "
              f"[{_f(s['pr_auc_ci95'][0])}, {_f(s['pr_auc_ci95'][1])}], ROC-AUC {_f(s.get('roc_auc'))}, "
              f"Brier {_f(s.get('brier'))}, recall at threshold {_f(s['at_threshold']['recall'])}."]
    b = r["tier_b_test_biased"]
    if b:
        lines += ["", "## Tier B test (selection-biased population, reported for completeness)", "",
                  f"Rows {b['n']}, base rate {_f(b['base_rate'])}, PR-AUC {_f(b.get('pr_auc'))}, "
                  f"ROC-AUC {_f(b.get('roc_auc'))}."]
    lines += ["", "## Permutation importance (test, drop in PR-AUC)", "", "| Feature | Mean | SD |", "|---|---|---|"]
    for f_, v in r["permutation_importance"].items():
        lines.append(f"| {f_} | {_f(v['mean'], 4)} | {_f(v['std'], 4)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="forecast")
    ap.add_argument("command", choices=["panel", "run", "all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.command in ("panel", "all"):
        cmd_panel(cfg)
    if args.command in ("run", "all"):
        cmd_run(cfg)


if __name__ == "__main__":
    main()
