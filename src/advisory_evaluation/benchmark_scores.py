"""Build matched scores for the frozen Member C benchmark in an empty working copy.

This optional step needs Member C's benchmark source and committed validation outputs.
It never selects models. The main evaluator consumes the portable files separately.
"""

import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from advisory_model.search import f1_optimal_threshold
from advisory_panel import feature_columns, load_panel

from .contract import GROUPS, KEY, MODELS, PANEL, digest, require, validate_plan

VALIDATION = Path("outputs/validation")
ARCHIVE = Path("outputs/evaluation/member_d")
BASELINES = {
    "prior": [],
    "ever": ["has_prior_advisory"],
    "total": ["adv_groups_total"],
    "persistence": ["adv_groups_last_182d"],
    "recent": ["adv_groups_last_365d"],
}


def fitted_variant(estimator, features, dev, folds):
    """Match training folds exactly. Only validation rows determine the decision threshold."""
    labels = dev["label"].to_numpy()
    x = dev[features]
    out = np.full(len(x), np.nan)
    for train, valid in folds:
        require(np.isnan(out[valid]).all(), "Validation row repeated")
        fitted = clone(estimator).fit(x.iloc[train], labels[train])
        require(list(fitted.classes_) == [0, 1], "Unexpected class order")
        out[valid] = fitted.predict_proba(x.iloc[valid])[:, 1]
    indices = np.concatenate([valid for _, valid in folds])
    require(np.isfinite(out[indices]).all(), "Missing validation predictions")
    threshold = float(f1_optimal_threshold(labels[indices], out[indices]))
    return clone(estimator).fit(x, labels), out[indices], threshold


def score_frame(frame, name, values):
    scores = frame[[*KEY, "split"]].copy()
    scores["experiment_id"] = name
    scores["score"] = values
    return scores[[*KEY, "experiment_id", "split", "score"]]


def build():
    """Regenerate predictions without writing to Member C's selection or validation files."""
    require(not ARCHIVE.exists(), "Results already archived. Use --report.")
    require(not MODELS.exists() or not any(MODELS.iterdir()), "Use an empty outputs/models")
    require(Path("src/advisory_model/benchmark.py").is_file(), "Member C benchmark required")
    from advisory_model import benchmark as bench

    files = [
        VALIDATION / f
        for f in ("selection.json", "splits.csv", "validation_predictions.csv", "ranking.csv")
    ]
    info = json.loads(files[0].read_bytes())
    require(info["sklearn"] == sklearn.__version__, "Match the frozen benchmark sklearn version")
    require(info["features"] == feature_columns(), "Frozen predictors changed")
    audit = pd.read_csv(files[1])
    reference = pd.read_csv(files[2])
    dev = bench.development(load_panel())
    folds = list(bench.expanding_folds(dev))
    require(len(dev) == info["train_rows"] and len(folds) == len(audit), "Development mismatch")
    s = bench.SPLITS
    require(s["test_start"] == info["test_start"], "Test date mismatch")
    require(
        pd.Timestamp(s["test_end"]) + pd.DateOffset(months=3)
        == pd.Timestamp(info["test_stop_exclusive"]),
        "Test stop mismatch",
    )
    split_dates = []
    for (_, row), (tr, va) in zip(audit.iterrows(), folds, strict=True):
        times = [
            dev.snapshot.iloc[tr].max(),
            dev.snapshot.iloc[va].min(),
            dev.snapshot.iloc[va].max(),
        ]
        dates = [str(t.date()) for t in times]
        require(
            dates == [row.last_train, row.first_validation, row.last_validation],
            "Mismatch in audited fold boundaries",
        )
        require(
            dev.label_window_end.iloc[tr].max() <= times[1]
            and dev.label_window_end.iloc[va].max() <= bench.TEST_START,
            "Unpurged fold",
        )
        split_dates.append(dates)
    ix = np.concatenate([va for _, va in folds])
    keys = dev.iloc[ix][["package", "snapshot", "label"]].reset_index(drop=True)
    keys["snapshot"] = keys.snapshot.dt.strftime("%Y-%m-%d")
    pd.testing.assert_frame_equal(keys, reference[list(keys)], check_dtype=False)
    panel = (PANEL / "build_manifest.json").read_bytes()
    provenance = json.loads(panel)["output_files"]
    # Only the key and allowed feature columns are used to produce predictions.
    frames = []
    for tier in "AB":
        source = PANEL / f"panel_tier_{tier.lower()}.csv"
        require(digest(source.read_bytes()) == provenance[source.name], "Panel checksum mismatch")
        data = pd.read_csv(source, usecols=KEY + feature_columns())
        for split in ("test", "stress"):
            mask = data.snapshot.between(s[split + "_start"], s[split + "_end"])
            frames.append(data.loc[mask].assign(split=split))
    target = pd.concat(frames, ignore_index=True)
    models, outputs = [], []
    ranks = bench.baseline_scores(target, dev.label.to_numpy())
    require(set(ranks) == set(BASELINES), "Unexpected benchmark rules")
    for name, features in BASELINES.items():
        kind = "probability" if name == "prior" else "score"
        models.append(
            dict(
                id=name,
                model_name=name,
                feature_group="history",
                features=features,
                kind=kind,
                threshold=0.5 if name == "prior" else 1,
                policy="predefined",
            )
        )
        outputs.append(score_frame(target, name, ranks[name]))
    candidates = dict(bench.candidates())
    names = {}
    comparison = {}
    for family, prefix in [("logistic", "lr"), ("hist", "hgb")]:
        chosen = info["family_models"][family]
        for group, suffix in [("history", "hist"), ("release", "rel"), ("combined", "all")]:
            name = f"{prefix}_{suffix}"
            features = GROUPS[group]
            model, out, cut = fitted_variant(candidates[chosen], features, dev, folds)
            if group == "combined":
                np.testing.assert_allclose(out, reference[chosen], rtol=0, atol=1e-8)
                comparison[name] = float(np.abs(out - reference[chosen].to_numpy()).max())
                names[chosen] = name
            models.append(
                dict(
                    id=name,
                    model_name=family,
                    feature_group=group,
                    features=features,
                    threshold=cut,
                    kind="probability",
                    policy="validation",
                    frozen_candidate=chosen,
                )
            )
            outputs.append(score_frame(target, name, model.predict_proba(target[features])[:, 1]))
    meta = dict(
        benchmark_commit="eb9c4c9e14713114a215715e4f966c429bf249be",
        evaluation_base="98b5c18d7ce8887b096dcfb9994d5d66da293101",
        common_base="5c49aeee3e5bad89c30931d9d4db1eae91924954",
        purpose="Follow-up on the previously reported window. No new selection.",
        source_files={
            f.as_posix(): digest(f.read_bytes().replace(b"\r\n", b"\n"))
            for f in [*files, Path("src/advisory_model/benchmark.py")]
        },
        versions=dict(
            python=platform.python_version(),
            sklearn=sklearn.__version__,
            pandas=pd.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            joblib=joblib.__version__,
        ),
        combined_validation_max_abs_difference=comparison,
        family_models=info["family_models"],
        seed=info["seed"],
        training_rows=len(dev),
        validation_rows=len(reference),
        selection=info["selected"],
        baseline_leader=info["best_overall"],
        decision_rule="Maximise pooled out-of-fold F1 for each fitted variant",
    )
    plan = dict(
        panel_sha256=digest(panel),
        split="purged_expanding",
        train_last=s["train_end"],
        test=[s["test_start"], s["test_end"]],
        stress=[s["stress_start"], s["stress_end"]],
        folds=split_dates,
        selection_complete=True,
        test_frozen=True,
        thresholds_frozen=True,
        selected=names[info["selected"]],
        models=models,
        benchmark=meta,
    )
    calendar = {
        v.date(): (v + pd.DateOffset(months=6)).date()
        for v in pd.date_range(dev.snapshot.min(), s["stress_end"], freq="QS")
    }
    validate_plan(plan, calendar)
    export = pd.concat(outputs).sort_values(["experiment_id", *KEY])
    require(not export.duplicated(["experiment_id", *KEY]).any(), "Duplicate scores")
    MODELS.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODELS.parent) as tmp:
        dest = Path(tmp) / "models"
        dest.mkdir()
        (dest / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf8")
        export.to_csv(dest / "predictions.csv", index=False, lineterminator="\n")
        if MODELS.is_dir():
            MODELS.rmdir()  # empty only
        dest.rename(MODELS)
    print(f"{len(export)} scores for {len(models)} rules and model variants. No test metrics.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        build()
