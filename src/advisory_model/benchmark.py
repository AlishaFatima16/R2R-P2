"""Member C: purged model selection on the verified Tier A panel."""

import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from advisory_panel import feature_columns, load_panel

from .baselines import history_scores, persistence_scores, prior_scores
from .config import load_config
from .splits import PurgedExpandingWindowSplit, temporal_masks

CONFIG = load_config()
SPLITS = CONFIG["splits"]
TEST_START = pd.Timestamp(SPLITS["test_start"])
TEST_STOP = pd.Timestamp(SPLITS["test_end"]) + pd.DateOffset(months=3)
SEED = CONFIG["search"]["random_state"]


def development(panel):
    """Keep only mature labels, using dates before reading features or targets."""
    dates = panel["snapshot"]
    ends = panel["label_window_end"]
    if dates.isna().any() or not (ends == dates + pd.DateOffset(months=6)).all():
        raise ValueError("Expected six-month label windows")
    dev = panel.loc[temporal_masks(panel, SPLITS)["train"]].copy()
    if dev.empty or not dev["tier"].eq("A").all() or dev["selection_biased"].any():
        raise ValueError("Expected a non-empty Tier A development set")
    if dev.duplicated(["package", "snapshot"]).any() or not dev.label.isin([0, 1]).all():
        raise ValueError("Duplicate package-quarter or invalid label")
    return dev.sort_values(["snapshot", "package"]).reset_index(drop=True)


def expanding_folds(dev):
    """Return positional indices. The exclusive end may touch the next start."""
    if (dev.label_window_end > TEST_START).any():
        raise ValueError("Call development before splitting")
    splitter = PurgedExpandingWindowSplit(
        dev.snapshot, dev.label_window_end, SPLITS["cv_val_starts"], SPLITS["train_end"]
    )
    for train, valid in splitter.split(dev):
        year = dev.snapshot.iloc[valid].min().year
        if any(dev.label.iloc[idx].nunique() != 2 for idx in (train, valid)):
            raise ValueError(f"Missing rows or class in fold {year}")
        yield train, valid


def candidates():
    for c in (0.1, 1.0, 10.0):
        yield f"logistic_C{c}", make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(C=c, max_iter=2000, random_state=SEED),
        )
    for leaves in (7, 15):
        for rate in (0.05, 0.1):
            yield f"hist_leaves{leaves}_lr{rate}", make_pipeline(
                HistGradientBoostingClassifier(
                    max_leaf_nodes=leaves, learning_rate=rate, max_iter=100,
                    early_stopping=False, random_state=SEED,
                )
            )


def baseline_scores(frame, train_labels):
    """The two count scores are rankings, not calibrated probabilities."""
    return {
        "prior": prior_scores(train_labels, len(frame)),
        "ever": frame["has_prior_advisory"],
        "total": history_scores(frame),
        "persistence": persistence_scores(frame),
        "recent": frame["adv_groups_last_365d"],
    }


def select(panel, output=Path("outputs/validation")):
    with threadpool_limits(limits=1):
        return _fit(development(panel), Path(output))


def _fit(dev, output):
    columns = feature_columns()
    x, y = dev[columns], dev.label
    models = dict(candidates())
    audit, results, predictions = [], [], []
    for train, valid in expanding_folds(dev):
        tr, va = dev.iloc[train], dev.iloc[valid]
        year = int(va.snapshot.min().year)
        audit.append({
            "fold": year, "train_n": len(tr), "validation_n": len(va),
            "last_train": tr.snapshot.max(), "last_train_end": tr.label_window_end.max(),
            "first_validation": va.snapshot.min(), "last_validation": va.snapshot.max(),
            "last_validation_end": va.label_window_end.max(),
            "purged_n": int((dev.snapshot < va.snapshot.min()).sum()) - len(tr),
        })
        scores = baseline_scores(va, tr.label.to_numpy())
        for name, model in models.items():
            fitted = clone(model).fit(x.iloc[train], y.iloc[train])
            scores[name] = fitted.predict_proba(x.iloc[valid])[:, 1]
        predictions.append(va[["package", "snapshot", "label"]].assign(fold=year, **scores))
        for name, score in scores.items():
            ap = average_precision_score(va.label, score)
            results.append({
                "fold": year, "model": name, "ap": ap, "prevalence": va.label.mean(),
                "lift": ap / va.label.mean(),
            })

    folds = pd.DataFrame(results)
    ranking = folds.groupby("model", as_index=False).agg(
        mean_ap=("ap", "mean"), sd_ap=("ap", "std"), mean_lift=("lift", "mean")
    ).sort_values(["mean_ap", "model"], ascending=[False, True])
    ordered = ranking.model.tolist()
    chosen = {family: next(n for n in ordered if n.startswith(family + "_"))
              for family in ("logistic", "hist")}
    winner = next(n for n in ordered if n in models)
    output.mkdir(parents=True, exist_ok=True)
    for family, name in chosen.items():
        joblib.dump(clone(models[name]).fit(x, y), output / f"{family}.joblib")
    pd.DataFrame(audit).to_csv(output / "splits.csv", index=False)
    pd.concat(predictions).to_csv(output / "validation_predictions.csv", index=False)
    folds.to_csv(output / "fold_scores.csv", index=False)
    ranking.to_csv(output / "ranking.csv", index=False)
    info = {
        "best_overall": ordered[0], "selected": winner, "family_models": chosen,
        "selected_file": winner.split("_")[0] + ".joblib",
        "test_start": str(TEST_START.date()), "test_stop_exclusive": str(TEST_STOP.date()),
        "features": columns, "train_rows": len(dev), "prior": float(y.mean()),
        "seed": SEED, "python": platform.python_version(), "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "joblib": joblib.__version__,
    }
    (output / "selection.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


if __name__ == "__main__":
    print(json.dumps(select(load_panel()), indent=2))
