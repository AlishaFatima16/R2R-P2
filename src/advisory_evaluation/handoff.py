"""Member C validation handoff. Inference uses only locally generated frozen pipelines."""

import io
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from advisory_model.baselines import history_scores, persistence_scores, prior_scores
from advisory_model.search import f1_optimal_threshold

from .contract import GROUPS, KEY, digest, require

ROOT = Path("outputs/validation")
CONFIG = Path("config/model.toml")
FAMILIES = ("logistic", "hist")


def read_handoff(keys: pd.DataFrame, panel_hash: str) -> tuple:
    """Inspect metadata, expanding folds and out-of-fold scores without loading test labels."""
    paths = [
        ROOT / name
        for name in (
            "selection.json",
            "splits.csv",
            "validation_predictions.csv",
            "logistic.joblib",
            "hist.joblib",
        )
    ]
    missing = [str(path) for path in paths if not path.is_file()]
    require(
        not missing,
        "Missing " + ", ".join(missing) + ". Generate Member C outputs locally "
        "or supply outputs/models/manifest.json and predictions.csv.",
    )
    settings = tomllib.loads(CONFIG.read_text("utf8"))["splits"]
    frozen = {p.as_posix(): digest(p.read_bytes()) for p in [*paths, CONFIG]}
    info = json.loads(paths[0].read_bytes())
    require(info["features"] == GROUPS["combined"], "Unexpected model features")
    require(
        info["sklearn"] == sklearn_version,
        "Regenerate trusted Member C pipelines in this environment (sklearn mismatch)",
    )
    test = [settings["test_start"], settings["test_end"]]
    later = [settings["stress_start"], settings["stress_end"]]
    stop = pd.Timestamp(test[1]) + pd.DateOffset(months=3)
    require(
        info["test_start"] == test[0]
        and pd.Timestamp(info["test_stop_exclusive"]) == stop
        and stop == pd.Timestamp(later[0])
        and later[1] == keys.snapshot.max(),
        "Member C test dates disagree with model.toml",
    )
    train = keys[(keys.tier == "A") & (keys.snapshot <= settings["train_end"])]
    require(len(train) == info["train_rows"], "Wrong refit population")
    audit = pd.read_csv(paths[1])
    require(not audit.fold.duplicated().any(), "Duplicate validation block")
    oof = pd.read_csv(paths[2])
    require(audit.first_validation.tolist() == settings["cv_val_starts"], "Wrong fold starts")
    require(oof.label.isin([0, 1]).all() and oof.label.nunique() == 2, "Invalid validation labels")
    require(oof.snapshot.lt(test[0]).all(), "Validation scores include future snapshots")
    folds, expected = [], []
    for row in audit.itertuples():
        folds.append([row.last_train, row.first_validation, row.last_validation])
        tr = train[train.label_window_end <= row.first_validation]
        va = train[train.snapshot.between(row.first_validation, row.last_validation)]
        require(
            len(tr) == row.train_n
            and len(va) == row.validation_n
            and tr.snapshot.max() == row.last_train
            and tr.label_window_end.max() == row.last_train_end
            and va.label_window_end.max() == row.last_validation_end,
            "Inconsistent purged fold",
        )
        expected.append(va[["package", "snapshot"]].assign(fold=row.fold))
    keys_oof = ["package", "snapshot", "fold"]
    require(
        not oof.duplicated(keys_oof).any()
        and len(oof) == len(pd.concat(expected))
        and len(oof.merge(pd.concat(expected), on=keys_oof)) == len(oof),
        "Validation coverage mismatch",
    )
    winners = info["family_models"]
    require(
        set(winners) == set(FAMILIES) and info["selected"] in winners.values(),
        "Expected frozen family winners",
    )
    require(0 <= info["prior"] <= 1, "Invalid development prior")
    require(
        info["selected_file"] == info["selected"].split("_")[0] + ".joblib",
        "Wrong selected pipeline filename",
    )
    models = []
    for family in FAMILIES:
        name = winners[family]
        require(name.startswith(family + "_"), "Wrong model family")
        scores = oof[name].to_numpy(float)
        require(
            np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1)),
            "Invalid out-of-fold probability",
        )
        threshold = f1_optimal_threshold(oof.label.to_numpy(), scores)
        models.append(
            dict(
                id=name,
                model_name=family,
                feature_group="combined",
                features=info["features"],
                kind="probability",
                policy="validation",
                threshold=float(threshold),
            )
        )
    for name, column in [
        ("total", "adv_groups_total"),
        ("persistence", "adv_groups_last_182d"),
        ("prior", None),
    ]:
        models.append(
            dict(
                id=name,
                model_name=name,
                feature_group="history",
                features=[column] if column else [],
                kind="score" if column else "probability",
                policy="predefined",
                threshold=1 if column else 0.5,
            )
        )
    plan = dict(
        selection_complete=True,
        thresholds_frozen=True,
        test_frozen=True,
        split="purged_expanding",
        folds=folds,
        train_last=settings["train_end"],
        selected=info["selected"],
        models=models,
        test=test,
        stress=later,
        panel_sha256=panel_hash,
        member_c=info,
    )
    require(
        all(digest(Path(k).read_bytes()) == v for k, v in frozen.items()),
        "Inputs changed during handoff",
    )
    return plan, frozen


def check_development(train: pd.DataFrame, plan: dict, inputs: dict) -> None:
    """Cross-check the development prior and out-of-fold labels before test inference."""
    path = ROOT / "validation_predictions.csv"
    payload = path.read_bytes()
    require(digest(payload) == inputs[path.as_posix()], "Changed validation predictions")
    labels = pd.read_csv(io.BytesIO(payload), usecols=["package", "snapshot", "label"])
    check = labels.merge(train, on=["package", "snapshot"], suffixes=("_oof", ""), validate="1:1")
    require(
        len(check) == len(labels) and check.label_oof.eq(check.label).all(),
        "Development labels disagree with the verified panel",
    )
    require(
        np.isclose(plan["member_c"]["prior"], train.label.mean(), rtol=0, atol=1e-12),
        "Development prior mismatch",
    )


def infer(panel: pd.DataFrame, plan: dict, inputs: dict) -> pd.DataFrame:
    """Use only trusted local benchmark artefacts, never downloaded pickle files."""
    import joblib

    info = plan["member_c"]
    features = panel[info["features"]]
    scores = {
        "prior": prior_scores([info["prior"]], len(panel)),
        "total": history_scores(panel),
        "persistence": persistence_scores(panel),
    }
    with threadpool_limits(limits=1):
        for family in FAMILIES:
            path = ROOT / f"{family}.joblib"
            data = path.read_bytes()
            require(digest(data) == inputs[path.as_posix()], "Pipeline changed during preflight")
            model = joblib.load(io.BytesIO(data))
            require(
                list(model.feature_names_in_) == info["features"]
                and list(model.classes_) == [0, 1],
                "Incompatible fitted pipeline",
            )
            scores[info["family_models"][family]] = model.predict_proba(features)[:, 1]
    return pd.concat(
        [panel[KEY].assign(experiment_id=name, score=values) for name, values in scores.items()],
        ignore_index=True,
    )
