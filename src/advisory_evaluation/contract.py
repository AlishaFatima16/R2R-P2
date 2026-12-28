"""Check frozen inputs before accessing any outcome columns."""

import hashlib
import io
import json
import re
import tomllib
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from advisory_panel import feature_columns, load_panel

KEY = ["tier", "snapshot", "package"]
GROUPS = {
    "history": feature_columns("advisory_history"),
    "release": feature_columns("release_maintenance"),
    "combined": feature_columns(),
}
PANEL = Path("outputs/panel")
MODELS = Path("outputs/models")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def quarter(value: str) -> date:
    day = date.fromisoformat(value)
    require(
        day.isoformat() == value and day.day == 1 and day.month in (1, 4, 7, 10),
        f"Expected quarter start YYYY-MM-DD: {value}",
    )
    return day


def unique_fields(pairs: list) -> dict:
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON field")
    return result


def validate_plan(plan: dict, calendar: dict) -> None:
    """Calendar maps each snapshot to its exclusive label-window end."""
    for flag in ("selection_complete", "thresholds_frozen", "test_frozen"):
        require(plan[flag] is True, f"Require {flag}=true")
    require(plan["split"] == "purged_expanding", "Expected purged_expanding split")
    start, end = map(quarter, plan["test"])
    require(start in calendar and start <= end and end in calendar, "Invalid fixed test period")
    if "stress" in plan:
        first_late, last_late = map(quarter, plan["stress"])
        require(
            first_late in calendar and end < first_late <= last_late == max(calendar),
            "Invalid stress period",
        )
    folds = plan["folds"]
    require(isinstance(folds, list) and folds, "Missing validation folds")
    previous = previous_train = None
    for fold in folds:
        require(isinstance(fold, list) and len(fold) == 3, "Expected three dates per fold")
        train, first, last = map(quarter, fold)
        require(all(d in calendar for d in (train, first, last)), "Unknown fold date")
        require(
            calendar[train] <= first <= last and calendar[last] <= start,
            "Overlapping training, validation or test label windows",
        )
        if previous:
            require(previous < first and previous_train < train, "Expected expanding folds")
        previous, previous_train = last, train
    cutoff = quarter(plan["train_last"])
    require(
        cutoff in calendar and previous <= cutoff and calendar[cutoff] <= start,
        "Invalid final training cutoff or purge",
    )
    models = plan["models"]
    require(isinstance(models, list) and models, "Missing models")
    ids, variants = set(), set()
    for model in models:
        name, family, group = (model[k] for k in ("id", "model_name", "feature_group"))
        for token in (name, family):
            require(
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", token),
                "Use simple model identifiers",
            )
        require(
            not name.isdigit() and name.lower() not in {"true", "false"},
            "Use a descriptive experiment ID",
        )
        require(name not in ids and (family, group) not in variants, "Duplicate experiment")
        ids.add(name)
        variants.add((family, group))
        require(group in GROUPS, "Invalid feature group")
        fields = model["features"]
        require(
            isinstance(fields, list)
            and (fields or (name == "prior" and group == "history"))
            and len(set(fields)) == len(fields)
            and set(fields) <= set(GROUPS[group]),
            "Unsafe or duplicate features",
        )
        if group == "combined":
            require(
                all(set(fields).intersection(GROUPS[g]) for g in ("history", "release")),
                "Combined model needs both groups",
            )
        require(model["kind"] in ("probability", "score"), "Invalid prediction kind")
        require(model["policy"] in ("validation", "predefined"), "Invalid threshold policy")
        t = model["threshold"]
        require(
            type(t) in (int, float)
            and np.isfinite(t)
            and (model["kind"] == "score" or 0 <= t <= 1),
            "Invalid frozen threshold",
        )
    for combined in models:
        if combined["feature_group"] != "combined":
            continue
        for base in models:
            if base["feature_group"] == "history" and base["model_name"] == combined["model_name"]:
                require(
                    set(base["features"]) == set(combined["features"]) & set(GROUPS["history"]),
                    "Paired models must retain the same history features",
                )
    require(plan["selected"] in ids, "Unknown selected model")


def fixed_dates(plan: dict) -> None:
    """Enforce the team's pre-existing time blocks before accepting any scores."""
    path = Path("config/model.toml")
    settings = tomllib.loads(path.read_text(encoding="utf8"))["splits"]
    require(
        plan["test"] == [settings["test_start"], settings["test_end"]]
        and plan["train_last"] == settings["train_end"]
        and [fold[1] for fold in plan["folds"]] == settings["cv_val_starts"],
        "Frozen split differs from config/model.toml",
    )
    if "stress" in plan:
        require(
            plan["stress"] == [settings["stress_start"], settings["stress_end"]],
            "Unexpected later period",
        )


def discover() -> tuple[dict, pd.DataFrame | None, dict]:
    files = [MODELS / "manifest.json", MODELS / "predictions.csv", PANEL / "build_manifest.json"]
    local = not any(path.exists() for path in files[:2])
    if local:
        files = files[-1:]
    missing = [str(p) for p in files if not p.is_file()]
    require(not missing, "Missing " + ", ".join(missing) + ". See Member D in README.md.")
    build = files[-1].read_bytes()
    hashes = json.loads(build)["output_files"]
    # Check the exact bytes, project keys only. No targets are parsed on --check.
    parts = []
    for tier in "AB":
        filename = f"panel_tier_{tier.lower()}.csv"
        data = (PANEL / filename).read_bytes()
        require(digest(data) == hashes[filename], f"Changed {filename}. Restore the panel.")
        part = pd.read_csv(io.BytesIO(data), usecols=KEY + ["label_window_end"], dtype=str)
        require(part.tier.eq(tier).all(), "Invalid tier in panel")
        parts.append(part)
    keys = pd.concat(parts, ignore_index=True)
    calendar = {
        quarter(s): quarter(e)
        for s, e in keys[["snapshot", "label_window_end"]].drop_duplicates().values
    }
    require(
        not keys.duplicated(KEY).any()
        and len(calendar) == len(keys[["snapshot", "label_window_end"]].drop_duplicates()),
        "Panel keys or label windows are inconsistent",
    )
    require(
        all(
            pd.Timestamp(s) + pd.DateOffset(months=6) == pd.Timestamp(e)
            for s, e in calendar.items()
        ),
        "Expected six-month labels",
    )
    if local:
        from .handoff import read_handoff

        plan, hashes = read_handoff(keys, digest(build))
        validate_plan(plan, calendar)
        hashes[files[-1].as_posix()] = digest(build)
        return plan, None, hashes

    metadata, csv = [path.read_bytes() for path in files[:2]]
    plan = json.loads(metadata, object_pairs_hook=unique_fields)
    require("member_c" not in plan, "Reserved handoff field")
    require(plan["panel_sha256"] == digest(build), "Panel manifest version mismatch")
    validate_plan(plan, calendar)
    fixed_dates(plan)
    expected = keys.loc[keys.snapshot.between(*plan["test"]), KEY].assign(split="test")
    if "stress" in plan:
        late = keys.loc[keys.snapshot.between(*plan["stress"]), KEY].assign(split="stress")
        expected = pd.concat([expected, late])

    require(b"\0" not in csv, "Unexpected NUL in predictions")
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.ParserWarning)
        pred = pd.read_csv(
            io.BytesIO(csv),
            dtype=str,
            keep_default_na=False,
            index_col=False,
            engine="python",
            on_bad_lines="error",
        )
    columns = {*KEY, "experiment_id", "split", "score"}
    require(
        set(pred) in (columns, columns | {"label"}), f"Expected {sorted(columns)}, optional label"
    )
    require(pred.split.isin(expected.split).all(), "Unexpected split")
    require(not pred.duplicated(["experiment_id", *KEY]).any(), "Duplicate prediction")
    pred["score"] = pd.to_numeric(pred.score, errors="raise").astype(float)
    require(np.isfinite(pred.score).all(), "Non-finite prediction")
    if "label" in pred:
        require(pred.label.isin(["0", "1"]).all(), "Invalid label")
        pred["label"] = pred.label.astype(int)
    require(
        set(pred.experiment_id) == {m["id"] for m in plan["models"]},
        "Missing or unexpected experiment_id",
    )
    for model in plan["models"]:
        rows = pred.loc[pred.experiment_id == model["id"]]
        require(
            len(rows) == len(expected)
            and rows.merge(expected, on=[*KEY, "split"], how="inner").shape[0] == len(expected),
            f"{model['id']}: missing or unexpected tier/package/snapshot",
        )
        if model["kind"] == "probability":
            require(rows.score.between(0, 1).all(), "Invalid probability")
    return (
        plan,
        pred,
        {p.as_posix(): digest(b) for p, b in zip(files, [metadata, csv, build], strict=True)},
    )


def attach(plan: dict, pred: pd.DataFrame | None, inputs: dict) -> pd.DataFrame:
    """Only final execution reaches the authoritative targets."""
    frames = []
    for tier in "AB":
        frame = load_panel(tier=tier)
        frame["snapshot"] = frame.snapshot.dt.strftime("%Y-%m-%d")
        mask = frame.snapshot.between(*plan["test"])
        if "stress" in plan:
            mask |= frame.snapshot.between(*plan["stress"])
        if tier == "A" and pred is None:
            from .handoff import check_development

            development = frame[frame.snapshot <= plan["train_last"]]
            check_development(development, plan, inputs)
        frames.append(frame.loc[mask])
    panel = pd.concat(frames)
    require(
        digest((PANEL / "build_manifest.json").read_bytes()) == plan["panel_sha256"],
        "Panel changed during preflight",
    )
    if pred is None:
        from .handoff import infer

        pred = infer(panel, plan, inputs)
        require(np.isfinite(pred.score).all(), "Non-finite model score")
        for m in plan["models"]:
            if m["kind"] == "probability":
                require(
                    pred.loc[pred.experiment_id == m["id"], "score"].between(0, 1).all(),
                    "Invalid probability",
                )
        pred["split"] = np.where(pred.snapshot.between(*plan["test"]), "test", "stress")
    result = pred.merge(panel, on=KEY, validate="many_to_one", suffixes=("_provided", ""))
    require(len(result) == len(pred), "Panel coverage changed")
    if "label_provided" in result:
        require(result.label_provided.eq(result.label).all(), "Label mismatch")
    return result.sort_values(KEY).reset_index(drop=True)
