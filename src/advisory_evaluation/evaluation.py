"""Compute each result once and preserve curve coordinates for offline reporting."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .bootstrap import bootstrap, intervals
from .contract import KEY, require
from .metrics import PRIMARY, quarterly, ranking, reliability, stress, summary


def curves(rows: pd.DataFrame) -> list[dict]:
    y = rows.label
    points = []
    if y.sum():
        precision, recall, _ = precision_recall_curve(y, rows.score)
        points.extend(dict(curve="PR", x=x, y=p) for x, p in zip(recall, precision, strict=True))
    if y.nunique() == 2:
        fpr, tpr, _ = roc_curve(y, rows.score)
        points.extend(dict(curve="ROC", x=x, y=t) for x, t in zip(fpr, tpr, strict=True))
    return points


def evaluate(data: pd.DataFrame, models: list, repetitions: int, seed: int) -> dict:
    tables = defaultdict(list)
    for tier, part in data.groupby("tier"):
        frames, points, history = {}, {}, {}
        for model in models:
            name = model["id"]
            rows = part[part.experiment_id == name].sort_values(KEY).reset_index(drop=True)
            if frames:
                require(
                    rows[KEY + ["label"]].equals(next(iter(frames.values()))[KEY + ["label"]]),
                    "Unpaired experiments",
                )
            frames[name] = rows
            if model["feature_group"] == "history":
                history[model["model_name"]] = name
            points[name] = summary(rows, model)
            identity = dict(tier=tier, experiment=name)
            tables["metrics"].append(dict(**identity, **points[name]))
            for table, records in [
                (
                    "quarterly",
                    [
                        r
                        for k in (5, 10, 20)
                        for r in quarterly(ranking(rows), model["kind"] == "probability", k)
                    ],
                ),
                ("stress", stress(rows, model)),
                ("curves", curves(rows)),
            ]:
                tables[table].extend(dict(**identity, **r) for r in records)
            if model["kind"] == "probability":
                tables["calibration"].extend(dict(**identity, **r) for r in reliability(rows))
        draws = bootstrap(frames, models, repetitions, seed + int(tier == "B"))
        for model in models:
            name = model["id"]
            for record in intervals(draws[name], points[name]):
                tables["intervals"].append(dict(tier=tier, experiment=name, **record))
            base = history.get(model["model_name"])
            if base and model["feature_group"] == "combined":
                delta = {m: points[name][m] - points[base][m] for m in PRIMARY}
                for record in intervals(draws[name] - draws[base], delta):
                    tables["ablation"].append(
                        dict(tier=tier, experiment=name, baseline=base, **record)
                    )
    # JSON null / blank CSV cells represent undefined metrics.
    return {
        key: pd.DataFrame(values).replace([np.inf, -np.inf], np.nan)
        for key, values in tables.items()
        if values
    }
