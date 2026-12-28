"""Whole-package draws shared by all experiments within one tier."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import PRIMARY, ranking


def draw_rows(clusters: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])


def replicate(y: np.ndarray, score: np.ndarray, day: np.ndarray, probability: bool) -> list:
    # Arrays arrive in quarter, descending score, then package order.
    starts = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(y)])
    positives = np.add.reduceat(y, starts)
    sizes = np.minimum(lengths, 10)
    cumulative = np.r_[0, y.cumsum()]
    hits = cumulative[starts + sizes] - cumulative[starts]
    valid = positives > 0
    rate = y.mean()
    ap = average_precision_score(y, score) if rate else np.nan
    auc = roc_auc_score(y, score) if 0 < rate < 1 else np.nan
    return [
        ap,
        ap / rate if rate else np.nan,
        auc,
        (hits / sizes).mean(),
        (hits[valid] / positives[valid]).mean() if valid.any() else np.nan,
        np.mean((score - y) ** 2) if probability else np.nan,
    ]


def bootstrap(frames: dict, models: list, repetitions: int, seed: int) -> dict:
    """Frames share the same positional index after alignment by panel keys."""
    rng = np.random.default_rng(seed)
    base = frames[models[0]["id"]]
    clusters = list(base.groupby("package", sort=True).indices.values())
    days = pd.factorize(base.snapshot)[0]
    arrays = {}
    for model in models:
        frame = frames[model["id"]]
        order = ranking(frame).index.to_numpy()
        arrays[model["id"]] = (
            frame.score.to_numpy(float),
            np.argsort(order),
            model["kind"] == "probability",
        )
    y = base.label.to_numpy(int)
    results = {name: np.empty((repetitions, len(PRIMARY))) for name in arrays}
    for i in range(repetitions):
        draw = draw_rows(clusters, rng)
        for name, (scores, ranks, prob) in arrays.items():
            idx = draw[np.argsort(ranks[draw])]
            results[name][i] = replicate(y[idx], scores[idx], days[idx], prob)
    return results


def intervals(samples: np.ndarray, point: dict) -> list[dict]:
    records = []
    for metric, values in zip(PRIMARY, samples.T, strict=True):
        valid = values[np.isfinite(values)]
        low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) >= 2 else (np.nan, np.nan)
        records.append(
            dict(
                metric=metric,
                estimate=point[metric],
                lower=low,
                upper=high,
                successful=len(valid),
                failed=len(values) - len(valid),
            )
        )
    return records
