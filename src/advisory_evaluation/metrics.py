"""Ranking, fixed-decision and calibration summaries for one experiment at a time."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

PRIMARY = ["ap", "lift", "roc_auc", "precision10", "recall10", "brier"]


def ratio(a: int, b: int) -> float:
    return a / b if b else np.nan


def ranking(rows: pd.DataFrame) -> pd.DataFrame:
    """Sort once. Duplicate bootstrap copies of a package have identical outcomes."""
    return rows.sort_values(["snapshot", "score", "package"], ascending=[True, False, True])


def quarterly(ordered: pd.DataFrame, probability: bool, k: int = 10) -> list[dict]:
    records = []
    for day, block in ordered.groupby("snapshot"):
        positives = int(block.label.sum())
        top = block.head(k)
        hits = int(top.label.sum())
        records.append(
            dict(
                snapshot=day,
                rows=len(block),
                positives=positives,
                prevalence=positives / len(block),
                k=k,
                hits=hits,
                precision=hits / len(top),
                recall=ratio(hits, positives),
                predicted=block.score.mean() if probability else np.nan,
            )
        )
    return records


def decisions(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tn, fp, fn, tp = map(int, np.bincount(2 * y + predicted, minlength=4))
    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return dict(
        threshold=threshold,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        precision=ratio(tp, tp + fp),
        recall=recall,
        specificity=specificity,
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        balanced_accuracy=(recall + specificity) / 2,
    )


def summary(rows: pd.DataFrame, model: dict) -> dict:
    if rows.empty:
        return dict(rows=0, packages=0, snapshots=0, valid_precision=0, valid_recall=0)
    prob = model["kind"] == "probability"
    y, scores = rows.label.to_numpy(int), rows.score.to_numpy(float)
    rates = pd.DataFrame(quarterly(ranking(rows), prob))
    ap = float(average_precision_score(y, scores)) if y.sum() else np.nan
    return dict(
        rows=len(rows),
        packages=rows.package.nunique(),
        snapshots=len(rates),
        positives=int(y.sum()),
        prevalence=y.mean(),
        ap=ap,
        lift=ratio(ap, y.mean()),
        roc_auc=roc_auc_score(y, scores) if 0 < y.sum() < len(y) else np.nan,
        precision10=rates.precision.mean(),
        recall10=rates.recall.mean(),
        valid_precision=rates.precision.count(),
        valid_recall=rates.recall.count(),
        predicted=scores.mean() if prob else np.nan,
        brier=brier_score_loss(y, scores) if prob else np.nan,
        **decisions(y, scores, model["threshold"]),
    )


def stress(rows: pd.DataFrame, model: dict) -> list[dict]:
    backfill = rows.label.eq(1) & rows.new_groups_backfilled.eq(rows.new_groups_in_window)
    prior = rows.has_prior_advisory.eq(1)
    subsets = {"exclude backfill": ~backfill, "no history": ~prior, "prior history": prior}
    for year in sorted({s[:4] for s in rows.snapshot}):
        subsets[year] = rows.snapshot.str.startswith(year)
    return [
        dict(subset=name, excluded_backfill=int(backfill.sum()), **summary(rows[mask], model))
        for name, mask in subsets.items()
    ]


def reliability(rows: pd.DataFrame) -> list[dict]:
    bins = np.minimum((rows.score * 10).astype(int), 9)
    return [
        dict(
            bin=int(i), count=len(block), predicted=block.score.mean(), observed=block.label.mean()
        )
        for i, block in rows.groupby(bins)
    ]
