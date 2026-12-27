"""Evaluation metrics for an imbalanced, ranking-style problem.

Accuracy alone is misleading here (a model that always says "no advisory" is ~80%+
accurate), so we report:
* PR-AUC (average precision) - primary; compared with the base rate (its chance level)
* ROC-AUC, Brier score (calibration of probabilities)
* precision@k / recall@k per quarter - "if the team reviews the top k packages"
* at the chosen threshold: precision, recall, F1, balanced accuracy, confusion matrix
* 95% CIs from a bootstrap that resamples whole PACKAGES (rows of one package are
  correlated, so resampling rows would give falsely narrow intervals)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def at_k(scores: np.ndarray, y: np.ndarray, times, packages, k: int) -> dict:
    """Mean precision@k and recall@k over snapshot quarters (ties broken by package name)."""
    df = pd.DataFrame({"s": scores, "y": y, "t": np.asarray(times), "p": np.asarray(packages)})
    precisions, recalls = [], []
    for _, g in df.groupby("t", sort=True):
        top = g.sort_values(["s", "p"], ascending=[False, True]).head(k)
        precisions.append(top["y"].sum() / len(top))
        if g["y"].sum() > 0:
            recalls.append(top["y"].sum() / g["y"].sum())
    return {f"precision_at_{k}": float(np.mean(precisions)),
            f"recall_at_{k}": float(np.mean(recalls)) if recalls else float("nan")}


def ranking_metrics(y: np.ndarray, scores: np.ndarray, times, packages, k: int,
                    probabilistic: bool) -> dict:
    base = float(np.mean(y))
    out = {"n": int(len(y)), "positives": int(y.sum()), "base_rate": base}
    if 0 < y.sum() < len(y):
        out["pr_auc"] = float(average_precision_score(y, scores))
        out["pr_auc_lift"] = out["pr_auc"] / base
        out["roc_auc"] = float(roc_auc_score(y, scores))
    if probabilistic:
        out["brier"] = float(brier_score_loss(y, scores))
    out.update(at_k(scores, y, times, packages, k))
    return out


def threshold_metrics(y: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float((pred == y).mean()),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def package_bootstrap_ci(y: np.ndarray, scores: np.ndarray, packages, n_boot: int,
                         random_state: int) -> dict:
    """95% percentile CIs for PR-AUC and ROC-AUC, resampling packages with replacement."""
    rng = np.random.default_rng(random_state)
    packages = np.asarray(packages)
    uniq = np.unique(packages)
    rows_of = {p: np.flatnonzero(packages == p) for p in uniq}
    pr, roc = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[p] for p in rng.choice(uniq, size=len(uniq), replace=True)])
        yb = y[idx]
        if 0 < yb.sum() < len(yb):
            pr.append(average_precision_score(yb, scores[idx]))
            roc.append(roc_auc_score(yb, scores[idx]))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"pr_auc_ci95": q(pr), "roc_auc_ci95": q(roc), "n_boot_valid": len(pr)}
