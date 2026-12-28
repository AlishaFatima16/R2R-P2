"""Build app/dashboard.html from the committed results: `python app/build_dashboard.py`.

Read-only: it never trains or scores. The page is self-contained and works offline.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
APP = ROOT / "app"

NAMES = {
    "prior": "Constant (base rate)",
    "ever": "Any past advisory",
    "total": "Lifetime advisory count",
    "persistence": "Advisory in last 182 days",
    "recent": "Advisories in last 365 days",
    "lr_hist": "Logistic: history only",
    "lr_rel": "Logistic: releases only",
    "lr_all": "Logistic: history + releases",
    "hgb_hist": "Boosting: history only",
    "hgb_rel": "Boosting: releases only",
    "hgb_all": "Boosting: history + releases",
}


def collect(out: Path = OUT) -> dict:
    labelled = pd.read_csv(out / "panel" / "panel_tier_a.csv")
    latest = pd.read_csv(out / "panel" / "unlabelled_tier_a.csv")
    panel = pd.concat([labelled, latest]).sort_values(["package", "snapshot"])
    forecast = pd.read_csv(out / "evaluation" / "forecast_latest.csv")
    now = forecast.snapshot.max()
    forecast = forecast[forecast.snapshot == now].set_index("package")
    snapshots = sorted(panel.snapshot.unique())

    packages = []
    for name, rows in panel.groupby("package"):
        if name not in forecast.index:
            continue
        rows = rows.set_index("snapshot")
        new = rows.adv_groups_total.diff().clip(lower=0).fillna(0)
        last = rows.loc[now]
        packages.append(
            {
                "name": name,
                "rank": int(forecast.loc[name, "rank_in_snapshot"]),
                "score": round(float(forecast.loc[name, "risk_score"]), 3),
                "flag": int(forecast.loc[name, "flagged"]),
                "total": int(last.adv_groups_total),
                "year": int(last.adv_groups_last_365d),
                "releases": int(last.releases_last_365d),
                "age": int(last.package_age_days // 365),
                "new": [int(new[s]) if s in new.index else None for s in snapshots],
            }
        )
    packages.sort(key=lambda p: p["rank"])

    tables = out / "evaluation" / "member_d" / "tables"
    quarterly = pd.read_csv(tables / "quarterly.csv")
    hits = quarterly[
        (quarterly.tier == "A") & (quarterly.experiment == "total") & (quarterly.k == 10)
    ].sort_values("snapshot")
    metrics = pd.read_csv(tables / "metrics.csv")
    intervals = pd.read_csv(tables / "intervals.csv")
    ap = intervals[intervals.metric == "ap"][["tier", "experiment", "lower", "upper"]]
    table = metrics[metrics.tier == "A"].merge(ap, on=["tier", "experiment"])
    test = json.loads((out / "evaluation" / "metrics.json").read_text("utf-8"))["test"]

    return {
        "asOf": now,
        "until": str((pd.Timestamp(now) + pd.DateOffset(months=6)).date()),
        "snapshots": snapshots,
        "packages": packages,
        "test": {
            "p10": test["precision_at_10"],
            "base": test["base_rate"],
            "ap": test["pr_auc"],
            "ci": test["pr_auc_ci95"],
        },
        "quarters": [
            {"date": r.snapshot, "hits": int(r.hits), "chance": round(10 * r.prevalence, 1)}
            for r in hits.itertuples()
        ],
        "methods": [
            {
                "name": NAMES.get(r.experiment, r.experiment),
                "ap": round(r.ap, 3),
                "lo": round(r.lower, 3),
                "hi": round(r.upper, 3),
            }
            for r in table.sort_values("ap", ascending=False).itertuples()
        ],
    }


def render(data: dict) -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (APP / "template.html").read_text("utf-8").replace("__DATA__", payload)


if __name__ == "__main__":
    (APP / "dashboard.html").write_text(render(collect()), encoding="utf-8", newline="\n")
    print(f"Wrote {APP / 'dashboard.html'}")
