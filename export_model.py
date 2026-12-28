"""Write the fitted pipeline's parameters to app/model.json so the dashboard can apply it.

Run after `python -m advisory_model run`, which saves outputs/models/model.joblib.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def export() -> dict:
    pipeline = joblib.load(ROOT / "outputs" / "models" / "model.joblib")
    numeric = pipeline.named_steps["prep"].named_transformers_["num"]
    imputer, scaler = numeric.named_steps["impute"], numeric.named_steps["scale"]
    model = pipeline.named_steps["model"]
    names = list(pipeline.named_steps["prep"].transformers_[0][2])
    columns = pd.read_csv(ROOT / "outputs" / "panel" / "columns.csv").set_index("name")
    metrics = json.loads((ROOT / "outputs" / "evaluation" / "metrics.json").read_text("utf-8"))
    return {
        "features": [
            {
                "name": n,
                "group": columns.loc[n, "group"],
                "help": columns.loc[n, "description"],
                "nullable": bool(columns.loc[n, "nullable"]),
                "median": float(imputer.statistics_[i]),
            }
            for i, n in enumerate(names)
        ],
        "indicators": [int(i) for i in imputer.indicator_.features_],
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in model.coef_[0]],
        "intercept": float(model.intercept_[0]),
        "threshold": metrics["best_model"]["threshold_from_oof_f1"],
        "cvAp": metrics["best_model"]["cv_pr_auc"],
        "params": metrics["best_model"]["params"],
    }


if __name__ == "__main__":
    path = ROOT / "app" / "model.json"
    path.write_text(json.dumps(export(), indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {path}")
