"""Synthetic probabilities and ordinal scores, independent of any real panel."""

from itertools import product

import numpy as np
import pandas as pd


def fixture() -> tuple[dict, pd.DataFrame]:
    plan = dict(selected="full", test=["2023-01-01", "2023-10-01"], models=[])
    for name, group in [("prior", "history"), ("full", "combined"), ("count", "history")]:
        plan["models"].append(
            dict(
                id=name,
                model_name="Frequency" if name == "count" else "Example",
                feature_group=group,
                kind="score" if name == "count" else "probability",
                threshold=2 if name == "count" else 0.35,
                policy="predefined",
            )
        )
    rng = np.random.default_rng(7)
    records = []
    for tier, month, i in product("AB", (1, 4, 7, 10), range(14)):
        label = int(rng.random() < (0.22 if tier == "A" else 0.46))
        for model in plan["models"]:
            score = rng.random() * 0.72 + label * (0.22 if model["id"] == "full" else 0.09)
            records.append(
                dict(
                    package=f"sample-{i:02}",
                    snapshot=f"2023-{month:02}-01",
                    tier=tier,
                    label=label,
                    experiment_id=model["id"],
                    score=int(score * 5) if model["kind"] == "score" else score,
                    new_groups_in_window=label,
                    new_groups_backfilled=label * (i % 4 == 0),
                    has_prior_advisory=i % 2,
                )
            )
    return plan, pd.DataFrame(records)
