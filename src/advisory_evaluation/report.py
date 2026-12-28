"""Generate the marked README block from saved estimates and paired intervals."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .contract import require

START = "<!-- member-d:start -->"
STOP = "<!-- member-d:end -->"


def replace_block(original: str, content: str) -> str:
    require(
        original.count(START) == original.count(STOP) == 1
        and original.index(START) < original.index(STOP),
        "Restore Member D README markers",
    )
    before = original.split(START)[0]
    after = original.split(STOP)[1]
    return before + START + "\n" + content.strip() + "\n" + STOP + after


def update(path: Path, content: str) -> None:
    original = path.read_bytes()
    newline = "\r\n" if b"\r\n" in original else "\n"
    result = replace_block(original.decode("utf-8"), content.replace("\n", newline))
    if newline == "\r\n":
        result = result.replace(START + "\n", START + newline).replace("\n" + STOP, newline + STOP)
    if result.encode() == original:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(result.encode())
    try:
        require(original == path.read_bytes(), "README changed while generating results")
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def number(value: float) -> str:
    return "NA" if pd.isna(value) else f"{value:.4f}"


def interval(row) -> str:
    return f"{number(row.estimate)} [{number(row.lower)}, {number(row.upper)}]"


def markdown(tables: dict, plan: dict) -> str:
    first, last = plan["test"]
    lines = [
        f"### Advisory disclosures from {first} through {last}",
        "",
        f"The validation-selected model is **{plan['selected']}**. "
        "AP intervals use the 95% package bootstrap. "
        "NA indicates an undefined or unavailable value.",
    ]
    models = {m["id"]: m for m in plan["models"]}
    if "panel_sha256" in plan:
        lines.append(
            "\nThe team has previously reported this period. Treat this as follow-up analysis."
        )
    for tier, block in tables["metrics"].groupby("tier"):
        title = "A · primary" if tier == "A" else "B · selected for high advisory counts"
        row = block.iloc[0]
        lines.extend(
            [
                "",
                f"#### Tier {title}",
                "",
                f"{row.packages} packages, {row.rows} rows, {row.snapshots} quarters, "
                f"{row.positives} positives ({row.prevalence:.2%}).",
                "",
                "| Experiment | AP [95% CI] | Lift | ROC AUC | P@10 | R@10 | Brier | F1 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        ci = tables["intervals"]
        for item in block.itertuples():
            name = item.experiment
            meta = models[name]
            ap = ci[(ci.tier == tier) & (ci.experiment == name) & (ci.metric == "ap")].iloc[0]
            values = [item.lift, item.roc_auc, item.precision10, item.recall10, item.brier, item.f1]
            lines.append(
                f"| {name} ("
                f"≥ {meta['threshold']:.4g}) | {interval(ap)} | "
                + " | ".join(map(number, values))
                + " |"
            )
        chosen = block[block.experiment == plan["selected"]].iloc[0]
        stress = tables["stress"]
        alt = stress[
            (stress.tier == tier)
            & (stress.experiment == plan["selected"])
            & (stress.subset == "exclude backfill")
        ].iloc[0]
        lines.extend(
            [
                "",
                f"The top ten captured {chosen.recall10:.1%} of positive packages on average "
                f"over {chosen.valid_recall} eligible quarters. At the validation cutoff, "
                f"the model flagged {chosen.tp} positives and {chosen.fp} negatives, "
                f"missing {chosen.fn} positives. "
                f"Excluding {alt.excluded_backfill} backfill-only positives gives AP "
                f"{number(alt.get('ap'))}.",
            ]
        )
        if "later" in tables:
            later = tables["later"]
            shifted = later[(later.tier == tier) & (later.experiment == plan["selected"])].iloc[0]
            lines.append(
                f"\nLater period {plan['stress'][0]} to {plan['stress'][1]} "
                f"has prevalence {number(shifted.prevalence)} and AP {number(shifted.ap)}."
            )
        if pd.notna(chosen.brier):
            lines.append(
                f"\nMean forecast probability was {chosen.predicted:.1%} against "
                f"{chosen.prevalence:.1%} observed. Brier loss was {number(chosen.brier)}."
            )
        paired = tables.get("ablation")
        if paired is not None:
            for pair in paired[(paired.tier == tier) & (paired.metric == "ap")].itertuples():
                conclusion = "Added predictive value is uncertain."
                if pair.successful >= 0.95 * (pair.successful + pair.failed):
                    if pair.lower > 0:
                        conclusion = "The interval supports an AP gain on this cohort."
                    elif pair.upper < 0:
                        conclusion = "The interval supports an AP decrease on this cohort."
                lines.append(
                    f"\n{pair.experiment} minus {pair.baseline}, ΔAP {interval(pair)}. "
                    + conclusion
                )
        else:
            lines.append("\nNo matched history and combined pair. Incremental signal unresolved.")
        groups = {item["feature_group"] for item in plan["models"]}
        if "release" not in groups:
            lines.append("\nRelease-only scores were unavailable.")
        links = ["curves", "comparison", "quarters", "decisions", "stress"]
        if block.brier.notna().any():
            links.append("calibration")
        else:
            lines.append("\nOnly ranking scores available. Calibration unavailable.")
        lines.append(
            "\n"
            + " · ".join(
                f"[{s}](outputs/evaluation/member_d/figures/{tier}_{s}.png)" for s in links
            )
        )
    selected = tables["metrics"].set_index(["tier", "experiment"])
    a, b = [selected.loc[(tier, plan["selected"])] for tier in "AB"]
    lines.append(
        f"\nFor the selected model, Tier B minus Tier A gives a prevalence difference of "
        f"{number(b.prevalence - a.prevalence)} and an AP difference of {number(b.ap - a.ap)}. "
        "Tier B is selection-biased. These descriptive differences cannot "
        "establish generalisation to PyPI."
    )
    lines.append(
        "\n[Intervals and valid draws](outputs/evaluation/member_d/tables/intervals.csv) · "
        "[Threshold counts](outputs/evaluation/member_d/tables/metrics.csv) · "
        "[Frozen inputs](outputs/evaluation/member_d/manifest.json)"
    )
    return "\n".join(lines)
