"""Non-interactive figures built entirely from saved tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def figures(tables: dict, directory: Path, banner: str) -> None:
    directory.mkdir(exist_ok=True)
    palette = [
        "#67778a",
        "#7570b3",
        "#0c6d67",
        "#a85220",
        "#b79523",
        "#0072b2",
        "#70a8d3",
        "#12395c",
        "#c23b58",
        "#bf76ad",
        "#72265b",
    ]
    for tier, metrics in tables["metrics"].groupby("tier"):
        heading = f"{banner} | Tier {tier}" + (" (selection-biased)" if tier == "B" else "")
        names = metrics.experiment.tolist()
        height = 3.8 + 0.28 * len(names)
        colors = {name: palette[i % len(palette)] for i, name in enumerate(names)}

        def save(fig, name, tier=tier, heading=heading):
            fig.suptitle(heading, weight="bold")
            fig.savefig(directory / f"{tier}_{name}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

        def subset(key, tier=tier):
            table = tables.get(key, pd.DataFrame(columns=["tier", "experiment"]))
            return table.loc[table.tier == tier]

        fig, axes = plt.subplots(1, 2, figsize=(12, height), layout="constrained")
        for ax, curve, x, y in zip(
            axes,
            ["PR", "ROC"],
            ["Recall", "False positive rate"],
            ["Precision", "True positive rate"],
            strict=True,
        ):
            frame = subset("curves")
            if not frame.empty:
                for name, block in frame[frame.curve == curve].groupby("experiment"):
                    if curve == "PR":
                        ax.step(block.x, block.y, where="post", label=name, color=colors[name])
                    else:
                        ax.plot(block.x, block.y, label=name, color=colors[name])
            if curve == "PR":
                ax.axhline(metrics.prevalence.iloc[0], ls=":", color="grey")
            else:
                ax.plot([0, 1], [0, 1], ":", color="grey")
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=x, ylabel=y, title=curve + " curve")
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0 - 0.17), ncol=2, fontsize=8)
            else:
                ax.text(0.5, 0.35, "Undefined", ha="center")
        save(fig, "curves")

        ci = subset("intervals")
        fig, axes = plt.subplots(2, 2, figsize=(13, height * 1.7), layout="constrained")
        for ax, metric, title in zip(
            axes.flat,
            ["ap", "roc_auc", "precision10", "recall10"],
            ["Average precision", "ROC AUC", "Precision@10", "Recall@10"],
            strict=True,
        ):
            block = ci[ci.metric == metric]
            pos = np.arange(len(block))
            ax.hlines(pos, block.lower, block.upper, color="#6ea8ba", lw=3)
            ax.scatter(block.estimate, pos, color="#153957")
            ax.set(
                yticks=pos,
                yticklabels=block.experiment,
                xlim=(-0.02, 1.02),
                xlabel=title + " (95% package interval)",
            )
            ax.grid(axis="x", alpha=0.2)
        save(fig, "comparison")

        q = subset("quarterly")
        q = q[q.k == 10]
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
        for name, block in q.groupby("experiment"):
            dates = pd.to_datetime(block.snapshot)
            axes[0].plot(dates, block.precision, "o-", label=name, color=colors[name])
            if block.predicted.notna().any():
                axes[1].plot(dates, block.predicted, ".-", label=name, color=colors[name])
        axes[1].plot(dates, block.prevalence, "k--o", label="Observed")
        for ax, title in zip(axes, ["Precision@10", "Observed and forecast rates"], strict=True):
            ax.set(ylabel=title, xlabel="Quarter start", ylim=(-0.03, 1.03))
            ax.set_xticks(dates, [f"{s.year} Q{s.quarter}" for s in dates])
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
        save(fig, "quarters")

        cal = subset("calibration")
        if len(cal):
            fig, axes = plt.subplots(1, 3, figsize=(15, height), layout="constrained")
            axes[0].plot([0, 1], [0, 1], "k:")
            for name, block in cal.groupby("experiment"):
                axes[0].plot(block.predicted, block.observed, "o-", label=name, color=colors[name])
                axes[1].stairs(
                    block.set_index("bin")["count"].reindex(range(10), fill_value=0),
                    np.linspace(0, 1, 11),
                    label=name,
                    color=colors[name],
                )
            axes[0].set(
                xlabel="Mean probability", ylabel="Observed fraction", xlim=(0, 1), ylim=(0, 1)
            )
            axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8)
            axes[1].set(xlabel="Predicted probability", ylabel="Package-quarters")
            axes[0].set_title("Probability calibration")
            axes[1].set_title("Forecast distribution")
            axes[2].set_title("Brier loss")
            axes[1].set(xlabel="Probability", ylabel="Count")
            valid = metrics.dropna(subset=["brier"])
            axes[2].barh(valid.experiment, valid.brier, color="#247c81")
            axes[2].set(xlabel="Brier loss (lower is better)")
            axes[2].margins(x=0.2)
            axes[2].bar_label(axes[2].containers[0], fmt="%.3f", padding=3)
            save(fig, "calibration")

        fig, axes = plt.subplots(
            (len(names) + 2) // 3,
            3,
            figsize=(13, 3.6 * ((len(names) + 2) // 3)),
            layout="constrained",
            squeeze=False,
        )
        for ax in axes.flat:
            ax.set_visible(False)
        for ax, row in zip(axes.flat, metrics.itertuples(), strict=False):
            ax.set_visible(True)
            counts = np.array([[row.tn, row.fp], [row.fn, row.tp]])
            ax.imshow(counts, cmap="Blues", vmin=0, vmax=max(1, counts.max()))
            for (i, j), count in np.ndenumerate(counts):
                ax.text(
                    j,
                    i,
                    str(count),
                    ha="center",
                    va="center",
                    color="white" if count > counts.max() / 2 else "black",
                )
            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xlabel="Predicted",
                ylabel="Observed",
                title=f"{row.experiment} at {row.threshold:g}",
            )
        save(fig, "decisions")

        fig, axes = plt.subplots(1, 2, figsize=(13, height), layout="constrained")
        stress = subset("stress")
        matrix = stress.pivot(index="experiment", columns="subset", values="ap")
        matrix = matrix.reindex(columns=["no history", "prior history", "exclude backfill"])
        matrix.insert(0, "All", metrics.set_index("experiment").ap)
        matrix.plot.barh(ax=axes[0], color=["#163c55", "#458895", "#df9242", "#926584"])
        axes[0].set(xlim=(0, 1), xlabel="Average precision")
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
        diff = subset("ablation")
        if len(diff):
            delta = diff[diff.metric == "ap"]
            ys = np.arange(len(delta))
            axes[1].hlines(ys, delta.lower, delta.upper, color="#247c81", lw=3)
            axes[1].set_ylim(-0.75, max(len(delta) - 0.25, 0.75))
            axes[1].set_title("Does release activity improve average precision?")
            for i, pair in enumerate(delta.itertuples()):
                axes[1].text(
                    0.5,
                    i + 0.12,
                    f"{pair.estimate:+.3f} [{pair.lower:+.3f}, {pair.upper:+.3f}]",
                    transform=axes[1].get_yaxis_transform(),
                    ha="center",
                )
            axes[1].scatter(delta.estimate, ys)
            axes[1].axvline(0, color="grey", ls=":")
            axes[1].set(
                yticks=ys,
                yticklabels=delta.experiment,
                xlabel="Combined minus history AP (paired 95% interval)",
            )
        else:
            axes[1].set_axis_off()
            axes[1].text(0.5, 0.5, "No paired ablation supplied", ha="center")
        save(fig, "stress")
