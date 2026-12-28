"""Run from the repository root. Only --final can open official outcome columns."""

import argparse
import json
import sys
import tomllib
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from advisory_panel.output import OutputError

from . import contract
from .contract import digest, require
from .evaluation import evaluate
from .plots import figures
from .report import markdown, replace_block, update

OUT = Path("outputs/evaluation/member_d")
README = Path("README.md")
CONFIG = Path("config/evaluation.toml")


@contextmanager
def lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError:
        raise ValueError(
            f"Busy: {path}. Check for an active process before clearing stale lock."
        ) from None
    try:
        yield
    finally:
        path.rmdir()


def versions() -> dict:
    return {
        "python": sys.version.split()[0],
        **{
            p: version(p)
            for p in (
                "pandas",
                "numpy",
                "matplotlib",
                "scikit-learn",
                "advisory-panel",
                "joblib",
                "scipy",
                "threadpoolctl",
            )
        },
    }


def render(saved: Path, metadata: dict, regenerate: bool) -> str:
    tables = {}
    for name, expected in metadata["tables"].items():
        require(name.isidentifier(), "Invalid table name")
        path = saved / "tables" / f"{name}.csv"
        require(
            digest(path.read_bytes().replace(b"\r\n", b"\n")) == expected,
            f"Damaged saved {name}. Restore archived files.",
        )
        tables[name] = pd.read_csv(
            path,
            dtype={"experiment": str, "baseline": str, "subset": str},
            keep_default_na=False,
            na_values=[""],
        )
    banner = "SYNTHETIC DEMO" if metadata["demo"] else "Evaluation"
    if "benchmark" in metadata["plan"]:
        banner = "Member C benchmark follow-up"
    if regenerate:
        with TemporaryDirectory(dir=saved) as tmp:
            figures(tables, Path(tmp), banner)
            dest = saved / "figures"
            dest.mkdir(exist_ok=True)
            for png in Path(tmp).glob("*.png"):
                png.replace(dest / png.name)
    report = markdown(tables, metadata["plan"])
    print(banner, " | Experiments:", len(metadata["plan"]["models"]))
    print(
        tables["metrics"][
            ["tier", "experiment", "ap", "lift", "roc_auc", "precision10", "recall10"]
        ].to_string(index=False, float_format="%.4f")
    )
    ci = tables["intervals"]
    print(
        "Package draws:",
        metadata["repetitions"],
        " | Undefined draws per metric:",
        int(ci.failed.max()),
        "maximum (including unavailable metrics)",
    )
    if "ablation" not in tables:
        print("No paired combined/history comparison.")
    if "calibration" not in tables or tables["metrics"].brier.isna().any():
        print("Calibration unavailable for ordinal scores.")
    print("Results:", OUT if not metadata["demo"] else Path("outputs/evaluation_demo"))
    return report


def reuse(regenerate: bool, check_only: bool = False) -> None:
    marker = OUT / "manifest.json"
    require(marker.is_file(), "No complete official archive. Supply frozen inputs and run --final.")
    metadata = json.loads(marker.read_bytes())
    require(metadata["complete"] is True and metadata["demo"] is False, "Invalid official archive")
    print("Reusing completed run. No model or panel access.")
    block = render(OUT, metadata, regenerate)
    if check_only:
        original = README.read_text(encoding="utf-8")
        require(replace_block(original, block) == original, "README is stale. Run --report")
        print("Archive and README verified. No rescoring required.")
        return
    update(README, block)
    print("README results current.")


def run(mode: str) -> None:
    if mode == "report" or (mode == "final" and OUT.exists()):
        reuse(mode == "report")
        return
    synthetic = mode == "demo"
    if mode == "check" and OUT.exists():
        reuse(False, check_only=True)
        return
    if not synthetic and not OUT.exists() and README.is_file():
        original = README.read_bytes().decode("utf-8")
        require(
            "member_d/manifest.json" not in original,
            "Published results detected. Restore outputs/evaluation/member_d before continuing.",
        )
    if synthetic:
        from .demo import fixture

        plan, rows = fixture()
        inputs = {"fixture": digest(rows.to_csv(index=False, lineterminator="\n").encode())}
    else:
        plan, predictions, inputs = contract.discover()
        print(
            "Frozen inputs validated.",
            "Local pipelines" if predictions is None else "Prediction keys verified",
        )
    config_data = CONFIG.read_bytes()
    settings = tomllib.loads(config_data.decode())
    inputs[CONFIG.as_posix()] = digest(config_data)
    if not synthetic:
        model_config = Path("config/model.toml")
        inputs[model_config.as_posix()] = digest(model_config.read_bytes())
    count = settings["demo_repetitions" if synthetic else "repetitions"]
    seed = settings["seed"]
    require(
        type(count) is int and count >= 2 and type(seed) is int and seed >= 0,
        "Expected positive bootstrap count >=2 and non-negative integer seed",
    )
    software = versions()
    if not synthetic:
        replace_block(README.read_bytes().decode("utf-8"), "")
        if mode == "check":
            print("Ready for --final. Outcome agreement checked only on final execution.")
            return
        rows = contract.attach(plan, predictions, inputs)
        print("Labels verified. Evaluating tiers separately with", count, "package draws each.")
    destination = Path("outputs/evaluation_demo") if synthetic else OUT
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        directory = stage / "tables"
        directory.mkdir()
        primary = rows if synthetic else rows[rows.split == "test"]
        tables = evaluate(primary, plan["models"], count, seed)
        if "stress" in plan:
            from .metrics import summary

            specs = {model["id"]: model for model in plan["models"]}
            late = rows[rows.split == "stress"]
            tables["later"] = pd.DataFrame(
                [
                    dict(tier=t, experiment=name, **summary(frame, specs[name]))
                    for (t, name), frame in late.groupby(["tier", "experiment_id"])
                ]
            )
        hashes = {}
        for name, frame in tables.items():
            path = directory / f"{name}.csv"
            frame.to_csv(path, index=False, lineterminator="\n")
            hashes[name] = digest(path.read_bytes())
        metadata = dict(
            source={
                path.name: digest(path.read_bytes().replace(b"\r\n", b"\n"))
                for path in sorted(Path(__file__).parent.glob("*.py"))
            },
            complete=True,
            demo=synthetic,
            inputs=inputs,
            plan=plan,
            config=settings,
            versions=software,
            seed=seed,
            repetitions=count,
            tables=hashes,
            created=datetime.now(UTC).isoformat(),
        )
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (stage / "metrics.json").write_text(
            tables["metrics"].to_json(orient="records", indent=2, double_precision=15),
            encoding="utf-8",
        )
        content = render(stage, metadata, True)
        if synthetic and destination.exists():
            previous = json.loads((destination / "manifest.json").read_bytes())
            require(previous["demo"] is True, "Unrecognised demo directory")
            # Replace only files produced by this demo. Preserve unrelated local files.
            for path in stage.rglob("*"):
                target = destination / path.relative_to(stage)
                if path.is_dir():
                    target.mkdir(exist_ok=True)
                else:
                    path.replace(target)
        else:
            stage.rename(destination)
    if not synthetic:
        update(README, content)
        print("Official evaluation saved. README results updated.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("demo", "check", "final", "report"):
        group.add_argument("--" + mode, action="store_const", const=mode, dest="mode")
    mode = parser.parse_args(argv).mode
    try:
        if mode == "check":
            run(mode)
        else:
            with lock(OUT.parent / (".demo.lock" if mode == "demo" else ".evaluation.lock")):
                run(mode)
    except (
        Warning,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        OutputError,
        RuntimeError,
        AttributeError,
        OverflowError,
    ) as error:
        print(
            f"Evaluation stopped: {str(error).rstrip('.')}. See the Member D handoff in README.md. "
            "If results were saved, use --report.",
            file=sys.stderr,
        )
        return 1
    return 0
