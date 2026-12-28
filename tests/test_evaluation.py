"""Small, hand-checkable experiments with no team test outcomes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from advisory_evaluation import cli, contract, demo
from advisory_evaluation.bootstrap import bootstrap, draw_rows, intervals, replicate
from advisory_evaluation.evaluation import evaluate
from advisory_evaluation.metrics import quarterly, ranking, reliability, stress, summary
from advisory_evaluation.report import START, STOP, replace_block

PROB = dict(kind="probability", threshold=0.5)


def block(labels, scores):
    return pd.DataFrame(
        dict(
            label=labels,
            score=scores,
            package=[f"p{i:02}" for i in range(len(labels))],
            snapshot="2024-01-01",
        )
    )


def test_perfect_and_confusion():
    result = summary(block([1, 0, 1, 0], [1, 0, 0.5, 0.1]), PROB)
    assert result["ap"] == result["roc_auc"] == result["balanced_accuracy"] == 1
    assert result["lift"] == 2 and result["brier"] == pytest.approx(0.065)
    assert [result[key] for key in ("tp", "fp", "tn", "fn")] == [2, 0, 2, 0]


def test_inverted_and_constant():
    result = summary(block([1, 0], [0, 1]), PROB)
    assert result["f1"] == result["roc_auc"] == 0
    assert result["ap"] == 0.5
    same = summary(block([0, 1] * 3, [0.5] * 6), PROB)
    assert same["ap"] == same["roc_auc"] == 0.5 and same["lift"] == 1


@pytest.mark.parametrize("label", [0, 1])
def test_one_class(label):
    result = summary(block([label] * 3, [1, 0, 0.2]), PROB)
    assert np.isnan(result["roc_auc"])
    assert result["precision10"] == label
    if label == 0:
        assert all(np.isnan(result[k]) for k in ["ap", "lift", "recall10", "balanced_accuracy"])
        assert result["valid_recall"] == 0
    else:
        assert result["ap"] == result["recall10"] == 1


def test_quarter_ties_small_and_zero():
    rows = block([1] + [0] * 9 + [1], [0.3] * 11).iloc[::-1]
    other = block([0, 0], [1, 1]).assign(snapshot="2024-04-01")
    sample = pd.concat([rows, other], ignore_index=True)
    result = summary(sample, PROB)
    assert result["precision10"] == 0.05 and result["recall10"] == 0.5
    assert result["valid_precision"] == 2 and result["valid_recall"] == 1
    assert quarterly(ranking(rows), True)[0]["hits"] == 1
    a = ranking(sample)
    assert replicate(a.label.to_numpy(), a.score.to_numpy(), a.snapshot.to_numpy(), True)[3:5] == [
        0.05,
        0.5,
    ]


def test_backfill_and_bins():
    rows = block([0, 1, 1], [0, 1, 0.93]).assign(
        new_groups_in_window=[0, 2, 2],
        new_groups_backfilled=[0, 2, 1],
        has_prior_advisory=[0, 1, 1],
    )
    assert reliability(rows)[1]["count"] == 2
    assert reliability(rows)[1]["observed"] == 1
    assert stress(rows, PROB)[0]["rows"] == 2 and rows.label.sum() == 2
    assert np.isnan(summary(rows, dict(PROB, kind="score"))["brier"])


def test_cluster_multiplicity_and_pairing():
    indices = draw_rows([np.array([0, 2]), np.array([1, 3])], np.random.default_rng(0))
    assert indices.tolist() == [1, 3, 1, 3]
    plan, rows = demo.fixture()
    models = plan["models"][:2]
    frame = rows.query("tier=='A' and experiment_id=='full'").reset_index(drop=True)
    frames = {m["id"]: frame for m in models}
    first = bootstrap(frames, models, 7, 18)
    second = bootstrap(frames, models, 7, 18)
    np.testing.assert_equal(first["prior"], second["full"])
    assert np.all(first["prior"] - first["full"] == 0)
    assert intervals(np.full((3, 6), np.nan), summary(frame, PROB))[0]["failed"] == 3


def test_demo_tables_and_pairing():
    plan, rows = demo.fixture()
    result = evaluate(rows, plan["models"], 4, 1)
    assert set(result["metrics"].tier) == {"A", "B"}
    assert len(result["ablation"]) == 12
    for tier, frame in result["metrics"].groupby("tier"):
        ap = frame.set_index("experiment").ap
        delta = result["ablation"]
        actual = delta[(delta.tier == tier) & (delta.metric == "ap")].iloc[0]
        assert actual.estimate == pytest.approx(ap.full - ap.prior)
    assert "count" not in set(result["calibration"].experiment)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.CONFIG.parent.mkdir()
    cli.CONFIG.write_text("seed=1\nrepetitions=4\ndemo_repetitions=3")
    cli.README.write_text(f"intro\n{START}\npending\n{STOP}\nteam\n")
    return tmp_path


@pytest.fixture
def frozen(workspace):
    """Build a tiny synthetic panel through Member B's schema and checksum interface."""
    from advisory_panel.spec import COLUMNS

    contract.PANEL.mkdir(parents=True)
    contract.MODELS.mkdir()
    plan, rows = demo.fixture()
    for model in plan["models"]:
        model["features"] = ["adv_groups_total"]
        if model["feature_group"] == "combined":
            model["features"].append("releases_total")
    outputs = {}
    for tier in "AB":
        sample = rows.query("tier==@tier and experiment_id=='full'").copy()
        previous = pd.DataFrame(
            dict(
                snapshot=pd.date_range("2020-01-01", "2022-10-01", freq="QS").strftime("%Y-%m-%d"),
                tier=tier,
                package="sample-00",
                label=[0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 0],
            )
        )
        frame = pd.concat([previous, sample], ignore_index=True)
        frame["package_entry"] = "2018-02-01"
        frame["label_window_end"] = (
            pd.to_datetime(frame.snapshot) + pd.DateOffset(months=6)
        ).dt.strftime("%Y-%m-%d")
        for column in COLUMNS:
            if column.name not in frame:
                frame[column.name] = 0
        name = f"panel_tier_{tier.lower()}.csv"
        path = contract.PANEL / name
        frame[[c.name for c in COLUMNS]].fillna(0).to_csv(path, index=False)
        outputs[name] = contract.digest(path.read_bytes())
    data = json.dumps(dict(output_files=outputs)).encode()
    (contract.PANEL / "build_manifest.json").write_bytes(data)
    plan.update(
        selection_complete=True,
        test_frozen=True,
        thresholds_frozen=True,
        split="purged_expanding",
        panel_sha256=contract.digest(data),
        train_last="2022-07-01",
        folds=[
            ["2020-07-01", "2021-01-01", "2021-10-01"],
            ["2021-07-01", "2022-01-01", "2022-07-01"],
        ],
    )
    (contract.MODELS / "manifest.json").write_text(json.dumps(plan))
    pred = rows[[*contract.KEY, "experiment_id", "score", "label"]].assign(split="test")
    pred.to_csv(contract.MODELS / "predictions.csv", index=False)
    Path("config/model.toml").write_text("""[splits]
cv_val_starts=["2021-01-01","2022-01-01"]
train_end="2022-07-01"
test_start="2023-01-01"
test_end="2023-10-01"
stress_start="2023-07-01"
stress_end="2023-10-01"
""")
    return plan, pred


def test_missing(workspace):
    for mode in ["--check", "--report", "--final"]:
        assert cli.main([mode]) == 1
    assert not cli.OUT.exists()


@pytest.mark.parametrize(
    "change",
    [
        "duplicate",
        "missing",
        "column",
        "tier",
        "snapshot",
        "package",
        "score",
        "label",
        "split",
        "experiment_id",
        "invalid",
        "nan",
    ],
)
def test_bad_predictions(frozen, change):
    _, frame = frozen
    if change == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif change == "missing":
        frame = frame.iloc[1:]
    elif change == "column":
        frame = frame.drop(columns="package")
    elif change == "invalid":
        frame.loc[0, "score"] = 2
    elif change == "nan":
        frame.loc[0, "score"] = np.nan
    elif change == "label":
        frame.loc[0, "label"] = 1 - frame.loc[0, "label"]
    else:
        frame[change] = frame[change].astype(object)
        frame.loc[0, change] = "unknown"
    frame.to_csv(contract.MODELS / "predictions.csv", index=False)
    assert cli.main(["--final"]) == 1
    assert not cli.OUT.exists()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("thresholds_frozen", False),
        ("selection_complete", False),
        ("train_last", "2022-10-01"),
        ("split", "random"),
        ("test", ["2022-07-01", "2023-10-01"]),
        ("folds", [["2021-10-01", "2022-01-01", "2022-04-01"]]),
        ("panel_sha256", "bad"),
        ("selected", "unknown"),
        ("features", ["label"]),
        ("id", "full"),
    ],
)
def test_invalid_freeze(frozen, key, value):
    plan, _ = frozen
    target = plan["models"][0] if key in {"id", "features"} else plan
    target[key] = value
    (contract.MODELS / "manifest.json").write_text(json.dumps(plan))
    assert cli.main(["--check"]) == 1


def test_demo_isolated(workspace, monkeypatch):
    monkeypatch.setattr(contract, "discover", lambda: pytest.fail("real inputs"))
    monkeypatch.setattr(cli, "figures", lambda *args: None)
    assert cli.main(["--demo"]) == 0
    assert not cli.OUT.exists() and "pending" in cli.README.read_text()
    assert json.loads(Path("outputs/evaluation_demo/manifest.json").read_bytes())["demo"]


def test_end_to_end_once(frozen, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(contract, "load_panel", lambda **kw: pytest.fail("access in check"))
        assert cli.main(["--check"]) == 0
    assert not cli.OUT.exists()
    assert cli.main(["--final"]) == 0
    before = cli.README.read_bytes()
    assert before.startswith(b"intro") and before.endswith(
        b"team\r\n" if b"\r\n" in before else b"team\n"
    )
    assert b"pending" not in before and b"Tier B" in before
    png = cli.OUT / "figures" / "A_curves.png"
    assert png.stat().st_size > 5000
    png.unlink()
    monkeypatch.setattr(contract, "discover", lambda: pytest.fail("rematched outputs"))
    monkeypatch.setattr(cli, "evaluate", lambda *args: pytest.fail("rescored"))
    assert cli.main(["--final"]) == 0
    assert cli.main(["--report"]) == 0
    assert png.exists() and before == cli.README.read_bytes()
    (cli.OUT / "tables" / "metrics.csv").write_bytes(b"changed")
    assert cli.main(["--final"]) == 1
    assert before == cli.README.read_bytes()


def test_staging_failure(frozen, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(cli, "figures", fail)
    assert cli.main(["--final"]) == 1
    assert not cli.OUT.exists() and "pending" in cli.README.read_text()
    with pytest.raises(ValueError):
        replace_block("no markers", "result")


def test_committed_open_keys():
    for tier in "AB":
        sample = contract.load_panel(tier=tier, labelled=False)
        assert "label" not in sample and set(sample.tier) == {tier}


def test_later_is_distinct(frozen, monkeypatch):
    plan, pred = frozen
    plan["test"][1] = "2023-04-01"
    plan["stress"] = ["2023-07-01", "2023-10-01"]
    cfg = Path("config/model.toml")
    cfg.write_text(cfg.read_text().replace('test_end="2023-10-01"', 'test_end="2023-04-01"'))
    pred.loc[pred.snapshot >= "2023-07-01", "split"] = "stress"
    pred.to_csv(contract.MODELS / "predictions.csv", index=False)
    (contract.MODELS / "manifest.json").write_text(json.dumps(plan))
    monkeypatch.setattr(cli, "figures", lambda *args: None)
    assert cli.main(["--final"]) == 0
    for name in ["metrics", "later"]:
        table = pd.read_csv(cli.OUT / "tables" / f"{name}.csv")
        assert set(table.snapshots) == {2}
        assert set(table.rows) == {28}


def test_member_c_local(frozen, monkeypatch):
    """Use synthetic folds and a frozen stand-in for each prediction interface."""
    from types import SimpleNamespace

    import joblib

    from advisory_evaluation import handoff

    for path in contract.MODELS.glob("*"):
        path.unlink()
    handoff.ROOT.mkdir()
    handoff.CONFIG.write_text("""[splits]
cv_val_starts=["2021-01-01","2022-01-01"]
train_end="2022-07-01"
test_start="2023-01-01"
test_end="2023-04-01"
stress_start="2023-07-01"
stress_end="2023-10-01"
""")
    names = {f: f + "_example" for f in handoff.FAMILIES}
    info = dict(
        features=contract.GROUPS["combined"],
        sklearn=handoff.sklearn_version,
        test_start="2023-01-01",
        test_stop_exclusive="2023-07-01",
        train_rows=11,
        family_models=names,
        selected_file=handoff.FAMILIES[0] + ".joblib",
        selected=next(iter(names.values())),
        prior=4 / 11,
    )
    (handoff.ROOT / "selection.json").write_text(json.dumps(info))
    dates = pd.date_range("2021-01-01", "2022-07-01", freq="QS")
    oof = pd.DataFrame(
        dict(
            snapshot=dates.strftime("%Y-%m-%d"),
            fold=dates.year,
            package="sample-00",
            label=[0, 1, 0, 1, 1, 0, 1],
        )
    )
    for family, name in names.items():
        (handoff.ROOT / f"{family}.joblib").write_bytes(b"synthetic inference")
        oof[name] = np.linspace(0.2, 0.8, len(oof))
    oof.to_csv(handoff.ROOT / "validation_predictions.csv", index=False)
    audit = pd.DataFrame(
        [
            dict(
                fold=y,
                train_n=n,
                validation_n=m,
                last_train=f"{y - 1}-07-01",
                last_train_end=f"{y}-01-01",
                first_validation=f"{y}-01-01",
                last_validation=last,
                last_validation_end=end,
            )
            for y, n, m, last, end in [
                (2021, 3, 4, "2021-10-01", "2022-04-01"),
                (2022, 7, 3, "2022-07-01", "2023-01-01"),
            ]
        ]
    )
    audit.to_csv(handoff.ROOT / "splits.csv", index=False)
    monkeypatch.setattr(joblib, "load", lambda *a: pytest.fail("premature loading"))
    assert cli.main(["--check"]) == 0
    pipeline = SimpleNamespace(
        classes_=[0, 1],
        feature_names_in_=info["features"],
        predict_proba=lambda features: np.tile([0.9, 0.1], (len(features), 1)),
    )
    monkeypatch.setattr(joblib, "load", lambda *a: pipeline)
    monkeypatch.setattr(cli, "figures", lambda *a: None)
    assert cli.main(["--final"]) == 0
    assert len(pd.read_csv(cli.OUT / "tables" / "metrics.csv")) == 10


def test_dates_cannot_shift_after_freeze(frozen):
    plan, _ = frozen
    plan["test"][1] = "2023-04-01"
    (contract.MODELS / "manifest.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="config/model"):
        contract.discover()


def test_rejects_unlabelled_extra_and_unsafe_pair(frozen):
    plan, frame = frozen
    frame.loc[0, "snapshot"] = "2027-01-01"
    frame.to_csv(contract.MODELS / "predictions.csv", index=False)
    assert cli.main(["--check"]) == 1
    plan["models"][1]["features"][0] = contract.GROUPS["history"][1]
    (contract.MODELS / "manifest.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="history features"):
        contract.discover()


def test_existing_readme_prevents_second_scoring(workspace, monkeypatch):
    cli.README.write_text(f"{START}outputs/evaluation/member_d/manifest.json{STOP}")
    monkeypatch.setattr(contract, "discover", lambda: pytest.fail("lost archive must stop"))
    assert cli.main(["--final"]) == 1


def test_development_only_mismatch(frozen):
    from advisory_evaluation import handoff

    handoff.ROOT.mkdir()
    path = handoff.ROOT / "validation_predictions.csv"
    path.write_text("package,snapshot,label\nsample-00,2020-01-01,1\n")
    train = pd.DataFrame(dict(package=["sample-00"], snapshot=["2020-01-01"], label=[0]))
    with pytest.raises(ValueError, match="Development labels"):
        handoff.check_development(train, {}, {path.as_posix(): contract.digest(path.read_bytes())})


def test_readme_contract_is_executable():
    import re

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf8")
    example = readme.split("## Member D", 1)[1]
    plan = json.loads(re.search(r"```json\s*(.*?)```", example, flags=re.S)[1])
    dates = pd.date_range("2016-01-01", plan["stress"][1], freq="QS")
    calendar = {v.date(): (v + pd.DateOffset(months=6)).date() for v in dates}
    contract.validate_plan(plan, calendar)
    contract.fixed_dates(plan)
