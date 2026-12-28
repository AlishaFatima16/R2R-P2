"""Exercise the matched comparison and saved results without scoring the real test set."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from advisory_evaluation import benchmark_scores as adapter
from advisory_evaluation import cli, contract, demo
from advisory_evaluation.report import START, STOP


def test_validation_scores_are_out_of_fold():
    dev = pd.DataFrame({"x": range(8), "label": [0, 1, 1, 1, 1, 1, 0, 0]})
    a = (np.arange(2), np.arange(2, 4))
    b = (np.arange(4), np.arange(4, 8))
    model, pred, threshold = adapter.fitted_variant(DummyClassifier(), ["x"], dev, [a, b])
    np.testing.assert_allclose(pred, [0.5, 0.5, 0.75, 0.75, 0.75, 0.75])
    assert model.class_prior_[1] == 5 / 8
    assert threshold in pred
    with pytest.raises(ValueError, match="repeated"):
        adapter.fitted_variant(DummyClassifier(), ["x"], dev, [a, a])


def test_export_excludes_targets():
    _, sample = demo.fixture()
    frame = sample.assign(split="test")
    pred = adapter.score_frame(frame, "combo", frame["score"])
    assert pred.columns.tolist() == [*contract.KEY, "experiment_id", "split", "score"]
    assert pred.experiment_id.eq("combo").all() and "label" not in pred


def test_benchmark_export_protects_archived_results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter.ARCHIVE.mkdir(parents=True)
    with pytest.raises(ValueError, match="archived"):
        adapter.build()


def test_check_uses_saved_tables_on_windows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.CONFIG.parent.mkdir()
    (cli.CONFIG.parent / "model.toml").write_text("[splits]")
    cli.CONFIG.write_text("seed=23\nrepetitions=3\ndemo_repetitions=3")
    cli.README.write_text(f"{START}\npending\n{STOP}\n", encoding="utf8")
    plan, rows = demo.fixture()
    monkeypatch.setattr(cli, "figures", lambda *args: None)
    monkeypatch.setattr(contract, "discover", lambda: (plan, rows, {}))
    monkeypatch.setattr(contract, "attach", lambda *args: rows.assign(split="test"))
    assert cli.main(["--final"]) == 0
    monkeypatch.setattr(contract, "discover", lambda: pytest.fail("reopened data"))
    marker = cli.OUT / "manifest.json"
    path = cli.OUT / "tables" / "metrics.csv"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    before = cli.README.read_bytes(), marker.read_bytes()
    assert cli.main(["--check"]) == 0
    assert before == (cli.README.read_bytes(), marker.read_bytes())
    assert json.loads(marker.read_bytes())["complete"]
    path.write_bytes(b"tampered")
    assert cli.main(["--check"]) == 1
