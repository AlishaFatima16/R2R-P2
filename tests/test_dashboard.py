"""The dashboard matches the committed results and is not stale."""

import importlib.util
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"
spec = importlib.util.spec_from_file_location("build_dashboard", APP / "build_dashboard.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_data_matches_committed_results():
    data = build.collect()
    packages = data["packages"]
    assert [p["rank"] for p in packages] == list(range(1, len(packages) + 1))
    assert all(len(p["new"]) == len(data["snapshots"]) for p in packages)
    assert len(data["quarters"]) == 6
    # six quarters of top-10 picks must reproduce the reported precision@10
    assert abs(sum(q["hits"] for q in data["quarters"]) / 60 - data["test"]["p10"]) < 1e-9


def test_committed_page_is_up_to_date():
    saved = (APP / "dashboard.html").read_text("utf-8")
    assert saved == build.render(build.collect()), "run: python app/build_dashboard.py"
    assert "__DATA__" not in saved
