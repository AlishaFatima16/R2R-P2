"""Checks against the real, committed panel: the splits used in the report are leakage-free."""

from advisory_model.config import PANEL_DIR, load_config
from advisory_model.splits import PurgedExpandingWindowSplit, temporal_masks
from advisory_panel import feature_columns, load_panel


def test_real_panel_splits_are_purged_and_separate():
    s = load_config()["splits"]
    panel = load_panel(PANEL_DIR, tier=s["population"])
    m = temporal_masks(panel, s)
    train, test = panel[m["train"]], panel[m["test"]]
    assert train["label_window_end"].max() <= test["snapshot"].min()
    assert set(train.index).isdisjoint(test.index)
    t = train.reset_index(drop=True)
    for tr, va in PurgedExpandingWindowSplit(
        t["snapshot"], t["label_window_end"], s["cv_val_starts"], s["train_end"]
    ).split(t):
        assert t["label_window_end"].iloc[tr].max() <= t["snapshot"].iloc[va].min()


def test_model_inputs_are_only_panel_features():
    feats = feature_columns()
    for banned in (
        "package",
        "snapshot",
        "tier",
        "label",
        "new_groups_in_window",
        "new_groups_backfilled",
        "label_window_end",
        "selection_biased",
    ):
        assert banned not in feats
