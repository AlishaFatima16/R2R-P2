import hashlib

from forecast.load import load_export
from forecast.panel import build_panel, write_atomic
from conftest import write_export


def test_rerun_produces_identical_file_and_no_duplicates(tmp_path, two_packages):
    m = write_export(tmp_path / "pk", two_packages)
    out = tmp_path / "out" / "panel.parquet"
    hashes = []
    for _ in range(2):
        panel = build_panel(load_export(tmp_path / "pk", m), "2018-01-01", "2020-01-01", 6)
        write_atomic(panel, out)
        hashes.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert hashes[0] == hashes[1]
    assert not panel.duplicated(["package", "snapshot_t"]).any()
    assert not list(out.parent.glob("*.tmp"))
