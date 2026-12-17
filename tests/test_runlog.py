import csv

from mdarepro.runlog import append_run

ROW = dict(run_id="e0-1", commit="abc123", config="configs/x.yaml", seed=1,
           outcome="ok", wall_seconds=2.5)


def test_writes_one_header_and_keeps_earlier_rows(tmp_path):
    table = tmp_path / "runs" / "run_table.csv"

    append_run(table, **ROW)
    append_run(table, **{**ROW, "run_id": "e0-2", "outcome": "failed: boom"})

    rows = list(csv.DictReader(table.open()))
    assert [r["run_id"] for r in rows] == ["e0-1", "e0-2"]
    assert rows[0]["commit"] == "abc123"
    assert rows[1]["outcome"] == "failed: boom"
