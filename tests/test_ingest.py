import duckdb

from hpcenergy.ingest import build_bronze
from hpcenergy.synthetic import write_sample


def test_bronze_counts_and_idempotent_rerun(tmp_path):
    raw = tmp_path / "raw.parquet"
    write_sample(raw, n_jobs=200)
    out = tmp_path / "bronze"
    first = build_bronze(raw, out)

    # a stale partition from an earlier, different input must not survive
    stale = out / "jobs" / "submit_month=1999-01"
    stale.mkdir()
    (stale / "x.parquet").write_bytes(b"")
    second = build_bronze(raw, out)

    assert first == second
    assert first["jobs"] == 200
    assert not stale.exists()


def test_power_rows_match_node_list_lengths(tmp_path):
    raw = tmp_path / "raw.parquet"
    write_sample(raw, n_jobs=100)
    counts = build_bronze(raw, tmp_path / "bronze")
    expected = duckdb.execute(
        f"select sum(len(node_power_consumption)) from read_parquet('{raw}')").fetchone()[0]
    assert counts["power_samples"] == expected
