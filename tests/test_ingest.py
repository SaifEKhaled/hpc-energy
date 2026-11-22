import duckdb
import pytest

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


def _checksum(path) -> tuple:
    """Order-independent fingerprint of every row under a partition directory."""
    return duckdb.execute(
        f"select count(*), sum(hash(columns(*))) from read_parquet('{path}/*.parquet')"
    ).fetchone()


def test_month_rebuild_matches_full_build_and_leaves_other_months(tmp_path):
    raw = tmp_path / "raw.parquet"
    write_sample(raw, n_jobs=300)
    full = tmp_path / "full"
    build_bronze(raw, full)
    months = sorted(p.name.split("=")[1] for p in (full / "jobs").iterdir())
    assert len(months) > 1
    m, other = months[0], months[1]

    inc = tmp_path / "inc"
    for month in months:
        build_bronze(raw, inc, month=month)
    for table in ("jobs", "power"):
        for month in months:
            part = f"{table}/submit_month={month}"
            assert _checksum(inc / part) == _checksum(full / part), part

    # rerunning one month (a backfill) is idempotent and touches nothing else
    before = (inc / f"jobs/submit_month={other}/data_0.parquet").stat().st_mtime_ns
    first = _checksum(inc / f"power/submit_month={m}")
    build_bronze(raw, inc, month=m)
    assert _checksum(inc / f"power/submit_month={m}") == first
    assert (inc / f"jobs/submit_month={other}/data_0.parquet").stat().st_mtime_ns == before
    assert not list(inc.glob("*/*.staging"))


def test_month_must_be_yyyy_mm(tmp_path):
    raw = tmp_path / "raw.parquet"
    write_sample(raw, n_jobs=10)
    with pytest.raises(ValueError):
        build_bronze(raw, tmp_path / "b", month="2020-7'; drop table x; --")
