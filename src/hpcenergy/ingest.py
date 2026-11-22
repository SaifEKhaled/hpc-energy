"""Raw PM100 parquet -> bronze layer.

The raw file is one row per job with three list columns holding 20-second
power samples (node, CPU, memory). That shape is awkward for anything but
per-job aggregates, so bronze splits it into:

  bronze/jobs/submit_month=YYYY-MM/*.parquet    one row per job; CPU and memory
                                                power stay as lists
  bronze/power/submit_month=YYYY-MM/*.parquet   one row per (job, node-power sample)

Only node power is exploded. The three lists are sampled by different sensors
and drop samples independently: in 11.6% of jobs they have different lengths,
so the k-th CPU sample is not the same 20 s window as the k-th node sample and
zipping them by position would misalign them in time.

Both are Hive-partitioned by submission month so downstream queries that
filter on time only read the files they need. Nothing is cleaned here:
bronze is the raw data in a better layout, so it can always be rebuilt
and re-cleaned without going back to the source.
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

import duckdb

JOB_COLUMNS = [
    "job_id", "user_id", "group_id", "partition", "qos", "job_state", "state_reason",
    "derived_ec", "submit_time", "eligible_time", "start_time", "end_time", "run_time",
    "time_limit", "priority", "num_nodes_req", "num_nodes_alloc", "num_cores_req",
    "num_cores_alloc", "num_gpus_req", "num_gpus_alloc", "mem_req", "mem_alloc",
    "num_tasks", "cores_per_task", "threads_per_core", "shared", "req_switch", "nodes",
    "cpu_power_consumption", "mem_power_consumption",
]

SAMPLE_SECONDS = 20


def _swap_in(staged: Path, final: Path) -> None:
    """Replace `final` with the fully written `staged` directory."""
    old = final.with_name(final.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if final.exists():
        final.rename(old)
    staged.rename(final)
    shutil.rmtree(old, ignore_errors=True)


def _connect(out: Path, threads: int | None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    # The power explode produces ~65M rows; let DuckDB spill instead of OOM.
    con.execute(f"SET temp_directory = '{out / '.tmp'}'")
    con.execute("SET preserve_insertion_order = false")
    return con


def _queries(src: str, where: str = "") -> dict[str, str]:
    """SELECTs for the two bronze tables over the raw file."""
    raw = (f"(SELECT *, strftime(submit_time, '%Y-%m') AS submit_month "
           f"FROM read_parquet('{src}')) {where}")
    return {
        "jobs": f"SELECT {', '.join(JOB_COLUMNS)}, submit_month FROM {raw}",
        "power": f"""
            SELECT job_id,
                   submit_month,
                   generate_subscripts(node_power_consumption, 1) - 1 AS sample_idx,
                   unnest(node_power_consumption) AS node_w
            FROM {raw}""",
    }


def _count(con: duckdb.DuckDBPyConnection, out: Path, part: str = "*") -> dict[str, int]:
    def n(table: str) -> int:
        files = out / table / part / "*.parquet"
        return con.execute(f"SELECT count(*) FROM read_parquet('{files}')").fetchone()[0]

    return {"jobs": n("jobs"), "power_samples": n("power")}


def build_bronze(raw: Path, out: Path, threads: int | None = None,
                 month: str | None = None) -> dict[str, int]:
    """Write the bronze layer and return row counts.

    Idempotent: each table is written to a staging directory and swapped in
    only once complete, so a rerun replaces everything (no stale partitions)
    and a crash mid-write leaves the previous version intact.

    With `month` ("YYYY-MM") only that partition is rebuilt and the others
    are left alone: one run per month is how a scheduler would load a live
    feed, and rerunning a month (a backfill) replaces exactly that month.
    """
    if month is not None:
        return _build_month(raw, out, month, threads)

    out.mkdir(parents=True, exist_ok=True)
    con = _connect(out, threads)
    src = str(raw).replace("'", "''")  # COPY can't take prepared parameters
    staged = {name: out / f"{name}.staging" for name in ("jobs", "power")}
    for d in staged.values():
        shutil.rmtree(d, ignore_errors=True)

    times = {}
    for name, query in _queries(src).items():
        t0 = time.time()
        row_group = ", ROW_GROUP_SIZE 1000000" if name == "power" else ""
        con.execute(f"""
            COPY ({query})
            TO '{staged[name]}' (FORMAT parquet, PARTITION_BY (submit_month),
                                 COMPRESSION zstd{row_group})
        """)
        times[name] = time.time() - t0
    for name, d in staged.items():
        _swap_in(d, out / name)
    shutil.rmtree(out / ".tmp", ignore_errors=True)

    counts = _count(con, out)
    print(f"bronze jobs:  {counts['jobs']:>12,} rows  ({times['jobs']:.1f} s)")
    print(f"bronze power: {counts['power_samples']:>12,} rows  ({times['power']:.1f} s)")
    return counts


def _build_month(raw: Path, out: Path, month: str, threads: int | None) -> dict[str, int]:
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        raise ValueError(f"month must look like 2020-07, got {month!r}")
    out.mkdir(parents=True, exist_ok=True)
    con = _connect(out, threads)
    src = str(raw).replace("'", "''")
    part = f"submit_month={month}"

    t0 = time.time()
    for name, query in _queries(src, f"WHERE submit_month = '{month}'").items():
        table = out / name
        table.mkdir(exist_ok=True)
        staged = table / f"{part}.staging"
        shutil.rmtree(staged, ignore_errors=True)
        staged.mkdir()
        # the partition column lives in the directory name, as with PARTITION_BY
        con.execute(f"""
            COPY (SELECT * EXCLUDE (submit_month) FROM ({query}))
            TO '{staged / "data_0.parquet"}' (FORMAT parquet, COMPRESSION zstd,
                                               ROW_GROUP_SIZE 1000000)
        """)
        _swap_in(staged, table / part)
    shutil.rmtree(out / ".tmp", ignore_errors=True)

    counts = _count(con, out, part)
    print(f"bronze {month}: {counts['jobs']:,} jobs, {counts['power_samples']:,} power rows "
          f"({time.time() - t0:.1f} s)")
    return counts
