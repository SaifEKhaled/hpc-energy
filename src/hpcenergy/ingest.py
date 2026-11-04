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


def build_bronze(raw: Path, out: Path, threads: int | None = None) -> dict[str, int]:
    """Write the bronze layer and return row counts.

    Idempotent: each table is written to a staging directory and swapped in
    only once complete, so a rerun replaces everything (no stale partitions)
    and a crash mid-write leaves the previous version intact.
    """
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    # The power explode produces ~65M rows; let DuckDB spill instead of OOM.
    con.execute(f"SET temp_directory = '{out / '.tmp'}'")
    con.execute("SET preserve_insertion_order = false")

    src = str(raw).replace("'", "''")  # views can't take prepared parameters
    con.execute(
        "CREATE VIEW raw AS SELECT *, strftime(submit_time, '%Y-%m') AS submit_month "
        f"FROM read_parquet('{src}')"
    )

    staged = {name: out / f"{name}.staging" for name in ("jobs", "power")}
    for d in staged.values():
        shutil.rmtree(d, ignore_errors=True)

    t0 = time.time()
    cols = ", ".join(JOB_COLUMNS)
    con.execute(f"""
        COPY (SELECT {cols}, submit_month FROM raw)
        TO '{staged["jobs"]}' (FORMAT parquet, PARTITION_BY (submit_month),
                            COMPRESSION zstd)
    """)
    t_jobs = time.time() - t0

    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT job_id,
                   submit_month,
                   generate_subscripts(node_power_consumption, 1) - 1 AS sample_idx,
                   unnest(node_power_consumption) AS node_w
            FROM raw
        )
        TO '{staged["power"]}' (FORMAT parquet, PARTITION_BY (submit_month),
                             COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
    """)
    t_power = time.time() - t0
    for name, d in staged.items():
        _swap_in(d, out / name)
    shutil.rmtree(out / ".tmp", ignore_errors=True)

    counts = {
        "jobs": con.execute(
            f"SELECT count(*) FROM read_parquet('{out}/jobs/*/*.parquet')"
        ).fetchone()[0],
        "power_samples": con.execute(
            f"SELECT count(*) FROM read_parquet('{out}/power/*/*.parquet')"
        ).fetchone()[0],
    }
    print(f"bronze jobs:  {counts['jobs']:>12,} rows  ({t_jobs:.1f} s)")
    print(f"bronze power: {counts['power_samples']:>12,} rows  ({t_power:.1f} s)")
    return counts
