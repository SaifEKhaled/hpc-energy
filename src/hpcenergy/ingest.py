"""Raw PM100 parquet -> bronze layer.

The raw file is one row per job with three list columns holding 20-second
power samples (node, CPU, memory). That shape is awkward for anything but
per-job aggregates, so bronze splits it into:

  bronze/jobs/submit_month=YYYY-MM/*.parquet    one row per job, scalar columns
  bronze/power/submit_month=YYYY-MM/*.parquet   one row per (job, sample)

Both are Hive-partitioned by submission month so downstream queries that
filter on time only read the files they need. Nothing is cleaned here:
bronze is the raw data in a better layout, so it can always be rebuilt
and re-cleaned without going back to the source.
"""

from __future__ import annotations

import time
from pathlib import Path

import duckdb

JOB_COLUMNS = [
    "job_id", "user_id", "group_id", "partition", "qos", "job_state", "state_reason",
    "derived_ec", "submit_time", "eligible_time", "start_time", "end_time", "run_time",
    "time_limit", "priority", "num_nodes_req", "num_nodes_alloc", "num_cores_req",
    "num_cores_alloc", "num_gpus_req", "num_gpus_alloc", "mem_req", "mem_alloc",
    "num_tasks", "cores_per_task", "threads_per_core", "shared", "req_switch", "nodes",
]

SAMPLE_SECONDS = 20


def build_bronze(raw: Path, out: Path, threads: int | None = None) -> dict[str, int]:
    """Write the bronze layer and return row counts."""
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

    t0 = time.time()
    cols = ", ".join(JOB_COLUMNS)
    con.execute(f"""
        COPY (SELECT {cols}, submit_month FROM raw)
        TO '{out / "jobs"}' (FORMAT parquet, PARTITION_BY (submit_month), OVERWRITE_OR_IGNORE,
                            COMPRESSION zstd)
    """)
    t_jobs = time.time() - t0

    # unnest() of several lists in one SELECT zips them element-wise; the
    # three lists have the same length for every job (checked in dbt tests).
    t0 = time.time()
    con.execute(f"""
        COPY (
            SELECT job_id,
                   submit_month,
                   generate_subscripts(node_power_consumption, 1) - 1 AS sample_idx,
                   unnest(node_power_consumption) AS node_w,
                   unnest(cpu_power_consumption)  AS cpu_w,
                   unnest(mem_power_consumption)  AS mem_w
            FROM raw
        )
        TO '{out / "power"}' (FORMAT parquet, PARTITION_BY (submit_month), OVERWRITE_OR_IGNORE,
                             COMPRESSION zstd, ROW_GROUP_SIZE 1000000)
    """)
    t_power = time.time() - t0

    counts = {
        "jobs": con.execute(f"SELECT count(*) FROM read_parquet('{out}/jobs/*/*.parquet')").fetchone()[0],
        "power_samples": con.execute(
            f"SELECT count(*) FROM read_parquet('{out}/power/*/*.parquet')"
        ).fetchone()[0],
    }
    print(f"bronze jobs:  {counts['jobs']:>12,} rows  ({t_jobs:.1f} s)")
    print(f"bronze power: {counts['power_samples']:>12,} rows  ({t_power:.1f} s)")
    return counts
