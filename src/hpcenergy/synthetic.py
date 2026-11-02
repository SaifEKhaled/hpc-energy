"""Synthetic raw file with the PM100 schema.

Used by tests and CI so the pipeline runs end to end without the real data
(which is not redistributed here). Values are plausible, not realistic: the
point is to exercise every column, state and edge case, not to fake results.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

STATES = ["COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"]
STATE_P = [0.78, 0.13, 0.05, 0.03, 0.007, 0.003]


def write_sample(out: Path, n_jobs: int = 3000, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    t0 = datetime(2020, 5, 5, tzinfo=UTC)

    users = rng.integers(0, 60, n_jobs)
    # each user has a "typical" power draw, which is what makes history useful
    user_power = rng.uniform(450, 1100, 60)

    submit = sorted(t0 + timedelta(seconds=float(s)) for s in rng.uniform(0, 150 * 86400, n_jobs))
    nodes = rng.choice([1, 1, 1, 2, 4, 8, 16], n_jobs)
    gpus_per_node = rng.choice([0, 4, 4, 4], n_jobs)
    time_limit_min = rng.choice([30, 60, 240, 720, 1440], n_jobs)
    state = rng.choice(STATES, n_jobs, p=STATE_P)

    rows = {k: [] for k in (
        "job_id", "user_id", "group_id", "partition", "qos", "job_state", "state_reason",
        "derived_ec", "submit_time", "eligible_time", "start_time", "end_time", "run_time",
        "time_limit", "priority", "num_nodes_req", "num_nodes_alloc", "num_cores_req",
        "num_cores_alloc", "num_gpus_req", "num_gpus_alloc", "mem_req", "mem_alloc",
        "num_tasks", "cores_per_task", "threads_per_core", "shared", "req_switch", "req_nodes",
        "nodes",
        "cores_alloc_layout", "cores_allocated", "node_power_consumption",
        "mem_power_consumption", "cpu_power_consumption")}

    for i in range(n_jobs):
        wait = timedelta(seconds=float(rng.exponential(1800)))
        limit_s = int(time_limit_min[i]) * 60
        run = int(min(limit_s, max(20, rng.lognormal(7.0, 1.5))))
        if state[i] == "TIMEOUT":
            run = limit_s
        start = submit[i] + wait
        n_samples = max(1, run // 20)
        n = int(nodes[i])
        base = user_power[users[i]] * n * rng.uniform(0.9, 1.1)
        node_w = np.maximum(20, rng.normal(base, 0.05 * base, n_samples)).astype(np.int32)
        cpu_w = (node_w * rng.uniform(0.10, 0.25)).astype(np.int32)
        mem_w = (node_w * rng.uniform(0.03, 0.08)).astype(np.int32)

        rows["job_id"].append(i)
        rows["user_id"].append(int(users[i]))
        rows["group_id"].append(int(users[i]) // 5)
        rows["partition"].append(str(rng.choice(["0", "1", "1", "1", "2"])))
        rows["qos"].append(str(rng.choice(["1", "1", "4", "11"])))
        rows["job_state"].append(str(state[i]))
        rows["state_reason"].append("None" if state[i] == "COMPLETED" else "NonZeroExitCode")
        rows["derived_ec"].append("0:0" if state[i] == "COMPLETED" else "1:0")
        rows["submit_time"].append(submit[i])
        rows["eligible_time"].append(submit[i])
        rows["start_time"].append(start)
        rows["end_time"].append(start + timedelta(seconds=run))
        rows["run_time"].append(run)
        rows["time_limit"].append(int(time_limit_min[i]))
        rows["priority"].append(int(rng.integers(1000, 100000)))
        rows["num_nodes_req"].append(n)
        rows["num_nodes_alloc"].append(n)
        rows["num_cores_req"].append(n * 32)
        rows["num_cores_alloc"].append(n * 32)
        rows["num_gpus_req"].append(n * int(gpus_per_node[i]))
        rows["num_gpus_alloc"].append(n * int(gpus_per_node[i]))
        rows["mem_req"].append(n * 240000)
        rows["mem_alloc"].append(n * 240000)
        rows["num_tasks"].append(float(n * 4))
        rows["cores_per_task"].append(8)
        rows["threads_per_core"].append(4.0)
        rows["shared"].append("0")
        rows["req_switch"].append(0)
        rows["req_nodes"].append("")
        rows["nodes"].append([int(x) for x in rng.choice(980, n, replace=False)])
        rows["cores_alloc_layout"].append("{}")
        rows["cores_allocated"].append("{}")
        rows["node_power_consumption"].append(node_w.tolist())
        rows["mem_power_consumption"].append(mem_w.tolist())
        rows["cpu_power_consumption"].append(cpu_w.tolist())

    ts = pa.timestamp("us", tz="UTC")
    schema = pa.schema([
        ("job_id", pa.int64()), ("user_id", pa.int64()), ("group_id", pa.int64()),
        ("partition", pa.string()), ("qos", pa.string()), ("job_state", pa.string()),
        ("state_reason", pa.string()), ("derived_ec", pa.string()),
        ("submit_time", ts), ("eligible_time", ts), ("start_time", ts), ("end_time", ts),
        ("run_time", pa.int64()), ("time_limit", pa.int64()), ("priority", pa.int64()),
        ("num_nodes_req", pa.int64()), ("num_nodes_alloc", pa.int64()),
        ("num_cores_req", pa.int64()), ("num_cores_alloc", pa.int64()),
        ("num_gpus_req", pa.int64()), ("num_gpus_alloc", pa.int64()),
        ("mem_req", pa.int64()), ("mem_alloc", pa.int64()), ("num_tasks", pa.float64()),
        ("cores_per_task", pa.int64()), ("threads_per_core", pa.float64()),
        ("shared", pa.string()), ("req_switch", pa.int64()), ("req_nodes", pa.string()),
        ("nodes", pa.list_(pa.int64())),
        ("cores_alloc_layout", pa.string()), ("cores_allocated", pa.string()),
        ("node_power_consumption", pa.list_(pa.int32())),
        ("mem_power_consumption", pa.list_(pa.int32())),
        ("cpu_power_consumption", pa.list_(pa.int32())),
    ])
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows, schema=schema), out)
    print(f"wrote {n_jobs} synthetic jobs to {out}")
