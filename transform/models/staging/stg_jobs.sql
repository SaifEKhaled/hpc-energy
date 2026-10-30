-- One row per job. Types fixed, names made explicit, nothing dropped.
-- PM100 only contains jobs that ran on nodes exclusively, so every job has
-- a power trace of its own.

select
    job_id,
    user_id,
    group_id,
    partition                                   as partition_id,
    qos                                         as qos_id,
    job_state,
    state_reason,
    cast(split_part(derived_ec, ':', 1) as integer) as exit_code,
    cast(split_part(derived_ec, ':', 2) as integer) as exit_signal,

    submit_time,
    eligible_time,
    start_time,
    end_time,
    cast(submit_month as varchar)               as submit_month,
    epoch(start_time - submit_time)             as wait_s,
    run_time                                    as run_time_s,
    time_limit * 60                             as time_limit_s,
    priority,

    num_nodes_req,
    num_nodes_alloc,
    num_cores_req,
    num_cores_alloc,
    num_gpus_req,
    num_gpus_alloc,
    mem_req                                     as mem_req_gb,
    mem_alloc                                   as mem_alloc_gb,
    num_tasks,
    cores_per_task,
    threads_per_core,
    shared,
    nodes                                       as node_ids,

    -- CPU and memory sensors: per-job summaries only (see ingest.py for why
    -- these are not treated as time series aligned with node power)
    len(cpu_power_consumption)                  as n_cpu_samples,
    list_avg(cpu_power_consumption)             as mean_cpu_w,
    list_avg(mem_power_consumption)             as mean_mem_w
from {{ source('bronze', 'jobs') }}
