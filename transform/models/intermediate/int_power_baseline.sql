-- What "other" power (node - cpu - mem, mostly the four V100s) looks like per
-- node when the GPUs are not in use: the median over CPU-only jobs that ran at
-- least 10 minutes.
-- Used as the reference for the GPU-idle heuristic.

select
    median((p.mean_node_w - j.mean_cpu_w - j.mean_mem_w) / j.num_nodes_alloc)
                                                        as idle_other_w_per_node,
    count(*)                                            as n_reference_jobs
from {{ ref('stg_jobs') }} j
join {{ ref('int_job_power') }} p using (job_id)
where j.num_gpus_alloc = 0
  and j.run_time_s >= 600
