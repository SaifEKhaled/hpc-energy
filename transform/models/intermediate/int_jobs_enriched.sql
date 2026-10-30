select
    j.*,
    p.n_samples,
    p.energy_kwh,
    p.mean_node_w,
    p.peak_node_w,
    p.p95_node_w,
    p.std_node_w,
    p.mean_node_w / j.num_nodes_alloc                   as mean_w_per_node,
    (p.mean_node_w - j.mean_cpu_w - j.mean_mem_w) / j.num_nodes_alloc
                                                        as other_w_per_node,
    j.mean_cpu_w / nullif(p.mean_node_w, 0)             as cpu_share,
    j.mean_mem_w / nullif(p.mean_node_w, 0)             as mem_share,

    -- data quality flags
    p.n_samples * {{ var('sample_seconds') }} / nullif(j.run_time_s, 0)
                                                        as trace_coverage,
    j.run_time_s < 200
      or p.n_samples * {{ var('sample_seconds') }} / nullif(j.run_time_s, 0)
         between 0.8 and 1.2                            as has_full_trace,
    -- an idle Marconi100 node draws > 300 W; below 250 W per node means power
    -- was not captured for every node of the job
    p.mean_node_w / j.num_nodes_alloc < 250             as power_trace_suspect,

    j.num_nodes_alloc * j.run_time_s / 3600.0           as node_hours,
    j.num_gpus_alloc * j.run_time_s / 3600.0            as gpu_hours,
    j.run_time_s / nullif(j.time_limit_s, 0)            as runtime_fraction_of_limit,
    j.job_state = 'COMPLETED'                           as is_completed,

    j.num_gpus_alloc > 0
      and (p.mean_node_w - j.mean_cpu_w - j.mean_mem_w) / j.num_nodes_alloc
          < b.idle_other_w_per_node + {{ var('gpu_idle_margin_w') }}
                                                        as gpus_likely_idle
from {{ ref('stg_jobs') }} j
join {{ ref('int_job_power') }} p using (job_id)
cross join {{ ref('int_power_baseline') }} b
