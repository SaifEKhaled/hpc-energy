-- GPU allocations whose power suggests the GPUs did little work.
-- Heuristic, not ground truth: see int_power_baseline for the reference and
-- the gpu_idle_margin_w variable for the threshold.

select
    case
        when num_gpus_alloc = 0 then 'cpu only'
        when gpus_likely_idle then 'gpus allocated, likely idle'
        else 'gpus allocated, in use'
    end                                                 as gpu_usage,
    count(*)                                            as n_jobs,
    count(distinct user_id)                             as n_users,
    sum(gpu_hours)                                      as gpu_hours,
    sum(energy_kwh) / 1000                              as energy_mwh,
    median(other_w_per_node)                            as median_other_w_per_node
from {{ ref('fct_jobs') }}
group by 1
order by gpu_hours desc
