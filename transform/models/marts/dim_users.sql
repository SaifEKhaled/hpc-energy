select
    user_id,
    any_value(group_id)                                 as group_id,
    min(submit_time)                                    as first_submit,
    max(submit_time)                                    as last_submit,
    count(*)                                            as n_jobs,
    sum(node_hours)                                     as node_hours,
    sum(gpu_hours)                                      as gpu_hours,
    sum(energy_kwh)                                     as energy_kwh,
    avg(is_completed::int)                              as completion_rate,
    sum(energy_kwh) filter (where not is_completed)     as energy_not_completed_kwh,
    sum(gpu_hours) filter (where gpus_likely_idle)      as gpu_hours_likely_idle,
    sum(energy_kwh) / nullif(sum(node_hours), 0) * 1000 as mean_w_per_node
from {{ ref('fct_jobs') }}
group by user_id
