-- Where the energy went, by how the job ended. TIMEOUT jobs in particular
-- run to their full limit, so a failure there is expensive.

select
    job_state,
    count(*)                                            as n_jobs,
    sum(node_hours)                                     as node_hours,
    sum(gpu_hours)                                      as gpu_hours,
    sum(energy_kwh) / 1000                              as energy_mwh,
    sum(energy_kwh) / sum(sum(energy_kwh)) over ()      as share_of_energy,
    median(run_time_s) / 60                             as median_runtime_min
from {{ ref('fct_jobs') }}
group by job_state
order by energy_mwh desc
