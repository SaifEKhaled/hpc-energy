-- How much of the requested time limit jobs actually use, binned on a log
-- scale (the median completed job uses ~3% of its limit, so a linear
-- histogram is one spike at zero). The scheduler plans backfill with the
-- limit, so the gap between requested and used node-hours is reservation
-- time it can't give to anyone else.

with jobs as (
    select
        job_state,
        num_nodes_alloc,
        run_time_s,
        time_limit_s,
        -- a few TIMEOUT jobs overshoot (limit extended by an admin); cap for binning
        least(greatest(runtime_fraction_of_limit, 1e-4), 1.0) as frac
    from {{ ref('fct_jobs') }}
    where time_limit_s > 0 and run_time_s > 0
)

select
    job_state,
    -- 10 bins per decade from 1e-4 to 1; bin value = lower edge
    round(power(10, floor(log10(frac) * 10) / 10), 6)   as frac_bin,
    count(*)                                            as n_jobs,
    sum(num_nodes_alloc * time_limit_s) / 3600.0        as node_hours_requested,
    sum(num_nodes_alloc * run_time_s) / 3600.0          as node_hours_used
from jobs
group by all
order by job_state, frac_bin
