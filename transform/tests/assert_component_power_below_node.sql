-- Mean CPU + memory power above mean node power is physically impossible.
-- Compared per job, not per sample: the sensors are not time-aligned.
-- Fail if it stops being rare (> 0.5% of jobs with a full trace).
select n_bad, n_total
from (
    select count(*) filter (where mean_cpu_w + mean_mem_w > mean_node_w) as n_bad,
           count(*) as n_total
    from {{ ref('fct_jobs') }}
    where has_full_trace and run_time_s >= 200
)
where n_bad > 0.005 * n_total
