-- Measured power of the exclusive jobs in PM100, summed across jobs and
-- aggregated per hour. Sample timestamps come from the job start plus 20 s
-- steps, so concurrent jobs line up to within one sample.
--
-- This is not the whole machine: shared-node jobs and idle nodes are not in
-- PM100. It is the load the dataset can account for.

with ticks as (
    select
        time_bucket(interval '{{ var("sample_seconds") }} seconds', sample_time) as tick,
        sum(node_w)                                     as node_w,
        count(distinct job_id)                          as running_jobs
    from {{ ref('stg_power_samples') }}
    group by 1
)

select
    date_trunc('hour', tick)                            as hour,
    avg(node_w) / 1000                                  as mean_kw,
    max(node_w) / 1000                                  as peak_kw,
    max(running_jobs)                                   as max_running_jobs,
    count(*)                                            as n_ticks
from ticks
group by 1
order by 1
