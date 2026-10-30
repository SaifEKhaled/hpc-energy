-- Per-job aggregates of the node power trace. Energy integrates the 20 s
-- samples as a step function: E = sum(P) * 20 s.

select
    job_id,
    count(*)                                            as n_samples,
    sum(node_w) * {{ var('sample_seconds') }} / 3.6e6   as energy_kwh,
    avg(node_w)                                         as mean_node_w,
    max(node_w)                                         as peak_node_w,
    quantile_cont(node_w, 0.95)                         as p95_node_w,
    stddev_pop(node_w)                                  as std_node_w
from {{ source('bronze', 'power') }}
group by job_id
