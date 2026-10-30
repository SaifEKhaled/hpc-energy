-- One row per 20 s node-power sample. Sample k covers
-- [start_time + 20k s, start_time + 20(k+1) s); node_w is summed over all
-- nodes of the job.

select
    p.job_id,
    p.sample_idx,
    j.start_time + to_seconds(p.sample_idx * {{ var('sample_seconds') }}) as sample_time,
    p.node_w
from {{ source('bronze', 'power') }} p
join {{ source('bronze', 'jobs') }} j using (job_id)
