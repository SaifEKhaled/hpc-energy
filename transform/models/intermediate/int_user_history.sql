-- Features describing a user's past behaviour, as known at the moment each job
-- was submitted. Only jobs that had *finished* before the submission are
-- used, so a model trained on these features never sees the future.
--
-- Running statistics are computed once per user in end_time order, then each
-- job picks the latest row with end_time < submit_time via an ASOF join.
-- That is O(n log n) instead of the O(n^2) self-join this usually turns into.

with finished as (
    select
        user_id,
        job_id,
        end_time,
        num_nodes_alloc,
        num_gpus_alloc,
        mean_w_per_node,
        energy_kwh,
        runtime_fraction_of_limit,
        run_time_s,
        ln(greatest(run_time_s, 1))                     as log_run_time,
        is_completed::int                               as completed
    from {{ ref('int_jobs_enriched') }}
),

running_all as (
    select
        user_id,
        end_time,
        count(*)                       over w           as hist_n_jobs,
        avg(mean_w_per_node)           over w           as hist_mean_w_per_node,
        stddev_pop(mean_w_per_node)    over w           as hist_std_w_per_node,
        avg(runtime_fraction_of_limit) over w           as hist_mean_runtime_fraction,
        avg(completed)                 over w           as hist_completion_rate,
        sum(energy_kwh)                over w           as hist_energy_kwh,
        mean_w_per_node                                 as last_w_per_node,
        -- exponentially weighted mean is not a window function in DuckDB;
        -- the last 10 jobs is a decent stand-in for "recent behaviour"
        avg(mean_w_per_node) over (
            partition by user_id order by end_time, job_id
            rows between 9 preceding and current row)  as hist_recent10_w_per_node,
        run_time_s                                      as last_run_time_s,
        avg(run_time_s) over (
            partition by user_id order by end_time, job_id
            rows between 1 preceding and current row)  as hist_recent2_run_time_s
    from finished
    window w as (partition by user_id order by end_time, job_id
                 rows between unbounded preceding and current row)
),

-- Several jobs can end in the same second: keep only the row that has seen
-- all of them, otherwise the ASOF join could pick a partial one.
running as (
    select * from running_all
    qualify row_number() over (partition by user_id, end_time order by hist_n_jobs desc) = 1
),

-- Same idea, but only over the user's past jobs with the same shape
-- (node count and GPUs): people tend to resubmit the same job.
running_shape_all as (
    select
        user_id,
        num_nodes_alloc,
        num_gpus_alloc,
        end_time,
        count(*) over w                                 as hist_shape_n_jobs,
        avg(mean_w_per_node) over w                     as hist_shape_mean_w_per_node,
        avg(log_run_time) over w                        as hist_shape_mean_log_run_time,
        log_run_time                                    as last_shape_log_run_time
    from finished
    window w as (partition by user_id, num_nodes_alloc, num_gpus_alloc
                 order by end_time, job_id
                 rows between unbounded preceding and current row)
),

running_shape as (
    select * from running_shape_all
    qualify row_number() over (
        partition by user_id, num_nodes_alloc, num_gpus_alloc, end_time
        order by hist_shape_n_jobs desc) = 1
)

select
    j.job_id,
    coalesce(r.hist_n_jobs, 0)                          as hist_n_jobs,
    r.hist_mean_w_per_node,
    r.hist_std_w_per_node,
    r.hist_mean_runtime_fraction,
    r.hist_completion_rate,
    coalesce(r.hist_energy_kwh, 0)                      as hist_energy_kwh,
    r.last_w_per_node,
    r.hist_recent10_w_per_node,
    r.last_run_time_s,
    r.hist_recent2_run_time_s,
    coalesce(s.hist_shape_n_jobs, 0)                    as hist_shape_n_jobs,
    s.hist_shape_mean_w_per_node,
    s.hist_shape_mean_log_run_time,
    s.last_shape_log_run_time,
    r.end_time                                          as hist_as_of
from {{ ref('stg_jobs') }} j
asof left join running r
    on j.user_id = r.user_id
   and j.submit_time > r.end_time
asof left join running_shape s
    on j.user_id = s.user_id
   and j.num_nodes_alloc = s.num_nodes_alloc
   and j.num_gpus_alloc = s.num_gpus_alloc
   and j.submit_time > s.end_time
