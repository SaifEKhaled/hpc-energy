-- The history features must only use jobs that ended before submission.
select job_id, submit_time, hist_as_of
from {{ ref('fct_jobs') }}
where hist_as_of is not null
  and hist_as_of >= submit_time
