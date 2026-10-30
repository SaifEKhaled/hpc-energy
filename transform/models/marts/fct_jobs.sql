-- One row per job: what was asked for, what it used, what it cost, and what
-- was known about the user when it was submitted.

select
    e.* exclude (node_ids),
    h.* exclude (job_id)
from {{ ref('int_jobs_enriched') }} e
left join {{ ref('int_user_history') }} h using (job_id)
