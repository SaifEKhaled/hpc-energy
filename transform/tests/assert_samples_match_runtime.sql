-- Traces of jobs longer than 200 s should cover their runtime to within 20%.
-- In PM100, 5.5% of such jobs fall short (sensor gaps; none over-cover). They
-- are kept but flagged (has_full_trace = false). Warn if that grows past 7%.
{{ config(severity = 'warn') }}

select n_bad, n_total
from (
    select count(*) filter (where not has_full_trace) as n_bad,
           count(*) as n_total
    from {{ ref('fct_jobs') }}
    where run_time_s >= 200
)
where n_bad > 0.07 * n_total
