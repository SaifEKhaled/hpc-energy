-- Energy in the facility timeline must match the sum over jobs (within 0.5%):
-- catches double counting or dropped samples in the time bucketing.
with a as (select sum(energy_kwh) as kwh from {{ ref('fct_jobs') }}),
     b as (select sum(mean_kw * n_ticks * {{ var('sample_seconds') }} / 3600.0) as kwh
           from {{ ref('mart_power_timeline') }})
select a.kwh as jobs_kwh, b.kwh as timeline_kwh
from a, b
where abs(a.kwh - b.kwh) > 0.005 * a.kwh
