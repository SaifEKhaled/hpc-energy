-- Per-job aggregates of the node power trace. Energy integrates the 20 s
-- samples as a step function: E = sum(P) * 20 s.
--
-- Incremental by submission month, the bronze partition key: a run replaces
-- whole months (delete+insert on submit_month), so reloading a month in
-- bronze and rerunning gives the same table as a full refresh.
--   dbt build --vars '{months: ["2020-07"]}'   rebuild these months
--   dbt build                                  rebuild the latest month and
--                                              anything newer than the table
--   dbt build --full-refresh                   everything

{{ config(
    materialized='incremental',
    incremental_strategy='delete+insert',
    unique_key='submit_month',
) }}

select
    job_id,
    submit_month,
    count(*)                                            as n_samples,
    sum(node_w) * {{ var('sample_seconds') }} / 3.6e6   as energy_kwh,
    avg(node_w)                                         as mean_node_w,
    max(node_w)                                         as peak_node_w,
    quantile_cont(node_w, 0.95)                         as p95_node_w,
    stddev_pop(node_w)                                  as std_node_w
from {{ source('bronze', 'power') }}
{% if is_incremental() %}
  {% set months = var('months', none) %}
  {% if months %}
where submit_month in ({% for m in months %}'{{ m }}'{{ ", " if not loop.last }}{% endfor %})
  {% else %}
-- the latest month may still be filling up on a live feed, so redo it
where submit_month >= (select coalesce(max(submit_month), '') from {{ this }})
  {% endif %}
{% endif %}
group by job_id, submit_month
