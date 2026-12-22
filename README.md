# hpc-energy

[![ci](https://github.com/SaifEKhaled/hpc-energy/actions/workflows/ci.yml/badge.svg)](https://github.com/SaifEKhaled/hpc-energy/actions/workflows/ci.yml)

A data pipeline and analysis of real supercomputer power data: **231,238 jobs and
65 million 20-second power samples** from CINECA's Marconi100 (the PM100 dataset,
May to October 2020). The pipeline answers four questions:

1. Where does the energy of an HPC machine go?
2. Can you predict how much power a job will draw *at the moment it is submitted*?
3. What is that prediction worth to a scheduler running under a power cap?
4. Does predicting runtime, instead of trusting the requested limit, help backfill?

Python, DuckDB, dbt, LightGBM, Airflow, Postgres, Docker. Everything runs on a
laptop: the full build over 65M rows takes about 15 seconds.

**At a glance**

- Idempotent bronze ingestion (staging + swap), monthly partitions, an `@monthly`
  Airflow backfill that matches the full rebuild row for row.
- 12 dbt models and 35 data tests, an incremental model, enforced contracts on the
  marts; the tests caught three real data problems (below).
- Marts published to Postgres with an atomic schema swap, for dashboards.
- Power prediction at submission: 115 W MAE vs 155 W for the request-only
  baseline, and a scheduling replay showing a P90 bound cuts queue waits 36x
  vs nameplate budgeting under a 70% power cap.
- Runtime prediction for backfill: planning with predicted runtimes instead of
  requested limits cuts mean wait 2.5x under a 60% cap (15.1 h to 6.0 h),
  wide jobs included.
- CI runs lint, unit tests, the whole pipeline on synthetic data, the DAG in a
  real Airflow, both Docker images, and the Postgres publish.

```
raw parquet (287 MB, nested lists)
  └─ hpcenergy ingest ─────────── bronze: jobs + exploded power samples, partitioned by month
      └─ dbt build ────────────── staging → intermediate → marts, 12 models, 35 tests
          ├─ hpcenergy train ──── power and runtime models, time-split evaluation vs baselines
          │   └─ hpcenergy study ─ FCFS + EASY backfill replay under a power cap,
          │                        planned with limits or with predicted runtimes
          ├─ hpcenergy report ─── figures below
          └─ hpcenergy publish ── marts to Postgres (staging schema, then swap)
  all orchestrated by dags/pm100_pipeline.py (Airflow 3)
```

## 1. Where the energy goes

![energy by outcome](docs/img/energy_by_outcome.png)

**Jobs that hit their time limit are 3.8% of jobs and 22% of the energy** (262 MWh
of 1,169). A timeout runs to the full requested limit by definition, so each one
is expensive. Not all of that is waste: some codes checkpoint and run to the limit
on purpose, and the data can't tell those apart from jobs that simply hung.

![GPU use](docs/img/gpu_idle.png)

**About a fifth of allocated GPU-hours look idle.** Node power minus CPU and memory
power is mostly the four V100s per node. On CPU-only jobs that remainder sits at a
median of 429 W per node (4,087 reference jobs): that is the "GPUs doing nothing"
level. GPU jobs that stay within 60 W of it account for 1.06M of 5.19M GPU-hours,
and ten users hold 39% of those. This is a heuristic, not ground truth: a job
could be memory-bound on the GPU at low power. But it's the kind of signal a centre
can follow up with users, and the threshold is a dbt variable.

![power timeline](docs/img/power_timeline.png)

Measured draw of the jobs in the dataset: 328 kW on average, 895 kW peak. The
gaps are days with no power data for exclusive jobs in PM100. This is not the
whole machine: PM100 only contains jobs that had their nodes to themselves.

![runtime usage](docs/img/runtime_usage.png)

**Jobs use 16% of the node-hours they reserve.** The median completed job runs
for 2.8% of its time limit. That matters because the scheduler plans backfill
around the *limit*: a job asking for 24 hours blocks a 24-hour hole in the plan
even if it finishes in 40 minutes. 39% of all jobs run for under a minute, and
41k "completed" jobs ran for about one second on a 24-hour limit; two users
submitted 95% of those, which looks like scripted submissions that exit
immediately. They cost almost no energy (185 kWh) but every one goes through
the scheduler.

## 2. Predicting power at submission

Target: mean power per node, which ranges from ~430 W (GPUs idle) to over 1.5 kW.
Total job power is that times the node count, which is known at submission.

The setup is where most projects like this go wrong, so:

- **Time split, not a random one.** Train on May to July, early-stop on August,
  test on September to October (29,228 jobs). A random split puts a user's
  future jobs in the training set.
- **Only features available at submission.** The resource request, plus the user's
  history built in dbt with an ASOF join on `end_time < submit_time`: only jobs
  that had *finished* before the submission count. A dbt test asserts it.
- **Baselines an operator could actually run.**

| predictor | MAE (W/node) | MAPE |
|---|---|---|
| global median | 158 | 18.4% |
| median by requested GPUs per node | 155 | 18.2% |
| user's history (same job shape, else any) | 119 | 15.3% |
| LightGBM, request + history | **115** | **14.4%** |

![prediction](results/model/prediction.png)

The honest reading: **the request tells you almost nothing, the user's history tells
you most of it, and gradient boosting adds about 3.5% on top of a one-line rule.**
The predictions also compress toward the middle (the horizontal band in the
scatter), because many jobs from the same user draw very different power.
Only 23 test jobs came from users with no history, too few to say anything
about cold start.

A second model predicts the 90th percentile. It covers 87.3% of test jobs instead
of 90%: user behaviour drifted between the August tuning month and the test months.

I tried fixing that with a rolling conformal offset ([conformal.py](src/hpcenergy/conformal.py)):
at each submission, add the 90% conformal quantile of (measured - P90) over the
last 2,000 jobs that had already finished.

| P90 bound | coverage | mean margin over the median |
|---|---|---|
| as trained | 87.3% | 187 W |
| + conformal offset | 89.2% | 209 W |

Close, not exactly 90%: jobs from the same user come in bursts, so they aren't
exchangeable. Window size (500 to 10,000) barely changes it.

## 3. What a prediction is worth: a power-capped scheduler

`hpcenergy study` replays all 88,837 jobs submitted in the test window through
first-come-first-served scheduling with EASY backfill, on Marconi100's 980 nodes,
with a facility power cap as a second resource. The scheduler only knows what a real
one would: requested time limits (jobs actually end at their real runtime) and a
power *estimate* per job. The simulated machine draws each job's *measured* power.

![power cap study](results/sim/power_cap_study.png)

At a cap of 70% of the uncapped peak (632 kW):

| power estimate the scheduler uses | mean wait | time over the cap |
|---|---|---|
| nameplate (99th percentile, 1,295 W/node) | 81 h | 0% |
| median by requested GPUs | 10 min | 19.4% |
| ML median | 35 min | 15.9% |
| **ML 90th percentile** | **2.3 h** | **0.02%** |
| ML 90th percentile, conformal | 2.9 h | 0% |
| oracle (true power) | 44 min | 0% |

The usual safe choice, budgeting every node at near-maximum power, never breaks
the cap, but it leaves 22% of the cap unused and the queue becomes unusable.
Median estimates, ML or not, keep queues short because they break the cap a
fifth of the time. The P90 model keeps to the cap and waits 36x less than the
nameplate budget. That's where the prediction earns its keep, much more than
the 4-watt MAE gain suggests: what matters for capping is a calibrated upper
bound, not a better average.

The conformal version didn't help the scheduler though: waits went up at every
cap (2.3 → 2.9 h at 70%) and at 60% it went over the cap slightly more often.
The cap is on the total of all running jobs, and summing per-job P90s already
over-budgets that total, which is why the raw P90 almost never breaks the cap.

Budgeting the total instead (ML median × k, with k the smallest value that keeps
an August replay under the cap 99.9% of the time) was mixed: 12-29% shorter waits
than P90 at the 70% and 60% caps, but over the cap more often than in August
(0.36% at 90%) and slower at 80%. k tuned on one month doesn't carry over well
enough, so P90 is still the simpler choice. All rows are in
[power_cap_study.csv](results/sim/power_cap_study.csv).

Simplifications, so nobody has to dig for them: each job draws its mean power
for its whole run, so short spikes above the mean are invisible to the
"time over cap" number. There is one queue with no priorities or fair-share.
Backfill looks 100 jobs deep. Only PM100's exclusive jobs are replayed.

## 4. Planning backfill with predicted runtimes

EASY backfill only lets a job jump the queue if it will finish before the head
job's reservation, and it decides that from requested limits. Users here ask
for about 9.5x the time they use, so the scheduler sees fewer holes than there
are. `hpcenergy train` also fits a runtime model (log runtime, L1 loss), with
three new dbt features: the user's last runtime, the mean of their last two, and
the mean log runtime of their past jobs with the same shape.

On its own LightGBM did not beat the classic estimate from Tsafrir et al. (2007),
the mean of the user's last two runtimes. Boosting *from* that estimate (it is the
initial score, the trees learn the correction) did. Test set, Sep-Oct, all
88,837 jobs:

| runtime estimate | mean \|log2 error\| | within 2x | MAE |
|---|---|---|---|
| requested limit | 8.07 | 11% | 13.2 h |
| user's mean used fraction x limit | 4.59 | 28% | 1.43 h |
| mean of the user's last two runtimes | 1.81 | 58% | 1.39 h |
| **LightGBM from that estimate** | **1.64** | 55% | **1.19 h** |

The simulator then plans backfill with each estimate. A job that runs past its
estimate is assumed to run to its limit from then on, so a bad guess delays the
head job's reservation but can't make the scheduler start a job that doesn't fit.
Power is budgeted with the ML P90 as in section 3.

![backfill study](results/sim/backfill_study.png)

| cap | limit | last two | ML runtime | oracle (actual runtime) |
|---|---|---|---|---|
| none | 7.8 min | 6.9 min | 7.0 min | 7.4 min |
| 70% | 2.3 h | 1.6 h | **1.4 h** | 2.2 h |
| 60% | 15.1 h | **5.7 h** | 6.0 h | 13.0 h |

Without a cap the queue is short anyway and it hardly matters. Under a cap,
predicted runtimes cut waits by 1.6x at 70% and 2.5x at 60%. Jobs with 16 or more
nodes, the ones backfill could starve, wait less too: 15.7 h to 10.6 h at 60%.

The surprise is the oracle: knowing every runtime exactly helps far less than the
predictions. This is a known effect (Mu'alem and Feitelson 2001, Tsafrir et al.
2007). The predictions underestimate 47% of jobs, and those jobs backfill earlier
than they "should", which pushes the schedule towards shortest-job-first. Exact
runtimes give an accurate but more conservative schedule. Better accuracy isn't
the goal by itself here.

Total energy predicted entirely at submission (power and runtime both
predicted) comes out 45% low, 210 vs 381 MWh, because the runtime model predicts
a median in log space, which is well below the mean for skewed runtimes. That's
fine for backfill but not for an energy budget, which would need a model of the
mean. All rows are in [backfill_study.csv](results/sim/backfill_study.csv).

## What the data tests caught

The dbt tests weren't decoration; they found three real problems.

- **The three power sensors aren't aligned.** The first version zipped node, CPU
  and memory power lists by position. A not-null test failed on 1.1M rows: in
  11.6% of jobs the lists have different lengths, because the sensors drop
  samples independently, so the k-th CPU sample isn't the same 20 s window as the
  k-th node sample. Node power is now the only time series; CPU and memory are
  used as per-job averages.
- **Some traces miss nodes.** A range test flagged a 162-node job averaging 3.5 W
  per node. 69 jobs fall below 250 W/node, which is impossible for a powered
  node (idle draw is above 300 W). They're flagged `power_trace_suspect`.
- **Sensor gaps.** 5.5% of jobs longer than 200 s have traces that cover less than
  80% of their runtime. They're flagged `has_full_trace = false` and kept out of
  model training. A test warns if the rate goes above 7%.

Also worth knowing: 71,722 jobs are COMPLETED but exited on signal 15 (SIGTERM).

## Running it

You need the PM100 job table, `job_table.parquet` (~290 MB), from Zenodo:
<https://doi.org/10.5281/zenodo.10127767>. Put it in `data/raw/`.

```bash
pip install -e ".[dev]"
hpcenergy ingest                    # ~25 s, ~1 GB RAM
cd transform && DBT_PROFILES_DIR=. dbt build && cd ..   # ~15 s
hpcenergy train                     # ~7 s
hpcenergy study                     # ~2 min
hpcenergy report
```

To serve the marts from Postgres (for Metabase or any BI tool):

```bash
hpcenergy publish --pg postgresql://user:pw@host/db    # or set HPCENERGY_PG
```

It copies the six marts into `analytics_staging`, adds primary keys, checks row
counts, then drops `analytics` and renames the staging schema in one
transaction. Dashboards see the old marts or the new ones, never a half-loaded
table, and a failed publish leaves the old ones in place (tested). 231k rows
take about 5 s.

Or in Docker (data stays on the host in `./data`):

```bash
docker compose run --rm pipeline                 # whole pipeline, once
RAW=sample docker compose run --rm pipeline      # same, on synthetic data
docker compose up airflow                        # Airflow UI on localhost:8080
docker compose --profile dashboard up -d         # Postgres + Metabase on localhost:3000
HPCENERGY_PG=postgresql://hpc:hpc@postgres/hpcenergy docker compose run --rm pipeline
```

The Airflow image keeps the project in its own virtualenv and points the DAGs
at it, so Airflow's pinned dependencies and dbt's never have to agree. CI
builds both images and runs the pipeline in each, the second time as a full
Airflow DAG run.

Or through Airflow, from a separate environment:

```bash
export AIRFLOW__CORE__DAGS_FOLDER=$PWD/dags HPCENERGY_BIN=/path/to/project/env/bin
airflow db migrate && airflow dags test pm100_pipeline
```

There are two DAGs. `pm100_pipeline` is the manual full rebuild above.
`pm100_monthly` loads one submission month per run (`hpcenergy ingest --month
2020-07`) and rebuilds the warehouse, scheduled `@monthly` over May to October
2020 with catchup, the way it would run against a live accounting feed.
Backfilling all six months through it from an empty bronze layer gives
partitions that are row-for-row identical (by hash) to the full rebuild, and
`dbt build` passes 47/47.

No data? `hpcenergy sample` writes a synthetic file with the exact raw schema. CI
runs the whole chain on it (ingest, every dbt model and test, model, study),
plus ruff, the unit tests, and an import check of the DAG in a real Airflow 3.

## Layout

```
src/hpcenergy/   ingest.py (bronze), model.py (power), runtime.py, sim.py (scheduler),
                 study.py, report.py, conformal.py, publish.py (Postgres)
transform/       dbt project: models/{staging,intermediate,marts}, tests/, macros/
dags/            Airflow DAG
tests/           ingestion idempotency, scheduler behaviour, runtime baselines, conformal, publish
results/         model metrics and plots, power-cap and backfill study tables
```

Ingestion is idempotent: each table (or, with `--month`, each partition) is
written to a staging directory and swapped in when complete, so a crash leaves
the previous version intact and rerunning a month replaces exactly that month.
DuckDB's own `OVERWRITE` left stale partitions behind. One month takes ~4 s.

## Engineering notes

- `int_user_history` would naively be an O(n²) self-join (every job against all of
  the user's earlier jobs). It's a window over each user's jobs in end-time order,
  then an ASOF join. Ties need care: several jobs can end in the same second, and
  the join must pick the row that has seen all of them.
- `int_job_power` (the 65M-row aggregate) is an incremental model that
  replaces whole submission months (delete+insert on `submit_month`); the
  monthly DAG passes the month it just loaded. It works, and CI checks that
  reloading a month gives the same table as a full build. But it doesn't pay
  off here: one month takes 0.5 s instead of 1.0 s, and the whole `dbt build` goes
  from 9.8 s to 9.2 s, because DuckDB aggregates 65M rows in about a second. At
  this size the simpler full rebuild is the better choice. The incremental
  path would start to matter at roughly 100x the data, or with an engine
  where a full scan costs money. (The two results differ only in
  `std_node_w`, by 3e-14 W: floating-point summation order.)
- The marts have enforced dbt contracts (column names and types, plus primary
  keys on `fct_jobs` and `dim_users`), because the model, the study and the
  report read them. If a change makes `run_time_s` an INTEGER instead of a
  BIGINT, the build stops before touching the table:

  ```
  | column_name | definition_type | contract_type | mismatch_reason    |
  | run_time_s  | BIGINT          | INTEGER       | data type mismatch |
  ```
- LightGBM with all 20 threads of this hybrid laptop CPU took 6.5 minutes. With 8
  threads it takes 6.5 seconds.
- Reproducibility took two fixes. LightGBM's `deterministic` mode alone wasn't
  enough: after a warehouse rebuild the test MAE moved from 116.3 to 115.4 W,
  because DuckDB doesn't promise row order and jobs submitted in the same
  second came back shuffled. Training data is now ordered by
  `(submit_time, job_id)`, and two rebuilds give byte-identical metrics.

## Next steps

- A runtime model of the mean (or a quantile tuned for totals), so energy can
  be budgeted at submission and not only scheduled.
- Use the per-job power *profile*, not just the mean, in the simulation, to see
  how much headroom spikes really need.
- Tune the total-power margin on a rolling window instead of one fixed month.

## Data

PM100: F. Antici, M. Seyedkazemi Ardebili, A. Bartolini, Z. Kiziltan, *PM100: A Job
Power Consumption Dataset of a Large-scale Production HPC System*, SC-W 2023.
Derived from the M100 dataset (Borghesi et al., Scientific Data 2023). The data
isn't redistributed in this repository.
