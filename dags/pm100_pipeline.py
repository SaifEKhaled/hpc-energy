"""PM100 pipelines.

pm100_monthly   one run per submission month: load that month's bronze
                partition, then `dbt build`. Scheduled @monthly over the
                dataset's span with catchup, so Airflow backfills May-Oct 2020
                in order; clearing a run reloads exactly that month.
pm100_pipeline  manual: full rebuild of bronze and the warehouse, then the
                model, the power-cap study, the report figures, and (if
                HPCENERGY_PG is set) the marts published to Postgres.

Airflow runs in its own environment; every task shells out to the project's
environment ($HPCENERGY_BIN) so the two dependency sets never mix. That is
the same separation you'd get with KubernetesPodOperator or DockerOperator in
production, without needing a cluster to try it.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

PROJECT = Path(__file__).resolve().parents[1]
PARAMS = {
    "raw": Param(str(PROJECT / "data" / "raw" / "job_table.parquet"), type="string"),
    "project": Param(str(PROJECT), type="string"),
}
DEFAULTS = {"retries": 1, "retry_delay": timedelta(minutes=1)}

# Fail with a readable message if the project environment isn't configured.
GUARD = 'test -x "$HPCENERGY_BIN/hpcenergy" || { echo "HPCENERGY_BIN is not set"; exit 1; }'


def step(task_id: str, cmd: str, subdir: str = "", **kw) -> BashOperator:
    """A task that runs `cmd` from the project (or one of its subdirectories)."""
    workdir = "{{ params.project }}" + (f"/{subdir}" if subdir else "")
    return BashOperator(
        task_id=task_id,
        bash_command=f'{GUARD}\ncd "{workdir}"\n{cmd}',
        env={"DBT_PROFILES_DIR": "."},
        append_env=True,
        **kw,
    )


def dbt_build(extra: str = "") -> BashOperator:
    # `dbt build` runs models and their tests in DAG order and skips downstream
    # models when a test fails, so bad data never reaches the marts.
    return step("dbt_build", f'"$HPCENERGY_BIN/dbt" build --fail-fast {extra}', "transform")


with DAG(
    dag_id="pm100_monthly",
    description="Load one submission month into bronze, then build and test the warehouse",
    start_date=datetime(2020, 5, 1),
    end_date=datetime(2020, 10, 31),
    schedule="@monthly",
    catchup=True,
    # one writer at a time: the warehouse is a single DuckDB file
    max_active_runs=1,
    default_args=DEFAULTS,
    params=PARAMS,
    tags=["hpc", "energy", "dbt"],
):
    month = "{{ data_interval_start.strftime('%Y-%m') }}"
    ingest = step(
        "ingest_month",
        f'"$HPCENERGY_BIN/hpcenergy" ingest --raw "{{{{ params.raw }}}}" '
        f"--out data/bronze --month {month}",
    )
    # incremental models only reprocess the month that was just loaded
    ingest >> dbt_build(f"--vars '{{months: [\"{month}\"]}}'")


with DAG(
    dag_id="pm100_pipeline",
    description="Full rebuild: ingest, transform, test, model, simulate, report",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    params=PARAMS,
    tags=["hpc", "energy", "dbt"],
):
    ingest = step(
        "ingest_bronze",
        '"$HPCENERGY_BIN/hpcenergy" ingest --raw "{{ params.raw }}" --out data/bronze',
    )
    build = dbt_build("--full-refresh")
    dbt_docs = step("dbt_docs", '"$HPCENERGY_BIN/dbt" docs generate', "transform")
    train = step("train_power_model", '"$HPCENERGY_BIN/hpcenergy" train')
    study = step(
        "power_cap_study",
        '"$HPCENERGY_BIN/hpcenergy" study',
        execution_timeout=timedelta(hours=1),
    )
    report = step("report_figures", '"$HPCENERGY_BIN/hpcenergy" report')
    # exit code 99 marks the task skipped when no Postgres is configured
    publish = step(
        "publish_postgres",
        '[ -n "${HPCENERGY_PG:-}" ] || exit 99\n"$HPCENERGY_BIN/hpcenergy" publish',
    )

    ingest >> build >> [dbt_docs, train, report, publish]
    train >> study
