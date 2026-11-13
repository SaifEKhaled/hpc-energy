"""PM100 pipeline: bronze -> dbt (models + tests) -> model -> scheduling study.

Airflow runs in its own environment; every task shells out to the project's
environment ($HPCENERGY_BIN) so the two dependency sets never mix. That is
the same separation you'd get with KubernetesPodOperator or DockerOperator in
production, without needing a cluster to try it.

Manual trigger only: PM100 is a fixed dataset. On a live feed the ingest task
would take the run's data interval and write one month partition at a time
(ingestion is already idempotent per run).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

PROJECT = Path(__file__).resolve().parents[1]

with DAG(
    dag_id="pm100_pipeline",
    description="PM100 job power: ingest, transform, test, model, simulate",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=1)},
    params={
        "raw": Param(str(PROJECT / "data" / "raw" / "job_table.parquet"), type="string"),
        "project": Param(str(PROJECT), type="string"),
    },
    tags=["hpc", "energy", "dbt"],
) as dag:
    # Fail with a readable message if the project environment isn't configured.
    guard = 'test -x "$HPCENERGY_BIN/hpcenergy" || { echo "HPCENERGY_BIN is not set"; exit 1; }'

    def step(task_id: str, cmd: str, subdir: str = "", **kw) -> BashOperator:
        workdir = "{{ params.project }}" + (f"/{subdir}" if subdir else "")
        return BashOperator(
            task_id=task_id,
            bash_command=f'{guard}\ncd "{workdir}"\n{cmd}',
            env={"DBT_PROFILES_DIR": "."},
            append_env=True,
            **kw,
        )

    ingest = step(
        "ingest_bronze",
        '"$HPCENERGY_BIN/hpcenergy" ingest --raw "{{ params.raw }}" --out data/bronze',
    )
    # `dbt build` runs models and their tests in DAG order and skips downstream
    # models when a test fails, so bad data never reaches the marts.
    dbt_build = step("dbt_build", '"$HPCENERGY_BIN/dbt" build --fail-fast', "transform")
    dbt_docs = step("dbt_docs", '"$HPCENERGY_BIN/dbt" docs generate', "transform")
    train = step("train_power_model", '"$HPCENERGY_BIN/hpcenergy" train')
    study = step(
        "power_cap_study",
        '"$HPCENERGY_BIN/hpcenergy" study',
        execution_timeout=timedelta(hours=1),
    )
    report = step("report_figures", '"$HPCENERGY_BIN/hpcenergy" report')

    ingest >> dbt_build >> [dbt_docs, train, report]
    train >> study
