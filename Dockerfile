# Two images from one file:
#   app      the project alone: `docker run ... hpc-energy` runs the whole pipeline
#   airflow  Airflow 3 with the project in its own venv, so the DAGs' tasks shell
#            out to $HPCENERGY_BIN exactly as they do outside containers
#
#   docker compose run --rm pipeline       one-shot pipeline
#   docker compose up airflow              Airflow UI on localhost:8080

FROM python:3.12-slim AS app
# LightGBM needs OpenMP at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# editable, so the CLI's default paths resolve inside /app (data/, results/)
RUN pip install --no-cache-dir -e .
COPY transform ./transform
COPY dags ./dags
COPY scripts ./scripts
ENV DBT_PROFILES_DIR=/app/transform
ENTRYPOINT ["scripts/run_pipeline.sh"]


FROM apache/airflow:3.0.6-python3.12 AS airflow
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir /opt/hpcenergy && chown airflow:root /opt/hpcenergy
COPY --chown=airflow:root . /opt/project
USER airflow
# the project gets its own venv: Airflow's pinned dependencies and dbt's
# never have to agree
RUN python -m venv /opt/hpcenergy \
    && /opt/hpcenergy/bin/pip install --no-cache-dir -e /opt/project
ENV HPCENERGY_BIN=/opt/hpcenergy/bin \
    AIRFLOW__CORE__DAGS_FOLDER=/opt/project/dags \
    AIRFLOW__CORE__LOAD_EXAMPLES=False
