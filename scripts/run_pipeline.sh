#!/usr/bin/env bash
# Whole pipeline, no Airflow: bronze -> dbt build -> model -> study -> figures.
#   scripts/run_pipeline.sh [path/to/job_table.parquet]
# With no PM100 file, run on synthetic data: RAW=sample scripts/run_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

raw="${1:-${RAW:-data/raw/job_table.parquet}}"
if [[ "$raw" == "sample" ]]; then
    raw=data/raw/sample.parquet
    mkdir -p data/raw
    hpcenergy sample --out "$raw"
fi
if [[ ! -f "$raw" ]]; then
    echo "no raw file at $raw: download job_table.parquet from" \
         "https://doi.org/10.5281/zenodo.10127767 into data/raw/, or pass RAW=sample" >&2
    exit 1
fi

# every path explicit and relative to this checkout
export HPCENERGY_BRONZE="$PWD/data/bronze" HPCENERGY_DB="$PWD/data/warehouse.duckdb"
hpcenergy ingest --raw "$raw" --out "$HPCENERGY_BRONZE"
(cd transform && DBT_PROFILES_DIR=. dbt build --fail-fast --full-refresh)
hpcenergy train --db "$HPCENERGY_DB" --out results/model
hpcenergy study --db "$HPCENERGY_DB" --predictions results/model/predictions.parquet \
    --out results/sim
hpcenergy report --db "$HPCENERGY_DB" --out docs/img
if [[ -n "${HPCENERGY_PG:-}" ]]; then
    hpcenergy publish --db "$HPCENERGY_DB"
fi
