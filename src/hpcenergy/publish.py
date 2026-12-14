"""Publish the marts to Postgres for dashboards: load a staging schema, then swap it in."""

from __future__ import annotations

from pathlib import Path

import duckdb
import psycopg

MARTS = ("fct_jobs", "dim_users", "mart_energy_by_outcome", "mart_gpu_idle",
         "mart_power_timeline", "mart_runtime_usage")
PRIMARY_KEYS = {"fct_jobs": "job_id", "dim_users": "user_id"}


def publish(db: Path, pg_url: str, schema: str = "analytics") -> dict[str, int]:
    staging = f"{schema}_staging"
    with psycopg.connect(pg_url, autocommit=True) as pg:
        pg.execute(f"DROP SCHEMA IF EXISTS {staging} CASCADE")
        pg.execute(f"CREATE SCHEMA {staging}")

        con = duckdb.connect()
        con.execute(f"ATTACH '{db}' AS wh (READ_ONLY)")
        con.execute("INSTALL postgres; LOAD postgres;")
        con.execute(f"ATTACH '{pg_url}' AS pg (TYPE postgres)")
        counts = {}
        for t in MARTS:
            con.execute(f"CREATE TABLE pg.{staging}.{t} AS SELECT * FROM wh.main.{t}")
            counts[t] = con.execute(f"SELECT count(*) FROM wh.main.{t}").fetchone()[0]
        con.close()

        for t, key in PRIMARY_KEYS.items():
            pg.execute(f"ALTER TABLE {staging}.{t} ADD PRIMARY KEY ({key})")
        for t, n in counts.items():
            got = pg.execute(f"SELECT count(*) FROM {staging}.{t}").fetchone()[0]
            if got != n:
                raise RuntimeError(f"{t}: {got} rows in Postgres, {n} in the warehouse")

        # readers see the old schema or the new one, never a mix
        with pg.transaction():
            pg.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            pg.execute(f"ALTER SCHEMA {staging} RENAME TO {schema}")
    return counts
