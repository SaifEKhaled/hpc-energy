import os

import duckdb
import psycopg
import pytest

from hpcenergy.publish import MARTS, publish

PG = os.environ.get("HPCENERGY_TEST_PG")
pytestmark = pytest.mark.skipif(not PG, reason="set HPCENERGY_TEST_PG to a scratch database")


def warehouse(path, n_jobs, marts=MARTS):
    con = duckdb.connect(str(path))
    for t in marts:
        key = {"fct_jobs": "job_id", "dim_users": "user_id"}.get(t, "id")
        con.execute(f"CREATE OR REPLACE TABLE {t} AS SELECT range AS {key}, range * 1.5 AS x "
                    f"FROM range({n_jobs})")
    con.close()


def rows(table, schema="test_analytics"):
    with psycopg.connect(PG) as c:
        return c.execute(f"SELECT count(*) FROM {schema}.{table}").fetchone()[0]


def test_publish_replaces_and_is_repeatable(tmp_path):
    db = tmp_path / "w.duckdb"
    warehouse(db, 10)
    publish(db, PG, "test_analytics")
    warehouse(db, 25)
    publish(db, PG, "test_analytics")
    assert rows("fct_jobs") == 25
    with psycopg.connect(PG) as c:
        pk = c.execute("SELECT count(*) FROM information_schema.table_constraints WHERE "
                       "table_schema = 'test_analytics' AND constraint_type = 'PRIMARY KEY'")
        assert pk.fetchone()[0] == 2


def test_failed_publish_leaves_the_old_schema(tmp_path):
    db = tmp_path / "w.duckdb"
    warehouse(db, 10)
    publish(db, PG, "test_analytics")
    broken = tmp_path / "broken.duckdb"
    warehouse(broken, 99, marts=MARTS[:-1])
    with pytest.raises(duckdb.Error):
        publish(broken, PG, "test_analytics")
    assert rows("fct_jobs") == 10
