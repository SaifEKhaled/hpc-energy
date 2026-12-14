"""Command line entry point: `hpcenergy <step>`."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hpcenergy")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="raw PM100 parquet -> bronze layer")
    p.add_argument("--raw", type=Path, default=DATA / "raw" / "job_table.parquet")
    p.add_argument("--out", type=Path, default=DATA / "bronze")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--month", default=None,
                   help="rebuild only this submission month (YYYY-MM)")

    p = sub.add_parser("sample", help="write a small synthetic raw file (CI, tests)")
    p.add_argument("--out", type=Path, default=DATA / "raw" / "sample.parquet")
    p.add_argument("--jobs", type=int, default=3000)

    p = sub.add_parser("train", help="fit and evaluate the power model")
    p.add_argument("--db", type=Path, default=DATA / "warehouse.duckdb")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "model")

    p = sub.add_parser("study", help="power-capped scheduling replay of the test window")
    p.add_argument("--db", type=Path, default=DATA / "warehouse.duckdb")
    p.add_argument("--predictions", type=Path,
                   default=ROOT / "results" / "model" / "predictions.parquet")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "sim")

    p = sub.add_parser("publish", help="copy the marts to Postgres (atomic schema swap)")
    p.add_argument("--db", type=Path, default=DATA / "warehouse.duckdb")
    p.add_argument("--pg", default=os.environ.get("HPCENERGY_PG", ""),
                   help="libpq connection string, e.g. postgresql://user:pw@host/db")
    p.add_argument("--schema", default="analytics")

    p = sub.add_parser("report", help="README figures from the marts")
    p.add_argument("--db", type=Path, default=DATA / "warehouse.duckdb")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "img")

    args = ap.parse_args(argv)
    if args.cmd == "ingest":
        from .ingest import build_bronze

        build_bronze(args.raw, args.out, args.threads, args.month)
    elif args.cmd == "sample":
        from .synthetic import write_sample

        write_sample(args.out, args.jobs)
    elif args.cmd == "train":
        import json

        from .model import evaluate

        res = evaluate(args.db, args.out)
        print(json.dumps({k: res[k] for k in ("n_train", "n_test", "metrics", "p90_coverage",
                                              "test_energy_mwh")}, indent=2))
    elif args.cmd == "study":
        from .study import run_study

        run_study(args.db, args.predictions, args.out)
    elif args.cmd == "publish":
        from .publish import publish

        if not args.pg:
            ap.error("give --pg or set HPCENERGY_PG")
        for table, n in publish(args.db, args.pg, args.schema).items():
            print(f"{args.schema}.{table}: {n} rows")
    elif args.cmd == "report":
        from .report import make_figures

        make_figures(args.db, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
