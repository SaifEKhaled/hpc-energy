"""Command line entry point: `hpcenergy <step>`."""

from __future__ import annotations

import argparse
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

    p = sub.add_parser("sample", help="write a small synthetic raw file (CI, tests)")
    p.add_argument("--out", type=Path, default=DATA / "raw" / "sample.parquet")
    p.add_argument("--jobs", type=int, default=3000)

    args = ap.parse_args(argv)
    if args.cmd == "ingest":
        from .ingest import build_bronze

        build_bronze(args.raw, args.out, args.threads)
    elif args.cmd == "sample":
        from .synthetic import write_sample

        write_sample(args.out, args.jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
