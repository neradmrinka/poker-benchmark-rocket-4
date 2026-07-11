#!/usr/bin/env python3
"""Sync the released Poker44 training benchmark into ``data/benchmark``.

Usage:
    python scripts/fetch_benchmark.py            # backfill + refresh latest
    python scripts/fetch_benchmark.py --start 2026-06-01 --end 2026-07-11
    python scripts/fetch_benchmark.py --latest-only   # just today's release
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from poker44_ml.benchmark_data import (  # noqa: E402
    EARLIEST_SOURCE_DATE,
    latest_source_date,
    sync_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch released Poker44 benchmark data")
    parser.add_argument("--start", default=None, help="earliest sourceDate (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="latest sourceDate (YYYY-MM-DD)")
    parser.add_argument("--latest-only", action="store_true", help="only fetch the latest release")
    args = parser.parse_args()

    if args.latest_only:
        latest = latest_source_date()
        if not latest:
            print("[fetch] could not resolve latest source date")
            return 1
        args.start = args.end = latest

    print(f"[fetch] api backfill range: {args.start or EARLIEST_SOURCE_DATE} .. {args.end or 'latest'}")
    summary = sync_benchmark(REPO_ROOT, start=args.start, end=args.end)
    print(
        f"[fetch] downloaded={len(summary['downloaded'])} "
        f"skipped={len(summary['skipped'])} empty={len(summary['empty'])} "
        f"new_records={summary['total_records']}"
    )
    if summary["downloaded"]:
        print(f"[fetch] new/updated dates: {summary['downloaded']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
