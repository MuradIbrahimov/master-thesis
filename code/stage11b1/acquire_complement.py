"""Retrieve manifest-listed 03/09/15/21 UTC windows to form an eight-window sample."""

from __future__ import annotations

import argparse
import csv
import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from acquire_months import process
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage11b"))
from download_gdelt import EVENT_COLUMNS

DATA = ROOT / "data/stage11b1"
ARCH = DATA / "complement_archive"
ARCH.mkdir(parents=True, exist_ok=True)


def main(workers):
    d = pd.read_csv(DATA / "complement_manifest.csv", dtype={"timestamp_utc": str})
    for year, frame in d.groupby(d.timestamp_utc.str[:4], sort=True):
        event_file = ARCH / f"{year}_conflict_events.csv.gz"
        ledger_file = ARCH / f"{year}_file_ledger.csv"
        if event_file.exists() and ledger_file.exists():
            print(year, "checkpoint exists", flush=True)
            continue
        event_tmp = event_file.with_suffix(".tmp")
        ledger_tmp = ledger_file.with_suffix(".tmp")
        with (
            gzip.open(event_tmp, "wt", encoding="utf-8", newline="") as ef,
            ledger_tmp.open("w", encoding="utf-8", newline="") as lf,
        ):
            ew = csv.writer(ef)
            ew.writerow(EVENT_COLUMNS)
            lw = csv.DictWriter(
                lf,
                fieldnames=[
                    "timestamp_utc",
                    "status",
                    "error",
                    "all_event_rows",
                    "conflict_event_rows",
                    "mention_rows",
                    "unique_mention_documents",
                    "unique_mention_domains",
                    "event_duplicates_within_file",
                    "event_bytes",
                    "mention_bytes",
                ],
            )
            lw.writeheader()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, (meta, rows) in enumerate(
                    pool.map(process, frame.itertuples(index=False)), 1
                ):
                    lw.writerow(meta)
                    ew.writerows(rows)
                    if i % 192 == 0 or i == len(frame):
                        print(year, i, len(frame), flush=True)
        event_tmp.replace(event_file)
        ledger_tmp.replace(ledger_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=28)
    main(parser.parse_args().workers)
