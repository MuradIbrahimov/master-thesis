"""Retry the five archived 404 requests still named in the official manifest."""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage11b"))
from download_gdelt import EVENT_COLUMNS, one

OUT = ROOT / "results/11b1"
DATA = ROOT / "data/stage11b1"


def main():
    audit = pd.read_csv(
        OUT / "missing_request_audit.csv", dtype={"file_timestamp_utc": str}
    )
    audit = audit.loc[audit.manifest_status.eq("both_listed")]
    rows = []
    events = []
    for ts in audit.file_timestamp_utc:
        meta, found = one(ts)
        rows.append(
            dict(
                timestamp_utc=ts,
                retry_status=meta[12],
                retry_error=meta[13],
                recovered_conflict_rows=len(found),
            )
        )
        events.extend(found)
        print(ts, meta[12], len(found), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "listed_missing_retry.csv", index=False)
    if events:
        with gzip.open(
            DATA / "recovered_conflict_events.csv.gz",
            "wt",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(EVENT_COLUMNS)
            writer.writerows(events)


if __name__ == "__main__":
    main()
