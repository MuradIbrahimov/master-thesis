"""Measure exact EventID-document duplicate Mentions on four fixed days."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage11b"))
from download_gdelt import fetch, records

DATA = ROOT / "data/stage11b1"
OUT = ROOT / "results/11b1"
DAYS = ("20180115", "20200420", "20220224", "20240115")


def main():
    m = pd.read_csv(
        DATA / "representative_month_manifest.csv", dtype={"timestamp_utc": str}
    )
    rows = []
    for day in DAYS:
        subset = m.loc[m.timestamp_utc.str[:8].eq(day) & m.mentions_listed]
        allpairs = []
        alltriple = []
        documents = []
        windows = 0
        for row in subset.itertuples():
            try:
                blob = fetch(row.mentions_url)
            except Exception:
                continue
            windows += 1
            for line in records(blob):
                assert len(line) == 16
                allpairs.append((line[0], line[5]))
                alltriple.append((line[0], line[5], line[2]))
                documents.append(line[5])
        rows.append(
            dict(
                day=day,
                windows_retrieved=windows,
                windows_listed=len(subset),
                mention_rows=len(allpairs),
                unique_event_document_pairs=len(set(allpairs)),
                duplicate_event_document_pairs=len(allpairs) - len(set(allpairs)),
                unique_event_document_timestamp_triples=len(set(alltriple)),
                duplicate_exact_triples=len(alltriple) - len(set(alltriple)),
                unique_documents=len(set(documents)),
                repeated_document_references=len(documents) - len(set(documents)),
            )
        )
        print(day, rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "mention_duplication_audit.csv", index=False)


if __name__ == "__main__":
    main()
