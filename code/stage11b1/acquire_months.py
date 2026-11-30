"""Download four predetermined complete-window months from official manifest URLs."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage11b"))
from download_gdelt import (
    EVENT_COLUMNS,
    domain,
    fetch,
    records,
)  # archived parser, read-only reuse

DATA = ROOT / "data/stage11b1"
ARCH = DATA / "full_months"
ARCH.mkdir(parents=True, exist_ok=True)


def process(row):
    ts = str(row.timestamp_utc)
    urls = (row.export_url, row.mentions_url)
    if not row.both_listed:
        return dict(
            timestamp_utc=ts,
            status="not_in_official_manifest",
            error="",
            all_event_rows=0,
            conflict_event_rows=0,
            mention_rows=0,
            unique_mention_documents=0,
            unique_mention_domains=0,
            event_duplicates_within_file=0,
            event_bytes=0,
            mention_bytes=0,
        ), []
    try:
        event_blob, mention_blob = [fetch(url) for url in urls]
        for kind, blob, expected in (
            ("export", event_blob, row.export_md5_manifest),
            ("mentions", mention_blob, row.mentions_md5_manifest),
        ):
            digest = hashlib.md5(blob).hexdigest()
            if digest.lower() != str(expected).lower():
                raise ValueError(f"{kind} MD5 mismatch {digest} != {expected}")
        mentions = {}
        docs, domains = set(), set()
        mention_rows = 0
        for m in records(mention_blob):
            if len(m) != 16:
                raise ValueError(f"Mentions schema {len(m)}")
            mention_rows += 1
            ident = m[5]
            docs.add(ident)
            host = domain(ident) if m[3] == "1" else ""
            if host:
                domains.add(host)
            rec = mentions.setdefault(m[0], [0, set(), 0.0, 0])
            rec[0] += 1
            rec[1].add(ident)
            try:
                rec[2] += float(m[13])
                rec[3] += 1
            except ValueError:
                pass
        selected, seen = [], set()
        all_rows, duplicates = 0, 0
        for e in records(event_blob):
            if len(e) != 61:
                raise ValueError(f"Event schema {len(e)}")
            all_rows += 1
            if e[0] in seen:
                duplicates += 1
            else:
                seen.add(e[0])
            if e[29] not in ("3", "4"):
                continue
            m = mentions.get(e[0], [0, set(), 0.0, 0])
            selected.append(
                (
                    e[0],
                    e[1],
                    e[59],
                    e[26],
                    e[28],
                    e[29],
                    e[6],
                    e[16],
                    e[7],
                    e[17],
                    e[53],
                    e[52],
                    e[34],
                    e[31],
                    e[60],
                    m[0],
                    len(m[1]),
                    m[2] / m[3] if m[3] else "",
                    ts,
                )
            )
        meta = dict(
            timestamp_utc=ts,
            status="ok",
            error="",
            all_event_rows=all_rows,
            conflict_event_rows=len(selected),
            mention_rows=mention_rows,
            unique_mention_documents=len(docs),
            unique_mention_domains=len(domains),
            event_duplicates_within_file=duplicates,
            event_bytes=len(event_blob),
            mention_bytes=len(mention_blob),
        )
        return meta, selected
    except Exception as exc:
        return dict(
            timestamp_utc=ts,
            status="failed",
            error=repr(exc),
            all_event_rows=0,
            conflict_event_rows=0,
            mention_rows=0,
            unique_mention_documents=0,
            unique_mention_domains=0,
            event_duplicates_within_file=0,
            event_bytes=0,
            mention_bytes=0,
        ), []


def main(workers):
    manifest = pd.read_csv(
        DATA / "representative_month_manifest.csv", dtype={"timestamp_utc": str}
    )
    for month, frame in manifest.groupby("month", sort=True):
        event_file = ARCH / f"{month}_conflict_events.csv.gz"
        ledger_file = ARCH / f"{month}_file_ledger.csv"
        if event_file.exists() and ledger_file.exists():
            print(month, "checkpoint exists", flush=True)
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
                        print(month, i, len(frame), flush=True)
        event_tmp.replace(event_file)
        ledger_tmp.replace(ledger_file)
    (ARCH / "retrieval_completed_utc.txt").write_text(
        datetime.now(timezone.utc).isoformat(), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=28)
    main(parser.parse_args().workers)
