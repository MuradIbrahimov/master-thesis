"""Bounded, systematic GDELT 2.0 Event/Mentions archive extraction.

The full mode samples four fixed 15-minute windows per UTC day (00, 06,
12, 18), not the complete 96-window daily stream. Counts must retain the
``sampled`` qualifier. No paid query service is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b"
BASE = "https://data.gdeltproject.org/gdeltv2/"
SLOTS = (0, 6, 12, 18)
PILOT_DAYS = ("2015-02-19", "2019-01-02", "2020-04-20", "2022-02-24", "2026-10-20")
EVENT_COLUMNS = (
    "event_id",
    "day_reported",
    "date_added_utc",
    "event_code",
    "event_root",
    "quad_class",
    "actor1_name",
    "actor2_name",
    "actor1_country",
    "actor2_country",
    "action_country",
    "action_name",
    "avg_tone",
    "num_mentions_initial",
    "source_url",
    "first_window_mention_count",
    "first_window_unique_documents",
    "first_window_avg_mention_tone",
    "file_timestamp_utc",
)
FILE_COLUMNS = (
    "file_timestamp_utc",
    "event_url",
    "mention_url",
    "event_zip_bytes",
    "mention_zip_bytes",
    "event_sha256",
    "mention_sha256",
    "all_event_rows",
    "conflict_event_rows",
    "mention_rows",
    "unique_mention_documents",
    "unique_mention_domains",
    "status",
    "error",
    "retrieved_utc",
)


def fetch(url: str, attempts: int = 3) -> bytes:
    last = None
    for i in range(attempts):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "KTU-Thesis-Stage11B/1.0"}
            )
            with urllib.request.urlopen(request, timeout=35) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(min(2**i, 4))
    raise RuntimeError(f"{url}: {last!r}")


def records(blob: bytes):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = archive.namelist()
        if len(names) != 1:
            raise ValueError(f"Expected one zipped file, found {names}")
        with archive.open(names[0]) as stream:
            for raw in stream:
                yield raw.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")


def domain(value: str) -> str:
    parsed = urlsplit(value if "://" in value else "https://" + value)
    return parsed.hostname.lower() if parsed.hostname else ""


def one(timestamp: str, keep_raw: bool = False):
    base = BASE + timestamp
    urls = (base + ".export.CSV.zip", base + ".mentions.CSV.zip")
    try:
        event_blob, mention_blob = [fetch(url) for url in urls]
        if keep_raw:
            raw_dir = DATA / "pilot_raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            (raw_dir / f"{timestamp}.export.CSV.zip").write_bytes(event_blob)
            (raw_dir / f"{timestamp}.mentions.CSV.zip").write_bytes(mention_blob)
        mentions = {}
        docs, domains = set(), set()
        mention_rows = 0
        for row in records(mention_blob):
            if len(row) != 16:
                raise ValueError(f"Mentions schema has {len(row)} fields")
            mention_rows += 1
            event_id = row[0]
            identifier = row[5]
            docs.add(identifier)
            host = domain(identifier) if row[3] == "1" else ""
            if host:
                domains.add(host)
            rec = mentions.setdefault(event_id, [0, set(), 0.0, 0])
            rec[0] += 1
            rec[1].add(identifier)
            try:
                rec[2] += float(row[13])
                rec[3] += 1
            except ValueError:
                pass
        selected = []
        all_rows = 0
        for row in records(event_blob):
            if len(row) != 61:
                raise ValueError(f"Events schema has {len(row)} fields")
            all_rows += 1
            # CAMEO verbal/material conflict; all event types form the coverage denominator.
            if row[29] not in ("3", "4"):
                continue
            m = mentions.get(row[0], [0, set(), 0.0, 0])
            selected.append(
                (
                    row[0],
                    row[1],
                    row[59],
                    row[26],
                    row[28],
                    row[29],
                    row[6],
                    row[16],
                    row[7],
                    row[17],
                    row[53],
                    row[52],
                    row[34],
                    row[31],
                    row[60],
                    m[0],
                    len(m[1]),
                    m[2] / m[3] if m[3] else "",
                    timestamp,
                )
            )
        manifest = (
            timestamp,
            urls[0],
            urls[1],
            len(event_blob),
            len(mention_blob),
            hashlib.sha256(event_blob).hexdigest(),
            hashlib.sha256(mention_blob).hexdigest(),
            all_rows,
            len(selected),
            mention_rows,
            len(docs),
            len(domains),
            "ok",
            "",
            datetime.now(timezone.utc).isoformat(),
        )
        return manifest, selected
    except Exception as exc:
        return (
            (
                timestamp,
                urls[0],
                urls[1],
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                "failed",
                repr(exc),
                datetime.now(timezone.utc).isoformat(),
            ),
            [],
        )


def timestamps(year: int, pilot: bool):
    if pilot:
        days = [
            datetime.strptime(x, "%Y-%m-%d").date()
            for x in PILOT_DAYS
            if x[:4] == str(year)
        ]
    else:
        start = max(datetime(year, 1, 1).date(), datetime(2015, 2, 19).date())
        end = min(datetime(year, 12, 31).date(), datetime(2026, 10, 26).date())
        days = [
            start + timedelta(days=i) for i in range(max(0, (end - start).days + 1))
        ]
    for day in days:
        hours = (12,) if pilot and year == 2015 else ((0, 12) if pilot else SLOTS)
        for hour in hours:
            yield f"{day:%Y%m%d}{hour:02d}0000"


def run(pilot: bool, workers: int):
    out = DATA / ("pilot" if pilot else "sampled_archive")
    out.mkdir(parents=True, exist_ok=True)
    for year in range(2015, 2027):
        candidates = list(timestamps(year, pilot))
        if not candidates:
            continue
        event_path = out / f"{year}_conflict_events.csv.gz"
        manifest_path = out / f"{year}_file_manifest.csv"
        if event_path.exists() and manifest_path.exists():
            print(f"{year}: existing complete-year checkpoint", flush=True)
            continue
        import gzip

        event_tmp = event_path.with_suffix(".tmp")
        manifest_tmp = manifest_path.with_suffix(".tmp")
        with (
            gzip.open(event_tmp, "wt", encoding="utf-8", newline="") as event_file,
            manifest_tmp.open("w", encoding="utf-8", newline="") as manifest_file,
        ):
            ew = csv.writer(event_file)
            ew.writerow(EVENT_COLUMNS)
            mw = csv.writer(manifest_file)
            mw.writerow(FILE_COLUMNS)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                # Work is bounded to one calendar year; record the outcome of every selected file.
                for i, (meta, rows) in enumerate(
                    pool.map(lambda ts: one(ts, pilot), candidates), start=1
                ):
                    mw.writerow(meta)
                    ew.writerows(rows)
                    if i % 80 == 0 or i == len(candidates):
                        print(f"{year}: {i}/{len(candidates)} windows", flush=True)
        event_tmp.replace(event_path)
        manifest_tmp.replace(manifest_path)
    summary = {
        "mode": "pilot" if pilot else "four_fixed_windows_per_utc_day",
        "slots_utc": [12] if pilot else list(SLOTS),
        "fraction_of_15_minute_windows": None if pilot else 4 / 96,
        "source": BASE,
        "codebook": "https://data.gdeltproject.org/documentation/GDELT-Event_Codebook-V2.0.pdf",
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "acquisition_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "full"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run(args.mode == "pilot", args.workers)
