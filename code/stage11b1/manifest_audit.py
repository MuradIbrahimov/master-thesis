"""Audit the official GDELT 2.0 master file list before requesting files."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b1"
OUT = ROOT / "results/11b1"
OUT.mkdir(parents=True, exist_ok=True)
PATTERN = re.compile(r"/(\d{14})\.(export|mentions)\.CSV\.zip$")
MONTHS = ("201801", "202004", "202202", "202401")  # fixed before examining outcomes


def main():
    found = {}
    with (DATA / "masterfilelist.txt").open(
        encoding="utf-8", errors="replace"
    ) as handle:
        for line in handle:
            fields = line.strip().split()
            if len(fields) != 3:
                continue
            match = PATTERN.search(fields[2])
            if match:
                timestamp, kind = match.groups()
                found.setdefault(timestamp, {})[kind] = dict(
                    bytes=int(fields[0]),
                    md5=fields[1],
                    url=fields[2].replace("http://", "https://", 1),
                )
    old = pd.concat(
        [
            pd.read_csv(path, dtype={"file_timestamp_utc": str})
            for path in sorted(
                glob.glob(
                    str(ROOT / "data/stage11b/sampled_archive/*_file_manifest.csv")
                )
            )
        ],
        ignore_index=True,
    )
    missing = old.loc[
        old.status.ne("ok"), ["file_timestamp_utc", "event_url", "mention_url", "error"]
    ].copy()
    missing["manifest_status"] = missing.file_timestamp_utc.map(
        lambda ts: (
            "both_listed"
            if set(found.get(ts, {})) == {"export", "mentions"}
            else "one_listed"
            if found.get(ts)
            else "neither_listed"
        )
    )
    missing["requested_urls_match_manifest"] = missing.apply(
        lambda row: (
            (
                row.event_url == found[row.file_timestamp_utc]["export"]["url"]
                and row.mention_url == found[row.file_timestamp_utc]["mentions"]["url"]
            )
            if row.manifest_status == "both_listed"
            else "not_listed"
        ),
        axis=1,
    )
    missing.to_csv(OUT / "missing_request_audit.csv", index=False)
    rows = []
    for month in MONTHS:
        days = pd.date_range(month + "01", periods=1, freq="D")[0].days_in_month
        for day in range(1, days + 1):
            for hour in range(24):
                for minute in (0, 15, 30, 45):
                    ts = f"{month}{day:02d}{hour:02d}{minute:02d}00"
                    parts = found.get(ts, {})
                    rows.append(
                        dict(
                            timestamp_utc=ts,
                            month=month,
                            both_listed=set(parts) == {"export", "mentions"},
                            export_listed="export" in parts,
                            mentions_listed="mentions" in parts,
                            export_url=parts.get("export", {}).get("url", ""),
                            mentions_url=parts.get("mentions", {}).get("url", ""),
                            export_bytes_manifest=parts.get("export", {}).get(
                                "bytes", ""
                            ),
                            mentions_bytes_manifest=parts.get("mentions", {}).get(
                                "bytes", ""
                            ),
                            export_md5_manifest=parts.get("export", {}).get("md5", ""),
                            mentions_md5_manifest=parts.get("mentions", {}).get(
                                "md5", ""
                            ),
                            old_sample_window=hour in (0, 6, 12, 18) and minute == 0,
                        )
                    )
    selected = pd.DataFrame(rows)
    selected.to_csv(DATA / "representative_month_manifest.csv", index=False)
    extra = []
    for ts, parts in found.items():
        if not (
            "20150219" <= ts[:8] <= "20261026"
            and ts[8:10] in ("03", "09", "15", "21")
            and ts[10:12] == "00"
        ):
            continue
        extra.append(
            dict(
                timestamp_utc=ts,
                month=ts[:6],
                both_listed=set(parts) == {"export", "mentions"},
                export_listed="export" in parts,
                mentions_listed="mentions" in parts,
                export_url=parts.get("export", {}).get("url", ""),
                mentions_url=parts.get("mentions", {}).get("url", ""),
                export_bytes_manifest=parts.get("export", {}).get("bytes", ""),
                mentions_bytes_manifest=parts.get("mentions", {}).get("bytes", ""),
                export_md5_manifest=parts.get("export", {}).get("md5", ""),
                mentions_md5_manifest=parts.get("mentions", {}).get("md5", ""),
            )
        )
    pd.DataFrame(extra).sort_values("timestamp_utc").to_csv(
        DATA / "complement_manifest.csv", index=False
    )
    archived_success = old.loc[old.status.eq("ok")]
    metadata = dict(
        months=MONTHS,
        total_event_or_mention_timestamps=len(found),
        archived_success_not_in_manifest=int(
            sum(
                set(found.get(ts, {})) != {"export", "mentions"}
                for ts in archived_success.file_timestamp_utc
            )
        ),
        old_failed_requests=len(missing),
        old_failed_by_manifest=missing.manifest_status.value_counts().to_dict(),
        listed_failed_url_mismatches=int(
            missing.loc[
                missing.manifest_status.eq("both_listed"),
                "requested_urls_match_manifest",
            ]
            .eq(False)
            .sum()
        ),
        representative_windows=len(selected),
        representative_both_listed=int(selected.both_listed.sum()),
        representative_partial=int(
            (selected.export_listed != selected.mentions_listed).sum()
        ),
        representative_neither=int(
            (~selected.export_listed & ~selected.mentions_listed).sum()
        ),
        complement_listed_pairs=len(extra),
    )
    (OUT / "manifest_audit.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
