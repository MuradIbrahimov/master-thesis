"""Quantify four-window measurement error against all available windows in fixed months."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b1"
ARCH = DATA / "full_months"
OUT = ROOT / "results/11b1"
THREATS = {"13", "15", "17", "18", "19", "20"}


def aggregate(ledger, events, sample):
    ledger = ledger.loc[ledger.status.eq("ok")].copy()
    events = events.loc[events.file_timestamp_utc.isin(ledger.timestamp_utc)].copy()
    if sample:
        slots = (
            ["0000", "0600", "1200", "1800"]
            if sample == "four"
            else [f"{h:02d}00" for h in range(0, 24, 3)]
        )
        ledger = ledger.loc[ledger.timestamp_utc.str[8:12].isin(slots)]
        events = events.loc[events.file_timestamp_utc.isin(ledger.timestamp_utc)]
    ledger["day"] = ledger.timestamp_utc.str[:8]
    events["day"] = events.date_added_utc.str[:8]
    pre = events.groupby("day").size().rename("conflict_rows_before_dedup")
    events = events.sort_values("date_added_utc").drop_duplicates("event_id")
    events["threat"] = events.event_root.isin(THREATS)
    events["avg_tone"] = pd.to_numeric(events.avg_tone, errors="coerce")
    ev = events.groupby("day").agg(
        conflict_events=("event_id", "size"),
        threat_events=("threat", "sum"),
        mean_tone=("avg_tone", "mean"),
    )
    ld = ledger.groupby("day").agg(
        windows_ok=("timestamp_utc", "size"),
        all_events=("all_event_rows", "sum"),
        mentions=("mention_rows", "sum"),
        unique_documents_within_window_sum=("unique_mention_documents", "sum"),
        duplicate_event_ids_within_file=("event_duplicates_within_file", "sum"),
    )
    out = ld.join(ev, how="left").join(pre, how="left")
    out[["conflict_events", "threat_events", "conflict_rows_before_dedup"]] = out[
        ["conflict_events", "threat_events", "conflict_rows_before_dedup"]
    ].fillna(0)
    out["conflict_per_1000_events"] = (
        out.conflict_events / out.all_events.replace(0, np.nan) * 1000
    )
    out["threat_per_1000_events"] = (
        out.threat_events / out.all_events.replace(0, np.nan) * 1000
    )
    out["cross_window_conflict_duplicates"] = (
        out.conflict_rows_before_dedup - out.conflict_events
    )
    out["document_reuse_within_window_sum"] = (
        out.mentions - out.unique_documents_within_window_sum
    )
    return out.reset_index()


def main():
    daily = []
    coverage = []
    for month in ("201801", "202004", "202202", "202401"):
        expected = pd.read_csv(
            DATA / "representative_month_manifest.csv", dtype={"timestamp_utc": str}
        )
        expected = expected.loc[expected.month.eq(int(month))].copy()
        ledger = pd.read_csv(
            ARCH / f"{month}_file_ledger.csv", dtype={"timestamp_utc": str}
        )
        expected = expected.merge(
            ledger, on="timestamp_utc", how="left", validate="one_to_one"
        )
        expected["month"] = month
        coverage.append(expected)
        ev = pd.read_csv(
            ARCH / f"{month}_conflict_events.csv.gz",
            low_memory=False,
            dtype={
                "event_id": str,
                "event_root": str,
                "date_added_utc": str,
                "file_timestamp_utc": str,
            },
        )
        full = (
            aggregate(ledger, ev, False)
            .add_prefix("full_")
            .rename(columns={"full_day": "day"})
        )
        four = (
            aggregate(ledger, ev, "four")
            .add_prefix("four_")
            .rename(columns={"four_day": "day"})
        )
        eight = (
            aggregate(ledger, ev, "eight")
            .add_prefix("eight_")
            .rename(columns={"eight_day": "day"})
        )
        joined = full.merge(four, on="day", how="left", validate="one_to_one")
        joined = joined.merge(eight, on="day", how="left", validate="one_to_one")
        joined["month"] = month
        joined["full_window_coverage"] = joined.full_windows_ok / 96
        joined["four_complete"] = joined.four_windows_ok.eq(4)
        joined["near_complete_full"] = joined.full_windows_ok.ge(90)
        joined["comparable"] = joined.four_complete & joined.near_complete_full
        joined["eight_complete"] = joined.eight_windows_ok.eq(8)
        joined["comparable_eight"] = joined.eight_complete & joined.near_complete_full
        joined["four_count_scaled_to_full"] = (
            joined.four_conflict_events * joined.full_windows_ok / 4
        )
        joined["scaled_count_relative_error"] = (
            joined.four_count_scaled_to_full - joined.full_conflict_events
        ) / joined.full_conflict_events.replace(0, np.nan)
        joined["conflict_rate_error_per_1000"] = (
            joined.four_conflict_per_1000_events - joined.full_conflict_per_1000_events
        )
        joined["threat_rate_error_per_1000"] = (
            joined.four_threat_per_1000_events - joined.full_threat_per_1000_events
        )
        joined["tone_error"] = joined.four_mean_tone - joined.full_mean_tone
        joined["eight_conflict_rate_error_per_1000"] = (
            joined.eight_conflict_per_1000_events - joined.full_conflict_per_1000_events
        )
        joined["eight_tone_error"] = joined.eight_mean_tone - joined.full_mean_tone
        daily.append(joined)
        print(
            month,
            "retrieved windows",
            int(ledger.status.eq("ok").sum()),
            "of",
            len(ledger),
            flush=True,
        )
    daily = pd.concat(daily, ignore_index=True)
    daily.to_csv(
        OUT / "full_vs_sampled_measurement.csv", index=False, float_format="%.12g"
    )
    pd.concat(coverage, ignore_index=True).to_csv(
        OUT / "source_coverage_ledger.csv", index=False
    )
    rows = []
    for month, group in daily.groupby("month"):
        matched = group.loc[group.comparable]
        matched_eight = group.loc[group.comparable_eight]
        rows.append(
            dict(
                month=month,
                days=len(group),
                full_windows_ok=int(group.full_windows_ok.sum()),
                full_windows_expected=len(group) * 96,
                four_complete_days=int(group.four_complete.sum()),
                comparable_days=len(matched),
                full_conflict_events=int(group.full_conflict_events.sum()),
                four_conflict_events=int(group.four_conflict_events.sum()),
                full_threat_events=int(group.full_threat_events.sum()),
                four_threat_events=int(group.four_threat_events.sum()),
                full_mention_rows=int(group.full_mentions.sum()),
                four_mention_rows=int(group.four_mentions.sum()),
                full_conflict_duplicate_fraction=float(
                    group.full_cross_window_conflict_duplicates.sum()
                    / max(1, group.full_conflict_rows_before_dedup.sum())
                ),
                four_conflict_duplicate_fraction=float(
                    group.four_cross_window_conflict_duplicates.sum()
                    / max(1, group.four_conflict_rows_before_dedup.sum())
                ),
                full_within_window_document_reuse=int(
                    group.full_document_reuse_within_window_sum.sum()
                ),
                four_within_window_document_reuse=int(
                    group.four_document_reuse_within_window_sum.sum()
                ),
                comparable_mean_abs_rate_error=float(
                    matched.conflict_rate_error_per_1000.abs().mean()
                ),
                comparable_mean_abs_tone_error=float(matched.tone_error.abs().mean()),
                comparable_mean_scaled_count_relative_error=float(
                    matched.scaled_count_relative_error.mean()
                ),
                comparable_full_mean_conflict_rate=float(
                    matched.full_conflict_per_1000_events.mean()
                ),
                comparable_four_mean_conflict_rate=float(
                    matched.four_conflict_per_1000_events.mean()
                ),
                comparable_rate_correlation=float(
                    matched[
                        [
                            "full_conflict_per_1000_events",
                            "four_conflict_per_1000_events",
                        ]
                    ]
                    .corr()
                    .iloc[0, 1]
                )
                if len(matched) > 2
                else np.nan,
                eight_complete_days=int(group.eight_complete.sum()),
                eight_comparable_days=len(matched_eight),
                four_mean_abs_rate_error_on_eight_days=float(
                    matched_eight.conflict_rate_error_per_1000.abs().mean()
                ),
                eight_mean_abs_rate_error=float(
                    matched_eight.eight_conflict_rate_error_per_1000.abs().mean()
                ),
                eight_mean_abs_tone_error=float(
                    matched_eight.eight_tone_error.abs().mean()
                ),
                eight_rate_correlation=float(
                    matched_eight[
                        [
                            "full_conflict_per_1000_events",
                            "eight_conflict_per_1000_events",
                        ]
                    ]
                    .corr()
                    .iloc[0, 1]
                )
                if len(matched_eight) > 2
                else np.nan,
            )
        )
    pd.DataFrame(rows).to_csv(
        OUT / "representative_month_summary.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
