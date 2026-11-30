"""Aggregate fixed-window GDELT Event/Mentions extracts without look-ahead."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data/stage11b/sampled_archive"
DATA = ROOT / "data/stage11b"
OUT = ROOT / "results/11b"
OUT.mkdir(parents=True, exist_ok=True)
THREAT_ROOTS = {"13", "15", "17", "18", "19", "20"}
OIL = re.compile(
    r"(?:^|[-_/])(?:refinery|refineries|oilfield|oil-field|oil-fields|oil-depot|oil-terminal|oil-facility|oil-platform|tanker|tankers|pipeline|pipelines|gas-pipeline|gasfield|lng-terminal)(?:[-_/]|$)",
    re.I,
)
DISRUPT = re.compile(
    r"(?:^|[-_/])(?:attack|attacks|struck|strike|strikes|sabotage|blockade|bomb|bombing|missile|missiles|drone|drones|seize|seized|sanction|sanctions|embargo)(?:[-_/]|$)",
    re.I,
)


def classify(row):
    """High precision URL-slug proxy, not a verified oil-supply disruption label."""
    path = unquote(urlsplit(str(row.source_url)).path).lower()
    oil = bool(OIL.search(path))
    disrupt = bool(DISRUPT.search(path))
    return bool(str(row.event_root) in THREAT_ROOTS and oil and disrupt)


def main():
    yearly = []
    coverage = []
    examples = []
    for year in range(2015, 2027):
        mpath = ARCHIVE / f"{year}_file_manifest.csv"
        epath = ARCHIVE / f"{year}_conflict_events.csv.gz"
        if not mpath.exists() or not epath.exists():
            raise FileNotFoundError(f"Missing complete-year checkpoint for {year}")
        manifest = pd.read_csv(mpath, dtype={"file_timestamp_utc": str})
        assert manifest.file_timestamp_utc.is_unique
        manifest["news_day"] = pd.to_datetime(
            manifest.file_timestamp_utc.str[:8], format="%Y%m%d"
        )
        manifest["ok"] = manifest.status.eq("ok")
        day = manifest.groupby("news_day", as_index=False).agg(
            files_attempted=("ok", "size"),
            files_ok=("ok", "sum"),
            all_events_sampled=("all_event_rows", "sum"),
            mentions_sampled=("mention_rows", "sum"),
            unique_documents_sampled=("unique_mention_documents", "sum"),
            unique_domains_window_sum=("unique_mention_domains", "sum"),
            latest_file_timestamp_utc=("file_timestamp_utc", "max"),
        )
        day["complete_four_window_day"] = day.files_attempted.eq(4) & day.files_ok.eq(4)
        day["year"] = year
        coverage.append(day)
        ev = pd.read_csv(
            epath,
            dtype={
                "event_id": str,
                "event_code": str,
                "event_root": str,
                "date_added_utc": str,
                "file_timestamp_utc": str,
            },
            low_memory=False,
        )
        if ev.empty:
            raise ValueError(f"No conflict events in {year}")
        assert ev.date_added_utc.str.len().eq(14).all()
        assert ev.file_timestamp_utc.str[:8].eq(ev.date_added_utc.str[:8]).all()
        ev = ev.sort_values(["event_id", "date_added_utc"]).drop_duplicates(
            "event_id", keep="first"
        )
        ev["news_day"] = pd.to_datetime(ev.date_added_utc.str[:8], format="%Y%m%d")
        ev["threat"] = ev.event_root.isin(THREAT_ROOTS)
        paths = ev.source_url.fillna("").map(
            lambda value: unquote(urlsplit(value).path).lower()
        )
        ev["oil_supply_candidate"] = (
            ev.event_root.isin(THREAT_ROOTS)
            & paths.str.contains(OIL, regex=True)
            & paths.str.contains(DISRUPT, regex=True)
        )
        ev["avg_tone"] = pd.to_numeric(ev.avg_tone, errors="coerce")
        ev["first_window_mention_count"] = pd.to_numeric(
            ev.first_window_mention_count, errors="coerce"
        ).fillna(0)
        agg = ev.groupby("news_day", as_index=False).agg(
            conflict_count_sampled=("event_id", "size"),
            threat_count_sampled=("threat", "sum"),
            oil_supply_candidate_count_sampled=("oil_supply_candidate", "sum"),
            general_conflict_tone=("avg_tone", "mean"),
            conflict_first_window_mentions=("first_window_mention_count", "sum"),
            latest_event_dateadded_utc=("date_added_utc", "max"),
        )
        merged = day.merge(agg, on="news_day", how="left", validate="one_to_one")
        for col in (
            "conflict_count_sampled",
            "threat_count_sampled",
            "oil_supply_candidate_count_sampled",
            "conflict_first_window_mentions",
        ):
            merged[col] = merged[col].fillna(0)
        merged["conflict_per_1000_sampled_events"] = (
            1000
            * merged.conflict_count_sampled
            / merged.all_events_sampled.replace(0, np.nan)
        )
        merged["news_available_assumed_utc"] = (
            merged.news_day + pd.Timedelta(days=2)
        ).dt.strftime("%Y-%m-%dT00:00:00Z")
        yearly.append(merged)
        positives = ev.loc[ev.oil_supply_candidate]
        negatives = ev.loc[ev.threat & ~ev.oil_supply_candidate]
        pos = positives.sample(min(8, len(positives)), random_state=1112000 + year)
        neg = negatives.sample(min(8, len(negatives)), random_state=1113000 + year)
        examples.append(
            pd.concat([pos, neg])[
                "event_id date_added_utc event_code event_root action_country actor1_name actor2_name source_url oil_supply_candidate".split()
            ]
        )
        print(
            year,
            len(manifest),
            "files;",
            len(ev),
            "unique sampled conflict events",
            flush=True,
        )
    daily = pd.concat(yearly, ignore_index=True).sort_values("news_day")
    assert daily.news_day.is_unique and daily.news_day.is_monotonic_increasing
    # The 30 prior calendar-day rows contribute only when their four windows
    # are complete; at least 20 complete rows are required.
    for name in ("conflict_count_sampled", "oil_supply_candidate_count_sampled"):
        history = daily[name].where(daily.complete_four_window_day).shift(1)
        mu = history.rolling(30, min_periods=20).mean()
        sd = history.rolling(30, min_periods=20).std(ddof=0)
        daily[name.replace("count_sampled", "surprise")] = (
            (daily[name] - mu) / sd.replace(0, np.nan)
        ).fillna(0)
        daily[name.replace("count_sampled", "prior30_mean")] = mu
        daily[name.replace("count_sampled", "prior30_sd")] = sd
    daily.to_csv(DATA / "daily_news_features.csv", index=False, float_format="%.12g")
    pd.concat(coverage, ignore_index=True).to_csv(
        OUT / "data_coverage.csv", index=False
    )
    validation = pd.concat(examples, ignore_index=True).drop_duplicates("event_id")
    validation["manual_truth_status"] = "not independently labelled"
    validation.to_csv(OUT / "classification_validation.csv", index=False)
    summary = daily.groupby("year", as_index=False).agg(
        days=("news_day", "size"),
        complete_days=("complete_four_window_day", "sum"),
        sampled_events=("all_events_sampled", "sum"),
        sampled_conflict_events=("conflict_count_sampled", "sum"),
        sampled_threat_events=("threat_count_sampled", "sum"),
        sampled_oil_candidates=("oil_supply_candidate_count_sampled", "sum"),
        average_conflict_tone=("general_conflict_tone", "mean"),
    )
    summary.to_csv(OUT / "news_feature_summary.csv", index=False)
    (DATA / "classification_rules.json").write_text(
        json.dumps(
            dict(
                conflict="CAMEO QuadClass 3 or 4",
                threat_roots=sorted(THREAT_ROOTS),
                cameo_lookup="https://gdeltproject.org/data/lookups/CAMEO.eventcodes.txt",
                oil_url_path_regex=OIL.pattern,
                disruption_url_path_regex=DISRUPT.pattern,
                oil_candidate="threat root AND infrastructure path term AND hostile-action path term; proxy, not verified disruption",
                sample="Four fixed 15-minute windows per UTC day: 00, 06, 12, 18; 4/96 of the stream",
                source_timing="DATEADDED or MentionTimeDate, not event occurrence Day",
                publication_delay="Full source day plus one additional calendar day; availability at day+2 midnight UTC",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
