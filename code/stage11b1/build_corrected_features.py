"""Build balanced eight-window news rates and an unlabeled annotation set."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b1"
OUT = ROOT / "results/11b1"
OLD = ROOT / "data/stage11b/sampled_archive"
NEW = DATA / "complement_archive"
THREAT = {"13", "15", "17", "18", "19", "20"}
REGION_CODES = {"SA", "IR", "IZ", "RS", "LY", "NI", "VE", "KU", "QA", "AE"}
ACTION = re.compile(
    r"(?:^|[-_/])(?:attack|attacks|bomb|bombing|strike|strikes|struck|sabotage|shutdown|shut|halt|halted|disrupt|disrupted|seize|seized|blockade|missile|drone|drones)(?:[-_/]|$)",
    re.I,
)
PRODUCTION = re.compile(
    r"(?:^|[-_/])(?:oilfield|oil-fields|oil-field|oil-well|oil-wells|oil-production|oil-output|gasfield)(?:[-_/]|$)",
    re.I,
)
INFRA = re.compile(
    r"(?:^|[-_/])(?:oil-pipeline|gas-pipeline|pipeline|pipelines|refinery|refineries|oil-terminal|export-terminal|oil-depot|oil-platform)(?:[-_/]|$)",
    re.I,
)
SHIPPING = re.compile(
    r"(?:^|[-_/])(?:oil-tanker|tanker|tankers|oil-shipping|strait-of-hormuz|red-sea-shipping)(?:[-_/]|$)",
    re.I,
)
SANCTIONS = re.compile(
    r"(?:^|[-_/])(?:oil-sanction|oil-sanctions|oil-embargo|oil-export-ban|oil-exports-sanction)(?:[-_/]|$)",
    re.I,
)


def classify(row):
    path = unquote(urlsplit(str(row.source_url)).path).lower()
    root = str(row.event_root)
    hostile = bool(ACTION.search(path)) and root in THREAT
    if hostile and PRODUCTION.search(path):
        cat = "explicit_production_candidate"
    elif hostile and INFRA.search(path):
        cat = "infrastructure_candidate"
    elif hostile and SHIPPING.search(path):
        cat = "shipping_candidate"
    elif SANCTIONS.search(path) and root in THREAT | {"16"}:
        cat = "oil_sanctions_candidate"
    elif root in THREAT and str(row.action_country) in REGION_CODES:
        cat = "oil_region_threat_no_supply_claim"
    else:
        cat = "general_conflict_other"
    return (
        cat,
        f"CAMEO root={root}; action_country={row.action_country}; url_path={path[:240]}",
    )


def year_data(year):
    m_old = pd.read_csv(
        OLD / f"{year}_file_manifest.csv", dtype={"file_timestamp_utc": str}
    )
    m_new = pd.read_csv(NEW / f"{year}_file_ledger.csv", dtype={"timestamp_utc": str})
    m_old = m_old.rename(columns={"file_timestamp_utc": "timestamp_utc"})
    led = pd.concat(
        [
            m_old[["timestamp_utc", "status", "all_event_rows", "mention_rows"]],
            m_new[["timestamp_utc", "status", "all_event_rows", "mention_rows"]],
        ],
        ignore_index=True,
    )
    assert led.timestamp_utc.is_unique
    led["day"] = pd.to_datetime(led.timestamp_utc.str[:8], format="%Y%m%d")
    led["ok"] = led.status.eq("ok")
    ld = led.groupby("day", as_index=False).agg(
        windows_listed=("ok", "size"),
        windows_ok=("ok", "sum"),
        all_events_sampled=("all_event_rows", "sum"),
        mentions_sampled=("mention_rows", "sum"),
        latest_file_timestamp_utc=("timestamp_utc", "max"),
    )
    ld["complete_eight_window_day"] = ld.windows_ok.eq(8)
    e_old = pd.read_csv(
        OLD / f"{year}_conflict_events.csv.gz",
        low_memory=False,
        dtype={
            "event_id": str,
            "date_added_utc": str,
            "event_root": str,
            "file_timestamp_utc": str,
            "action_country": str,
        },
    )
    e_new = pd.read_csv(
        NEW / f"{year}_conflict_events.csv.gz",
        low_memory=False,
        dtype={
            "event_id": str,
            "date_added_utc": str,
            "event_root": str,
            "file_timestamp_utc": str,
            "action_country": str,
        },
    )
    ev = pd.concat([e_old, e_new], ignore_index=True)
    raw_rows = len(ev)
    ev = ev.sort_values("date_added_utc").drop_duplicates("event_id", keep="first")
    ev["day"] = pd.to_datetime(ev.date_added_utc.str[:8], format="%Y%m%d")
    ev["threat"] = ev.event_root.isin(THREAT)
    ev["avg_tone"] = pd.to_numeric(ev.avg_tone, errors="coerce")
    agg = ev.groupby("day", as_index=False).agg(
        conflict_count_sampled=("event_id", "size"),
        threat_count_sampled=("threat", "sum"),
        general_conflict_tone=("avg_tone", "mean"),
    )
    d = ld.merge(agg, on="day", how="left", validate="one_to_one")
    d[["conflict_count_sampled", "threat_count_sampled"]] = d[
        ["conflict_count_sampled", "threat_count_sampled"]
    ].fillna(0)
    d["conflict_rate_per_1000"] = (
        d.conflict_count_sampled / d.all_events_sampled.replace(0, np.nan) * 1000
    )
    d["threat_rate_per_1000"] = (
        d.threat_count_sampled / d.all_events_sampled.replace(0, np.nan) * 1000
    )
    d = d.rename(columns={"day": "news_day"})
    d["news_available_assumed_utc"] = (d.news_day + pd.Timedelta(days=2)).dt.strftime(
        "%Y-%m-%dT00:00:00Z"
    )
    d["year"] = year
    print(
        year,
        "events",
        len(ev),
        "cross-window duplicates",
        raw_rows - len(ev),
        "complete days",
        int(d.complete_eight_window_day.sum()),
        flush=True,
    )
    return d, ev


def main():
    daily = []
    candidates = []
    categories = (
        "explicit_production_candidate",
        "infrastructure_candidate",
        "shipping_candidate",
        "oil_sanctions_candidate",
        "oil_region_threat_no_supply_claim",
        "general_conflict_other",
    )
    for year in range(2015, 2027):
        d, ev = year_data(year)
        daily.append(d)
        # Pre-stratified bounded draw; URL and evidence are supplied for independent review.
        broad_oil = ev.source_url.fillna("").str.contains(
            r"oil|refiner|pipeline|tanker|petroleum|gasfield|hormuz",
            case=False,
            regex=True,
        )
        sample = pd.concat(
            [
                ev.loc[broad_oil],
                ev.sample(min(len(ev), 6000), random_state=1112100 + year),
            ],
            ignore_index=True,
        )
        sample = sample.drop_duplicates("event_id")
        labelled = sample.apply(classify, axis=1, result_type="expand")
        sample["suggested_category"] = labelled.iloc[:, 0]
        sample["rule_evidence"] = labelled.iloc[:, 1]
        candidates.append(sample)
    daily = pd.concat(daily, ignore_index=True).sort_values("news_day")
    daily = daily.drop_duplicates("news_day", keep="first")
    assert daily.news_day.is_monotonic_increasing and daily.news_day.is_unique
    # Explicit one-, three- and seven-day windows; incomplete days never become zero counts.
    rate = daily.conflict_rate_per_1000.where(daily.complete_eight_window_day)
    daily["conflict_rate_1d"] = rate
    daily["conflict_rate_3d"] = rate.rolling(3, min_periods=3).mean()
    daily["conflict_rate_change_3d"] = (
        daily.conflict_rate_3d - daily.conflict_rate_3d.shift(3)
    )
    threat = daily.threat_count_sampled.where(daily.complete_eight_window_day)
    denominator = daily.all_events_sampled.where(daily.complete_eight_window_day)
    daily["threat_rate_7d"] = (
        threat.rolling(7, min_periods=7).sum()
        / denominator.rolling(7, min_periods=7).sum()
        * 1000
    )
    daily.to_csv(
        DATA / "corrected_news_features.csv", index=False, float_format="%.12g"
    )
    old = pd.read_csv(
        ROOT / "data/stage11b/daily_news_features.csv", parse_dates=["news_day"]
    )
    old["four_conflict_rate"] = (
        old.conflict_count_sampled / old.all_events_sampled.replace(0, np.nan) * 1000
    )
    matched = daily[
        ["news_day", "year", "complete_eight_window_day", "conflict_rate_per_1000"]
    ].merge(
        old[["news_day", "complete_four_window_day", "four_conflict_rate"]],
        on="news_day",
        validate="one_to_one",
    )
    annual = []
    for year, block in matched.groupby("year"):
        both = block.loc[
            block.complete_eight_window_day & block.complete_four_window_day
        ]
        annual.append(
            dict(
                year=year,
                calendar_days=len(block),
                four_complete_days=int(block.complete_four_window_day.sum()),
                eight_complete_days=int(block.complete_eight_window_day.sum()),
                matched_days=len(both),
                four_mean_rate_on_matched=float(both.four_conflict_rate.mean()),
                eight_mean_rate_on_matched=float(both.conflict_rate_per_1000.mean()),
                matched_rate_correlation=float(
                    both[["four_conflict_rate", "conflict_rate_per_1000"]]
                    .corr()
                    .iloc[0, 1]
                )
                if len(both) > 2
                else np.nan,
            )
        )
    pd.DataFrame(annual).to_csv(
        OUT / "annual_sample_coverage_trends.csv", index=False, float_format="%.12g"
    )
    pool = pd.concat(candidates, ignore_index=True).drop_duplicates("event_id")
    # High-specificity candidates are sparse: collect all archive matches separately.
    # The annotation file is stratified but carries no human truth labels.
    pool["ground_truth_category"] = ""
    chosen = []
    for category in categories:
        block = pool.loc[pool.suggested_category.eq(category)]
        if len(block):
            chosen.append(
                block.sample(
                    min(50, len(block)),
                    random_state=1112101 + categories.index(category),
                )
            )
    chosen = pd.concat(chosen, ignore_index=True).drop_duplicates("event_id")
    if len(chosen) < 300:
        remainder = pool.loc[~pool.event_id.isin(chosen.event_id)]
        chosen = pd.concat(
            [
                chosen,
                remainder.sample(
                    min(300 - len(chosen), len(remainder)), random_state=1112199
                ),
            ],
            ignore_index=True,
        )
    assert len(chosen) >= 300 and chosen.ground_truth_category.eq("").all()
    chosen["is_oil_supply_candidate"] = chosen.suggested_category.isin(categories[:4])
    chosen[
        [
            "event_id",
            "date_added_utc",
            "event_code",
            "event_root",
            "action_country",
            "actor1_name",
            "actor2_name",
            "source_url",
            "rule_evidence",
            "suggested_category",
            "is_oil_supply_candidate",
            "ground_truth_category",
        ]
    ].to_csv(OUT / "classification_annotation.csv", index=False)
    (DATA / "classification_rules.json").write_text(
        json.dumps(
            dict(
                categories=categories,
                threat_roots=sorted(THREAT),
                oil_region_fips=sorted(REGION_CODES),
                action_regex=ACTION.pattern,
                production_regex=PRODUCTION.pattern,
                infrastructure_regex=INFRA.pattern,
                shipping_regex=SHIPPING.pattern,
                sanctions_regex=SANCTIONS.pattern,
                precision_recall_agreement="unavailable_without_independent_human_ground_truth",
                model_use="no oil-specific candidates in confirmatory N1 model",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
