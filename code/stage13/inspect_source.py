"""Inspect OPEC workbook semantics and event support before estimation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"


def main():
    daily = pd.read_excel(
        DATA / "OPECshocks_shared_Jun25.xlsx",
        sheet_name="daily",
        parse_dates=["AnnouncementDate"],
    )
    monthly = pd.read_excel(
        DATA / "OPECshocks_shared_Jun25.xlsx",
        sheet_name="monthly",
        parse_dates=["AnnouncementDate"],
    )
    old = pd.read_excel(
        DATA / "OPECshocks_shared_Jun23.xlsx",
        sheet_name="daily",
        parse_dates=["AnnouncementDate"],
    )
    assert (
        daily.AnnouncementDate.is_unique
        and daily.AnnouncementDate.is_monotonic_increasing
    )
    assert monthly.AnnouncementDate.is_unique
    for c in ("PC_Kaenzig", "dSP500", "sp500_pos", "sp500_neg"):
        assert pd.api.types.is_numeric_dtype(daily[c])
    daily = daily.rename(
        columns={
            "AnnouncementDate": "event_date",
            "PC_Kaenzig": "combined_surprise",
            "dSP500": "sp500_surprise",
            "sp500_neg": "supply_instrument",
            "sp500_pos": "information_instrument",
        }
    )
    daily["component"] = np.select(
        [
            daily.supply_instrument.ne(0) & daily.information_instrument.eq(0),
            daily.information_instrument.ne(0) & daily.supply_instrument.eq(0),
        ],
        ["supply", "information"],
        default="ambiguous_or_zero",
    )
    daily["after_2000"] = daily.event_date.ge("2000-01-01")
    daily["after_2015"] = daily.event_date.ge("2016-01-01")
    daily["during_2020_2025"] = daily.event_date.between("2020-01-01", "2025-12-31")
    daily.to_csv(DATA / "published_daily_events.csv", index=False, float_format="%.15g")
    summary = []
    for variable in (
        "supply_instrument",
        "information_instrument",
        "combined_surprise",
        "sp500_surprise",
    ):
        for label, part in (
            ("all_published", daily),
            ("2000_onward", daily.loc[daily.after_2000]),
        ):
            x = part[variable]
            summary.append(
                dict(
                    period=label,
                    variable=variable,
                    n=len(x),
                    nonzero=int(x.ne(0).sum()),
                    mean=x.mean(),
                    std=x.std(ddof=1),
                    min=x.min(),
                    p10=x.quantile(0.1),
                    median=x.median(),
                    p90=x.quantile(0.9),
                    max=x.max(),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "shock_summary_statistics.csv", index=False)
    dictionary = [
        (
            "AnnouncementDate",
            "Daily OPEC conference closing/announcement date; one row per published event",
            "date",
            "Jun25 daily sheet",
        ),
        (
            "PC_Kaenzig",
            "First principal component of daily WTI futures-price surprises; combined announcement surprise",
            "publisher native PC units; not identified percentage units",
            "Jun25 daily and monthly sheets; paper section 3.1.1",
        ),
        (
            "dSP500",
            "S&P 500 announcement-day surprise used for sign classification",
            "publisher native units; scale not documented in workbook",
            "Jun25 daily and monthly sheets",
        ),
        (
            "sp500_neg",
            "Oil-supply-news external instrument: oil futures surprise when oil/stock surprises move in opposite directions; zero otherwise",
            "publisher native PC units",
            "Jun25/Jun23; paper section 3.1.2",
        ),
        (
            "sp500_pos",
            "Information-component external instrument: oil futures surprise when oil/stock surprises move in same direction; zero otherwise",
            "publisher native PC units",
            "Jun25/Jun23; paper section 3.1.2",
        ),
        (
            "monthly zeros",
            "Monthly rows without a qualifying announcement component are zero; daily rows are events, so opposite-component zeros are not non-events",
            "not applicable",
            "paper section 3.1.1-3.1.2",
        ),
    ]
    pd.DataFrame(
        dictionary, columns=["column", "definition", "units", "source"]
    ).to_csv(OUT / "shock_data_dictionary.csv", index=False)
    overlap = old.merge(
        daily,
        left_on="AnnouncementDate",
        right_on="event_date",
        how="outer",
        indicator=True,
        suffixes=("_Jun23", "_Jun25"),
    )
    overlap["supply_difference"] = overlap.sp500_neg - overlap.supply_instrument
    overlap["information_difference"] = (
        overlap.sp500_pos - overlap.information_instrument
    )
    overlap.to_csv(OUT / "release_overlap.csv", index=False, float_format="%.15g")
    coverage = [
        dict(
            scope=label,
            n=len(part),
            supply_nonzero=int(part.supply_instrument.ne(0).sum()),
            information_nonzero=int(part.information_instrument.ne(0).sum()),
            ambiguous_or_zero=int(part.component.eq("ambiguous_or_zero").sum()),
        )
        for label, part in (
            ("all_published", daily),
            ("2000_onward", daily.loc[daily.after_2000]),
            ("before_2016", daily.loc[daily.event_date.lt("2016-01-01")]),
            ("2016_onward", daily.loc[daily.after_2015]),
            ("2020_2025", daily.loc[daily.during_2020_2025]),
        )
    ]
    pd.DataFrame(coverage).to_csv(OUT / "source_event_coverage.csv", index=False)
    metadata = dict(
        daily_rows=len(daily),
        monthly_rows=len(monthly),
        daily_unique_dates=daily.event_date.nunique(),
        monthly_zero_rows=int(
            (monthly[["sp500_pos", "sp500_neg"]] == 0).all(axis=1).sum()
        ),
        daily_component_partition_counts=daily.component.value_counts().to_dict(),
        max_additive_error=float(
            np.max(
                np.abs(
                    daily.combined_surprise
                    - daily.supply_instrument
                    - daily.information_instrument
                )
            )
        ),
        sign_classification_error_count=int(
            (
                (daily.combined_surprise * daily.sp500_surprise < 0)
                & daily.supply_instrument.eq(0)
            ).sum()
            + (
                (daily.combined_surprise * daily.sp500_surprise > 0)
                & daily.information_instrument.eq(0)
            ).sum()
        ),
        release_overlap_counts=overlap._merge.value_counts().to_dict(),
        overlap_nonzero_differences=int(
            (
                (overlap.supply_difference.abs() > 1e-10)
                | (overlap.information_difference.abs() > 1e-10)
            ).sum()
        ),
        overlap_component_classification_flips=int(
            (
                overlap.loc[overlap._merge.eq("both"), "sp500_neg"].ne(0).to_numpy()
                != overlap.loc[overlap._merge.eq("both"), "supply_instrument"]
                .ne(0)
                .to_numpy()
            ).sum()
        ),
        source_paper="https://www.bancaditalia.it/pubblicazioni/temi-discussione/2026/2026-1516/index.html?com.dotmarketing.htmlpage.language=1",
    )
    (OUT / "source_semantics.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(coverage).to_string(index=False), flush=True)
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
