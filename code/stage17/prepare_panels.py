"""Build publication-aware Stage 17 panels from the pinned source snapshots."""

import argparse
import calendar
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from collect_data import (
    BASE,
    CUTOFF,
    DATA,
    EIA,
    EIA_SERIES,
    FRED,
    FRED_SERIES,
    RAW,
    RESULTS,
    ROOT,
    START,
    WPSR,
    eia_url,
    sha,
)

OUTPUT = DATA / "processed"
BEGIN, END = pd.Timestamp(START), pd.Timestamp(CUTOFF)
WARMUP = BEGIN - pd.DateOffset(years=1)
WINDOWS = (5, 10, 20, 60)
HORIZONS = (1, 5, 10, 20)
ORIGINALS = {
    "brent": "data/processed/01_brent_max.csv",
    "wti": "data/processed/01_wti_robustness.csv",
}
OPEC = (
    "Algeria",
    "Congo-Brazzaville",
    "Equatorial Guinea",
    "Gabon",
    "Iran",
    "Iraq",
    "Kuwait",
    "Libya",
    "Nigeria",
    "Saudi Arabia",
    "Venezuela",
)
OFFSETS = {
    "next_calendar_day": pd.Timedelta(days=1),
    "two_weekdays": pd.offsets.BDay(2),
    "news_two_days": pd.Timedelta(days=2),
    "weekly_14_days": pd.Timedelta(days=14),
    "psm_76_days": pd.Timedelta(days=76),
    "international_150_days": pd.Timedelta(days=150),
    "macro_65_days": pd.Timedelta(days=65),
    "annual_370_days": pd.Timedelta(days=370),
}
REVISED = (
    "Revised download. Historical values as initially published were not reconstructed."
)
LOCAL = "Keep local. Check redistribution authorization."


def split(dates):
    return np.select(
        [dates < "2016-01-01", dates < "2020-01-01"],
        ["train", "validation"],
        default="later_evaluation",
    )


def save(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(
        temporary,
        index=False,
        date_format="%Y-%m-%d",
        float_format="%.12g",
        lineterminator="\n",
    )
    temporary.replace(path)


def archive_dates():
    rows = {}
    for path in [*sorted((RAW / "monthly").glob("*.html")), RAW / "psm_current.html"]:
        if not path.exists():
            continue
        page = BeautifulSoup(path.read_bytes(), "html.parser").get_text(" ", strip=True)
        match = re.search(
            r"With Data for\s+([A-Za-z]+ 20\d\d).{0,80}?Release Date:\s*([A-Za-z]+ \d{1,2}, 20\d\d)",
            page,
            re.I,
        )
        if match:
            rows[pd.Timestamp(match[1])] = pd.Timestamp(match[2])
    return pd.Series(rows, dtype="datetime64[ns]")


def weekly_first_prints():
    rows = []
    for path in sorted((RAW / "weekly").glob("*.csv")):
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as file:
            table = list(csv.reader(file))
        if not table or len(table[0]) < 4:
            continue
        reference = pd.to_datetime(
            table[0][1].strip(), format="%m/%d/%y", errors="coerce"
        )
        release = pd.Timestamp(path.stem.replace("_", "-"))
        if pd.isna(reference) or not 1 <= (release - reference).days <= 14:
            continue
        for row in table[1:]:
            if len(row) >= 4 and row[0].strip().lower().startswith(
                "commercial (excluding spr"
            ):
                values = pd.to_numeric(pd.Series(row[1:4]), errors="coerce") * 1000
                rows.append(
                    dict(
                        reference_date=reference,
                        release_date=release,
                        actual=values.iloc[0],
                        previous_report_value=values.iloc[1],
                        published_change=values.iloc[2],
                        source_snapshot=path.relative_to(ROOT).as_posix(),
                    )
                )
                break
    columns = [
        "reference_date",
        "release_date",
        "actual",
        "previous_report_value",
        "published_change",
        "source_snapshot",
    ]
    return (
        pd.DataFrame(rows, columns=columns)
        .dropna(subset=["actual"])
        .sort_values("release_date")
    )


class Catalog:
    def __init__(self):
        self.book = {}
        self.inventory = []

    def add(
        self,
        name,
        values,
        path,
        provider,
        url,
        identifier,
        freq,
        unit,
        description,
        timing,
        vintage=REVISED,
        rights=LOCAL,
        exact=None,
        change=None,
    ):
        if values.index.has_duplicates or not values.index.is_monotonic_increasing:
            raise ValueError(
                f"{name} requires monotonically increasing, unique source dates"
            )
        values = values.loc[WARMUP:END]
        values.index.name = "observation_date"
        frame = values.rename("value").to_frame()
        period_end = values.index
        if freq == "M":
            period_end = period_end + pd.offsets.MonthEnd(0)
        elif freq == "A":
            period_end = period_end + pd.offsets.YearEnd(0)
        frame["reference_period_end"] = period_end
        frame["original_release_date"] = (
            exact.reindex(frame.index) if exact is not None else pd.NaT
        )
        frame["available_date"] = frame["original_release_date"] + pd.Timedelta(days=1)
        if timing in OFFSETS:
            empty = frame["available_date"].isna()
            frame.loc[empty, "available_date"] = period_end[empty] + OFFSETS[timing]
        frame["timing_basis"] = np.where(
            frame["original_release_date"].notna(), "archive date plus one day", timing
        )
        frame["vintage_date"] = pd.NaT
        if vintage.startswith("Archived initial"):
            frame["vintage_date"] = frame["original_release_date"]
        if change in {"growth", "month_change"}:
            for months, label in ((1, "mom_pct"), (12, "yoy_pct")):
                prior = values.reindex(
                    values.index - pd.DateOffset(months=months)
                ).set_axis(values.index)
                if change == "growth":
                    frame[label] = values.div(prior.where(prior > 0)).sub(1).mul(100)
                elif months == 1:
                    frame["change"] = values - prior
        elif change == "week":
            prior = values.reindex(values.index - pd.Timedelta(days=7)).set_axis(
                values.index
            )
            frame["change"] = values - prior
        elif change == "daily_change":
            frame["change"] = values.dropna().diff().reindex(values.index)
        self.book[name] = frame
        observed = values.loc[BEGIN:END].dropna()
        self.inventory.append(
            dict(
                variable=name,
                description=description,
                provider=provider,
                original_source_url=url,
                series_id=identifier,
                frequency=freq,
                units=unit,
                first_observation=observed.index.min(),
                last_observation=observed.index.max(),
                observed_count=len(observed),
                timing_rule=timing,
                archive_release_dates=int(
                    frame.loc[BEGIN:END, "original_release_date"].notna().sum()
                ),
                vintage_availability=vintage,
                transformations=change or "level",
                missing_treatment="blank; no backward fill",
                dataset=path.name,
                redistribution=rights,
                source_sha256=sha(path),
            )
        )


def series_file(path, identifier, freq, excel=False):
    if excel:
        frame = pd.read_excel(path, sheet_name="Data 1", header=None)
        if frame.iloc[1, 1] != identifier:
            raise ValueError(f"Unexpected source identifier in {path.name}")
        frame = frame.iloc[3:, :2]
    else:
        frame = pd.read_csv(path, usecols=["observation_date", identifier])
    dates = pd.DatetimeIndex(pd.to_datetime(frame.iloc[:, 0]))
    if freq == "M":
        dates = dates.to_period("M").to_timestamp()
    parsed = pd.to_numeric(frame.iloc[:, 1].replace(".", np.nan), errors="raise")
    return pd.Series(parsed.to_numpy(), index=dates, dtype=float)


def eia_api_series(paths, identifier):
    observations = []
    for path in paths:
        response = json.loads(path.read_bytes())["response"]
        rows = response["data"]
        if len(rows) != int(response["total"]):
            raise ValueError(f"Incomplete EIA API partition: {path.name}")
        if any(row["series"] != identifier or row["units"] != "$/GAL" for row in rows):
            raise ValueError(f"Unexpected series or units in {path.name}")
        observations.extend((row["period"], row["value"]) for row in rows)
    if not observations:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    dates, values = zip(*observations)
    return pd.Series(
        pd.to_numeric(values), index=pd.to_datetime(dates), dtype=float
    ).sort_index()


def add_eia_fred(catalog, authorized, weekly):
    first_prints = (
        weekly.drop_duplicates("reference_date", keep="first")
        .set_index("reference_date")
        .sort_index()
    )
    week_dates = first_prints["release_date"]
    month_dates = archive_dates()
    for name, identifier, freq, unit, description in EIA_SERIES:
        path = RAW / f"{name}.xls"
        url = eia_url(identifier, freq)
        if path.exists():
            values = series_file(path, identifier, freq, True)
        else:
            paths = sorted(RAW.glob(f"{name}_[01].json"))
            if len(paths) != 2:
                continue
            path = paths[0]
            values = eia_api_series(paths, identifier)
            url = BASE[path.name].split("?")[0]
            if values.empty:
                continue
        future = name.endswith(("_front", "_second"))
        timing = {"W": "weekly_14_days", "M": "psm_76_days"}.get(
            freq, "next_calendar_day" if future else "two_weekdays"
        )
        catalog.add(
            name,
            values,
            path,
            "EIA",
            url,
            identifier,
            freq,
            unit,
            description,
            timing,
            rights=LOCAL
            if future
            else "EIA with attribution, subject to third-party terms",
            exact={"M": month_dates, "W": week_dates}.get(freq),
            change={"M": "growth", "W": "week"}.get(freq),
        )
        if path.suffix == ".json":
            catalog.inventory[-1]["source_sha256"] = " | ".join(
                sha(candidate) for candidate in paths
            )
            catalog.inventory[-1]["dataset"] = " | ".join(
                candidate.name for candidate in paths
            )
    controlled = {
        "vix": "data/raw/VIXCLS.csv",
        "ovx": "results/stage11a_ovx/11a_ovx_fred_download.csv",
    }
    for name, identifier, freq, unit, description in FRED_SERIES:
        path = RAW / f"{name}.csv"
        if name in controlled:
            local = ROOT / controlled[name]
            path = local if local.exists() else authorized / controlled[name]
        if not path.exists():
            continue
        timing = (
            "macro_65_days"
            if freq == "M"
            else ("next_calendar_day" if name in controlled else "two_weekdays")
        )
        change = (
            ("growth" if name in {"us_cpi", "us_indpro"} else "month_change")
            if freq == "M"
            else "daily_change"
        )
        catalog.add(
            name,
            series_file(path, identifier, freq),
            path,
            "Cboe via FRED" if name in controlled else "FRED",
            f"{FRED}/series/{identifier}",
            identifier,
            freq,
            unit,
            description,
            timing,
            change=change,
        )
    if not weekly.empty:
        catalog.add(
            "us_crude_stocks_first_print",
            first_prints["actual"],
            RAW / "wpsr_index.html",
            "EIA",
            WPSR,
            "WPSR Table 1 commercial excluding SPR",
            "W",
            "kbbl",
            "Archived WPSR first-print commercial crude stocks",
            "weekly_14_days",
            "Archived initial value and release date",
            "EIA with attribution",
            week_dates,
            "week",
        )
        catalog.book["us_crude_stocks_first_print"]["change"] = first_prints[
            "published_change"
        ]


def add_international(catalog):
    crude = "crude oil including lease condensate"
    columns = [
        "GEOGRAPHY",
        "PRODUCT",
        "ACTIVITY",
        "UNIT",
        "UNIT_DESCRIPTION",
        "DATE",
        "DATAVALUE_UNROUNDED",
    ]
    sources = {
        freq: RAW / f"international_{label}.csv"
        for freq, label in (("A", "annual"), ("M", "monthly"))
    }
    for freq, path in sources.items():
        raw = pd.read_csv(path, usecols=columns, low_memory=False)
        definitions = (
            [
                (
                    "world_oil_demand_annual",
                    ("World",),
                    "petroleum and other liquids",
                    "consumption",
                )
            ]
            if freq == "A"
            else [
                ("world_crude", ("World",), crude, "production"),
                (
                    "world_liquids_output",
                    ("World",),
                    "total petroleum and other liquids",
                    "production",
                ),
                ("opec_fixed_crude", OPEC, crude, "production"),
            ]
        )
        for name, countries, product, activity in definitions:
            rows = raw.loc[
                raw["GEOGRAPHY"].isin(countries)
                & raw["PRODUCT"].eq(product)
                & raw["ACTIVITY"].eq(activity)
                & raw["UNIT"].eq("MBPD")
            ].copy()
            if (
                rows.empty
                or not rows["UNIT_DESCRIPTION"].eq("thousand barrels per day").all()
            ):
                raise ValueError(
                    f"Unexpected international series or source units: {name}"
                )
            rows["date"] = pd.to_datetime(rows["DATE"], format="%d-%b-%Y")
            rows["numeric"] = pd.to_numeric(
                rows["DATAVALUE_UNROUNDED"], errors="coerce"
            )
            matrix = rows.pivot(
                index="date", columns="GEOGRAPHY", values="numeric"
            ).reindex(columns=countries)
            values = matrix.sum(axis=1, min_count=len(countries)).astype(float)
            catalog.add(
                name,
                values,
                path,
                "EIA International Energy Statistics",
                EIA + "/international/data/",
                " + ".join(countries) + f" | {product} | {activity}",
                freq,
                "kb/d",
                f"{'World' if len(countries) == 1 else 'Fixed 11-country OPEC basket'}: {product} {activity}",
                "annual_370_days" if freq == "A" else "international_150_days",
                rights="EIA with attribution; underlying terms may apply",
                change="growth" if freq == "M" else None,
            )
    path = RAW / "steo_oct26.xlsx"
    for name, identifier, sheet in (
        ("world_oil_demand_steo", "patc_world", "3atab"),
        ("opec_crude_steo", "copr_opec", "3dtab"),
        ("opec_spare_steo", "cops_opec", "3dtab"),
    ):
        frame = pd.read_excel(path, sheet_name=sheet, header=None)
        row = frame.loc[frame[0].eq(identifier)].iloc[0]
        years = frame.iloc[2].ffill()
        months = {calendar.month_abbr[i]: i for i in range(1, 13)}
        values = {
            pd.Timestamp(int(years[col]), months[label], 1): row[col] * 1000
            for col, label in frame.iloc[3, 2:].items()
            if label in months
        }
        values = pd.Series(values, dtype=float).sort_index().loc[:"2026-09-01"]
        catalog.add(
            name,
            values,
            path,
            "EIA STEO",
            BASE[path.name],
            identifier,
            "M",
            "kb/d",
            f"{row[1]} ({sheet}, October 2026 historical columns)",
            "single_vintage_only",
            "October 6, 2026 edition, retrospective historical columns; excluded from historical predictor joins",
            "EIA with attribution",
            change="growth",
        )
        catalog.book[name]["vintage_date"] = pd.Timestamp("2026-10-06")
        catalog.book[name]["available_date"] = pd.Timestamp("2026-10-07")


def add_markets(catalog, authorized):
    specs = [
        (
            "brent",
            "data/raw/DCOILBRENTEU.csv",
            "DCOILBRENTEU",
            "Brent Europe spot",
            "USD/bbl",
        ),
        ("wti", "data/raw/DCOILWTICO.csv", "DCOILWTICO", "WTI Cushing spot", "USD/bbl"),
        (
            "henry_hub",
            "data/stage12/henry_hub_eia_prices.csv",
            "henry_hub_usd_per_mmbtu",
            "Henry Hub spot",
            "USD/MMBtu",
        ),
    ]
    for name, relative, column, description, unit in specs:
        path = ROOT / relative
        frame = pd.read_csv(path)
        values = frame.set_index(pd.to_datetime(frame.iloc[:, 0]))[column].astype(float)
        identifier = "RNGWHHD" if name == "henry_hub" else column
        url = (
            EIA + "/dnav/ng/hist_xls/RNGWHHDd.xls"
            if name == "henry_hub"
            else f"{FRED}/series/{column}"
        )
        catalog.add(
            name,
            values,
            path,
            "EIA",
            url,
            identifier,
            "D",
            unit,
            description,
            "two_weekdays",
            "Pinned research quote snapshot. Exact historical provider posting time unverified.",
        )
    relative = "data/stage12/xle_adjusted_prices.csv"
    path = ROOT / relative if (ROOT / relative).exists() else authorized / relative
    if path.exists():
        frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
        catalog.add(
            "xle_adjusted_close",
            frame["xle_adjclose_usd_total_return_basis"],
            path,
            "Yahoo Finance via Stage 12",
            "https://finance.yahoo.com/quote/XLE/history/",
            "XLE",
            "D",
            "adjusted USD/share",
            "Distribution- and split-adjusted market close; fund inception 1998-12-16",
            "next_calendar_day",
            "Pinned Stage 12 adjusted quotes. Same-day close is used retrospectively.",
        )
    etf_actions = []
    inception = {"xle": "1998-12-16", "spy": "1993-01-22", "xop": "2006-06-19"}
    split_actions = {"xle": {"2025-12-05": 2.0}, "spy": {}, "xop": {"2020-03-30": 0.25}}
    for ticker, launch in inception.items():
        path = RAW / f"{ticker}_nav.xlsx"
        distribution = RAW / f"{ticker}_distributions.json"
        if not path.exists() or not distribution.exists():
            continue
        raw = pd.read_excel(path, header=3).dropna(subset=["Date", "NAV"])
        values = (
            raw.set_index(pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"))[
                "NAV"
            ]
            .astype(float)
            .sort_index()
        )
        catalog.add(
            f"{ticker}_nav",
            values,
            path,
            "State Street",
            BASE[path.name],
            ticker.upper(),
            "D",
            "USD/share",
            f"Issuer NAV per share; fund inception {launch}",
            "next_calendar_day",
            "Issuer NAV snapshot",
        )
        raw_cash = pd.DataFrame(json.loads(distribution.read_bytes()))
        distributions = raw_cash[
            ["dividend", "shortTeamCapital", "longTeamCapital"]
        ].replace("-", "0")
        cash = distributions.apply(pd.to_numeric, errors="raise").sum(axis=1)
        cash = cash.groupby(pd.to_datetime(raw_cash["exDate"], format="%m/%d/%Y")).sum()
        nav = values.loc[WARMUP:END]
        ratio = pd.Series(1.0, index=nav.index)
        for day, factor in split_actions[ticker].items():
            if pd.Timestamp(day) in ratio:
                ratio.loc[day] = factor
        cash = cash.reindex(nav.index, fill_value=0)
        gross = ratio * (nav.where(nav > 0) + cash) / nav.shift().where(nav.shift() > 0)
        wealth = (gross.fillna(1).cumprod() * 100).where(nav > 0)
        catalog.add(
            f"{ticker}_nav_total",
            wealth,
            distribution,
            "State Street",
            BASE[distribution.name],
            f"{ticker.upper()} NAV + ex-date cash",
            "D",
            "index (first retained quote=100)",
            f"Cash-reinvested, split-adjusted NAV index; fund inception {launch}",
            "next_calendar_day",
            "Constructed from issuer NAV and distribution snapshots",
        )
        catalog.inventory[-1]["source_sha256"] = f"{sha(path)} | {sha(distribution)}"
        catalog.inventory[-1]["dataset"] = f"{path.name} | {distribution.name}"
        catalog.inventory[-1]["transformations"] = (
            "Cash distributions and capital gains reinvested on ex-date; split-adjusted NAV"
        )
        etf_actions.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "nav": nav,
                    "cash_per_share": cash,
                    "new_shares_per_old": ratio,
                    "nav_gross_return": gross,
                }
            )
        )
    return (
        pd.concat(etf_actions).rename_axis("date").reset_index()
        if etf_actions
        else pd.DataFrame()
    )


def add_news(catalog):
    path = ROOT / "data/raw/data_gpr_daily_recent.xls"
    raw = pd.read_excel(path)
    raw.columns = raw.columns.str.lower()
    raw = raw.set_index(pd.to_datetime(raw["date"]))
    catalog.add(
        "gpr_original",
        raw["gprd"],
        path,
        "Caldara and Iacoviello",
        "https://www.matteoiacoviello.com/gpr.htm",
        "GPRD",
        "D",
        "index",
        "Original daily newspaper keyword GPR",
        "news_two_days",
        REVISED,
        "CC BY with attribution",
    )
    path = ROOT / "data/raw/ai_gpr_data_daily.csv"
    raw = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")
    for name, column in (
        ("gpr_ai", "GPR_AI"),
        ("gpr_oil", "GPR_OIL"),
        ("gpr_keyword_matched", "GPR_AER"),
    ):
        catalog.add(
            name,
            raw[column],
            path,
            "Iacoviello and Tong",
            "https://www.matteoiacoviello.com/ai_gpr",
            column,
            "D",
            "index",
            "Daily " + column,
            "news_two_days",
            "Retrospective reconstruction",
            "CC BY with attribution",
        )
    path = ROOT / "data/stage11b1/corrected_news_features.csv"
    raw = pd.read_csv(path, parse_dates=["news_day"]).set_index("news_day").sort_index()
    known = pd.to_datetime(raw["news_available_assumed_utc"], utc=True).dt.tz_convert(
        "America/New_York"
    )
    for label in ("conflict_rate_per_1000", "threat_rate_per_1000"):
        name = f"gdelt_{label}"
        catalog.add(
            name,
            raw[label].where(raw["complete_eight_window_day"]),
            path,
            "GDELT Project",
            "https://www.gdeltproject.org/data.html",
            label,
            "D",
            "events per 1000",
            "Corrected Stage 11B1 sampled complete-day " + label,
            "stage11b1_assumed",
            "Retrospective sampled archive with assumed availability timestamps",
            "GDELT attribution",
        )
        catalog.book[name]["available_date"] = known.dt.tz_localize(
            None
        ).dt.normalize() + pd.Timedelta(days=1)


def price_features(values):
    returns = 100 * np.log(
        values.where(values > 0) / values.shift().where(values.shift() > 0)
    )
    frame = pd.DataFrame(
        {
            "level": values,
            "previous_date": values.index.to_series().shift(),
            "return_pct": returns,
            "absolute_return_pct": returns.abs(),
            "squared_return_pct2": returns.pow(2),
        }
    )
    for window in WINDOWS:
        rolling = returns.rolling(window)
        frame[f"vol_{window}_pct"] = rolling.std(ddof=1)
        frame[f"mean_{window}_pct"] = rolling.mean()
    return frame


def futures_pairs(book):
    contracts = {}
    for market in ("wti", "distillate", "rbob", "gas"):
        front, second = f"{market}_front", f"{market}_second"
        if front not in book or second not in book:
            continue
        front_prices = book[front]["value"].dropna().rename("front")
        prices = front_prices.to_frame().join(book[second]["value"].rename("second"))
        date = prices.index.to_series()
        month = date.dt.to_period("M")
        expiry = {}
        for bucket, rows in date.groupby(month):
            if market == "wti":
                candidates = rows.loc[rows <= bucket.start_time + pd.Timedelta(days=24)]
                if len(candidates) >= 4:
                    expiry[bucket] = candidates.iloc[-4]
            elif market == "gas":
                if len(rows) >= 3:
                    expiry[bucket] = rows.iloc[-3]
            else:
                expiry[bucket] = rows.iloc[-1]
        # An incomplete terminal month cannot identify a month-end expiration.
        if date.iloc[-1].day < 26:
            expiry.pop(month.iloc[-1], None)
        delivery = month + 1 + (date > month.map(expiry)).astype(int)
        roll = delivery.ne(delivery.shift()) & delivery.shift().notna()
        multi_month_jump = (
            delivery.sub(delivery.shift())
            .map(lambda x: x.n if pd.notna(x) else 0)
            .gt(1)
        )
        prior_front = prices["front"].shift()
        previous = prior_front.where(~roll, prices["second"].shift()).where(
            ~multi_month_jump
        )
        prices["delivery_month"] = delivery.astype(str)
        prices["second_delivery_month"] = (delivery + 1).astype(str)
        prices["front_inferred_last_trade"] = (delivery - 1).map(expiry)
        prices["roll"] = roll
        prices["previous_date"] = date.shift()
        prices["previous_same_contract_price"] = previous
        prices["within_front_log_pct"] = 100 * np.log(
            prices["front"].where(prices["front"] > 0)
            / prior_front.where((prior_front > 0) & ~roll)
        )
        prices["chained_log_pct"] = 100 * np.log(
            prices["front"].where(prices["front"] > 0) / previous.where(previous > 0)
        )
        prices["same_contract_change"] = prices["front"] - previous
        spread = prices["second"] - prices["front"]
        prices["term_spread_c2_minus_c1"] = spread
        prices["curve"] = np.sign(spread).map(
            {-1: "backwardation", 0: "flat", 1: "contango"}
        )
        if market == "distillate":
            prices["specification"] = np.where(
                delivery >= pd.Period("2013-05", freq="M"), "ULSD", "heating_oil"
            )
        contracts[market] = prices
    return contracts


def targets_for(markets):
    targets = []
    for market in ORIGINALS:
        squared = markets[market]["squared_return_pct2"].loc[BEGIN:END]
        dates = squared.index.to_series()
        block = pd.DataFrame({"market": market, "date": dates, "split": split(dates)})
        for horizon in HORIZONS:
            end = dates.shift(-horizon)
            same = end.notna() & (split(end) == block["split"])
            average = squared.rolling(horizon).mean().shift(-horizon)
            block[f"mean_sq_next_{horizon}"] = average.where(same)
            block[f"target_end_{horizon}"] = end.where(same & average.notna())
        targets.append(block)
    return pd.concat(targets, ignore_index=True)


def asof(spine, payload, freshness):
    payload = payload.dropna(subset=["available_date"]).sort_values(
        ["available_date", "source_date"]
    )
    payload = payload.loc[payload["source_date"].eq(payload["source_date"].cummax())]
    payload = payload.assign(
        available_date=payload["available_date"].astype(spine.dtype)
    )
    return pd.merge_asof(
        pd.DataFrame({"date": spine}),
        payload,
        left_on="date",
        right_on="available_date",
        direction="backward",
        tolerance=pd.Timedelta(days=freshness),
    ).set_index("date")


def aligned_series(spine, name, rows, carried):
    columns = [
        "value",
        "available_date",
        *[x for x in ("mom_pct", "yoy_pct", "change") if x in rows],
    ]
    payload = (
        rows[columns].dropna(subset=["value"]).assign(source_date=lambda x: x.index)
    )
    return asof(spine, payload, carried).add_prefix(name + "_")


def event_panel(weekly):
    eia = weekly.rename(columns={"release_date": "event_date"}).assign(
        event="EIA crude inventories",
        units="kbbl",
        release_timezone="America/New_York",
        value_basis="Archived first print; previous week as shown in this same release",
    )
    relative = "data/stage13/published_daily_events.csv"
    opec = pd.read_csv(ROOT / relative, parse_dates=["event_date"]).rename(
        columns={"combined_surprise": "opec_published_shock"}
    )
    opec = opec.assign(
        event="OPEC Degasperi shock",
        units="author instrument units",
        source_snapshot=relative,
        value_basis="Market-based research shock instrument",
    )
    gdp = pd.read_excel(
        RAW / "gdp_vintages.xlsx", sheet_name="Vintage History", header=None
    )
    quarter = gdp[0].where(gdp[0].astype(str).str.fullmatch(r"\d{4}Q[1-4]")).ffill()
    advance = gdp[1].astype(str).str.match(r"^Advance", case=False) & quarter.notna()
    release = gdp[6].astype(str).str.extract(r"([A-Za-z]{3} \d{1,2}, \d{4})")[0]
    real = pd.DataFrame(
        {
            "event": "US GDP advance",
            "event_date": pd.to_datetime(release.loc[advance], format="%b %d, %Y"),
            "reference_date": pd.PeriodIndex(
                quarter.loc[advance], freq="Q"
            ).end_time.normalize(),
            "actual": pd.to_numeric(gdp.loc[advance, 4], errors="coerce"),
            "units": "annualized % real GDP growth",
            "release_timezone": "America/New_York",
            "value_basis": "BEA advance release",
            "source_snapshot": "data/stage17/raw/gdp_vintages.xlsx",
        }
    )
    index_name = "data/stage17/raw/wpsr_index.html"
    links = re.findall(
        r'href="([^"\s]+/wpsr_(20\d\d_\d\d_\d\d)\.php)"',
        (ROOT / index_name).read_text(encoding="utf-8", errors="replace"),
    )
    calendar_rows = [
        {
            "event_date": pd.Timestamp(d.replace("_", "-")),
            "official_release_link": EIA + url,
        }
        for url, d in set(links)
    ]
    schedule = pd.DataFrame(calendar_rows).drop_duplicates("event_date")
    schedule = schedule.loc[~schedule["event_date"].isin(eia["event_date"])].assign(
        event="EIA crude inventories",
        release_timezone="America/New_York",
        value_basis="Archived release date; first-print value unavailable",
        source_snapshot=index_name,
    )
    events = [eia, schedule, opec, real.dropna(subset=["event_date", "actual"])]
    for name, event in (
        ("cpi", "US CPI release calendar"),
        ("employment", "US employment release calendar"),
    ):
        path = RAW / f"{name}_release_dates.txt"
        if path.exists():
            lines = path.read_text(encoding="utf-8").split("Release Dates:")[-1]
            dates = pd.to_datetime(re.findall(r"^\d{4}-\d\d-\d\d$", lines, re.M))
            events.append(
                pd.DataFrame(
                    {
                        "event": event,
                        "event_date": dates,
                        "release_timezone": "America/New_York",
                        "value_basis": "ALFRED release-level calendar; can include revision-only dates",
                        "source_snapshot": path.relative_to(ROOT).as_posix(),
                    }
                )
            )
    fed = []
    for path in sorted(RAW.glob("fomc_*.html")):
        page = BeautifulSoup(path.read_bytes(), "html.parser")
        for link in page.find_all("a", href=True):
            label = link.get_text(" ", strip=True)
            href = link["href"]
            date = re.search(r"monetary(20\d{6})[a-z]\.htm", href)
            if date and label.lower() in {
                "html",
                "statement",
                "fomc statement",
                "policy statement",
            }:
                fed.append(
                    {
                        "event": "FOMC statement",
                        "event_date": pd.to_datetime(date[1], format="%Y%m%d"),
                        "release_timezone": "America/New_York",
                        "value_basis": "Fed archive statement link",
                        "source_snapshot": path.relative_to(ROOT).as_posix(),
                        "official_release_link": "https://www.federalreserve.gov" + href
                        if href.startswith("/")
                        else href,
                    }
                )
    if fed:
        events.append(pd.DataFrame(fed).drop_duplicates("event_date"))
    frame = pd.concat(events, ignore_index=True)
    frame = frame.loc[frame["event_date"].between(BEGIN, END)].sort_values(
        ["event_date", "event"]
    )
    frame["split"] = split(frame["event_date"])
    frame[["release_time_local", "consensus", "surprise"]] = np.nan
    return frame.reset_index(drop=True)


def build_panels(catalog, futures):
    book = catalog.book
    price_names = [
        name
        for name in (
            "brent",
            "wti",
            "henry_hub",
            "diesel_spot",
            "heating_oil_spot",
            "gasoline_spot",
            "xle_adjusted_close",
            "xle_nav_total",
            "spy_nav_total",
            "xop_nav_total",
        )
        if name in book
    ]
    markets = {
        name: price_features(book[name]["value"].dropna()) for name in price_names
    }
    spine = markets["brent"].index.union(markets["wti"].index).sort_values()
    spine = spine[(spine >= BEGIN) & (spine <= END)].rename("date")
    anchors = pd.DataFrame({"split": split(spine)}, index=spine)
    marks = {
        name: frame.reindex(spine).add_prefix(name + "_")
        for name, frame in markets.items()
    }
    oil = pd.concat([anchors, *(marks[name] for name in ORIGINALS)], axis=1)
    fuel_names = ["diesel_spot", "heating_oil_spot", "gasoline_spot"]
    product_marks = [
        marks[name] for name in ["henry_hub", *fuel_names] if name in marks
    ]
    products = pd.concat(
        [
            oil,
            *product_marks,
            *[
                frame.reindex(spine).add_prefix(name + "_")
                for name, frame in futures.items()
            ],
        ],
        axis=1,
    ).copy()
    if "wti" in futures:
        products["wti_front_minus_spot_usd_bbl"] = (
            products["wti_front"] - oil["wti_level"]
        )
    for fuel in fuel_names:
        if fuel in marks:
            products[f"{fuel}_minus_wti_usd_bbl"] = (
                42 * marks[fuel][f"{fuel}_level"] - oil["wti_level"]
            )
    price_groups = [
        name for name in price_names if name.startswith(("xle", "xop", "spy"))
    ]
    etfs = pd.concat(
        [
            oil,
            *[marks[name] for name in price_groups],
            *[
                book[name]["value"].rename(name + "_raw").reindex(spine)
                for name in ("xle_nav", "spy_nav", "xop_nav")
                if name in book
            ],
        ],
        axis=1,
    )
    connected = anchors.copy()
    for name in ["brent", "wti", "henry_hub", "diesel_spot", *price_groups]:
        if name in marks:
            connected[[f"{name}_return_pct", f"{name}_previous_date"]] = marks[name][
                [f"{name}_return_pct", f"{name}_previous_date"]
            ]
            if name != "brent":
                same_span = connected[f"{name}_previous_date"].eq(
                    connected["brent_previous_date"]
                )
                connected[f"{name}_brent_matched_interval_pct"] = connected[
                    f"{name}_return_pct"
                ].where(same_span)
    metadata = {row["variable"]: row for row in catalog.inventory}
    time_limited = {"D": 7, "W": 28, "M": 120, "A": 500}
    fundamental_features = [
        aligned_series(spine, name, book[name], time_limited[meta["frequency"]])
        for name, meta in metadata.items()
        if meta["frequency"] in {"W", "M", "A"}
        and meta["timing_rule"] != "single_vintage_only"
    ]
    fundamentals = pd.concat([anchors, *fundamental_features], axis=1)
    lagged_daily = [
        aligned_series(spine, name, book[name], 7)
        for name, meta in metadata.items()
        if meta["frequency"] == "D"
        and name not in markets
        and not name.endswith(("_front", "_second", "_nav"))
    ]
    lagged_returns = []
    for name, frame in markets.items():
        payload = (
            frame.drop(columns="previous_date")
            .join(book[name]["available_date"])
            .assign(source_date=lambda x: x.index)
        )
        lagged_returns.append(asof(spine, payload, 7).add_prefix(name + "_"))
    for name, frame in futures.items():
        payload = frame[
            ["term_spread_c2_minus_c1", "same_contract_change", "chained_log_pct"]
        ].join(book[f"{name}_front"]["available_date"])
        lagged_returns.append(
            asof(spine, payload.assign(source_date=lambda x: x.index), 7).add_prefix(
                f"{name}_futures_"
            )
        )
    ml = pd.concat([fundamentals, *lagged_daily, *lagged_returns], axis=1)
    combined = pd.concat(
        [
            products,
            etfs.drop(columns=oil.columns),
            fundamentals.drop(columns="split"),
            *lagged_daily,
        ],
        axis=1,
    )
    panels = {
        "economic_fundamentals": fundamentals,
        "futures_products": products,
        "energy_investment": etfs,
        "connectedness": connected,
        "ml_predictors": ml,
        "extended_combined": combined,
    }
    return {
        name: frame.copy().reset_index() for name, frame in panels.items()
    }, targets_for(markets)


def coverage_reports(panels, catalog, ledger):
    matched = [
        "brent_return_pct",
        "wti_brent_matched_interval_pct",
        "henry_hub_brent_matched_interval_pct",
    ]
    etf = (
        "xle_adjusted_close"
        if "xle_adjusted_close" in catalog.book
        else "xle_nav_total"
    )
    oil = ["brent_return_pct", "wti_return_pct"]
    fundamentals = [
        f"{name}_value"
        for name in ("world_crude", "opec_fixed_crude", "us_crude", "us_crude_stocks")
    ]
    profiles = {
        "economic_fundamentals": {"core fundamentals": fundamentals},
        "futures_products": {
            "WTI curve + oil and products": oil
            + [
                "wti_front",
                "wti_second",
                "henry_hub_return_pct",
                "heating_oil_spot_return_pct",
            ]
        },
        "energy_investment": {
            "oil + XLE": oil + [f"{etf}_return_pct"],
            "oil + three issuer NAV series": oil
            + [
                "xle_nav_total_return_pct",
                "spy_nav_total_return_pct",
                "xop_nav_total_return_pct",
            ],
        },
        "connectedness": {
            "matched endpoints oil + gas": matched,
            "matched endpoints oil + gas + XLE": matched
            + [f"{etf}_brent_matched_interval_pct"],
        },
        "ml_predictors": {"core features": oil + fundamentals},
        "extended_combined": {
            "oil + gas + XLE + core fundamentals": oil
            + ["henry_hub_return_pct", f"{etf}_return_pct"]
            + fundamentals
        },
        "events": {"numeric actual": ["actual"], "consensus surprise": ["surprise"]},
        **{
            f"ml_targets_{market}": {
                f"next {n}": [f"mean_sq_next_{n}"] for n in HORIZONS
            }
            for market in ORIGINALS
        },
    }
    coverage, missing = [], []
    for name, frame in panels.items():
        date = "event_date" if name == "events" else "date"
        subsets = {"all rows": [], **profiles.get(name, {})}
        if name == "events":
            subsets.update({event: [] for event in frame["event"].unique()})
        for label, required in subsets.items():
            present = len(frame)
            if name == "events" and label in frame["event"].unique():
                match = frame.loc[frame["event"].eq(label)]
                reason = "event family subset"
            elif all(column in frame for column in required):
                match = frame.dropna(subset=required)
                reason = (
                    "at least one required value or matched interval is absent"
                    if required
                    else "base rows preserved"
                )
            else:
                match = frame.iloc[:0]
                reason = "at least one requested series was unavailable"
            coverage.append(
                dict(
                    panel=name,
                    profile=label,
                    date_start=match[date].min(),
                    date_end=match[date].max(),
                    observations=len(match),
                    train=match["split"].eq("train").sum(),
                    validation=match["split"].eq("validation").sum(),
                    later_evaluation=match["split"].eq("later_evaluation").sum(),
                    alignment_or_profile_loss=present - len(match),
                    reason=reason,
                    variables=" | ".join(
                        required or [col for col in frame if col not in {date, "split"}]
                    ),
                )
            )
        for period, group in [("all", frame), *frame.groupby("split")]:
            for variable, number in group.isna().sum().items():
                missing.append(
                    dict(
                        panel=name,
                        split=period,
                        variable=variable,
                        rows=len(group),
                        present=len(group) - number,
                        missing=number,
                    )
                )
    inventory = pd.DataFrame(catalog.inventory)
    dates = {Path(key).name: item.get("download_date") for key, item in ledger.items()}
    inventory["download_date"] = inventory["dataset"].map(
        lambda value: " | ".join(
            sorted(
                {
                    dates.get(name)
                    or "reused snapshot; see prior-stage source metadata"
                    for name in value.split(" | ")
                }
            )
        )
    )
    inventory["series_checksum"] = inventory["variable"].map(
        {
            key: hashlib.sha256(
                frame.loc[BEGIN:END]
                .to_csv(date_format="%Y-%m-%d", lineterminator="\n")
                .encode()
            ).hexdigest()
            for key, frame in catalog.book.items()
        }
    )
    save(inventory, RESULTS / "data_inventory.csv")
    save(pd.DataFrame(coverage), RESULTS / "sample_coverage.csv")
    save(pd.DataFrame(missing), RESULTS / "missing_data_summary.csv")
    save(
        inventory[
            [
                "variable",
                "frequency",
                "timing_rule",
                "archive_release_dates",
                "vintage_availability",
                "original_source_url",
            ]
        ],
        RESULTS / "information_timing.csv",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authorized",
        type=Path,
        default=ROOT.parent / "master_thesis_authorized_evidence",
    )
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    ledger = json.loads((RAW / "manifest.json").read_bytes())
    catalog = Catalog()
    weekly = weekly_first_prints()
    add_eia_fred(catalog, args.authorized, weekly)
    add_international(catalog)
    actions = add_markets(catalog, args.authorized)
    add_news(catalog)
    futures = futures_pairs(catalog.book)
    panels, targets = build_panels(catalog, futures)
    for name, frame in panels.items():
        save(frame, OUTPUT / f"{name}.csv")
    save(targets, OUTPUT / "ml_targets.csv")
    events = event_panel(weekly)
    save(events, OUTPUT / "economic_announcements.csv")
    save(actions, OUTPUT / "etf_action_audit.csv")
    for market, frame in futures.items():
        save(
            frame.loc[BEGIN:END].rename_axis("date").reset_index(),
            OUTPUT / f"{market}_contracts.csv",
        )
    if (RAW / "brent_expiries.html").exists():
        page = BeautifulSoup((RAW / "brent_expiries.html").read_bytes(), "html.parser")
        html_rows = [tr.find_all(["th", "td"]) for tr in page.select("table tr")]
        rows = [
            [cell.get_text(" ", strip=True) for cell in row] for row in html_rows if row
        ]
        table = pd.DataFrame(rows[1:], columns=rows[0])
        save(table, OUTPUT / "brent_ice_expiries.csv")
    observations = pd.concat(
        [
            frame.loc[BEGIN:END].assign(variable=name).reset_index()
            for name, frame in catalog.book.items()
        ],
        ignore_index=True,
    )
    save(observations, OUTPUT / "observations.csv")
    annual = []
    for name in ("world_crude", "us_crude", "opec_fixed_crude"):
        rates = catalog.book[name]["value"].loc["2000":"2020"]
        volumes = rates * rates.index.days_in_month / 1000
        for year, values in volumes.groupby(volumes.index.year):
            months = int(values.count())
            annual.append(
                {
                    "series": name,
                    "year": year,
                    "reported_months": months,
                    "million_barrels": values.sum() if months == 12 else np.nan,
                }
            )
    save(pd.DataFrame(annual), OUTPUT / "annual_crude_extraction_2000_2020.csv")
    for market, relative in ORIGINALS.items():
        original = pd.read_csv(ROOT / relative, parse_dates=["date"])
        panels[f"original_{market}"] = original.assign(split=split(original["date"]))
        panels[f"ml_targets_{market}"] = targets.loc[targets["market"].eq(market)]
    coverage_reports({**panels, "events": events}, catalog, ledger)


if __name__ == "__main__":
    main()
