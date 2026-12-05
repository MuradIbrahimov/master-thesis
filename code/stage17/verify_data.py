"""Verify Stage 17 data, independently recompute selected outputs and audit preservation."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect_data import DATA, RAW, RESULTS, ROOT, sha
from prepare_panels import BEGIN, END, HORIZONS, ORIGINALS, OUTPUT, WINDOWS, save

BASELINE = "f4aa0e9bc540b044c30909532de5a9a0a1d1c7cb"
PANELS = (
    "economic_fundamentals",
    "futures_products",
    "energy_investment",
    "connectedness",
    "ml_predictors",
    "extended_combined",
)
AUTHORIZED_METADATA_EDITS = {".gitignore", "REPRODUCIBILITY.md"}


def hashes(paths):
    return {path.name: sha(path) for path in sorted(paths)}


def read(name, dates=("date",)):
    return pd.read_csv(
        OUTPUT / f"{name}.csv", parse_dates=list(dates), low_memory=False
    )


def period(date):
    if date.year < 2016:
        return "train"
    if date.year < 2020:
        return "validation"
    return "later_evaluation"


def preserve(check):
    receipt = DATA / "prework.json"
    if receipt.exists():
        snapshot = json.loads(receipt.read_bytes())
        protected = {
            name: digest
            for name, digest in snapshot["files"].items()
            if name not in AUTHORIZED_METADATA_EDITS
        }
        changed = [
            name
            for name, digest in protected.items()
            if not (ROOT / name).is_file() or sha(ROOT / name) != digest
        ]
        check(
            "Existing workspace bytes",
            snapshot["commit"] == BASELINE and not changed,
            f"{len(protected)} pre-existing paths checked; changed: {changed}",
        )
    else:
        drift = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                BASELINE,
                "--",
                "code",
                "data",
                "results",
                "thesis",
                "notebooks",
                "archives",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
        protected = [
            name
            for name in drift
            if not name.startswith(("code/stage17/", "results/stage17/"))
        ]
        check(
            "Tracked baseline files",
            not protected,
            f"Protected tracked changes: {protected}",
        )


def check_quotes(check, audit, products, obs):
    for market, original in ORIGINALS.items():
        history = pd.read_csv(ROOT / original, parse_dates=["date"]).set_index("date")
        column = f"{market}_return_pct"
        paired = (
            products.set_index("date")[[column]]
            .join(history[[column]], lsuffix="_new", rsuffix="_old")
            .dropna()
        )
        difference = (paired.iloc[:, 0] - paired.iloc[:, 1]).abs().max()
        check(
            f"{market} legacy spot return consistency",
            len(paired) > 6000 and difference < 2e-7,
            f"{len(paired)} common observations; maximum absolute difference {difference:.3g} percentage points",
        )
        quotes = obs.loc[(obs.variable == market) & obs.value.notna()].set_index(
            "observation_date"
        )["value"]
        prices = quotes.to_list()
        log_moves = [
            math.log(prices[index] / prices[index - 1]) * 100
            if min(prices[index], prices[index - 1]) > 0
            else math.nan
            for index in range(1, len(prices))
        ]
        product = products.set_index("date").loc[quotes.index]
        check(
            f"{market} independent spot return formula",
            np.allclose(product[column].iloc[1:], log_moves, atol=1e-8, equal_nan=True),
            f"{len(log_moves)} adjacent quote pairs; positive prices required",
        )
        audit.append(
            dict(
                check=f"{market} nonpositive quotes",
                status="reviewed",
                detail=", ".join(quotes.loc[quotes <= 0].index.strftime("%Y-%m-%d"))
                or "none",
            )
        )
        for window in WINDOWS:
            independent = np.std(log_moves[-window:], ddof=1)
            check(
                f"{market} trailing volatility {window}",
                math.isclose(
                    independent,
                    product[f"{market}_vol_{window}_pct"].iloc[-1],
                    abs_tol=1e-8,
                ),
                f"Independent sample standard deviation of final {window} quote returns",
            )
    for fuel in ("diesel_spot", "heating_oil_spot", "gasoline_spot"):
        spread = f"{fuel}_minus_wti_usd_bbl"
        if spread not in products:
            continue
        same_day = products[[f"{fuel}_level", "wti_level", spread]].dropna()
        check(
            f"{fuel} crude spread units",
            len(same_day) > 3000
            and np.allclose(
                same_day[spread],
                same_day[f"{fuel}_level"] * 42 - same_day["wti_level"],
                atol=1e-8,
            ),
            f"{len(same_day)} same-date observations converted at 42 gallons per barrel",
        )


def check_futures(check, audit, obs):
    cutoff = pd.Timestamp("2024-04-05")
    for market in ("wti", "distillate", "rbob", "gas"):
        table = read(
            f"{market}_contracts",
            ("date", "previous_date", "front_inferred_last_trade"),
        )
        table["delivery_change"] = table["delivery_month"].ne(
            table["delivery_month"].shift()
        )
        source = obs.loc[obs.variable.eq(f"{market}_front") & obs.value.notna()]
        check(
            f"{market} native front settlement preservation",
            table.date.is_unique
            and table.date.is_monotonic_increasing
            and table.date.max() == cutoff
            and len(table) == len(source)
            and np.allclose(table.front, source.value),
            f"{len(table)} front quotes through {cutoff.date()}",
        )
        expected = np.where(
            table["roll"], table["second"].shift(), table["front"].shift()
        )
        prior = table["previous_same_contract_price"]
        usable = prior.notna() & table.index.to_series().gt(0)
        expected = pd.Series(expected, index=table.index)
        check(
            f"{market} roll linking",
            np.allclose(prior[usable], expected[usable])
            and table.loc[table.roll, "within_front_log_pct"].isna().all()
            and table["delivery_change"].iloc[1:].eq(table["roll"].iloc[1:]).all(),
            f"{table.roll.sum()} inferred switches. Prior C2 settlement used when present.",
        )
        valid = prior.gt(0) & table["front"].gt(0)
        independent = [
            100 * math.log(current / previous)
            for current, previous in zip(table.loc[valid, "front"], prior[valid])
        ]
        check(
            f"{market} futures return and curve identity",
            np.allclose(table.loc[valid, "chained_log_pct"], independent, atol=1e-8)
            and table.loc[~valid, "chained_log_pct"].isna().all()
            and np.allclose(
                table["second"] - table["front"],
                table["term_spread_c2_minus_c1"],
                equal_nan=True,
            ),
            f"{valid.sum()} valid chained log returns and audited same-day term spreads",
        )
        big = table.loc[table["chained_log_pct"].abs() >= 15, ["date", "roll"]]
        for date, roll in big.itertuples(index=False, name=None):
            audit.append(
                dict(
                    check=f"{market} futures absolute log return at least 15%",
                    status="retained for review",
                    detail=f"{date.date()}; inferred roll={roll}; settlement pair retained",
                )
            )
        if market == "wti":
            april = table.set_index("date").loc["2020-04-20":"2020-04-22"]
            check(
                "April 2020 WTI expiry independent quote anchors",
                april["front"].tolist() == [-37.63, 10.01, 13.78]
                and april["delivery_month"].tolist()
                == ["2020-05", "2020-05", "2020-06"]
                and april["chained_log_pct"].iloc[:2].isna().all()
                and math.isclose(april["previous_same_contract_price"].iloc[-1], 11.57),
                "April 20 negative May settlement, April 21 expiration, April 22 linked to April 21 June settlement",
            )
        if market == "distillate":
            check(
                "Heating oil to ULSD specification",
                table["specification"]
                .eq(np.where(table.delivery_month >= "2013-05", "ULSD", "heating_oil"))
                .all(),
                "May 2013 delivery starts the ULSD specification",
            )


def check_predictors(check, ml, obs):
    avail = [column for column in ml if column.endswith("_available_date")]
    lookahead = 0
    for column in avail:
        available = pd.to_datetime(ml[column])
        reference = pd.to_datetime(
            ml[column.replace("_available_date", "_source_date")]
        )
        lookahead += int(
            (
                available.gt(ml.date) | reference.ge(ml.date) | reference.ge(available)
            ).sum()
        )
    check(
        "All ML predictor dates",
        len(avail) > 25
        and lookahead == 0
        and not any(
            column.startswith(("mean_sq_next_", "target_end_")) for column in ml
        ),
        f"{len(avail)} feature date pairs checked against New York calendar-day origin; {lookahead} violations",
    )
    release = obs["original_release_date"].notna()
    check(
        "Archived publication dates precede availability",
        (
            obs.loc[release, "available_date"]
            > obs.loc[release, "original_release_date"]
        ).all()
        and (
            obs.loc[release, "original_release_date"]
            > obs.loc[release, "reference_period_end"]
        ).all(),
        f"{release.sum()} archive-dated observation rows",
    )
    profiles = {
        "us_crude": 120,
        "us_crude_stocks": 28,
        "us_crude_stocks_first_print": 28,
        "world_crude": 120,
    }
    for name, days in profiles.items():
        records = obs.loc[
            obs.variable.eq(name) & obs.value.notna() & obs.available_date.notna()
        ]
        independently = 0
        # The published native panel starts in 2000. Earlier warm-up observations
        # can still be selected by the first months of the modeled sample.
        for row in ml.loc[ml.date >= "2001-01-01"].iloc[::19][
            ["date", f"{name}_value", f"{name}_available_date"]
        ].itertuples(index=False, name=None):
            date, value, availability = row
            asof = records.loc[
                (records.available_date <= date)
                & (records.available_date >= date - pd.Timedelta(days=days))
            ]
            if asof.empty:
                independently += int(pd.notna(value))
            else:
                most_recent = asof.sort_values(
                    ["observation_date", "available_date"]
                ).iloc[-1]
                independently += int(
                    not math.isclose(value, most_recent.value, abs_tol=1e-7)
                    or pd.Timestamp(availability) != most_recent.available_date
                )
        check(
            f"{name} independent publication alignment",
            independently == 0,
            f"Checked every nineteenth daily row from 2001 onward; {independently} differences",
        )
    month = obs.loc[obs.variable.eq("us_crude")].set_index("observation_date")
    date = pd.Timestamp("2020-05-01")
    current = month.at[date, "value"]
    expected = (
        (current / month.at[date - pd.DateOffset(months=1), "value"] - 1) * 100,
        (current / month.at[date - pd.DateOffset(months=12), "value"] - 1) * 100,
    )
    check(
        "Production growth independently recomputed",
        np.allclose(
            month.loc[date, ["mom_pct", "yoy_pct"]].astype(float), expected, atol=1e-8
        ),
        "Calendar-month baselines for May 2020",
    )


def check_targets(check, products):
    targets = read("ml_targets")
    possible = {"train": 0, "validation": 0, "later_evaluation": 0}
    mismatch = 0
    for market in ORIGINALS:
        product = products.set_index("date")
        frame = targets.loc[targets.market.eq(market)].set_index("date")
        values = product.loc[frame.index, f"{market}_return_pct"].to_numpy()
        days = list(frame.index)
        for horizon in HORIZONS:
            actual = frame[f"mean_sq_next_{horizon}"].to_numpy()
            endpoint = pd.to_datetime(frame[f"target_end_{horizon}"])
            for index, date in enumerate(days):
                future = values[index + 1 : index + horizon + 1]
                valid = (
                    len(future) == horizon
                    and period(days[index + horizon]) == period(date)
                    and np.isfinite(future).all()
                )
                if valid:
                    expected = sum(value * value for value in future) / horizon
                    mismatch += int(
                        not math.isclose(
                            actual[index], expected, rel_tol=1e-8, abs_tol=1e-10
                        )
                        or endpoint.iloc[index] != days[index + horizon]
                    )
                    possible[period(date)] += 1
                else:
                    mismatch += int(
                        pd.notna(actual[index]) or pd.notna(endpoint.iloc[index])
                    )
    check(
        "Every forward target recomputed, split boundaries enforced",
        mismatch == 0,
        f"{sum(possible.values())} nonblank horizon targets; {mismatch} value or endpoint differences",
    )


def check_etfs(check, audit):
    records = read("etf_action_audit")
    for ticker, group in records.groupby("ticker"):
        nav = group["nav"].where(group["nav"] > 0)
        expected = (
            group["new_shares_per_old"] * (nav + group["cash_per_share"]) / nav.shift()
        )
        matched = group["nav_gross_return"].notna() & expected.notna()
        outsized = group.loc[group["nav_gross_return"].sub(1).abs() >= 0.15]
        check(
            f"{ticker.upper()} ETF cash and split arithmetic",
            group.date.is_unique
            and np.allclose(
                expected[matched], group.loc[matched, "nav_gross_return"], atol=1e-8
            )
            and group.loc[group.new_shares_per_old.ne(1), "nav_gross_return"]
            .sub(1)
            .abs()
            .lt(0.08)
            .all(),
            f"{matched.sum()} NAV return pairs and {(group.new_shares_per_old != 1).sum()} verified split rows",
        )
        audit.extend(
            {
                "check": f"{ticker.upper()} NAV absolute return at least 15%",
                "status": "retained for review",
                "detail": str(date.date()),
            }
            for date in outsized.date
        )
        audit.extend(
            {
                "check": f"{ticker.upper()} nonpositive issuer NAV",
                "status": "raw retained; return unavailable",
                "detail": str(date.date()),
            }
            for date in group.loc[group.nav.le(0), "date"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild from the cached bytes and compare output checksums",
    )
    parser.add_argument("--authorized", type=Path)
    args = parser.parse_args()
    checks, audit = [], []

    def check(name, passed, detail):
        checks.append(
            dict(check=name, status="pass" if passed else "fail", detail=detail)
        )

    preserve(check)
    ledger = json.loads((RAW / "manifest.json").read_bytes())
    registered = {
        name: item["sha256"]
        for name, item in ledger.items()
        if item["status"] == "collected"
    }
    invalid = [
        name
        for name, digest in registered.items()
        if not (RAW / name).exists() or sha(RAW / name) != digest
    ]
    check(
        "Raw acquisition integrity",
        not invalid,
        f"{len(registered)} registered snapshots; mismatches: {invalid}",
    )
    output_hashes = hashes(OUTPUT.glob("*.csv"))
    if args.rebuild:
        command = [sys.executable, str(ROOT / "code/stage17/prepare_panels.py")]
        if args.authorized:
            command.extend(["--authorized", str(args.authorized)])
        subprocess.run(command, cwd=ROOT, check=True)
        check(
            "Rebuild is byte-identical",
            hashes(OUTPUT.glob("*.csv")) == output_hashes,
            f"{len(output_hashes)} processed CSVs rebuilt from cached downloads and pinned inputs",
        )
    obs = read(
        "observations",
        (
            "observation_date",
            "reference_period_end",
            "original_release_date",
            "available_date",
            "vintage_date",
        ),
    )
    check(
        "Unique chronological native observations",
        ~obs.duplicated(["variable", "observation_date"]).any()
        and bool(
            obs.groupby("variable")["observation_date"]
            .apply(lambda dates: dates.is_monotonic_increasing)
            .all()
        ),
        f"{len(obs)} native observations across {obs.variable.nunique()} series including explicit missing quotes",
    )
    check(
        "Native date cutoff and no infinite values",
        obs.observation_date.between(BEGIN, END).all()
        and not np.isinf(obs.select_dtypes(include=np.number)).any().any(),
        f"Study cutoff {END.date()}",
    )
    inventory = pd.read_csv(RESULTS / "data_inventory.csv").set_index("variable")
    inventory_bounds = obs.dropna(subset=["value"]).groupby("variable").size()
    check(
        "Inventory matches normalized native counts",
        inventory.loc[inventory_bounds.index, "observed_count"]
        .eq(inventory_bounds)
        .all(),
        f"{len(inventory_bounds)} nonempty source series",
    )
    ranges = {
        "us_refinery_utilization": (0, 100),
        "us_unemployment": (0, 100),
        "world_crude": (1, 150000),
        "opec_fixed_crude": (1, 70000),
        "us_crude_stocks": (1, 1000000),
    }
    for name, bounds in ranges.items():
        values = obs.loc[obs.variable.eq(name), "value"].dropna()
        check(
            f"{name} canonical unit and plausible bounds",
            not values.empty and values.between(*bounds).all(),
            f"{len(values)} observed values in documented bounds {bounds}",
        )
    spine = pd.DatetimeIndex(
        obs.loc[
            obs.variable.isin(ORIGINALS) & obs.value.notna(), "observation_date"
        ].unique()
    ).sort_values()
    for name in PANELS:
        frame = read(name)
        check(
            f"{name} dates and splits",
            frame.date.is_unique
            and frame.date.is_monotonic_increasing
            and frame.date.tolist() == spine.tolist()
            and frame["split"].eq(frame.date.map(period)).all()
            and not np.isinf(frame.select_dtypes(include=np.number)).any().any(),
            f"{len(frame)} oil-calendar rows; no global intersection loss",
        )
    products = read("futures_products")
    check_quotes(check, audit, products, obs)
    check_futures(check, audit, obs)
    check_predictors(check, read("ml_predictors"), obs)
    check_targets(check, products)
    check_etfs(check, audit)
    announcements = read("economic_announcements", ("event_date",))
    events_ok = not announcements.duplicated(["event", "event_date"]).any()
    check(
        "Event timestamps and consensus discipline",
        events_ok
        and announcements.event_date.between(BEGIN, END).all()
        and announcements.loc[announcements.consensus.isna(), "surprise"].isna().all(),
        f"{len(announcements)} event rows; no consensus proxy",
    )
    extraction = read("annual_crude_extraction_2000_2020", ())
    independent_year = obs.loc[
        (obs.variable == "world_crude") & obs.observation_date.dt.year.eq(2000)
    ]
    volume = sum(
        value * date.days_in_month / 1000
        for date, value in zip(
            independent_year.observation_date, independent_year.value
        )
    )
    check(
        "Annual extraction coverage and independent conversion",
        len(extraction) == 63
        and extraction.reported_months.eq(12).all()
        and math.isclose(
            extraction.loc[
                extraction.series.eq("world_crude") & extraction.year.eq(2000),
                "million_barrels",
            ].iloc[0],
            volume,
        ),
        "Each 2000–2020 year has 12 native monthly rates for each of the three aggregates",
    )
    save(pd.DataFrame(checks), RESULTS / "verification.csv")
    save(pd.DataFrame(audit), RESULTS / "data_quality_checks.csv")
    save(
        pd.DataFrame(
            [
                {"dataset": name, "sha256": digest}
                for name, digest in output_hashes.items()
            ]
        ),
        RESULTS / "processed_checksums.csv",
    )
    failures = [row for row in checks if row["status"] == "fail"]
    print(f"{len(checks) - len(failures)}/{len(checks)} checks passed")
    for failure in failures:
        print(failure)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
