"""Stage 19 forecast origins, release vintages, matched samples and model grids."""

from dataclasses import dataclass
from pathlib import Path
import json
import uuid

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "d0866e504c98fbe03034ae6e0b863ea7320931d4"
DATA = ROOT / "data/stage17/processed"
OUT = ROOT / "results/stage19"
LOCAL = ROOT / "data/stage19"
END = pd.Timestamp("2026-10-26")
FUTURES_END = pd.Timestamp("2024-04-05")
VALID = pd.Timestamp("2016-01-01")
LATER = pd.Timestamp("2020-01-01")
SEED = 191026
MARKETS = ("Brent", "WTI")
PARTS = ("training", "validation", "later")

# The fields ending in _source_date and _available_date are Stage 17 origin-day values.
FIELDS = {
    "vix": ("vix", "value", "D", 7, "index points"),
    "gpr": ("gpr_original", "value", "D", 7, "index"),
    "ovx": ("ovx", "value", "D", 7, "index points"),
    "inventory_first": (
        "us_crude_stocks_first_print",
        "change",
        "W",
        28,
        "million bbl",
    ),
    "inventory_revised": ("us_crude_stocks", "change", "W", 28, "million bbl"),
    "production": ("us_crude", "yoy_pct", "M", 120, "pct"),
    "us_mom": ("us_crude", "mom_pct", "M", 120, "pct"),
    "world_yoy": ("world_crude", "yoy_pct", "M", 120, "pct"),
    "opec_yoy": ("opec_fixed_crude", "yoy_pct", "M", 120, "pct"),
    "term": ("wti_futures", "term_spread_c2_minus_c1", "D", 7, "USD/bbl"),
    "distillate": ("us_distillate_stocks", "change", "W", 28, "million bbl"),
    "refinery": ("us_refinery_utilization", "change", "W", 28, "pp"),
    "consumption": ("us_petroleum_demand", "yoy_pct", "M", 120, "pct"),
}
DERIVED = {
    "inventory_abs": "inventory_first",
    "inventory_pct": "inventory_first",
    "term_pct": "term",
    "contango": "term",
    "backwardation": "term",
    "inventory_delayed": "inventory_revised",
    "production_delayed": "production",
}


@dataclass(frozen=True)
class Case:
    name: str
    factors: tuple
    group: str = "primary"
    ovx: bool = False
    start_year: int = 2000
    vintage_pair: bool = False


PRIMARY = (
    Case("first_print", ("inventory_first",)),
    Case("revised_inventory", ("inventory_revised",)),
    Case("production", ("production",)),
    Case("futures", ("term",)),
)
CASES = (
    PRIMARY
    + tuple(Case(c.name + "_ovx", c.factors, "ovx", True) for c in PRIMARY)
    + (
        Case("joint", ("inventory_revised", "production"), "joint"),
        Case("joint_ovx", ("inventory_revised", "production"), "joint", True),
        Case(
            "vintage_matched_first",
            ("inventory_first",),
            "sensitivity",
            vintage_pair=True,
        ),
        Case(
            "vintage_matched_revised",
            ("inventory_revised",),
            "sensitivity",
            vintage_pair=True,
        ),
    )
    + tuple(
        Case(factor, (factor,), "sensitivity")
        for factor in (
            "inventory_abs",
            "inventory_pct",
            "us_mom",
            "world_yoy",
            "opec_yoy",
            "term_pct",
            "contango",
            "distillate",
            "refinery",
            "consumption",
            "inventory_delayed",
            "production_delayed",
        )
    )
    + tuple(
        Case(c.name + "_start2007", c.factors, "sensitivity", start_year=2007)
        for c in PRIMARY
        if c.name != "first_print"
    )
)
# Primary LR family is fixed before inspecting any model or bootstrap output.
LR_CASES = ("first_print", "production", "futures")


def save_csv(frame, name, local=False):
    target = (LOCAL if local else OUT) / f"{name}.csv"
    temp = target.with_suffix(".tmp")
    frame.to_csv(
        temp,
        index=False,
        lineterminator="\n",
        date_format="%Y-%m-%d",
        float_format="%.12g",
    )
    temp.replace(target)


def save_json(path, obj):
    temp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def periods(dates):
    return np.select([dates < VALID, dates < LATER], PARTS[:2], default=PARTS[2])


def spec_grid(case, family):
    f = case.factors
    if case.group == "primary":
        table = [
            ("C", ()),
            ("V", ("vix",)),
            ("GV", ("vix", "gpr")),
            ("F", f),
            ("VF", ("vix", *f)),
            ("GVF", ("vix", "gpr", *f)),
        ]
        return (
            [("MS", tag, terms) for tag, terms in table]
            + [("MG", tag, terms) for tag, terms in table if tag != "F"]
            + [("bench", "CV", ())]
            + [("bench", "GARCH", ())]
        )
    if case.ovx:
        return [
            ("MS", "VO", ("vix", "ovx")),
            ("MS", "GVO", ("vix", "gpr", "ovx")),
            ("MS", "VOF", ("vix", "ovx", *f)),
            ("MS", "GVOF", ("vix", "gpr", "ovx", *f)),
        ]
    if case.group == "joint":
        return [
            ("MS", "V", ("vix",)),
            ("MS", "GV", ("vix", "gpr")),
            ("MS", "VF", ("vix", *f)),
            ("MS", "GVF", ("vix", "gpr", *f)),
        ]
    if family != "T":
        return []
    if (
        case.vintage_pair
        or case.start_year != 2000
        or any(p.endswith("_delayed") for p in f)
    ):
        return [
            ("MS", "V", ("vix",)),
            ("MS", "VF", ("vix", *f)),
            ("MG", "V", ("vix",)),
            ("MG", "VF", ("vix", *f)),
        ]
    return [("MS", "V", ("vix",)), ("MS", "VF", ("vix", *f))]


def shifted_source(rows, field, origins, days, freshness):
    source = (
        rows[["observation_date", "available_date", field]]
        .dropna()
        .sort_values(["available_date", "observation_date"])
    )
    source = source.loc[source.observation_date.eq(source.observation_date.cummax())]
    source = source.rename(
        columns={field: "value", "observation_date": "reference_date"}
    )
    source["available_date"] += pd.Timedelta(days=days)
    origin = pd.DataFrame({"origin": origins}).drop_duplicates().sort_values("origin")
    source["available_date"] = source.available_date.astype(origin.origin.dtype)
    return pd.merge_asof(
        origin,
        source,
        left_on="origin",
        right_on="available_date",
        tolerance=pd.Timedelta(days=freshness),
    ).set_index("origin")


def source_meta(covariate):
    return FIELDS[DERIVED.get(covariate, covariate)]


def histories():
    predictors = pd.read_csv(
        DATA / "ml_predictors.csv", low_memory=False, parse_dates=["date"]
    ).set_index("date")
    n = pd.read_csv(
        DATA / "observations.csv",
        low_memory=False,
        parse_dates=[
            "observation_date",
            "reference_period_end",
            "original_release_date",
            "available_date",
        ],
    )
    contracts = pd.read_csv(DATA / "wti_contracts.csv", parse_dates=["date"]).set_index(
        "date"
    )
    events = pd.read_csv(
        DATA / "economic_announcements.csv",
        low_memory=False,
        parse_dates=["reference_date", "event_date"],
    )
    prints = events.loc[
        events.event.eq("EIA crude inventories") & events.actual.notna()
    ].sort_values("event_date")
    prints = prints.drop_duplicates("reference_date", keep="first").set_index(
        "reference_date"
    )
    prices = pd.read_csv(
        DATA / "futures_products.csv",
        usecols=[
            "date",
            "brent_return_pct",
            "brent_previous_date",
            "wti_return_pct",
            "wti_previous_date",
        ],
        parse_dates=["date", "brent_previous_date", "wti_previous_date"],
    )
    histories = {}
    for market in MARKETS:
        lower = market.lower()
        base = (
            prices[["date", f"{lower}_return_pct", f"{lower}_previous_date"]]
            .rename(
                columns={f"{lower}_return_pct": "y", f"{lower}_previous_date": "origin"}
            )
            .dropna()
        )
        base = base.sort_values("date").reset_index(drop=True)
        base["native_row"] = np.arange(len(base))
        base["split"] = periods(base.date)
        by_origin = predictors.reindex(pd.DatetimeIndex(base.origin)).set_axis(
            base.index
        )
        for tag, (key, field, freq, _, units) in FIELDS.items():
            value = by_origin[f"{key}_{field}"]
            base[tag] = value / 1000 if units == "million bbl" else value
            base[f"{tag}_ref"] = pd.to_datetime(by_origin[f"{key}_source_date"])
            base[f"{tag}_avail"] = pd.to_datetime(by_origin[f"{key}_available_date"])
            published = (
                n.loc[n.variable.eq(key)]
                .set_index("observation_date")
                .original_release_date
            )
            base[f"{tag}_released"] = published.reindex(base[f"{tag}_ref"]).to_numpy()
            ref = base[f"{tag}_ref"]
            base[f"{tag}_ref_end"] = (
                ref + pd.offsets.MonthEnd(0) if freq == "M" else ref
            )
        for tag, delay, history in (
            ("inventory_delayed", 7, "inventory_revised"),
            ("production_delayed", 30, "production"),
        ):
            key, field, freq, fresh, unit = FIELDS[history]
            aligned = shifted_source(
                n.loc[n.variable.eq(key)], field, base.origin, delay, fresh
            ).reindex(base.origin)
            base[tag] = aligned.value.to_numpy() / (
                1000 if unit == "million bbl" else 1
            )
            ref = pd.Series(aligned.reference_date.to_numpy(), index=base.index)
            base[f"{tag}_ref"] = ref
            base[f"{tag}_avail"] = aligned.available_date.to_numpy()
            published = (
                n.loc[n.variable.eq(key)]
                .set_index("observation_date")
                .original_release_date
            )
            base[f"{tag}_released"] = published.reindex(ref).to_numpy()
            base[f"{tag}_ref_end"] = (
                ref + pd.offsets.MonthEnd(0) if freq == "M" else ref
            )
        ref = base.term_ref
        front = ref.map(contracts.front)
        second = ref.map(contracts.second)
        term = base.term
        end = base.date.le(FUTURES_END)
        base["term"] = term.where(end)
        base["term_pct"] = (100 * term / front).where(end & front.gt(0) & second.gt(0))
        base["contango"] = term.gt(0).astype(float).where(term.notna() & end)
        base["backwardation"] = term.lt(0).astype(float).where(term.notna() & end)
        base["inventory_abs"] = base.inventory_first.abs()
        prior = base.inventory_first_ref.map(prints.previous_report_value)
        base["inventory_pct"] = (base.inventory_first * 100000 / prior).where(
            prior.gt(0)
        )
        base = base.copy()
        for tag, key in DERIVED.items():
            if tag.endswith("_delayed"):
                continue
            for suffix in ("ref", "avail", "released", "ref_end"):
                base[f"{tag}_{suffix}"] = base[f"{key}_{suffix}"]
        histories[market] = base
    return histories


def frame_for(base, case):
    terms = ["vix", "gpr", *case.factors] + (["ovx"] if case.ovx else [])
    keep = base[terms].notna().all(axis=1) & base.date.dt.year.ge(case.start_year)
    if case.vintage_pair:
        keep &= (
            base.inventory_first.notna()
            & base.inventory_revised.notna()
            & base.inventory_first_ref.eq(base.inventory_revised_ref)
        )
    frame = base.loc[keep].copy()
    # Do not compress missing covariate rows or the two invalid WTI quote returns in April 2020.
    reset = frame.native_row.diff().ne(1) | frame.origin.ne(frame.date.shift())
    frame["segment"] = reset.cumsum().astype(int)
    return frame.reset_index(drop=True)


def sample_ledgers(data):
    coverage, counts, timing, gaps, collinearity = [], [], [], [], []
    for market, base in data.items():
        for case in CASES:
            frame = frame_for(base, case)
            columns = ["vix", "gpr", *case.factors] + (["ovx"] if case.ovx else [])
            for split in PARTS:
                window = frame.loc[frame.split.eq(split)]
                native = base.loc[base.split.eq(split)]
                count = len(window)
                coverage.append(
                    dict(
                        market=market,
                        sample=case.name,
                        split=split,
                        n=count,
                        excluded=len(native) - count,
                        segments=window.segment.nunique(),
                        first=window.date.min(),
                        last=window.date.max(),
                        longest_segment=window.groupby("segment").size().max(),
                    )
                )
                for factor in columns:
                    _, _, freq, fresh, units = source_meta(factor)
                    ages = (window.origin - window[f"{factor}_avail"]).dt.days
                    release_ages = (
                        window.origin - window[f"{factor}_released"]
                    ).dt.days
                    available = window[f"{factor}_avail"].le(window.origin)
                    release = window[f"{factor}_released"]
                    timing.append(
                        dict(
                            market=market,
                            sample=case.name,
                            split=split,
                            factor=factor,
                            n=count,
                            orderly=bool(
                                available.all()
                                and window[f"{factor}_ref"].lt(window.origin).all()
                                and (release.isna() | release.lt(window.origin)).all()
                            ),
                            age_max=ages.max(),
                            freshness_limit=fresh,
                            age_p50=ages.median(),
                        )
                    )
                    counts.append(
                        dict(
                            market=market,
                            sample=case.name,
                            split=split,
                            factor=factor,
                            frequency=freq,
                            units=units,
                            returns=count,
                            distinct_periods=window[f"{factor}_ref"].nunique(),
                            original_dates_known=release.nunique(),
                            updates=window[f"{factor}_avail"].nunique(),
                            original_release_age_median=release_ages.median(),
                            availability_age_max=ages.max(),
                            dates_with_fallback=int(release.isna().sum()),
                        )
                    )
                if split == "training" and len(window) > 4:
                    corr = window[columns].corr()
                    cond = np.linalg.cond(
                        (
                            (window[columns] - window[columns].mean())
                            / window[columns].std(ddof=0)
                        ).to_numpy()
                    )
                    for first in columns:
                        for second in columns:
                            if first < second:
                                collinearity.append(
                                    dict(
                                        market=market,
                                        sample=case.name,
                                        left=first,
                                        right=second,
                                        pearson=corr.at[first, second],
                                        design_condition=cond,
                                        n=count,
                                    )
                                )
            breaks = frame.loc[frame.segment.ne(frame.segment.shift())].copy()
            ones = (
                frame.groupby("segment")
                .agg(previous_end=("date", "max"), previous_row=("native_row", "max"))
                .shift()
            )
            for row in breaks.join(ones, on="segment").iloc[1:].itertuples(index=False):
                gaps.append(
                    dict(
                        market=market,
                        sample=case.name,
                        segment=row.segment,
                        new_start=row.date,
                        previous_end=row.previous_end,
                        excluded_native_returns=int(
                            row.native_row - row.previous_row - 1
                        ),
                        prior_quote=row.origin,
                    )
                )
    return {
        "sample_coverage": coverage,
        "predictor_release_counts": counts,
        "information_timing_checks": timing,
        "sample_gaps": gaps,
        "predictor_collinearity": collinearity,
    }


def main():
    save_json(
        OUT / "design.json",
        {
            "baseline": BASELINE,
            "primary_LR": [
                f"{c}: {m} Student-t MS-V vs MS-VF" for m in MARKETS for c in LR_CASES
            ],
            "primary_LR_selection": "Each market and one factor per hypothesis. Signed first print, US YoY, dollar spread.",
            "pilot": 49,
            "primary_valid": 199,
            "extend_rule": "999 if provisional Holm cutoff lies in the MC interval and the point p is within 0.012 of it",
            "forecast_bootstrap_draws": 4000,
            "fixed_parameters": "Training only through 2015, held fixed through validation and later. Sensitivity starts in 2007.",
            "path": "Reset at unavailable predictors or discontinuous observed returns. Update both GARCH states on every return within a segment.",
            "bootstrap_design": "Conditional parametric LR with fixed predictor designs and same resets, paired moving blocks for forecast losses",
            "seed": SEED,
        },
    )
    for name, rows in sample_ledgers(histories()).items():
        save_csv(pd.DataFrame(rows), name)


if __name__ == "__main__":
    main()
