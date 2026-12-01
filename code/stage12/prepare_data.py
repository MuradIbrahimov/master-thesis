"""Reconstruct four-market returns and preserve market-specific price intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
MARKETS = ("brent", "wti", "gas", "xle")
LIMIT = pd.Timestamp("2026-10-26")


def source(name):
    if name in ("brent", "wti"):
        key = "DCOILBRENTEU" if name == "brent" else "DCOILWTICO"
        raw = pd.read_csv(
            ROOT / "data/raw" / f"{key}.csv", parse_dates=["observation_date"]
        )
        return raw.rename(columns={"observation_date": "date", key: "price"})[
            ["date", "price"]
        ]
    if name == "gas":
        return pd.read_csv(
            DATA / "henry_hub_eia_prices.csv", parse_dates=["date"]
        ).rename(columns={"henry_hub_usd_per_mmbtu": "price"})
    return pd.read_csv(DATA / "xle_adjusted_prices.csv", parse_dates=["date"])[
        ["date", "xle_adjclose_usd_total_return_basis"]
    ].rename(columns={"xle_adjclose_usd_total_return_basis": "price"})


def make_returns(raw, name):
    raw = raw.copy().sort_values("date")
    raw.price = pd.to_numeric(raw.price, errors="coerce")
    assert raw.date.is_unique and raw.date.is_monotonic_increasing
    observed = raw.dropna(subset=["price"]).copy()
    observed["previous_date"] = observed.date.shift(1)
    observed["previous_price"] = observed.price.shift(1)
    observed["gap_days"] = (observed.date - observed.previous_date).dt.days
    observed["valid"] = observed.price.gt(0) & observed.previous_price.gt(0)
    observed["return_pct"] = np.nan
    valid = observed.valid
    observed.loc[valid, "return_pct"] = 100 * np.log(
        observed.loc[valid, "price"] / observed.loc[valid, "previous_price"]
    )
    observed = observed.loc[observed.date.between("2000-01-01", LIMIT)].copy()
    observed.to_csv(
        DATA / f"{name}_price_return_audit.csv", index=False, float_format="%.12g"
    )
    return raw, observed


def main():
    all_data = {}
    raw_data = {}
    for name in MARKETS:
        raw_data[name], all_data[name] = make_returns(source(name), name)
    # Independently compare retained Brent/WTI returns with the established files.
    for name, path, col in (
        ("brent", "01_brent_max.csv", "brent_return_pct"),
        ("wti", "01_wti_price_return_audit.csv", "wti_return_pct"),
    ):
        existing = pd.read_csv(ROOT / "data/processed" / path, parse_dates=["date"])
        merged = all_data[name][["date", "return_pct"]].merge(
            existing[["date", col]], on="date", how="inner"
        )
        mask = merged[col].notna()
        assert np.allclose(
            merged.loc[mask, "return_pct"], merged.loc[mask, col], atol=1e-8
        )
        if name == "wti":
            a = all_data[name].set_index("date")
            assert not a.loc[pd.Timestamp("2020-04-20"), "valid"]
            assert not a.loc[pd.Timestamp("2020-04-21"), "valid"]
            assert a.loc[pd.Timestamp("2020-04-22"), "valid"]
    common = None
    for name in MARKETS:
        d = all_data[name].loc[
            all_data[name].valid,
            ["date", "price", "previous_date", "gap_days", "return_pct"],
        ]
        d = d.rename(columns={c: f"{name}_{c}" for c in d.columns if c != "date"})
        common = (
            d
            if common is None
            else common.merge(d, on="date", how="inner", validate="one_to_one")
        )
    common = common.sort_values("date").reset_index(drop=True)
    common["split"] = np.select(
        [common.date.dt.year.le(2015), common.date.dt.year.le(2019)],
        ["train", "validation"],
        default="later",
    )
    assert common.date.is_unique and common.date.is_monotonic_increasing
    assert common[[f"{x}_return_pct" for x in MARKETS]].notna().all().all()
    common.to_csv(DATA / "common_market_returns.csv", index=False, float_format="%.12g")
    rows = []
    for name in MARKETS:
        raw = raw_data[name]
        obs = all_data[name]
        for year in range(2000, 2027):
            part = obs.loc[obs.date.dt.year.eq(year)]
            raw_part = raw.loc[raw.date.dt.year.eq(year)]
            rows.append(
                dict(
                    market=name,
                    year=year,
                    raw_date_rows=len(raw_part),
                    positive_prices=int(part.price.gt(0).sum()),
                    nonpositive_prices=int(part.price.le(0).sum()),
                    missing_price_rows=int(raw_part.price.isna().sum()),
                    valid_returns=int(part.valid.sum()),
                    matched_returns=int(common.date.dt.year.eq(year).sum()),
                    intervals_over_3_days=int(
                        part.loc[part.valid, "gap_days"].gt(3).sum()
                    ),
                    max_gap_days=float(part.gap_days.max()) if len(part) else np.nan,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "data_coverage.csv", index=False)
    (OUT / "data_preparation_metadata.json").write_text(
        json.dumps(
            dict(
                sample_end=str(LIMIT.date()),
                market_order=MARKETS,
                return_unit="100 log(P_t/P_previous_observed)",
                price_policy="immediately previous observed price, strict positive endpoints; no filling",
                xle_basis="Yahoo adjusted close, split/dividend adjusted",
                gas_basis="EIA Henry Hub spot price, underlying FRED DHHNGSP",
                common_counts={
                    k: int(v) for k, v in common.split.value_counts().items()
                },
                common_start=str(common.date.min().date()),
                common_end=str(common.date.max().date()),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "common",
        len(common),
        common.split.value_counts().to_dict(),
        common.date.min(),
        common.date.max(),
    )


if __name__ == "__main__":
    main()
