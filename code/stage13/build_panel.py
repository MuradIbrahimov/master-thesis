"""Exact-date OPEC event matching and pre/post oil-volatility construction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"
EPSILON = 0.01  # fixed squared percentage-point return units, before estimation
HORIZONS = (1, 5, 10)


def oil_returns(oil):
    if oil == "brent":
        q = pd.read_csv(ROOT / "data/processed/01_brent_max.csv", parse_dates=["date"])
        return q[["date", "brent_return_pct", "observation_gap_calendar_days"]].rename(
            columns={
                "brent_return_pct": "return_pct",
                "observation_gap_calendar_days": "gap_days",
            }
        )
    q = pd.read_csv(
        ROOT / "data/processed/01_wti_price_return_audit.csv", parse_dates=["date"]
    )
    return q.loc[
        q.return_valid.eq(True),
        ["date", "wti_return_pct", "observation_gap_calendar_days"],
    ].rename(
        columns={
            "wti_return_pct": "return_pct",
            "observation_gap_calendar_days": "gap_days",
        }
    )


def last_quote(frame, date, name):
    p = frame.loc[frame.observation_date.le(date - pd.Timedelta(days=2))]
    if p.empty:
        return (pd.NaT, np.nan, np.nan)
    row = p.iloc[-1]
    age = (date - row.observation_date).days
    return (row.observation_date, float(row[name]) if age <= 7 else np.nan, age)


def main():
    events = pd.read_csv(
        DATA / "published_daily_events.csv", parse_dates=["event_date"]
    )
    events = events.loc[events.event_date.ge("2000-01-01")].copy()
    vix = pd.read_csv(ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"])
    vix.VIXCLS = pd.to_numeric(vix.VIXCLS, errors="coerce")
    vix = vix.dropna(subset=["VIXCLS"])
    ovx = pd.read_csv(
        ROOT / "results/stage11a_ovx/11a_ovx_fred_download.csv",
        parse_dates=["observation_date"],
    )
    ovx.OVXCLS = pd.to_numeric(ovx.OVXCLS, errors="coerce")
    ovx = ovx.dropna(subset=["OVXCLS"])
    state = pd.read_csv(
        ROOT / "data/stage12/filtered_regime_probabilities.csv", parse_dates=["date"]
    )
    state = state.loc[
        state.oil.eq("brent") & state.parameter_period.eq("validation")
    ].sort_values("date")
    mapped = []
    forward = []
    for oil in ("brent", "wti"):
        ret = (
            oil_returns(oil)
            .dropna(subset=["return_pct"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        ret = ret.loc[ret.date.le("2026-10-26")].reset_index(drop=True)
        assert ret.date.is_unique and ret.date.is_monotonic_increasing
        positions = {d: i for i, d in enumerate(ret.date)}
        for e in events.itertuples():
            day = e.event_date
            idx = positions.get(day)
            future = ret.loc[ret.date.gt(day), "date"]
            next_date = future.iloc[0] if len(future) else pd.NaT
            vix_date, vix_value, vix_age = last_quote(vix, day, "VIXCLS")
            ovx_date, ovx_value, ovx_age = last_quote(ovx, day, "OVXCLS")
            state_prior = state.loc[state.date.lt(day)]
            state_date = (
                state_prior.date.iloc[-1]
                if len(state_prior) and day >= pd.Timestamp("2016-01-01")
                else pd.NaT
            )
            state_prob = (
                float(state_prior.filtered_high.iloc[-1])
                if pd.notna(state_date)
                else np.nan
            )
            row = dict(
                oil=oil,
                event_date=day,
                mapped_market_date=day if idx is not None else pd.NaT,
                mapping_rule="exact_valid_return_date"
                if idx is not None
                else "unmatched_no_same_day_valid_return",
                next_valid_return_date_if_unmatched=next_date,
                supply_instrument=e.supply_instrument,
                information_instrument=e.information_instrument,
                combined_surprise=e.combined_surprise,
                sp500_surprise=e.sp500_surprise,
                component=e.component,
                event_return_pct=float(ret.return_pct.iloc[idx])
                if idx is not None
                else np.nan,
                vix_source_date=vix_date,
                prior_vix=vix_value,
                vix_age_days=vix_age,
                ovx_source_date=ovx_date,
                prior_ovx=ovx_value,
                ovx_age_days=ovx_age,
                pre_event_state_source_date=state_date,
                prior_high_state_prob=state_prob,
                state_parameter_fit_end="2015-12-31" if pd.notna(state_date) else "",
            )
            if idx is not None:
                before = ret.iloc[max(0, idx - 20) : idx]
                for h in (5, 20):
                    recent = before.tail(h)
                    row[f"pre_{h}_vol_pct"] = (
                        float(np.sqrt(np.mean(recent.return_pct**2)))
                        if len(recent) == h
                        else np.nan
                    )
                    row[f"pre_{h}_abs_mean_pct"] = (
                        float(np.mean(abs(recent.return_pct)))
                        if len(recent) == h
                        else np.nan
                    )
                    row[f"pre_{h}_source_first_date"] = (
                        recent.date.iloc[0] if len(recent) == h else pd.NaT
                    )
                    row[f"pre_{h}_source_last_date"] = (
                        recent.date.iloc[-1] if len(recent) == h else pd.NaT
                    )
                for h in HORIZONS:
                    window = ret.iloc[idx + 1 : idx + 1 + h]
                    if len(window) != h:
                        continue
                    rv = float(np.mean(window.return_pct.to_numpy(float) ** 2))
                    forward.append(
                        dict(
                            oil=oil,
                            event_date=day,
                            mapped_market_date=day,
                            horizon=h,
                            outcome_first_date=window.date.iloc[0],
                            outcome_last_date=window.date.iloc[-1],
                            outcome_max_return_gap_days=int(window.gap_days.max()),
                            rv_pct2=rv,
                            log_rv=np.log(rv + EPSILON),
                            epsilon_pct2=EPSILON,
                        )
                    )
            mapped.append(row)
    panel = pd.DataFrame(mapped).sort_values(["oil", "event_date"])
    outcome = pd.DataFrame(forward).sort_values(["oil", "event_date", "horizon"])
    assert not panel.duplicated(["oil", "event_date"]).any()
    assert (outcome.outcome_first_date > outcome.event_date).all()
    assert (
        panel.loc[panel.mapped_market_date.notna(), "mapped_market_date"]
        .eq(panel.loc[panel.mapped_market_date.notna(), "event_date"])
        .all()
    )
    assert (
        panel.loc[
            panel.pre_event_state_source_date.notna(), "pre_event_state_source_date"
        ]
        .lt(panel.loc[panel.pre_event_state_source_date.notna(), "event_date"])
        .all()
    )
    panel.to_csv(DATA / "matched_event_panel.csv", index=False, float_format="%.15g")
    outcome.to_csv(DATA / "forward_volatility.csv", index=False, float_format="%.15g")
    panel.loc[
        panel.prior_high_state_prob.notna(),
        [
            "oil",
            "event_date",
            "mapped_market_date",
            "pre_event_state_source_date",
            "state_parameter_fit_end",
            "prior_high_state_prob",
            "component",
            "supply_instrument",
            "information_instrument",
        ],
    ].to_csv(
        OUT / "pre_event_regime_probabilities.csv", index=False, float_format="%.15g"
    )
    counts = []
    for oil, q in panel.groupby("oil"):
        for period, part in (
            ("2000_onward", q),
            ("before_2016", q.loc[q.event_date.lt("2016-01-01")]),
            ("2016_onward", q.loc[q.event_date.ge("2016-01-01")]),
            ("2020_2025", q.loc[q.event_date.between("2020-01-01", "2025-12-31")]),
        ):
            m = part.loc[part.mapped_market_date.notna()]
            counts.append(
                dict(
                    oil=oil,
                    period=period,
                    published_events=len(part),
                    exact_matched_events=len(m),
                    unmatched_events=len(part) - len(m),
                    matched_supply=int(m.supply_instrument.ne(0).sum()),
                    matched_information=int(m.information_instrument.ne(0).sum()),
                    with_prior_vix=int(m.prior_vix.notna().sum()),
                    with_prior_ovx=int(m.prior_ovx.notna().sum()),
                    with_prior_M1=int(m.prior_high_state_prob.notna().sum()),
                )
            )
    market_counts = pd.DataFrame(counts)
    market_counts.to_csv(OUT / "event_market_coverage.csv", index=False)
    source_counts = pd.read_csv(OUT / "source_event_coverage.csv")
    source_counts["oil"] = "publisher_all"
    source_counts["published_events"] = source_counts.n
    source_counts["exact_matched_events"] = np.nan
    source_counts["unmatched_events"] = np.nan
    source_counts["matched_supply"] = np.nan
    source_counts["matched_information"] = np.nan
    market_counts = market_counts.rename(columns={"period": "scope"})
    market_counts["n"] = market_counts.exact_matched_events
    market_counts["supply_nonzero"] = market_counts.matched_supply
    market_counts["information_nonzero"] = market_counts.matched_information
    pd.concat([source_counts, market_counts], ignore_index=True).to_csv(
        OUT / "event_coverage.csv", index=False
    )
    (OUT / "panel_metadata.json").write_text(
        json.dumps(
            dict(
                returns="existing percentage log returns from immediately prior observed positive price pair",
                mapping="exact valid oil-return date only; unmatched event dates not moved",
                event_day="descriptive only, announcement timestamp unavailable",
                forward_horizons=HORIZONS,
                rv="mean of next h observed squared percentage returns",
                epsilon_pct2=EPSILON,
                control_time="strictly before event; VIX/OVX quote at least two calendar days old and at most seven",
                prior_regime="Brent M1 parameters fitted through 2015; available only for post-2015 event analysis; prior filtered probability",
                unmatched_event_dates=panel.loc[
                    panel.mapped_market_date.isna(),
                    ["oil", "event_date", "next_valid_return_date_if_unmatched"],
                ]
                .astype(str)
                .to_dict("records"),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(counts).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
