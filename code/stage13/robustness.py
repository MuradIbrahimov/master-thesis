"""Fixed Stage 13 sensitivity cases; primary exact-date results stay separate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from build_panel import oil_returns
from estimate import read_panel, fit, SUP, INF, CONTROL

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"


def next_session_rows():
    source = pd.read_csv(
        DATA / "matched_event_panel.csv",
        parse_dates=[
            "event_date",
            "mapped_market_date",
            "next_valid_return_date_if_unmatched",
        ],
    )
    extras = []
    mapping = []
    for oil in ("brent", "wti"):
        returns = (
            oil_returns(oil)
            .dropna(subset=["return_pct"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        positions = {d: i for i, d in enumerate(returns.date)}
        for row in source.loc[
            source.oil.eq(oil) & source.mapped_market_date.isna()
        ].itertuples():
            mapped = row.next_valid_return_date_if_unmatched
            delay = (mapped - row.event_date).days if pd.notna(mapped) else np.nan
            accepted = bool(pd.notna(mapped) and 1 <= delay <= 3)
            mapping.append(
                dict(
                    oil=oil,
                    event_date=row.event_date,
                    mapped_market_date=mapped,
                    delay_calendar_days=delay,
                    accepted=accepted,
                    rule="first_later_valid_return_max_3d",
                )
            )
            if not accepted:
                continue
            idx = positions[mapped]
            before = returns.loc[returns.date.lt(row.event_date)]
            if len(before) < 20:
                continue
            prior = before.tail(20)
            for h in (1, 5, 10):
                window = returns.iloc[idx + 1 : idx + 1 + h]
                if len(window) != h:
                    continue
                rv = float(np.mean(window.return_pct.to_numpy(float) ** 2))
                extras.append(
                    dict(
                        oil=oil,
                        event_date=row.event_date,
                        horizon=h,
                        outcome_first_date=window.date.iloc[0],
                        outcome_last_date=window.date.iloc[-1],
                        log_rv=np.log(rv + 0.01),
                        rv_pct2=rv,
                        supply_instrument=row.supply_instrument,
                        information_instrument=row.information_instrument,
                        combined_surprise=row.combined_surprise,
                        component=row.component,
                        pre_20_vol_pct=float(
                            np.sqrt(np.mean(prior.return_pct.to_numpy(float) ** 2))
                        ),
                        prior_vix=row.prior_vix,
                        prior_ovx=row.prior_ovx,
                        prior_high_state_prob=row.prior_high_state_prob,
                        mapped_market_date=mapped,
                    )
                )
    pd.DataFrame(mapping).to_csv(
        OUT / "next_session_mapping_sensitivity.csv", index=False
    )
    return pd.DataFrame(extras)


def nonoverlap(frame):
    chosen = []
    prior_end = pd.Timestamp("1900-01-01")
    for row in frame.sort_values("event_date").itertuples():
        if row.event_date > prior_end:
            chosen.append(row.Index)
            prior_end = row.outcome_last_date
    return frame.loc[chosen]


def main():
    primary = read_panel()
    next_rows = next_session_rows()
    old = pd.read_excel(
        DATA / "OPECshocks_shared_Jun23.xlsx",
        sheet_name="daily",
        parse_dates=["AnnouncementDate"],
    )
    old = old.rename(
        columns={
            "AnnouncementDate": "event_date",
            "sp500_neg": "old_supply",
            "sp500_pos": "old_information",
        }
    )
    records = []
    for oil in ("brent", "wti"):
        for horizon in (1, 5, 10):
            base = (
                primary.loc[primary.oil.eq(oil) & primary.horizon.eq(horizon)]
                .dropna(subset=["pre_20_vol_pct", "prior_vix"])
                .copy()
                .sort_values("event_date")
            )
            cases = {
                "primary_exact": base,
                "post2007_with_ovx": base.dropna(subset=["prior_ovx"]),
                "exclude_2020": base.loc[base.event_date.dt.year.ne(2020)],
                "nonoverlap": nonoverlap(base),
                "first_later_session": pd.concat(
                    [
                        base,
                        next_rows.loc[
                            next_rows.oil.eq(oil) & next_rows.horizon.eq(horizon)
                        ],
                    ],
                    ignore_index=True,
                ),
            }
            overlap = base.merge(
                old[["event_date", "old_supply", "old_information"]],
                on="event_date",
                how="inner",
            )
            cases["Jun25_on_Jun23_dates"] = overlap
            old_case = overlap.copy()
            old_case[SUP] = old_case.old_supply
            old_case[INF] = old_case.old_information
            cases["Jun23_on_same_dates"] = old_case
            for case, frame in cases.items():
                frame = frame.sort_values("event_date").dropna(
                    subset=[SUP, INF, "pre_20_vol_pct", "prior_vix"]
                )
                cols = (
                    CONTROL
                    + (("prior_ovx",) if case == "post2007_with_ovx" else ())
                    + (SUP, INF)
                )
                if len(frame) < 25:
                    continue
                model, hc, x = fit(frame, cols)
                names = list(x.columns)
                js = names.index(SUP)
                ji = names.index(INF)
                diff = hc.params[js] - hc.params[ji]
                se = np.sqrt(
                    hc.cov_params()[js, js]
                    + hc.cov_params()[ji, ji]
                    - 2 * hc.cov_params()[js, ji]
                )
                critical = t.ppf(0.975, model.df_resid)
                for term, j in (
                    (SUP, js),
                    (INF, ji),
                    ("supply_minus_information", None),
                ):
                    value = float(hc.params[j]) if j is not None else float(diff)
                    stderr = float(hc.bse[j]) if j is not None else float(se)
                    sd = (
                        frame.loc[frame[term].ne(0), term].std(ddof=1)
                        if j is not None
                        else np.nan
                    )
                    records.append(
                        dict(
                            oil=oil,
                            horizon=horizon,
                            case=case,
                            term=term,
                            n=len(frame),
                            supply_events=int(frame[SUP].ne(0).sum()),
                            information_events=int(frame[INF].ne(0).sum()),
                            estimate=value,
                            se_hc3=stderr,
                            ci95_low=value - critical * stderr,
                            ci95_high=value + critical * stderr,
                            nonzero_instrument_sd=sd,
                            one_nonzero_sd_effect=value * sd
                            if np.isfinite(sd)
                            else np.nan,
                            r2=model.rsquared,
                            release_scale="native Jun23"
                            if case == "Jun23_on_same_dates"
                            else "native Jun25",
                        )
                    )
            print(oil, horizon, "cases", len(cases), flush=True)
    pd.DataFrame(records).to_csv(
        OUT / "robustness_results.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
