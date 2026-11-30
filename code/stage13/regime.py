"""Pre-event M1 support and precision gate for two component interactions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"


def main():
    events = pd.read_csv(
        DATA / "matched_event_panel.csv",
        parse_dates=["event_date", "pre_event_state_source_date"],
    )
    outcomes = pd.read_csv(DATA / "forward_volatility.csv", parse_dates=["event_date"])
    d = outcomes.merge(events, on=["oil", "event_date"], validate="many_to_one")
    rows = []
    for (oil, horizon), block in d.groupby(["oil", "horizon"]):
        q = block.loc[block.event_date.ge("2016-01-01")].dropna(
            subset=["prior_high_state_prob", "pre_20_vol_pct", "prior_vix"]
        )
        p = q.prior_high_state_prob.to_numpy(float)
        s = q.supply_instrument.to_numpy(float)
        info = q.information_instrument.to_numpy(float)
        x = np.c_[
            np.ones(len(q)), q.pre_20_vol_pct, q.prior_vix, s, info, p, s * p, info * p
        ]
        # A design-based sensitivity calculation, not an interaction fit.
        baseline = x[:, :6]
        residual = (
            q.log_rv.to_numpy(float)
            - baseline @ np.linalg.lstsq(baseline, q.log_rv, rcond=None)[0]
        )
        noise = np.sqrt(np.sum(residual**2) / max(1, len(q) - baseline.shape[1]))
        for component, column in (("supply", 6), ("information", 7)):
            others = np.delete(x, column, axis=1)
            independent = (
                x[:, column]
                - others @ np.linalg.lstsq(others, x[:, column], rcond=None)[0]
            )
            se_proxy = noise / np.sqrt(np.sum(independent**2))
            rows.append(
                dict(
                    oil=oil,
                    horizon=horizon,
                    interaction=f"{component}_instrument_x_prior_high_probability",
                    n=len(q),
                    design_parameters=x.shape[1],
                    residual_df_if_fitted=len(q) - x.shape[1],
                    supply_events=int(np.count_nonzero(s)),
                    information_events=int(np.count_nonzero(info)),
                    high_probability_events=int(np.sum(p > 0.8)),
                    low_probability_events=int(np.sum(p < 0.2)),
                    high_probability_supply=int(np.sum((p > 0.8) & (s != 0))),
                    high_probability_information=int(np.sum((p > 0.8) & (info != 0))),
                    design_rank=int(np.linalg.matrix_rank(x)),
                    approximate_se_native_units=se_proxy,
                    mde_80pct_power_native_units=2.8 * se_proxy,
                    gate_passed=bool(
                        len(q) >= 60
                        and min(np.count_nonzero(s), np.count_nonzero(info)) >= 20
                    ),
                    result="not_estimated_due_to_sparsity",
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(
        OUT / "regime_interaction_feasibility.csv", index=False, float_format="%.12g"
    )
    assert not table.gate_passed.any()
    (OUT / "regime_interaction_status.json").write_text(
        json.dumps(
            dict(
                status="not_estimated_due_to_sparsity",
                fit_end="2015-12-31",
                timing="all probabilities filtered using strictly prior Brent returns",
                rule="require at least 60 exact-date events and 20 in each component before fitting two interaction coefficients",
                observed_n={oil: int(q.n.iloc[0]) for oil, q in table.groupby("oil")},
                rationale="37/36 post-2015 matched events versus eight interaction-model parameters; only 7/6 events have prior high-state probability above 0.8",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        table[
            [
                "oil",
                "horizon",
                "interaction",
                "n",
                "high_probability_events",
                "mde_80pct_power_native_units",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
