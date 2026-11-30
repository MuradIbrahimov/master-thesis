"""Describe delayed connectedness by prior filtered oil-volatility state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
INDICATORS = ("tci", "brent_to_gas", "oil_to_xle")


def main():
    panel = pd.read_csv(
        DATA / "forecast_panel.csv",
        parse_dates=[
            "forecast_date",
            "connectedness_source_date",
            "brent_regime_source_date",
            "wti_regime_source_date",
        ],
    )
    d = panel.loc[panel.eligible].copy()
    assert d.connectedness_source_date.le(d.forecast_date - pd.Timedelta(days=7)).all()
    assert d.brent_regime_source_date.lt(d.forecast_date).all()
    d["state_group"] = np.select(
        [d.brent_prior_high_prob.le(0.2), d.brent_prior_high_prob.ge(0.8)],
        ["low_probability", "high_probability"],
        default="intermediate",
    )
    rows = []
    for (split, group), q in d.groupby(["split", "state_group"]):
        row = dict(
            split=split,
            state_group=group,
            n=len(q),
            mean_prior_high_probability=q.brent_prior_high_prob.mean(),
            mean_trailing_brent_sd20=q.brent_sd20.mean(),
            mean_ovx=q.ovx_lag.mean(),
        )
        for col in INDICATORS:
            row[f"mean_{col}"] = q[col].mean()
        rows.append(row)
    for group, q in d.groupby("state_group"):
        row = dict(
            split="all_descriptive",
            state_group=group,
            n=len(q),
            mean_prior_high_probability=q.brent_prior_high_prob.mean(),
            mean_trailing_brent_sd20=q.brent_sd20.mean(),
            mean_ovx=q.ovx_lag.mean(),
        )
        for col in INDICATORS:
            row[f"mean_{col}"] = q[col].mean()
        rows.append(row)
    group_table = pd.DataFrame(rows)
    group_table.to_csv(
        OUT / "regime_connectedness.csv", index=False, float_format="%.12g"
    )
    regress = []
    for split, q in [("all_descriptive", d)] + list(d.groupby("split")):
        X = sm.add_constant(q[["brent_prior_high_prob", "brent_sd20", "ovx_lag"]])
        for col in INDICATORS:
            fit = sm.OLS(q[col], X).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
            for term in X.columns:
                regress.append(
                    dict(
                        split=split,
                        outcome=col,
                        n=len(q),
                        term=term,
                        coefficient=fit.params[term],
                        standard_error=fit.bse[term],
                        p_value=fit.pvalues[term],
                        ci95_low=fit.conf_int().loc[term, 0],
                        ci95_high=fit.conf_int().loc[term, 1],
                        r2=fit.rsquared,
                    )
                )
    pd.DataFrame(regress).to_csv(
        OUT / "regime_adjustment.csv", index=False, float_format="%.12g"
    )
    print(group_table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
