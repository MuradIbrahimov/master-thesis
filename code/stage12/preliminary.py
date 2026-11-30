"""Noncausal cross-market correlation and volatility diagnostics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
MARKETS = ("brent", "wti", "gas", "xle")


def main():
    d = pd.read_csv(DATA / "common_market_returns.csv", parse_dates=["date"])
    cols = [f"{m}_return_pct" for m in MARKETS]
    rows = []
    lagged = []
    rolling = []
    diag = []
    for label, part in (
        ("train", d.loc[d.split.eq("train")]),
        ("all_descriptive", d),
        ("2020", d.loc[d.date.dt.year.eq(2020)]),
        ("2022", d.loc[d.date.dt.year.eq(2022)]),
    ):
        for proxy, x in (
            ("return", part[cols]),
            ("absolute", part[cols].abs()),
            ("squared", part[cols] ** 2),
        ):
            corr = x.corr()
            for i, a in enumerate(MARKETS):
                for j, b in enumerate(MARKETS):
                    if i < j:
                        rows.append(
                            dict(
                                period=label,
                                proxy=proxy,
                                market_a=a,
                                market_b=b,
                                correlation=float(corr.iloc[i, j]),
                                n=len(part),
                            )
                        )
    for a in MARKETS:
        y = d.loc[d.split.eq("train"), f"{a}_return_pct"].to_numpy(float)
        lb = acorr_ljungbox(y**2, lags=[5, 10, 20], return_df=True)
        arch = het_arch(y, nlags=10, result_object=False)
        for lag in (5, 10, 20):
            diag.append(
                dict(
                    market=a,
                    period="train",
                    test="Ljung_Box_squared",
                    lag=lag,
                    statistic=float(lb.loc[lag, "lb_stat"]),
                    p_value=float(lb.loc[lag, "lb_pvalue"]),
                )
            )
        diag.append(
            dict(
                market=a,
                period="train",
                test="ARCH_LM",
                lag=10,
                statistic=float(arch[0]),
                p_value=float(arch[1]),
            )
        )
    x = d[cols].abs()
    for a in MARKETS:
        for b in MARKETS:
            if a == b:
                continue
            for lag in range(1, 6):
                lagged.append(
                    dict(
                        origin=a,
                        destination=b,
                        lag_matched_observations=lag,
                        train_abs_return_correlation=float(
                            x.loc[d.split.eq("train"), f"{a}_return_pct"]
                            .shift(lag)
                            .corr(x.loc[d.split.eq("train"), f"{b}_return_pct"])
                        ),
                    )
                )
    for a, b in (
        ("brent", "wti"),
        ("brent", "gas"),
        ("brent", "xle"),
        ("wti", "xle"),
        ("gas", "xle"),
    ):
        series = (
            d[f"{a}_return_pct"].abs().rolling(252).corr(d[f"{b}_return_pct"].abs())
        )
        rolling.append(
            pd.DataFrame(
                {
                    "date": d.date,
                    "market_a": a,
                    "market_b": b,
                    "rolling_252_abs_return_correlation": series,
                }
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "preliminary_correlations.csv", index=False)
    pd.DataFrame(lagged).to_csv(OUT / "lagged_dependence.csv", index=False)
    pd.DataFrame(diag).to_csv(OUT / "volatility_diagnostics.csv", index=False)
    pd.concat(rolling, ignore_index=True).to_csv(
        OUT / "rolling_correlations.csv", index=False
    )


if __name__ == "__main__":
    main()
