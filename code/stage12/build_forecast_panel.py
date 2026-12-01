"""Create leak-checked future gas/XLE stress targets and dated predictors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
MARKETS = ("brent", "wti", "gas", "xle")


def market_quotes(name):
    path = (
        ROOT / "data/raw/VIXCLS.csv"
        if name == "vix"
        else ROOT / "results/stage11a_ovx/11a_ovx_fred_download.csv"
    )
    key = "VIXCLS" if name == "vix" else "OVXCLS"
    d = pd.read_csv(path, parse_dates=["observation_date"])
    d[key] = pd.to_numeric(d[key], errors="coerce")
    return (
        d.dropna(subset=[key])
        .sort_values("observation_date")
        .rename(
            columns={"observation_date": f"{name}_source_date", key: f"{name}_lag"}
        )[[f"{name}_source_date", f"{name}_lag"]]
    )


def main():
    d = pd.read_csv(DATA / "common_market_returns.csv", parse_dates=["date"])
    assert d.date.is_unique and d.date.is_monotonic_increasing
    future = (
        d.gas_return_pct.to_numpy(float) ** 2 + d.xle_return_pct.to_numpy(float) ** 2
    ) / 2
    targets = []
    for i in range(len(d) - 5):
        end = i + 5
        targets.append(
            dict(
                forecast_date=d.date.iloc[i],
                target_first_date=d.date.iloc[i + 1],
                target_last_date=d.date.iloc[end],
                future_mean_squared_return_pct2=float(future[i + 1 : end + 1].mean()),
            )
        )
    targets = pd.DataFrame(targets)
    threshold_basis = targets.loc[targets.target_last_date.le("2011-12-31")]
    threshold = float(threshold_basis.future_mean_squared_return_pct2.quantile(0.9))
    assert len(threshold_basis) > 500 and threshold > 0
    targets["threshold_pct2"] = threshold
    targets["stress_5obs"] = targets.future_mean_squared_return_pct2.gt(
        threshold
    ).astype(int)
    targets["split"] = np.select(
        [
            targets.target_last_date.le("2015-12-31"),
            targets.forecast_date.ge("2016-01-01")
            & targets.target_last_date.le("2019-12-31"),
            targets.forecast_date.ge("2020-01-01"),
        ],
        ["train", "validation", "later"],
        default="embargo",
    )
    targets.to_csv(DATA / "stress_targets.csv", index=False, float_format="%.12g")
    source = d[["date"] + [f"{m}_return_pct" for m in MARKETS]].copy()
    for market in MARKETS:
        r = source[f"{market}_return_pct"]
        source[f"{market}_last_abs"] = r.abs()
        source[f"{market}_abs5"] = r.abs().rolling(5, min_periods=5).mean()
        source[f"{market}_sd20"] = r.rolling(20, min_periods=20).std(ddof=0)
    conn = pd.read_csv(OUT / "rolling_connectedness.csv", parse_dates=["date"])
    source = source.merge(
        conn[["date", "tci", "brent_to_gas", "oil_to_xle"]],
        on="date",
        how="left",
        validate="one_to_one",
    )
    source = source.drop(columns=[f"{m}_return_pct" for m in MARKETS])
    source = source.rename(columns={"date": "connectedness_source_date"})
    panel = targets.loc[targets.split.ne("embargo")].copy()
    panel["asof_connectedness_date"] = panel.forecast_date - pd.Timedelta(days=7)
    panel = pd.merge_asof(
        panel.sort_values("asof_connectedness_date"),
        source.sort_values("connectedness_source_date"),
        left_on="asof_connectedness_date",
        right_on="connectedness_source_date",
        direction="backward",
    )
    panel = panel.sort_values("forecast_date")
    for market in ("vix", "ovx"):
        q = market_quotes(market)
        panel[f"{market}_asof_date"] = panel.forecast_date - pd.Timedelta(days=2)
        panel = pd.merge_asof(
            panel.sort_values(f"{market}_asof_date"),
            q,
            left_on=f"{market}_asof_date",
            right_on=f"{market}_source_date",
            direction="backward",
        )
    regime = pd.read_csv(
        OUT / "regime_predictor_ledger.csv", parse_dates=["date", "source_date"]
    )
    for oil in ("brent", "wti"):
        r = regime.loc[
            regime.oil.eq(oil), ["date", "split", "source_date", "filtered_high"]
        ].rename(
            columns={
                "source_date": f"{oil}_regime_source_date",
                "filtered_high": f"{oil}_prior_high_prob",
            }
        )
        panel = panel.merge(
            r,
            left_on=["forecast_date", "split"],
            right_on=["date", "split"],
            how="left",
            validate="one_to_one",
        ).drop(columns="date")
    # A later refit must use one coherent through-2019 observation equation for its
    # entire fit matrix, including historical training and validation rows.
    paths = pd.read_csv(
        DATA / "filtered_regime_probabilities.csv", parse_dates=["date"]
    )
    for oil in ("brent", "wti"):
        q = paths.loc[
            paths.oil.eq(oil) & paths.parameter_period.eq("later"),
            ["date", "filtered_high"],
        ].rename(
            columns={
                "date": f"{oil}_laterfit_source_date",
                "filtered_high": f"{oil}_prior_high_prob_laterfit",
            }
        )
        panel = pd.merge_asof(
            panel.sort_values("forecast_date"),
            q.sort_values(f"{oil}_laterfit_source_date"),
            left_on="forecast_date",
            right_on=f"{oil}_laterfit_source_date",
            direction="backward",
            allow_exact_matches=False,
        )
    panel = panel.sort_values("forecast_date").reset_index(drop=True)
    panel["connectedness_age_days"] = (
        panel.forecast_date - panel.connectedness_source_date
    ).dt.days
    for market in ("vix", "ovx"):
        panel[f"{market}_age_days"] = (
            panel.forecast_date - panel[f"{market}_source_date"]
        ).dt.days
    panel["eligible"] = (
        panel.connectedness_age_days.between(7, 14)
        & panel.vix_age_days.between(2, 7)
        & panel.ovx_age_days.between(2, 7)
        & panel[
            [
                "tci",
                "brent_to_gas",
                "oil_to_xle",
                "brent_prior_high_prob",
                "wti_prior_high_prob",
            ]
        ]
        .notna()
        .all(axis=1)
    )
    cols = [
        f"{market}_{suffix}"
        for market in MARKETS
        for suffix in ("last_abs", "abs5", "sd20")
    ]
    panel["eligible"] &= np.isfinite(panel[cols].to_numpy(float)).all(axis=1)
    good = panel.loc[panel.eligible]
    assert good.connectedness_source_date.le(
        good.forecast_date - pd.Timedelta(days=7)
    ).all()
    assert good.brent_regime_source_date.lt(good.forecast_date).all()
    assert good.wti_regime_source_date.lt(good.forecast_date).all()
    assert good.brent_laterfit_source_date.lt(good.forecast_date).all()
    assert good.wti_laterfit_source_date.lt(good.forecast_date).all()
    assert good.vix_source_date.le(good.forecast_date - pd.Timedelta(days=2)).all()
    assert good.ovx_source_date.le(good.forecast_date - pd.Timedelta(days=2)).all()
    assert good.target_first_date.gt(good.forecast_date).all()
    panel.to_csv(DATA / "forecast_panel.csv", index=False, float_format="%.12g")
    panel[
        [
            "forecast_date",
            "split",
            "target_first_date",
            "target_last_date",
            "connectedness_source_date",
            "brent_regime_source_date",
            "wti_regime_source_date",
            "vix_source_date",
            "ovx_source_date",
            "connectedness_age_days",
            "vix_age_days",
            "ovx_age_days",
            "eligible",
        ]
    ].to_csv(OUT / "timestamp_audit.csv", index=False)
    (OUT / "stress_target_metadata.json").write_text(
        json.dumps(
            dict(
                threshold_basis_end="2011-12-31",
                threshold_basis_n=len(threshold_basis),
                threshold_pct2=threshold,
                future_horizon_matched_observations=5,
                source_rule="gas/XLE squared percentage returns averaged equally",
                forecast_cutoff="end of anchor matched date; target begins next matched date",
                gas_connectedness_lag="last common observation at least seven calendar days before anchor",
                vix_ovx_lag="last quote at least two calendar days before anchor, max age seven",
                sample_counts={k: int(v) for k, v in good.split.value_counts().items()},
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "threshold",
        threshold,
        "eligible",
        good.split.value_counts().to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    main()
