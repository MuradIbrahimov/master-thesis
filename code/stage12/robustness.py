"""Prespecified rolling VAR, oil-regime and training-start sensitivities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from forecast import forecast
from evaluate import score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"


def read_panel():
    return pd.read_csv(
        DATA / "forecast_panel.csv",
        parse_dates=[
            "forecast_date",
            "target_first_date",
            "target_last_date",
            "asof_connectedness_date",
            "connectedness_source_date",
            "brent_regime_source_date",
            "wti_regime_source_date",
            "brent_laterfit_source_date",
            "wti_laterfit_source_date",
            "vix_source_date",
            "ovx_source_date",
        ],
    )


def alternate_connectedness(panel, variant):
    d = panel.drop(
        columns=[
            "tci",
            "brent_to_gas",
            "oil_to_xle",
            "connectedness_source_date",
            "connectedness_age_days",
        ]
    ).copy()
    source = variant[["date", "tci", "brent_to_gas", "oil_to_xle"]].rename(
        columns={"date": "connectedness_source_date"}
    )
    d = pd.merge_asof(
        d.sort_values("asof_connectedness_date"),
        source.sort_values("connectedness_source_date"),
        left_on="asof_connectedness_date",
        right_on="connectedness_source_date",
        direction="backward",
    )
    d = d.sort_values("forecast_date").reset_index(drop=True)
    d["connectedness_age_days"] = (
        d.forecast_date - d.connectedness_source_date
    ).dt.days
    d["eligible"] &= d.connectedness_age_days.between(7, 14) & d[
        ["tci", "brent_to_gas", "oil_to_xle"]
    ].notna().all(axis=1)
    return d


def main():
    base = read_panel()
    variants = pd.read_csv(
        OUT / "robustness_connectedness_paths.csv", parse_dates=["date"]
    )
    cases = {
        "horizon_5": (252, 5, "absolute"),
        "horizon_20": (252, 20, "absolute"),
        "window_500": (500, 10, "absolute"),
        "squared_proxy": (252, 10, "squared"),
    }
    summaries = []
    allpred = []
    allfit = []
    for case in [
        "primary",
        "horizon_5",
        "horizon_20",
        "window_500",
        "squared_proxy",
        "wti_regime",
        "train_start_2007",
        "train_start_2010",
    ]:
        panel = base.copy()
        start = "2000-01-01"
        if case in cases:
            window, horizon, proxy = cases[case]
            q = variants.loc[
                variants.window_n.eq(window)
                & variants.horizon.eq(horizon)
                & variants.proxy.eq(proxy)
            ]
            panel = alternate_connectedness(panel, q)
        if case == "wti_regime":
            panel["brent_prior_high_prob"] = panel.wti_prior_high_prob
            panel["brent_regime_source_date"] = panel.wti_regime_source_date
            panel["brent_prior_high_prob_laterfit"] = panel.wti_prior_high_prob_laterfit
            panel["brent_laterfit_source_date"] = panel.wti_laterfit_source_date
        if case == "train_start_2007":
            start = "2007-01-01"
        if case == "train_start_2010":
            start = "2010-01-01"
        if case == "primary":
            pred = pd.read_csv(
                OUT / "model_predictions.csv",
                parse_dates=[
                    "forecast_date",
                    "target_first_date",
                    "target_last_date",
                    "fit_max_label_date",
                    "connectedness_source_date",
                    "brent_regime_source_date",
                    "vix_source_date",
                    "ovx_source_date",
                ],
            )
            fitlog = pd.DataFrame()
        else:
            pred, fitlog, _ = forecast(panel, case=case, train_start=start)
        perf, _, _, _ = score(pred)
        perf.insert(0, "case", case)
        perf["train_start"] = start
        perf["training_eligible_n"] = int(
            (
                panel.eligible & panel.split.eq("train") & panel.forecast_date.ge(start)
            ).sum()
        )
        perf["primary_validation_date_overlap"] = int(
            len(
                set(pred.loc[pred.split.eq("validation"), "forecast_date"])
                & set(
                    base.loc[
                        base.eligible & base.split.eq("validation"), "forecast_date"
                    ]
                )
            )
        )
        summaries.append(perf)
        if case != "primary":
            allpred.append(pred)
            allfit.append(fitlog)
        print(
            case,
            perf.loc[
                perf.model.isin(("B1", "C1", "C2", "C3")),
                ["split", "model", "n", "brier", "log_loss"],
            ].to_string(index=False),
            flush=True,
        )
    pd.concat(summaries, ignore_index=True).to_csv(
        OUT / "robustness_results.csv", index=False, float_format="%.12g"
    )
    pd.concat(allpred, ignore_index=True).to_csv(
        OUT / "robustness_predictions.csv", index=False, float_format="%.12g"
    )
    pd.concat(allfit, ignore_index=True).to_csv(
        OUT / "robustness_fit_log.csv", index=False
    )


if __name__ == "__main__":
    main()
