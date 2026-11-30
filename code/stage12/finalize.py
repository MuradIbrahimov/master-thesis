"""Machine-readable Stage 12 execution metadata and artifact inventory."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
REQUIRED = (
    DATA / "common_market_returns.csv",
    DATA / "stress_targets.csv",
    OUT / "data_coverage.csv",
    OUT / "rolling_connectedness.csv",
    OUT / "directional_connectedness.csv",
    OUT / "regime_connectedness.csv",
    OUT / "model_predictions.csv",
    OUT / "model_performance.csv",
    OUT / "paired_comparisons.csv",
    OUT / "robustness_results.csv",
    OUT / "verification_results.csv",
)


def main():
    missing = [str(p.relative_to(ROOT)) for p in REQUIRED if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    common = pd.read_csv(DATA / "common_market_returns.csv")
    panel = pd.read_csv(DATA / "forecast_panel.csv")
    rolling = pd.read_csv(OUT / "rolling_connectedness.csv")
    failures = pd.read_csv(OUT / "var_failures.csv")
    verify = pd.read_csv(OUT / "verification_results.csv")
    perf = pd.read_csv(OUT / "model_performance.csv")
    metadata = dict(
        status="completed_with_documented_limitations",
        stage="12_connectedness",
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
        ),
        seeds=dict(
            VAR_reordering=120012,
            WTI_M1_multistart=[1201, 1202, 1203],
            paired_block_bootstrap=120512,
        ),
        sample=dict(
            common_n=len(common),
            common_start=common.date.min(),
            common_end=common.date.max(),
            common_split_counts=common.split.value_counts().to_dict(),
            eligible_split_counts=panel.loc[panel.eligible, "split"]
            .value_counts()
            .to_dict(),
            matched_forecast_events=perf.loc[
                perf.model.eq("B0"), ["split", "n", "events"]
            ].to_dict("records"),
        ),
        model_design=dict(
            VAR="rolling VAR(1), four proxies, stable estimates only",
            primary_window=252,
            primary_gfevd_horizon=10,
            primary_proxy="absolute percentage log return",
            market_order=["brent", "wti", "gas", "xle"],
            gfevd_orientation="row affected/receiving, column transmitting/shock; row-normalized",
            future_stress="next five matched observations mean of gas and XLE squared percentage returns; > 90th percentile of targets ending by 2011-12-31",
            ridge_C_selection="B1-only training chronological folds 2013 and 2015; common C for all specifications",
            refits="quarterly expanding with only matured target labels; validation train-only; later uses train+validation and matured later labels",
            predictor_timing="rolling connectedness and market histories at least 7 calendar days old; VIX/OVX at least 2; oil filtered probability from strictly prior oil observation",
            filtering="no smoothed probabilities; validation through-2015 M1; later through-2019 M1 throughout each fit matrix",
            scaling="within each historical fit only",
            later_period_inference="exploratory reuse of previously examined 2020 onward years",
        ),
        numerical=dict(
            primary_VAR_valid=len(rolling),
            VAR_failures=failures.groupby(["window_n", "horizon", "proxy"])
            .size()
            .rename("n")
            .reset_index()
            .to_dict("records"),
            verification_pass=int(verify.status.eq("PASS").sum()),
            verification_fail=int(verify.status.eq("FAIL").sum()),
        ),
        caveats=[
            "OVX availability limits matched model training to 2007 onward; the underlying common return series begins in 2000",
            "EIA Henry Hub spot prices underlie FRED DHHNGSP; direct FRED CSV timed out",
            "Seven-calendar-day gas/connectedness delay is a conservative timing proxy, not an independently verified point-in-time release archive",
            "Historical XLE adjusted closes reflect later corporate-action adjustments; historical point-in-time adjusted vintages were not checked",
            "Previously inspected 2020 onward data are exploratory rather than untouched confirmatory evidence",
            "The 2010 training-start sensitivity reverses the small primary validation connectedness Brier gain",
            "Six squared-proxy VAR windows failed stability or covariance checks; they were recorded, not filled",
            "Generalized FEVD measures predictive variance attribution under a VAR, not causal transmission",
        ],
        reproduction_order=[
            f"python code/stage12/{x}.py"
            for x in (
                "acquire_data",
                "prepare_data",
                "preliminary",
                "connectedness",
                "regimes",
                "build_forecast_panel",
                "forecast",
                "evaluate",
                "regime_connectedness",
                "robustness",
                "verify",
                "finalize",
            )
        ],
        required_files=[str(p.relative_to(ROOT)).replace("\\", "/") for p in REQUIRED],
    )
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(
        "Stage12",
        metadata["status"],
        "required",
        len(REQUIRED),
        "verification",
        metadata["numerical"]["verification_pass"],
        flush=True,
    )


if __name__ == "__main__":
    main()
