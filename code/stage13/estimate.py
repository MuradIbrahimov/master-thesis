"""Noncausal event-level horizon regressions with sparse-event uncertainty."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import jarque_bera, t
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage13"
OUT = ROOT / "results/13_opec_shocks"
SEED = 130013
REPS = 1500
BLOCK = 3
SUP = "supply_instrument"
INF = "information_instrument"
CONTROL = ("pre_20_vol_pct", "prior_vix")
SPECS = {
    "A_controls": CONTROL,
    "B_combined": CONTROL + ("combined_surprise",),
    "C_two_components": CONTROL + (SUP, INF),
    "D_two_plus_regime": CONTROL + (SUP, INF, "prior_high_state_prob"),
}


def read_panel():
    events = pd.read_csv(DATA / "matched_event_panel.csv", parse_dates=["event_date"])
    forward = pd.read_csv(
        DATA / "forward_volatility.csv",
        parse_dates=["event_date", "outcome_first_date", "outcome_last_date"],
    )
    panel = forward.merge(events, on=["oil", "event_date"], validate="many_to_one")
    return panel.sort_values(["oil", "horizon", "event_date"])


def fit(data, columns):
    x = sm.add_constant(data[list(columns)], has_constant="add")
    y = data.log_rv.to_numpy(float)
    if np.linalg.matrix_rank(x.to_numpy(float)) != x.shape[1]:
        raise ValueError("singular event design")
    ols = sm.OLS(y, x).fit()
    hc = ols.get_robustcov_results(cov_type="HC3", use_t=True)
    return ols, hc, x


def bootstrap(data, columns, seed):
    x = np.c_[np.ones(len(data)), data[list(columns)].to_numpy(float)]
    y = data.log_rv.to_numpy(float)
    n = len(data)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, seed]))
    starts = rng.integers(0, n, size=(REPS, math.ceil(n / BLOCK)))
    idx = ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(REPS, -1)[:, :n]
    samples = []
    failed = 0
    for sample in idx:
        xx = x[sample]
        yy = y[sample]
        if np.linalg.matrix_rank(xx) < xx.shape[1]:
            failed += 1
            continue
        samples.append(np.linalg.lstsq(xx, yy, rcond=None)[0])
    if len(samples) < 0.9 * REPS:
        raise RuntimeError(f"Too many rank-deficient bootstrap replications {failed}")
    return np.asarray(samples), failed


def main():
    panel = read_panel()
    estimates = []
    contrasts = []
    benchmarks = []
    diagnostics = []
    influences = []
    replications = []
    for oil in ("brent", "wti"):
        for horizon in (1, 5, 10):
            block = (
                panel.loc[panel.oil.eq(oil) & panel.horizon.eq(horizon)]
                .dropna(subset=["pre_20_vol_pct", "prior_vix"])
                .sort_values("event_date")
                .reset_index(drop=True)
            )
            n = len(block)
            if n < 40:
                raise RuntimeError(f"Insufficient primary sample {oil} h{horizon}: {n}")
            for name, cols in SPECS.items():
                if name == "D_two_plus_regime":
                    continue
                ols, hc, x = fit(block, cols)
                benchmarks.append(
                    dict(
                        oil=oil,
                        horizon=horizon,
                        sample="primary_exact",
                        model=name,
                        n=n,
                        parameters=x.shape[1],
                        r2=ols.rsquared,
                        adjusted_r2=ols.rsquared_adj,
                        aic=ols.aic,
                        bic=ols.bic,
                        in_sample_only=True,
                    )
                )
            # Matching A/B/C comparisons are explicitly on the identical event rows.
            cols = SPECS["C_two_components"]
            ols, hc, x = fit(block, cols)
            names = list(x.columns)
            boot, failed = bootstrap(
                block, cols, (0 if oil == "brent" else 1) * 100 + horizon
            )
            cov = np.asarray(hc.cov_params())
            df = ols.df_resid
            critical = t.ppf(0.975, df)
            for j, term in enumerate(names):
                b = float(hc.params[j])
                se = float(hc.bse[j])
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                effect_sd = (
                    block.loc[block[term].ne(0), term].std(ddof=1)
                    if term in (SUP, INF)
                    else np.nan
                )
                estimates.append(
                    dict(
                        oil=oil,
                        horizon=horizon,
                        sample="primary_exact",
                        model="C_two_components",
                        term=term,
                        n=n,
                        estimate=b,
                        se_hc3=se,
                        ci95_low=b - critical * se,
                        ci95_high=b + critical * se,
                        p_hc3=float(hc.pvalues[j]),
                        bootstrap_ci95_low=lo,
                        bootstrap_ci95_high=hi,
                        nonzero_instrument_sd=effect_sd,
                        effect_one_nonzero_sd_log_rv=b * effect_sd
                        if np.isfinite(effect_sd)
                        else np.nan,
                        effect_one_nonzero_sd_rv_pct=(
                            np.expm1(b * effect_sd) * 100
                            if np.isfinite(effect_sd)
                            else np.nan
                        ),
                        units="log RV per native published PC unit"
                        if term in (SUP, INF)
                        else "model term units",
                        bootstrap_valid=len(boot),
                        bootstrap_failed=failed,
                    )
                )
            js = names.index(SUP)
            ji = names.index(INF)
            for kind, vector in (
                (
                    "native_beta_supply_minus_information",
                    np.eye(len(names))[js] - np.eye(len(names))[ji],
                ),
                (
                    "nonzero_sd_effect_supply_minus_information",
                    np.eye(len(names))[js]
                    * block.loc[block[SUP].ne(0), SUP].std(ddof=1)
                    - np.eye(len(names))[ji]
                    * block.loc[block[INF].ne(0), INF].std(ddof=1),
                ),
            ):
                diff = float(vector @ hc.params)
                se = float(np.sqrt(vector @ cov @ vector))
                samples = boot @ vector
                blo, bhi = np.quantile(samples, [0.025, 0.975])
                contrasts.append(
                    dict(
                        oil=oil,
                        horizon=horizon,
                        sample="primary_exact",
                        contrast=kind,
                        n=n,
                        estimate=diff,
                        se_hc3=se,
                        ci95_low=diff - critical * se,
                        ci95_high=diff + critical * se,
                        p_hc3=float(2 * t.sf(abs(diff / se), df)),
                        bootstrap_ci95_low=blo,
                        bootstrap_ci95_high=bhi,
                    )
                )
            for k, b in enumerate(boot):
                replications.append(
                    dict(
                        oil=oil,
                        horizon=horizon,
                        draw=k,
                        seed=SEED,
                        supply_coefficient=b[js],
                        information_coefficient=b[ji],
                        contrast=b[js] - b[ji],
                    )
                )
            lb = acorr_ljungbox(ols.resid, lags=[min(3, n // 10)], return_df=True)
            cooks = ols.get_influence().cooks_distance[0]
            scaled = x.to_numpy(float).copy()
            scaled[:, 1:] = (scaled[:, 1:] - scaled[:, 1:].mean(0)) / scaled[:, 1:].std(
                0, ddof=0
            )
            diagnostics.append(
                dict(
                    oil=oil,
                    horizon=horizon,
                    n=n,
                    resid_sd=np.std(ols.resid, ddof=int(ols.df_model) + 1),
                    jb_p=jarque_bera(ols.resid).pvalue,
                    ljung_box_lag=int(lb.index[0]),
                    ljung_box_p=float(lb.lb_pvalue.iloc[0]),
                    raw_condition=np.linalg.cond(x),
                    scaled_condition=np.linalg.cond(scaled),
                    supply_vif=variance_inflation_factor(x.to_numpy(float), js),
                    info_vif=variance_inflation_factor(x.to_numpy(float), ji),
                    max_cook=float(cooks.max()),
                    max_cook_event_date=block.event_date.iloc[int(np.argmax(cooks))],
                )
            )
            for i, row in block.iterrows():
                trimmed = block.drop(index=i)
                b = np.linalg.lstsq(
                    sm.add_constant(trimmed[list(cols)], has_constant="add"),
                    trimmed.log_rv,
                    rcond=None,
                )[0]
                influences.append(
                    dict(
                        oil=oil,
                        horizon=horizon,
                        left_out_event_date=row.event_date,
                        left_out_component=row.component,
                        supply_coefficient=b[js],
                        information_coefficient=b[ji],
                        contrast=b[js] - b[ji],
                        supply_change=b[js] - hc.params[js],
                        info_change=b[ji] - hc.params[ji],
                    )
                )
            # Post-2015 benchmark including the prior state probability as a
            # main effect, with no gated interactions or forecasting claim.
            later = block.loc[block.event_date.ge("2016-01-01")].dropna(
                subset=["prior_high_state_prob"]
            )
            for name, cols in SPECS.items():
                if len(later) <= len(cols) + 5:
                    continue
                q, _, design = fit(later, cols)
                benchmarks.append(
                    dict(
                        oil=oil,
                        horizon=horizon,
                        sample="post2015_exact_exploratory",
                        model=name,
                        n=len(later),
                        parameters=design.shape[1],
                        r2=q.rsquared,
                        adjusted_r2=q.rsquared_adj,
                        aic=q.aic,
                        bic=q.bic,
                        in_sample_only=True,
                    )
                )
            print(
                oil,
                horizon,
                "n",
                n,
                "supply",
                hc.params[js],
                "info",
                hc.params[ji],
                "boot valid",
                len(boot),
                flush=True,
            )
    pd.DataFrame(estimates).to_csv(
        OUT / "local_projection_estimates.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(contrasts).to_csv(
        OUT / "coefficient_contrasts.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(benchmarks).to_csv(
        OUT / "benchmark_comparisons.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(diagnostics).to_csv(
        OUT / "residual_diagnostics.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(influences).to_csv(
        OUT / "influence_diagnostics.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(replications).to_csv(
        OUT / "bootstrap_replications.csv", index=False, float_format="%.12g"
    )
    (OUT / "estimation_metadata.json").write_text(
        json.dumps(
            dict(
                model="horizon-specific noncausal event-level OLS",
                response="log(next-h observed mean squared percentage returns + 0.01)",
                primary_controls=CONTROL,
                instruments="native published PC units; zeros retained as opposite-component event assignments",
                standard_error="HC3 with small-sample t reference; circular 3-event block bootstrap percentile 95% interval",
                bootstrap_reps=REPS,
                bootstrap_seed=SEED,
                regression_interpretation="associations conditional on pre-event controls; not IV or causal impulse responses",
                benchmark_interpretation="in-sample fit on matched events; no forecasting comparison",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
