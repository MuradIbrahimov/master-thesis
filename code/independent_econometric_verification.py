"""Read-only, independent arithmetic verification of the thesis research.

This script does not import the Stage 03-09 project modules or estimate models.
It reconstructs returns from raw prices, evaluates saved parameters with library
likelihoods, recursively reconstructs forecasts, and checks saved resampling.
Only files prefixed independent_audit_ are written.
"""

from __future__ import annotations

import json
import math
import platform
from pathlib import Path

import arch
from arch import arch_model
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit, logsumexp
from scipy.stats import norm, t as student_t
import statsmodels
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
CLAIMS: list[dict] = []
EXTRA: list[dict] = []
MODEL_KEYS = {"M1": (), "M3": ("gpr",), "M4": ("vix",), "M5": ("gpr", "vix")}
SOURCE_COL = {"gpr": "gpr_lag1_calendar_day", "vix": "vix_lag1_observation"}


def claim(name, reported, verified, tolerance=1e-7, unit="", evidence=""):
    ok = bool(np.isclose(float(reported), float(verified), atol=tolerance, rtol=0))
    CLAIMS.append(
        dict(
            claim=name,
            reported=float(reported),
            independently_verified=float(verified),
            absolute_difference=abs(float(reported) - float(verified)),
            tolerance=tolerance,
            unit=unit,
            status="pass" if ok else "discrepancy",
            evidence=evidence,
        )
    )
    if not ok:
        raise AssertionError(f"{name}: reported {reported}, verified {verified}")


def read_csv(name, **kwargs):
    return pd.read_csv(ROOT / name, **kwargs)


def check_returns_and_alignment():
    complete = read_csv(
        "data/processed/01_brent_complete_case.csv",
        parse_dates=["date", "previous_observed_date", "vix_lag_source_date"],
    )
    maximum = read_csv(
        "data/processed/01_brent_max.csv",
        parse_dates=["date", "previous_observed_date"],
    )
    for oil, raw_file, raw_col, saved, price_col, return_col in [
        (
            "Brent",
            "DCOILBRENTEU.csv",
            "DCOILBRENTEU",
            maximum,
            "brent_price_usd_per_bbl",
            "brent_return_pct",
        ),
        (
            "WTI",
            "DCOILWTICO.csv",
            "DCOILWTICO",
            read_csv(
                "data/processed/01_wti_price_return_audit.csv",
                parse_dates=["date", "previous_observed_date"],
            ),
            "wti_price_usd_per_bbl",
            "wti_return_pct",
        ),
    ]:
        raw = read_csv(f"data/raw/{raw_file}", parse_dates=["observation_date"])
        raw[raw_col] = pd.to_numeric(raw[raw_col], errors="coerce")
        observed = raw.dropna(subset=[raw_col]).copy()
        observed["prior_date"] = observed.observation_date.shift()
        observed["prior_price"] = observed[raw_col].shift()
        valid = observed[raw_col].gt(0) & observed.prior_price.gt(0)
        observed["independent_return"] = np.nan
        observed.loc[valid, "independent_return"] = 100 * np.log(
            observed.loc[valid, raw_col] / observed.loc[valid, "prior_price"]
        )
        observed = observed.loc[
            observed.observation_date.between("2000-01-01", "2026-10-26")
        ]
        if oil == "Brent":
            calculated = observed.loc[observed.independent_return.notna()].copy()
            assert calculated.observation_date.tolist() == saved.date.tolist()
            claim(
                "Brent maximum usable returns",
                len(saved),
                len(calculated),
                0,
                "returns",
                raw_file,
            )
            match = (
                calculated.independent_return.to_numpy() - saved[return_col].to_numpy()
            )
            assert np.max(abs(match)) < 5e-9
            assert (
                calculated.prior_date.tolist() == saved.previous_observed_date.tolist()
            )
            assert np.array_equal(
                (calculated.observation_date - calculated.prior_date).dt.days,
                saved.observation_gap_calendar_days,
            )
        else:
            assert observed.observation_date.tolist() == saved.date.tolist()
            assert np.allclose(
                observed.independent_return,
                saved[return_col],
                atol=5e-9,
                equal_nan=True,
            )
            assert observed.prior_date.tolist() == saved.previous_observed_date.tolist()
            for day, should_exist in [
                ("2020-04-20", False),
                ("2020-04-21", False),
                ("2020-04-22", True),
            ]:
                row = observed.loc[observed.observation_date.eq(day)].iloc[0]
                assert bool(np.isfinite(row.independent_return)) == should_exist
                if day == "2020-04-22":
                    claim(
                        "WTI 2020-04-22 return",
                        42.583,
                        row.independent_return,
                        0.001,
                        "return percentage points",
                        raw_file,
                    )
        if oil == "Brent":
            annual = (
                observed.assign(year=observed.observation_date.dt.year)
                .groupby("year")[raw_col]
                .agg(raw_rows="size", positive=lambda s: s.gt(0).sum())
            )
            for year, positive, common in [
                (2000, 202, 197),
                (2001, 194, 189),
                (2002, 194, 188),
            ]:
                claim(
                    f"Brent {year} positive raw prices",
                    positive,
                    annual.loc[year, "positive"],
                    0,
                    "prices",
                    raw_file,
                )
                claim(
                    f"Brent {year} complete returns",
                    common,
                    complete.date.dt.year.eq(year).sum(),
                    0,
                    "returns",
                    "01_brent_complete_case.csv",
                )
    assert complete.date.is_monotonic_increasing and complete.date.is_unique
    for period, n in [("train", 3699), ("validation", 999), ("test", 1712)]:
        claim(
            f"Brent {period} sample", n, complete.split.eq(period).sum(), 0, "returns"
        )
    train = complete.loc[complete.split.eq("train")]
    gap = (train.date - train.previous_observed_date).dt.days
    claim(
        "Training gaps over three calendar days", 167, gap.gt(3).sum(), 0, "intervals"
    )
    claim("Maximum training calendar gap", 11, gap.max(), 0, "calendar days")
    assert np.array_equal(
        (complete.date - complete.previous_observed_date).dt.days,
        complete.observation_gap_calendar_days,
    )
    gap_table = read_csv(
        "results/tables/09_calendar_interval_ledger.csv", parse_dates=["date"]
    )
    assert gap_table.date.tolist() == complete.date.tolist()
    exposure = np.busday_count(
        complete.previous_observed_date.to_numpy(dtype="datetime64[D]"),
        complete.date.to_numpy(dtype="datetime64[D]"),
    )
    assert np.array_equal(exposure, gap_table.business_day_exposure)
    claim(
        "Training intervals with extra weekday exposure",
        276,
        np.sum(exposure[complete.split.eq("train")] > 1),
        0,
        "intervals",
    )

    gpr_raw = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    lookup = pd.Series(
        pd.to_numeric(gpr_raw.GPRD, errors="coerce").to_numpy(),
        index=pd.to_datetime(gpr_raw.DAY.astype(str), format="%Y%m%d"),
    )
    assert np.allclose(
        complete.gpr_lag1_calendar_day,
        (complete.date - pd.Timedelta(days=1)).map(lookup),
        atol=5e-6,
    )
    vix = read_csv("data/raw/VIXCLS.csv", parse_dates=["observation_date"])
    vix["VIXCLS"] = pd.to_numeric(vix.VIXCLS, errors="coerce")
    vix = vix.dropna(subset=["VIXCLS"])[["observation_date", "VIXCLS"]]
    prior = pd.merge_asof(
        maximum[["date"]].sort_values("date"),
        vix,
        left_on="date",
        right_on="observation_date",
        direction="backward",
        allow_exact_matches=False,
    )
    assert (prior.observation_date < prior.date).all()
    overlap = prior.loc[prior.date.isin(complete.date)].merge(
        complete[["date", "vix_lag1_observation", "vix_lag_source_date"]], on="date"
    )
    assert np.allclose(overlap.VIXCLS, overlap.vix_lag1_observation, atol=1e-9)
    assert overlap.observation_date.equals(overlap.vix_lag_source_date)
    excluded = maximum.loc[~maximum.date.isin(complete.date)]
    assert (
        excluded.vix_index.isna().all() and excluded.gpr_lag1_calendar_day.notna().all()
    )
    assert prior.loc[prior.date.isin(excluded.date), "VIXCLS"].notna().all()
    for period, count in [("train", 51), ("validation", 21), ("test", 13)]:
        claim(
            f"VIX same-day exclusions {period}",
            count,
            excluded.split.eq(period).sum(),
            0,
            "returns",
        )
    seven = (complete.date - pd.Timedelta(days=7)).map(lookup)
    assert seven.notna().all()
    return complete, maximum, seven


def parameter_map(period, name):
    p = read_csv("results/tables/05_fitted_parameters.csv")
    return (
        p.loc[p.period.eq(period) & p.model.eq(name)]
        .set_index("parameter")
        .estimate.to_dict()
    )


def standardized(est, period):
    saved = read_csv("results/tables/05_scaling.csv")
    out = {}
    for key, col in SOURCE_COL.items():
        mean, sd = float(est[col].mean()), float(est[col].std(ddof=0))
        row = saved.loc[saved.period.eq(period) & saved.predictor.eq(key)].iloc[0]
        claim(f"{period} {key} scaling mean", row["mean"], mean, 1e-8)
        claim(f"{period} {key} scaling SD", row.sd, sd, 1e-8)
        out[key] = (mean, sd)
    return out


def transition(name, p, date_row, scales, order):
    if name == "M1":
        low_destination = [p["p[0->0]"], p["p[1->0]"]]
    else:
        x = [1.0] + [
            (date_row[SOURCE_COL[k]] - scales[k][0]) / scales[k][1]
            for k in MODEL_KEYS[name]
        ]
        low_destination = [
            expit(sum(p[f"p[{origin}->0].tvtp{j}"] * x[j] for j in range(len(x))))
            for origin in (0, 1)
        ]
    P = np.array(
        [
            [low_destination[0], 1 - low_destination[0]],
            [low_destination[1], 1 - low_destination[1]],
        ]
    )
    P = P[np.ix_(order, order)]
    assert P.min() >= 0 and P.max() <= 1 and np.allclose(P.sum(axis=1), 1, atol=1e-12)
    return P


def check_forecasts(data):
    forecast = read_csv(
        "results/tables/05_forecasts.csv",
        parse_dates=["date", "forecast_information_through"],
    )
    perf = read_csv("results/tables/05_performance.csv")
    assert forecast.groupby(["period", "date"]).model.nunique().eq(7).all()
    assert forecast.forecast_information_through.lt(forecast.date).all()
    for period in ("validation", "test"):
        est = data.loc[
            data.split.eq("train")
            if period == "validation"
            else data.split.isin(["train", "validation"])
        ].copy()
        ev = data.loc[data.split.eq(period)].copy().reset_index(drop=True)
        scales = standardized(est, period)
        assert est.date.max() < ev.date.min()
        for name in ("B0", "B1", "B1-t", "M1", "M3", "M4", "M5"):
            group = forecast.loc[
                forecast.period.eq(period) & forecast.model.eq(name)
            ].sort_values("date")
            assert group.date.reset_index(drop=True).equals(ev.date)
            p = parameter_map(period, name)
            y_est = est.brent_return_pct.to_numpy(float)
            if name in ("M1", "M3", "M4", "M5"):
                keys = MODEL_KEYS[name]
                X = (
                    np.column_stack(
                        [np.ones(len(est))]
                        + [
                            (est[SOURCE_COL[k]] - scales[k][0]) / scales[k][1]
                            for k in keys
                        ]
                    )
                    if keys
                    else None
                )
                mod = MarkovRegression(
                    y_est,
                    k_regimes=2,
                    trend="c",
                    switching_trend=True,
                    switching_variance=True,
                    exog_tvtp=X,
                )
                params = np.array([p[k] for k in mod.param_names])
                fit = mod.filter(params)
                fit_diag = read_csv("results/tables/05_fit_diagnostics.csv")
                reported_ll = fit_diag.loc[
                    fit_diag.period.eq(period) & fit_diag.model.eq(name), "llf"
                ].iloc[0]
                claim(
                    f"{period} {name} training log likelihood",
                    reported_ll,
                    fit.llf,
                    0.0002,
                )
                order = np.argsort([p[f"sigma2[{j}]"] for j in (0, 1)])
                means = np.array([p[f"const[{j}]"] for j in order])
                variances = np.array([p[f"sigma2[{j}]"] for j in order])
                state = np.asarray(fit.filtered_marginal_probabilities)[-1, order]
            elif name in ("B1", "B1-t"):
                dist = "t" if name == "B1-t" else "normal"
                model = arch_model(
                    y_est,
                    mean="Constant",
                    vol="GARCH",
                    p=1,
                    o=0,
                    q=1,
                    dist=dist,
                    rescale=False,
                )
                param_names = ["mu", "omega", "alpha[1]", "beta[1]"] + (
                    ["nu"] if dist == "t" else []
                )
                fixed = model.fix(np.array([p[k] for k in param_names]))
                hprev = float(fixed.conditional_volatility[-1] ** 2)
                previous_return = float(y_est[-1])
                fit_diag = read_csv("results/tables/05_fit_diagnostics.csv")
                reported_ll = fit_diag.loc[
                    fit_diag.period.eq(period) & fit_diag.model.eq(name), "llf"
                ].iloc[0]
                claim(
                    f"{period} {name} training log likelihood",
                    reported_ll,
                    fixed.loglikelihood,
                    0.0001,
                )
                if period == "validation":
                    z = np.asarray(fixed.std_resid)
                    tests = read_csv(
                        "results/tables/03_correction_garch_residual_tests.csv"
                    )
                    for series, values in [
                        ("standardized", z),
                        ("squared_standardized", z * z),
                    ]:
                        lb = acorr_ljungbox(
                            values, lags=[5, 10, 20], return_df=True, model_df=0
                        )
                        for lag in (5, 10, 20):
                            row = tests.loc[
                                tests.distribution.eq(dist)
                                & tests.series.eq(series)
                                & tests.test.eq("Ljung-Box")
                                & tests.lag.eq(lag)
                            ].iloc[0]
                            claim(
                                f"{name} {series} LB p lag {lag}",
                                row.p_value,
                                lb.loc[lag, "lb_pvalue"],
                                2e-7,
                            )
                    lm, lm_p, _, _ = het_arch(
                        z - z.mean(), nlags=10, ddof=1, result_object=False
                    )
                    row = tests.loc[
                        tests.distribution.eq(dist) & tests.test.eq("ARCH-LM")
                    ].iloc[0]
                    claim(f"{name} ARCH-LM p lag 10", row.p_value, lm_p, 2e-7)
                    claim(f"{name} ARCH-LM statistic lag 10", row.statistic, lm, 0.0001)
            else:
                mu0 = float(y_est.mean())
                var0 = float(np.mean((y_est - mu0) ** 2))
                claim(f"{period} B0 mean", p["mu"], mu0, 1e-9)
                claim(f"{period} B0 variance", p["sigma2"], var0, 1e-8)
            out = []
            for i, row in ev.iterrows():
                y = float(row.brent_return_pct)
                if name in ("M1", "M3", "M4", "M5"):
                    P = transition(name, p, row, scales, order)
                    prior = state @ P
                    mean = float(prior @ means)
                    second = float(prior @ (variances + means**2))
                    var = second - mean**2
                    logparts = np.log(prior) + norm.logpdf(y, means, np.sqrt(variances))
                    ld = float(logsumexp(logparts))
                    state = np.exp(
                        logparts - ld
                    )  # current return enters only after forecast
                    high = float(prior[1])
                    assert np.isclose(prior.sum(), 1, atol=1e-11)
                elif name in ("B1", "B1-t"):
                    mean = float(p["mu"])
                    var = float(
                        p["omega"]
                        + p["alpha[1]"] * (previous_return - mean) ** 2
                        + p["beta[1]"] * hprev
                    )
                    second = var + mean**2
                    if name == "B1":
                        ld = float(norm.logpdf(y, mean, math.sqrt(var)))
                    else:
                        nu = float(p["nu"])
                        tvalue = (y - mean) / math.sqrt(var) * math.sqrt(nu / (nu - 2))
                        ld = float(
                            student_t.logpdf(tvalue, nu)
                            + 0.5 * math.log(nu / (nu - 2))
                            - 0.5 * math.log(var)
                        )
                    hprev = var
                    previous_return = y
                    high = np.nan
                else:
                    mean, var = mu0, var0
                    second = var + mean**2
                    ld = float(norm.logpdf(y, mean, math.sqrt(var)))
                    high = np.nan
                assert var > 0 and second > 0 and np.isfinite(ld)
                out.append(
                    (
                        mean,
                        var,
                        second,
                        ld,
                        high,
                        math.log(second) + y * y / second,
                        (second - y * y) ** 2,
                    )
                )
            pred = np.array(out)
            for label, col, tol in [
                ("mean", "predicted_mean_pct", 3e-6),
                ("variance", "predicted_variance_pct2", 3e-6),
                ("second moment", "predicted_second_moment_pct2", 3e-6),
                ("density", "log_predictive_density", 3e-6),
                ("QLIKE", "qlike", 3e-6),
                ("squared loss", "squared_error", 3e-4),
            ]:
                err = float(
                    np.max(
                        abs(
                            pred[
                                :,
                                [
                                    "mean",
                                    "variance",
                                    "second moment",
                                    "density",
                                    "high probability",
                                    "QLIKE",
                                    "squared loss",
                                ].index(label),
                            ]
                            - group[col].to_numpy(float)
                        )
                    )
                )
                EXTRA.append(
                    dict(
                        check=f"{period} {name} {label} path",
                        maximum_absolute_error=err,
                        tolerance=tol,
                        status="pass" if err < tol else "discrepancy",
                    )
                )
                assert err < tol, (period, name, label, err)
            if name in MODEL_KEYS:
                err = float(
                    np.max(
                        abs(
                            pred[:, 4]
                            - group.predicted_high_probability.to_numpy(float)
                        )
                    )
                )
                assert err < 3e-6
            perf_row = perf.loc[perf.period.eq(period) & perf.model.eq(name)].iloc[0]
            claim(
                f"{period} {name} mean QLIKE", perf_row.qlike, pred[:, 5].mean(), 1e-7
            )
            claim(
                f"{period} {name} mean squared error",
                perf_row.mse,
                pred[:, 6].mean(),
                1e-5,
            )
            claim(
                f"{period} {name} mean negative log score",
                perf_row.log_score,
                -pred[:, 3].mean(),
                1e-7,
            )
    return forecast


def check_model_comparison_and_effects(data):
    train = data.loc[data.split.eq("train")]
    m1_matrix = read_csv(
        "results/tables/03_m1_transition_matrix.csv", index_col=0
    ).to_numpy(float)
    m1_regimes = read_csv("results/tables/03_m1_regimes.csv")
    m1_probabilities = read_csv("results/tables/03_m1_probabilities.csv")
    assert np.allclose(m1_matrix.sum(axis=1), 1, atol=1e-8)
    for state in (0, 1):
        row = m1_regimes.loc[m1_regimes.state.eq(state)].iloc[0]
        claim(f"M1 state {state} SD", row.sd_pct, math.sqrt(row.variance_pct2), 1e-8)
        claim(
            f"M1 state {state} expected duration",
            row.expected_duration_observations,
            1 / (1 - m1_matrix[state, state]),
            1e-5,
            "retained observations",
        )
        claim(
            f"M1 state {state} smoothed occupancy",
            row.mean_smoothed_occupancy,
            m1_probabilities[["smoothed_low", "smoothed_high"][state]].mean(),
            1e-8,
        )
    assert np.allclose(
        m1_probabilities[["filtered_low", "filtered_high"]].sum(axis=1), 1, atol=1e-8
    )
    assert np.allclose(
        m1_probabilities[["smoothed_low", "smoothed_high"]].sum(axis=1), 1, atol=1e-8
    )
    m2_matrix = read_csv(
        "results/tables/03_correction_m2_transition_matrix.csv", index_col=0
    ).to_numpy(float)
    m2_regimes = read_csv("results/tables/03_correction_m2_regimes.csv")
    m2_params = read_csv("results/tables/03_correction_m2_parameters.csv")
    assert np.allclose(m2_matrix.sum(axis=1), 1, atol=1e-8)
    assert np.all(np.diff(m2_regimes.variance) > 0)
    assert m2_params.loc[m2_params.parameter.eq("p[2->0]"), "std_error"].isna().all()
    claim(
        "M2 direct high-to-low transition",
        3.322744006630733e-20,
        m2_matrix[2, 0],
        1e-15,
    )
    for state in range(3):
        row = m2_regimes.iloc[state]
        claim(
            f"M2 state {state} expected duration",
            row.expected_duration,
            1 / (1 - m2_matrix[state, state]),
            1e-5,
            "retained observations",
        )
    m2_model = MarkovRegression(
        train.brent_return_pct.to_numpy(float),
        k_regimes=3,
        trend="c",
        switching_trend=True,
        switching_variance=True,
    )
    m2_dict = m2_params.set_index("parameter").estimate.to_dict()
    m2_ll = m2_model.loglike(np.array([m2_dict[k] for k in m2_model.param_names]))
    m2_starts = read_csv("results/tables/03_correction_m2_ten_starts.csv")
    claim(
        "Corrected M2 maximum likelihood", m2_starts.log_likelihood.max(), m2_ll, 0.0002
    )
    claim("Corrected M2 independent starts", 10, len(m2_starts), 0)
    rows = read_csv("results/tables/04_model_comparison.csv")
    effects = read_csv("results/tables/04_transition_scenarios.csv")
    params_table = read_csv("results/tables/04_m5_parameters.csv")
    p5 = params_table.set_index("parameter").estimate.to_dict()
    for name in MODEL_KEYS:
        ptab = read_csv(f"results/tables/04_{name.lower()}_parameters.csv")
        p = ptab.set_index("parameter").estimate.to_dict()
        keys = MODEL_KEYS[name]
        X = (
            np.column_stack(
                [np.ones(len(train))]
                + [
                    (train[SOURCE_COL[k]] - train[SOURCE_COL[k]].mean())
                    / train[SOURCE_COL[k]].std(ddof=0)
                    for k in keys
                ]
            )
            if keys
            else None
        )
        mod = MarkovRegression(
            train.brent_return_pct.to_numpy(float),
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_variance=True,
            exog_tvtp=X,
        )
        ll = float(mod.loglike(np.array([p[k] for k in mod.param_names])))
        row = rows.loc[rows.model.eq(name)].iloc[0]
        claim(f"Stage 04 {name} log likelihood", row.log_likelihood, ll, 0.0001)
        claim(f"Stage 04 {name} AIC", row.aic, -2 * ll + 2 * len(p), 0.0002)
        claim(
            f"Stage 04 {name} BIC",
            row.bic,
            -2 * ll + len(p) * math.log(len(train)),
            0.0002,
        )
        assert row.parameters == len(p) and row.observations == len(train)
        rawP = mod.regime_transition_matrix(
            np.array([p[k] for k in mod.param_names]), exog_tvtp=X
        )
        assert np.allclose(rawP.sum(axis=0), 1, atol=1e-9)
    m4 = rows.loc[rows.model.eq("M4")].iloc[0]
    m5 = rows.loc[rows.model.eq("M5")].iloc[0]
    LR = 2 * (m5.log_likelihood - m4.log_likelihood)
    claim("M4 versus M5 LR", 8.81296961127, LR, 1e-4)
    # Rebuild two M5 p10-to-p90 contrasts directly from the saved logit slopes.
    for predictor, origin, destination, saved_scenario in [
        ("gpr", 0, 1, "gpr"),
        ("vix", 1, 1, "vix"),
    ]:
        values = {}
        for quantile, index in [("p10", 0.1), ("p90", 0.9)]:
            x = [1.0]
            for key in MODEL_KEYS["M5"]:
                col = SOURCE_COL[key]
                value = train[col].quantile(index if key == predictor else 0.5)
                x.append((value - train[col].mean()) / train[col].std(ddof=0))
            p_to_low = expit(
                sum(p5[f"p[{origin}->0].tvtp{k}"] * x[k] for k in range(3))
            )
            values[quantile] = p_to_low if destination == 0 else 1 - p_to_low
            saved = effects.loc[
                effects.model.eq("M5")
                & effects.scenario.eq(f"{saved_scenario}_{quantile}_other_median")
            ].iloc[0]
            column = "low_to_high" if origin == 0 else "high_to_high"
            claim(
                f"M5 {predictor} {quantile} {column}",
                saved[column],
                values[quantile],
                2e-5,
            )
        column = "low_to_high" if origin == 0 else "high_to_high"
        saved_p10 = effects.loc[
            effects.model.eq("M5")
            & effects.scenario.eq(f"{saved_scenario}_p10_other_median"),
            column,
        ].iloc[0]
        saved_p90 = effects.loc[
            effects.model.eq("M5")
            & effects.scenario.eq(f"{saved_scenario}_p90_other_median"),
            column,
        ].iloc[0]
        reported = saved_p90 - saved_p10
        claim(
            f"M5 {predictor} p90-p10 contrast",
            reported,
            values["p90"] - values["p10"],
            2e-5,
            "probability",
        )

    # Independently recover the Stage 06 delta intervals.  Its Brent-original
    # parameters are a near-identical, separately selected multistart refit.
    six = read_csv("results/tables/06_all_coefficients.csv")
    six = six.loc[six.case.eq("brent_original") & six.model.eq("M5")]
    p6 = six.set_index("parameter").estimate.to_dict()
    x6 = np.column_stack(
        [np.ones(len(train))]
        + [
            (train[SOURCE_COL[k]] - train[SOURCE_COL[k]].mean())
            / train[SOURCE_COL[k]].std(ddof=0)
            for k in MODEL_KEYS["M5"]
        ]
    )
    mod6 = MarkovRegression(
        train.brent_return_pct.to_numpy(float),
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=x6,
    )
    vec = np.array([p6[k] for k in mod6.param_names])
    filtered = mod6.filter(vec, cov_type="approx")
    covariance = np.asarray(filtered.cov_params())
    for key, se in six.set_index("parameter").std_error.items():
        claim(
            f"M5 Stage 06 {key} standard error",
            se,
            filtered.bse[mod6.param_names.index(key)],
            5e-5,
        )
    saved_six = read_csv("results/tables/06_transition_scenarios.csv")
    for predictor, origin, column in [
        ("gpr", 0, "low_to_high"),
        ("vix", 1, "high_to_high"),
    ]:

        def probability(theta, quantile):
            x = [1.0]
            for key in MODEL_KEYS["M5"]:
                series = train[SOURCE_COL[key]]
                x.append(
                    (
                        series.quantile(quantile if key == predictor else 0.5)
                        - series.mean()
                    )
                    / series.std(ddof=0)
                )
            eta = sum(
                theta[mod6.param_names.index(f"p[{origin}->0].tvtp{k}")] * x[k]
                for k in range(3)
            )
            return 1 - expit(eta)

        def contrast(theta):
            return probability(theta, 0.9) - probability(theta, 0.1)

        gradient = np.zeros(len(vec))
        for i, value in enumerate(vec):
            step = 1e-5 * max(1, abs(value))
            plus = vec.copy()
            minus = vec.copy()
            plus[i] += step
            minus[i] -= step
            gradient[i] = (contrast(plus) - contrast(minus)) / (2 * step)
        effect = contrast(vec)
        se = math.sqrt(float(gradient @ covariance @ gradient))
        record = saved_six.loc[
            saved_six.case.eq("brent_original")
            & saved_six.model.eq("M5")
            & saved_six.predictor.eq(predictor)
            & saved_six.transition.eq(column)
        ].iloc[0]
        claim(
            f"Stage 06 M5 {predictor} {column} delta effect",
            record.p90_minus_p10,
            effect,
            1e-7,
        )
        claim(f"Stage 06 M5 {predictor} {column} delta SE", record.delta_se, se, 1e-5)
        claim(
            f"Stage 06 M5 {predictor} {column} CI low",
            record.delta_ci95_low,
            effect - 1.96 * se,
            2e-5,
        )
        claim(
            f"Stage 06 M5 {predictor} {column} CI high",
            record.delta_ci95_high,
            effect + 1.96 * se,
            2e-5,
        )


def check_sensitivities_and_bootstrap(data, maximum, seven, forecasts):
    for path, report_path, kind in [
        (
            "09_gpr_7day_proxy_validation_forecasts.csv",
            "09_gpr_7day_proxy_validation_performance.csv",
            "seven-day GPR",
        ),
        (
            "09_gap_exposure_validation_forecasts.csv",
            "09_gap_exposure_validation_performance.csv",
            "gap exposure",
        ),
        (
            "09_vix_lag_only_validation_forecasts.csv",
            "09_vix_lag_only_validation_performance.csv",
            "VIX restored",
        ),
    ]:
        f = read_csv(f"results/tables/{path}", parse_dates=["date"])
        report = read_csv(f"results/tables/{report_path}")
        for row in report.itertuples():
            series = f.loc[f.model.eq(row.model)]
            if (
                hasattr(row, "evaluation_set")
                and row.evaluation_set == "original_999_dates"
            ):
                originals = set(data.loc[data.split.eq("validation"), "date"])
                series = series.loc[series.date.isin(originals)]
            assert len(series) == row.n
            assert series.date.is_unique
            direct = (
                np.log(series.predicted_second_moment_pct2)
                + series.observed_return_pct**2 / series.predicted_second_moment_pct2
            )
            claim(
                f"{kind} {row.model} {getattr(row, 'evaluation_set', 'all')} QLIKE",
                row.qlike,
                direct.mean(),
                1e-7,
            )
        if kind == "VIX restored":
            orig = set(data.loc[data.split.eq("validation"), "date"])
            assert len(set(f.date)) == 1020 and len(orig & set(f.date)) == 999
        if kind == "gap exposure":
            exposure = (
                read_csv(
                    "results/tables/09_calendar_interval_ledger.csv",
                    parse_dates=["date"],
                )
                .set_index("date")
                .business_day_exposure
            )
            assert np.array_equal(f.date.map(exposure), f.business_day_exposure)
            assert np.allclose(
                f.predicted_second_moment_pct2,
                f.predicted_variance_pct2 + f.predicted_mean_pct**2,
                atol=1e-8,
            )
    train = data.loc[data.split.eq("train")]
    gpr7 = seven[data.split.eq("train")]
    sens = read_csv("results/tables/09_sensitivity_parameters.csv")
    p = (
        sens.loc[sens.case.eq("gpr_7day_proxy") & sens.model.eq("M5")]
        .set_index("parameter")
        .estimate.to_dict()
    )
    z_gpr = (gpr7 - gpr7.mean()) / gpr7.std(ddof=0)
    z_vix = (
        train.vix_lag1_observation - train.vix_lag1_observation.mean()
    ) / train.vix_lag1_observation.std(ddof=0)
    X = np.column_stack([np.ones(len(train)), z_gpr, z_vix])
    mod = MarkovRegression(
        train.brent_return_pct.to_numpy(float),
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X,
    )
    diag = read_csv("results/tables/09_sensitivity_diagnostics.csv")
    reported = diag.loc[diag.case.eq("gpr_7day_proxy") & diag.model.eq("M5")].llf.iloc[
        0
    ]
    claim(
        "Seven-calendar-day GPR training likelihood",
        reported,
        mod.loglike(np.array([p[k] for k in mod.param_names])),
        0.0002,
    )

    # Rebuild the two validation sensitivities from their saved estimates.  This
    # checks the predictor paths and filtered-state updates as well as loss means.
    delayed = data.copy()
    delayed["gpr_lag1_calendar_day"] = seven.to_numpy()
    raw_vix = read_csv("data/raw/VIXCLS.csv", parse_dates=["observation_date"])
    raw_vix.VIXCLS = pd.to_numeric(raw_vix.VIXCLS, errors="coerce")
    raw_vix = raw_vix.dropna(subset=["VIXCLS"])
    restored = pd.merge_asof(
        maximum.sort_values("date"),
        raw_vix[["observation_date", "VIXCLS"]],
        left_on="date",
        right_on="observation_date",
        direction="backward",
        allow_exact_matches=False,
    )
    restored["vix_lag1_observation"] = restored.VIXCLS
    for case, frame, names, file in [
        (
            "gpr_7day_proxy",
            delayed,
            ("M5",),
            "09_gpr_7day_proxy_validation_forecasts.csv",
        ),
        (
            "vix_lag_only",
            restored,
            ("M1", "M4", "M5"),
            "09_vix_lag_only_validation_forecasts.csv",
        ),
    ]:
        est = frame.loc[frame.split.eq("train")]
        ev = frame.loc[frame.split.eq("validation")].reset_index(drop=True)
        saved_f = read_csv(f"results/tables/{file}", parse_dates=["date"])
        for name in names:
            spec = MODEL_KEYS[name]
            row_params = sens.loc[sens.case.eq(case) & sens.model.eq(name)]
            pp = row_params.set_index("parameter").estimate.to_dict()
            scales = {
                key: (
                    float(est[SOURCE_COL[key]].mean()),
                    float(est[SOURCE_COL[key]].std(ddof=0)),
                )
                for key in spec
            }
            x = (
                np.column_stack(
                    [np.ones(len(est))]
                    + [
                        (est[SOURCE_COL[key]] - scales[key][0]) / scales[key][1]
                        for key in spec
                    ]
                )
                if spec
                else None
            )
            m = MarkovRegression(
                est.brent_return_pct.to_numpy(float),
                k_regimes=2,
                trend="c",
                switching_trend=True,
                switching_variance=True,
                exog_tvtp=x,
            )
            vec = np.array([pp[k] for k in m.param_names])
            state = np.asarray(m.filter(vec).filtered_marginal_probabilities)[-1]
            order = np.argsort([pp[f"sigma2[{j}]"] for j in (0, 1)])
            state = state[order]
            means = np.array([pp[f"const[{j}]"] for j in order])
            variances = np.array([pp[f"sigma2[{j}]"] for j in order])
            rebuilt = []
            for row in ev.itertuples(index=False):
                row = row._asdict()
                P = transition(name, pp, row, scales, order)
                q = state @ P
                mu = q @ means
                second = q @ (variances + means**2)
                y = float(row["brent_return_pct"])
                terms = np.log(q) + norm.logpdf(y, means, np.sqrt(variances))
                density = float(logsumexp(terms))
                rebuilt.append(
                    (q[1], second, math.log(second) + y * y / second, density)
                )
                state = np.exp(terms - density)
            saved_group = saved_f.loc[saved_f.model.eq(name)].sort_values("date")
            assert saved_group.date.reset_index(drop=True).equals(ev.date)
            rebuilt = np.asarray(rebuilt)
            for index, col in enumerate(
                (
                    "predicted_high_probability",
                    "predicted_second_moment_pct2",
                    "qlike",
                    "log_predictive_density",
                )
            ):
                err = np.max(abs(rebuilt[:, index] - saved_group[col].to_numpy(float)))
                EXTRA.append(
                    dict(
                        check=f"{case} {name} {col} path",
                        maximum_absolute_error=err,
                        tolerance=3e-6,
                        status="pass" if err < 3e-6 else "discrepancy",
                    )
                )
                assert err < 3e-6, (case, name, col, err)

    # Exposure sensitivity: standardize the observed return by sqrt(number of
    # intervening weekdays), forecast on that scale, and transform the entire
    # density and second moment back to the raw return scale at each date.
    ledger = read_csv(
        "results/tables/09_calendar_interval_ledger.csv", parse_dates=["date"]
    )
    exposure = ledger.set_index("date").business_day_exposure
    adjusted = data.copy()
    adjusted["weekday_exposure"] = adjusted.date.map(exposure).to_numpy(float)
    adjusted["adjusted_return"] = adjusted.brent_return_pct / np.sqrt(
        adjusted.weekday_exposure
    )
    est = adjusted.loc[adjusted.split.eq("train")]
    ev = adjusted.loc[adjusted.split.eq("validation")].reset_index(drop=True)
    saved_gap = read_csv(
        "results/tables/09_gap_exposure_validation_forecasts.csv", parse_dates=["date"]
    )
    for name in ("B1", "B1-t", "M1", "M4", "M5"):
        pp = (
            sens.loc[sens.case.eq("gap_exposure") & sens.model.eq(name)]
            .set_index("parameter")
            .estimate.to_dict()
        )
        if name in MODEL_KEYS:
            spec = MODEL_KEYS[name]
            scales = {
                key: (
                    float(est[SOURCE_COL[key]].mean()),
                    float(est[SOURCE_COL[key]].std(ddof=0)),
                )
                for key in spec
            }
            x = (
                np.column_stack(
                    [np.ones(len(est))]
                    + [
                        (est[SOURCE_COL[key]] - scales[key][0]) / scales[key][1]
                        for key in spec
                    ]
                )
                if spec
                else None
            )
            model = MarkovRegression(
                est.adjusted_return.to_numpy(float),
                k_regimes=2,
                trend="c",
                switching_trend=True,
                switching_variance=True,
                exog_tvtp=x,
            )
            params = np.array([pp[key] for key in model.param_names])
            state = np.asarray(model.filter(params).filtered_marginal_probabilities)[-1]
            order = np.argsort([pp[f"sigma2[{j}]"] for j in (0, 1)])
            state = state[order]
            means = np.array([pp[f"const[{j}]"] for j in order])
            variances = np.array([pp[f"sigma2[{j}]"] for j in order])
        else:
            dist = "t" if name == "B1-t" else "normal"
            model = arch_model(
                est.adjusted_return.to_numpy(float),
                mean="Constant",
                vol="GARCH",
                p=1,
                o=0,
                q=1,
                dist=dist,
                rescale=False,
            )
            keys = ["mu", "omega", "alpha[1]", "beta[1]"] + (
                ["nu"] if dist == "t" else []
            )
            fixed = model.fix([pp[k] for k in keys])
            hprev = float(fixed.conditional_volatility[-1] ** 2)
            prior_return = float(est.adjusted_return.iloc[-1])
        reconstructed = []
        for row in ev.itertuples(index=False):
            row = row._asdict()
            y = float(row["adjusted_return"])
            e = float(row["weekday_exposure"])
            if name in MODEL_KEYS:
                q = state @ transition(name, pp, row, scales, order)
                mean = float(q @ means)
                variance = float(q @ (variances + means**2) - mean**2)
                second = float(q @ (variances + means**2))
                terms = np.log(q) + norm.logpdf(y, means, np.sqrt(variances))
                density = float(logsumexp(terms))
                state = np.exp(terms - density)
            else:
                mean = float(pp["mu"])
                variance = float(
                    pp["omega"]
                    + pp["alpha[1]"] * (prior_return - mean) ** 2
                    + pp["beta[1]"] * hprev
                )
                second = variance + mean**2
                if name == "B1":
                    density = float(norm.logpdf(y, mean, math.sqrt(variance)))
                else:
                    nu = float(pp["nu"])
                    tvalue = (y - mean) / math.sqrt(variance) * math.sqrt(nu / (nu - 2))
                    density = float(
                        student_t.logpdf(tvalue, nu)
                        + 0.5 * math.log(nu / (nu - 2))
                        - 0.5 * math.log(variance)
                    )
                prior_return = y
                hprev = variance
            raw_return = float(row["brent_return_pct"])
            second_raw = second * e
            reconstructed.append(
                (
                    mean * math.sqrt(e),
                    variance * e,
                    second_raw,
                    density - 0.5 * math.log(e),
                    math.log(second_raw) + raw_return**2 / second_raw,
                )
            )
        group = saved_gap.loc[saved_gap.model.eq(name)].sort_values("date")
        assert group.date.reset_index(drop=True).equals(ev.date)
        pred = np.asarray(reconstructed)
        for i, col in enumerate(
            (
                "predicted_mean_pct",
                "predicted_variance_pct2",
                "predicted_second_moment_pct2",
                "log_predictive_density",
                "qlike",
            )
        ):
            error = float(np.max(abs(pred[:, i] - group[col].to_numpy(float))))
            EXTRA.append(
                dict(
                    check=f"gap_exposure {name} {col} path",
                    maximum_absolute_error=error,
                    tolerance=3e-6,
                    status="pass" if error < 3e-6 else "discrepancy",
                )
            )
            assert error < 3e-6, (name, col, error)

    sims = read_csv("results/tables/09_parametric_bootstrap_replications.csv")
    null = sims.loc[sims.experiment.eq("lr_under_m4") & sims.valid]
    summary = read_csv("results/tables/09_parametric_bootstrap_summary.csv")
    lrrow = summary.loc[summary.experiment.eq("lr_under_m4")].iloc[0]
    tail = int(null.lr.ge(lrrow.observed).sum())
    claim("Valid conditional LR bootstrap replications", 120, len(null), 0)
    claim("LR bootstrap tail exceedances", lrrow.tail_count, tail, 0)
    claim(
        "LR conditional add-one bootstrap p",
        lrrow.bootstrap_p,
        (tail + 1) / (len(null) + 1),
        1e-12,
    )
    effects = sims.loc[sims.experiment.eq("effect_under_m5") & sims.valid]
    for column in ("gpr_low_high", "vix_high_high"):
        row = summary.loc[summary.experiment.eq(column)].iloc[0]
        lo, hi = np.quantile(effects[column], [0.025, 0.975])
        claim(f"{column} percentile CI low", row.bootstrap_ci95_low, lo, 1e-10)
        claim(f"{column} percentile CI high", row.bootstrap_ci95_high, hi, 1e-10)
    attempts = read_csv("results/tables/09_parametric_bootstrap_fit_attempts.csv")
    claim("Conditional bootstrap fit attempts", 720, len(attempts), 0)
    assert (
        attempts.converged.all()
        and attempts.warnings.isna().all()
        and attempts.error.isna().all()
    )

    wti = read_csv("results/tables/06_wti_forecasts.csv", parse_dates=["date"])
    wide = wti.loc[wti.period.eq("wti_test")].pivot(
        index="date", columns="model", values="qlike"
    )
    differences = (wide.M1 - wide.M4).to_numpy(float)
    n = len(differences)
    rng = np.random.default_rng(7205)
    starts = rng.integers(0, n, size=(2000, math.ceil(n / 10)))
    ix = ((starts[:, :, None] + np.arange(10)) % n).reshape(2000, -1)[:, :n]
    observed = differences.mean()
    boot = differences[ix].mean(axis=1)
    centered = boot - observed
    lo, hi = 2 * observed - np.quantile(boot, [0.975, 0.025])
    equal_tail = min(
        1.0,
        2
        * min(
            (1 + np.sum(centered <= observed)) / 2001,
            (1 + np.sum(centered >= observed)) / 2001,
        ),
    )
    correction = read_csv("results/tables/07_stage06_bootstrap_correction.csv").iloc[0]
    claim("WTI M1-M4 QLIKE difference", correction.mean_difference, observed, 1e-8)
    claim("WTI M1-M4 basic CI low", correction.basic_ci95_low, lo, 1e-8)
    claim("WTI M1-M4 basic CI high", correction.basic_ci95_high, hi, 1e-8)
    claim(
        "WTI M1-M4 equal-tail p",
        correction.corrected_equal_tail_p_consistent_with_basic_ci,
        equal_tail,
        1e-12,
    )

    paired = read_csv("results/tables/05_paired_block_bootstrap.csv")
    for period in ("validation", "test"):
        wide = forecasts.loc[forecasts.period.eq(period)].pivot(
            index="date", columns="model", values="qlike"
        )
        assert wide.notna().all().all()
        n = len(wide)
        rng = np.random.default_rng(7205)
        starts = rng.integers(0, n, size=(2000, math.ceil(n / 10)))
        positions = ((starts[:, :, None] + np.arange(10)) % n).reshape(2000, -1)[:, :n]
        for row in paired.loc[paired.period.eq(period)].itertuples():
            differences = (wide[row.left] - wide[row.right]).to_numpy(float)
            average = float(differences.mean())
            boot = differences[positions].mean(axis=1)
            lo, hi = 2 * average - np.quantile(boot, [0.975, 0.025])
            centered = boot - average
            p_absolute = (1 + np.sum(abs(centered) >= abs(average))) / 2001
            label = f"{period} {row.left}-{row.right}"
            claim(
                f"{label} paired QLIKE difference",
                row.mean_qlike_left_minus_right,
                average,
                1e-8,
            )
            claim(f"{label} basic CI low", row.basic_ci95_low, lo, 1e-8)
            claim(f"{label} basic CI high", row.basic_ci95_high, hi, 1e-8)
            claim(
                f"{label} absolute-tail p",
                row.centered_block_bootstrap_p,
                p_absolute,
                1e-12,
            )


def main():
    data, maximum, seven = check_returns_and_alignment()
    forecasts = check_forecasts(data)
    check_model_comparison_and_effects(data)
    check_sensitivities_and_bootstrap(data, maximum, seven, forecasts)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(CLAIMS).to_csv(TABLES / "independent_audit_claims.csv", index=False)
    pd.DataFrame(EXTRA).to_csv(
        TABLES / "independent_audit_forecast_paths.csv", index=False
    )
    manifest = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        statsmodels=statsmodels.__version__,
        arch=arch.__version__,
        procedure="No project-module imports, no new parameter estimation; library filter/fix at saved parameters",
        claim_count=len(CLAIMS),
        all_claims_pass=all(x["status"] == "pass" for x in CLAIMS),
        forecast_path_count=len(EXTRA),
    )
    (TABLES / "independent_audit_environment.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
