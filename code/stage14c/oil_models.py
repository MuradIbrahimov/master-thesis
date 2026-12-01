"""Original-sample Brent/WTI Gaussian and Student-t TVTP model comparison."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t as student_t, kstest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage14"))
from simulate import SEED  # noqa: E402
from student_t_markov import design, from_statsmodels, likelihood, fit, contrast, delta  # noqa: E402

OUT = ROOT / "results/14c_heavy_tail"
OUT.mkdir(parents=True, exist_ok=True)
SPECS = {"M4": ("vix",), "M5": ("gpr", "vix")}


def samples(benchmark):
    name = (
        "01_brent_complete_case.csv"
        if benchmark == "Brent"
        else "01_wti_robustness.csv"
    )
    data = pd.read_csv(
        ROOT / "data/processed" / name, parse_dates=["date", "vix_lag_source_date"]
    )
    train = data.loc[data.split.eq("train")].reset_index(drop=True)
    val = data.loc[data.split.eq("validation")].reset_index(drop=True)
    response = "brent_return_pct" if benchmark == "Brent" else "wti_return_pct"
    assert (
        train.date.max() < val.date.min()
        and train.date.is_monotonic_increasing
        and val.date.is_monotonic_increasing
    )
    assert (train.vix_lag_source_date < train.date).all() and (
        val.vix_lag_source_date < val.date
    ).all()
    scale = {}
    for key, source in (
        ("gpr", "gpr_lag1_calendar_day"),
        ("vix", "vix_lag1_observation"),
    ):
        a = train[source].to_numpy(float)
        mu = float(a.mean())
        sd = float(a.std(ddof=0))
        scale[key] = (mu, sd, source)

    def standardized(frame):
        return {
            key: (frame[source].to_numpy(float) - mu) / sd
            for key, (mu, sd, source) in scale.items()
        }

    return train, val, response, scale, standardized(train), standardized(val)


def gaussian_fit(benchmark, model, y, x):
    fitted = ROOT / "results/tables"
    if benchmark == "Brent":
        table = pd.read_csv(fitted / "05_fitted_parameters.csv")
        selected = table.loc[table.period.eq("validation") & table.model.eq(model)]
    else:
        table = pd.read_csv(fitted / "06_brent_wti_coefficients.csv")
        selected = table.loc[table.case.eq("wti_training") & table.model.eq(model)]
    values = selected.set_index("parameter").estimate.to_dict()
    mod = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=x,
    )
    params = np.array([values[name] for name in mod.param_names])
    res = mod.filter(params, cov_type="approx")
    theta = from_statsmodels(dict(params=params, model=mod), model)
    custom, *_ = likelihood(y, x, theta, gaussian=True)
    assert abs(custom - res.llf) < 1e-6, (benchmark, model, custom, res.llf)
    return dict(
        params=params,
        model=mod,
        result=res,
        theta=theta,
        covariance=np.asarray(res.cov_params()),
        llf=float(res.llf),
        nu=math.inf,
        means=theta[2 * x.shape[1] : 2 * x.shape[1] + 2],
        variances=np.array(
            [
                math.exp(theta[2 * x.shape[1] + 2]),
                math.exp(theta[2 * x.shape[1] + 2] + theta[2 * x.shape[1] + 3]),
            ]
        ),
    )


def gaussian_delta(fit, x, model, kind):
    p = fit["params"]
    cov = fit["covariance"]

    def effect(values):
        theta = from_statsmodels(dict(params=values, model=fit["model"]), model)
        return contrast(theta, x, model, kind)

    grad = np.empty(len(p))
    for j in range(len(p)):
        step = 1e-5 * max(1.0, abs(p[j]))
        plus = p.copy()
        minus = p.copy()
        plus[j] += step
        minus[j] -= step
        grad[j] = (effect(plus) - effect(minus)) / (2 * step)
    v = float(grad @ cov @ grad)
    e = effect(p)
    se = math.sqrt(v) if v > 0 and np.isfinite(v) else math.nan
    return dict(effect_pp=e, se_pp=se, low_pp=e - 1.96 * se, high_pp=e + 1.96 * se)


def diagnostics(ytrain, yval, xtrain, xval, theta, model, nu, benchmark, label, dates):
    yall = np.r_[ytrain, yval]
    xall = np.vstack([xtrain, xval])
    _, q, filtered, logs = likelihood(
        yall,
        xall,
        theta,
        nu_fixed=nu if np.isfinite(nu) else None,
        gaussian=not np.isfinite(nu),
        keep=True,
    )
    n = len(ytrain)
    q = q[n:]
    logs = logs[n:]
    assert len(q) == len(yval) and np.all((q >= 0) & (q <= 1))
    k = xtrain.shape[1]
    means = theta[2 * k : 2 * k + 2]
    v0 = math.exp(theta[2 * k + 2])
    vars_ = np.array([v0, v0 * math.exp(theta[2 * k + 3])])
    second = q * (vars_[1] + means[1] ** 2) + (1 - q) * (vars_[0] + means[0] ** 2)
    mean = q * means[1] + (1 - q) * means[0]
    variance = second - mean**2
    assert np.all(second > 0) and np.all(variance > 0)
    if np.isfinite(nu):
        z0 = (yval - means[0]) / math.sqrt(vars_[0]) * math.sqrt(nu / (nu - 2))
        z1 = (yval - means[1]) / math.sqrt(vars_[1]) * math.sqrt(nu / (nu - 2))
        cdf = (1 - q) * student_t.cdf(z0, nu) + q * student_t.cdf(z1, nu)
    else:
        cdf = (1 - q) * norm.cdf(yval, means[0], math.sqrt(vars_[0])) + q * norm.cdf(
            yval, means[1], math.sqrt(vars_[1])
        )
    assert np.all((cdf > 0) & (cdf < 1))
    qlike = np.log(second) + yval**2 / second
    # At t, q depends only on observations through t-1; alter y_t and compare.
    altered = yall.copy()
    altered[n] = altered[n] + 100.0
    _, q_alt, _, _ = likelihood(
        altered,
        xall,
        theta,
        nu_fixed=nu if np.isfinite(nu) else None,
        gaussian=not np.isfinite(nu),
        keep=True,
    )
    assert abs(q_alt[n] - q[0]) < 1e-12
    row = dict(
        benchmark=benchmark,
        model=label,
        period="validation_2016_2019",
        n=len(yval),
        start=str(dates.iloc[0].date()),
        end=str(dates.iloc[-1].date()),
        qlike=float(np.mean(qlike)),
        mse=float(np.mean((second - yval**2) ** 2)),
        negative_log_score=float(-np.mean(logs)),
        pit_01=float(np.mean(cdf < 0.01)),
        pit_05=float(np.mean(cdf < 0.05)),
        pit_95=float(np.mean(cdf > 0.95)),
        pit_99=float(np.mean(cdf > 0.99)),
        pit_ks_statistic=float(kstest(cdf, "uniform").statistic),
        pit_ks_pvalue_descriptive=float(kstest(cdf, "uniform").pvalue),
        standardized_residual_abs_gt3=float(
            np.mean(np.abs((yval - mean) / np.sqrt(variance)) > 3)
        ),
        min_predictive_variance=float(np.min(variance)),
        no_target_return_leakage=True,
    )
    path = pd.DataFrame(
        dict(
            benchmark=benchmark,
            model=label,
            period="validation_2016_2019",
            date=dates,
            observed_return_pct=yval,
            predicted_high_probability=q,
            predicted_mean_pct=mean,
            predicted_variance_pct2=variance,
            predicted_second_moment_pct2=second,
            log_predictive_density=logs,
            qlike=qlike,
            negative_log_score=-logs,
            pit=cdf,
        )
    )
    return row, path


def execute():
    comparisons = []
    parameter_rows = []
    contrasts_g = []
    contrasts_v = []
    predictive = []
    nested = []
    attempts = []
    scaling = []
    scenarios = []
    paths = []
    for benchmark in ("Brent", "WTI"):
        train, val, response, scale, ztrain, zval = samples(benchmark)
        y = train[response].to_numpy(float)
        yv = val[response].to_numpy(float)
        for key, (mu, sd, source) in scale.items():
            scaling.append(
                dict(
                    benchmark=benchmark,
                    predictor=key,
                    source=source,
                    training_mean=mu,
                    training_sd=sd,
                    n=len(train),
                )
            )
        fitted = {}
        for model in ("M4", "M5"):
            x = design(ztrain["gpr"], ztrain["vix"], model)
            xv = design(zval["gpr"], zval["vix"], model)
            gaussian = gaussian_fit(benchmark, model, y, x)
            fixed = fit(
                y,
                x,
                model,
                gaussian["theta"],
                df="estimated",
                starts=4,
                maxiter=260,
                seed=SEED + (1 if benchmark == "Brent" else 2) * 100 + len(model),
            )
            if not fixed["valid"]:
                raise RuntimeError(
                    f"Student-t fit failed: {benchmark}/{model}: {fixed['attempts']}"
                )
            fitted[model] = (gaussian, fixed)
            for name, object_ in ((model, gaussian), (model + "-t", fixed)):
                theta = object_["theta"]
                k = x.shape[1]
                nu = object_["nu"]
                ll = object_["llf"]
                _, _, filtered, _ = likelihood(
                    y,
                    x,
                    theta,
                    nu_fixed=nu if np.isfinite(nu) else None,
                    gaussian=not np.isfinite(nu),
                    keep=True,
                )
                scenario_x = np.quantile(x, [0.1, 0.5, 0.9], axis=0)
                for qname, row in zip(("p10", "p50", "p90"), scenario_x):
                    scenarios.append(
                        dict(
                            benchmark=benchmark,
                            model=name,
                            scenario=qname,
                            low_to_high=float(expit(theta[:k] @ row)),
                            high_to_high=float(expit(theta[k : 2 * k] @ row)),
                        )
                    )
                npar = len(theta) if np.isfinite(nu) else len(gaussian["params"])
                comparisons.append(
                    dict(
                        benchmark=benchmark,
                        model=name,
                        training_n=len(y),
                        training_start=str(train.date.iloc[0].date()),
                        training_end=str(train.date.iloc[-1].date()),
                        llf=ll,
                        aic=-2 * ll + 2 * npar,
                        bic=-2 * ll + npar * math.log(len(y)),
                        state0_mean_pct=theta[2 * k],
                        state1_mean_pct=theta[2 * k + 1],
                        state0_variance_pct2=math.exp(theta[2 * k + 2]),
                        state1_variance_pct2=math.exp(
                            theta[2 * k + 2] + theta[2 * k + 3]
                        ),
                        state0_sd_pct=math.sqrt(math.exp(theta[2 * k + 2])),
                        state1_sd_pct=math.sqrt(
                            math.exp(theta[2 * k + 2] + theta[2 * k + 3])
                        ),
                        filtered_high_occupancy=float(np.mean(filtered)),
                        df=nu if np.isfinite(nu) else math.nan,
                        covariance_condition=object_.get("hessian_condition", math.nan),
                        covariance_valid=bool(object_.get("covariance_valid", True)),
                        min_transition_probability=object_.get(
                            "min_transition_probability", math.nan
                        ),
                        representative_near=object_.get("representative_near", False),
                        ll_spread=object_.get("ll_spread", math.nan),
                        converged_starts=sum(
                            bool(a["converged"]) for a in object_.get("attempts", [])
                        )
                        if np.isfinite(nu)
                        else math.nan,
                    )
                )
                pname = (
                    [f"low_to_high_{j}" for j in ("intercept",) + SPECS[model]]
                    + [f"high_to_high_{j}" for j in ("intercept",) + SPECS[model]]
                    + [
                        "mean_low",
                        "mean_high",
                        "log_variance_low",
                        "log_variance_ratio",
                    ]
                )
                if np.isfinite(nu):
                    pname.append("log_df_minus_2")
                for p, v in zip(pname, theta):
                    parameter_rows.append(
                        dict(
                            benchmark=benchmark,
                            model=name,
                            parameter=p,
                            estimate=float(v),
                        )
                    )
                if np.isfinite(nu):
                    parameter_rows.append(
                        dict(
                            benchmark=benchmark,
                            model=name,
                            parameter="df",
                            estimate=float(nu),
                        )
                    )
                if model == "M5":
                    effect = (
                        gaussian_delta(gaussian, x, model, "gpr_entry")
                        if not np.isfinite(nu)
                        else delta(theta, fixed["covariance"], x, model, "gpr_entry")
                    )
                    contrasts_g.append(dict(benchmark=benchmark, model=name, **effect))
                effect = (
                    gaussian_delta(gaussian, x, model, "vix_persistence")
                    if not np.isfinite(nu)
                    else delta(theta, fixed["covariance"], x, model, "vix_persistence")
                )
                contrasts_v.append(dict(benchmark=benchmark, model=name, **effect))
                diag, path = diagnostics(
                    y, yv, x, xv, theta, model, nu, benchmark, name, val.date
                )
                predictive.append(diag)
                paths.append(path)
            for start in fixed["attempts"]:
                attempts.append(dict(benchmark=benchmark, model=model + "-t", **start))
            print(
                f"{benchmark} {model}: Gaussian LL {gaussian['llf']:.3f}; t LL {fixed['llf']:.3f}; df {fixed['nu']:.3f}",
                flush=True,
            )
        for family in ("Gaussian", "Student-t"):
            index = 0 if family == "Gaussian" else 1
            m4 = fitted["M4"][index]
            m5 = fitted["M5"][index]
            lr = 2 * (m5["llf"] - m4["llf"])
            assert lr >= -1e-5
            nested.append(
                dict(
                    benchmark=benchmark,
                    family=family,
                    training_n=len(y),
                    lr=lr,
                    degrees_added=2,
                    student_t_null_bootstrap_status="pending"
                    if family == "Student-t"
                    else "Stage10 separate",
                    chi2_p_descriptive_only=math.nan,
                )
            )
    outputs = {
        "student_t_model_parameters.csv": pd.DataFrame(parameter_rows),
        "gaussian_vs_student_t.csv": pd.DataFrame(comparisons),
        "gpr_transition_contrasts.csv": pd.DataFrame(contrasts_g),
        "vix_transition_contrasts.csv": pd.DataFrame(contrasts_v),
        "predictive_diagnostics.csv": pd.DataFrame(predictive),
        "validation_forecast_paths.csv": pd.concat(paths, ignore_index=True),
        "gpr_nested_model_comparison.csv": pd.DataFrame(nested),
        "transition_probability_scenarios.csv": pd.DataFrame(scenarios),
        "estimation_attempts.csv": pd.DataFrame(attempts),
        "training_scaling.csv": pd.DataFrame(scaling),
    }
    for name, frame in outputs.items():
        frame.to_csv(OUT / name, index=False, float_format="%.12g")
    print("saved", list(outputs), flush=True)


if __name__ == "__main__":
    execute()
