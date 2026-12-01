"""Compare conditional emissions, fitted regimes and stability on matched dates."""

import math
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import binomtest, cramervonmises, kurtosis, kstest, norm, skew, t
from statsmodels.stats.diagnostic import acorr_ljungbox

from audit_forecasts import (
    MARKETS,
    OUT,
    ROOT,
    add_losses,
    block_means,
    masks,
    panel,
    save,
    sensitivity_table,
)

sys.path.insert(0, str(ROOT / "code/stage14c"))
from student_t_markov import bounds, design, hessian, likelihood

BASE = ROOT / "results/14c_heavy_tail"
PREDICTORS = {"gpr": "gpr_lag1_calendar_day", "vix": "vix_lag1_observation"}
WINDOWS = {
    "multistart_2000–2015": ("2000", "2015"),
    "2000–2007": ("2000", "2007"),
    "2008–2015": ("2008", "2015"),
    "2016–2019": ("2016", "2019"),
    "2000–2019": ("2000", "2019"),
}
FAMILIES = ("Gaussian", "Student-t")


def columns(spec):
    return ("intercept", "vix") if spec == "M4" else ("intercept", "gpr", "vix")


def parameter_names(spec, family):
    entries = [
        f"{direction}_{name}"
        for direction in ("low_to_high", "high_to_high")
        for name in columns(spec)
    ]
    return (
        entries
        + ["mean_low", "mean_high", "log_variance_low", "log_variance_ratio"]
        + (["log_df_minus_2"] if family == "Student-t" else [])
    )


def scale(frame):
    return {
        key: (frame[col].mean(), frame[col].std(ddof=0))
        for key, col in PREDICTORS.items()
    }


def matrix(frame, scalers, spec):
    z = {
        key: (frame[col].to_numpy() - scalers[key][0]) / scalers[key][1]
        for key, col in PREDICTORS.items()
    }
    return design(z["gpr"], z["vix"], spec)


def emissions(theta, k):
    return theta[2 * k : 2 * k + 2], np.exp(
        [theta[2 * k + 2], theta[2 * k + 2] + theta[2 * k + 3]]
    )


def nu_value(theta, family):
    return math.inf if family == "Gaussian" else 2 + math.exp(theta[-1])


def forward(y, x, theta, family):
    return likelihood(y, x, theta, gaussian=(family == "Gaussian"), keep=True)


def predictive_path(y, q, theta, k, nu):
    mu, v = emissions(theta, k)
    mean = (1 - q) * mu[0] + q * mu[1]
    second = (1 - q) * (v[0] + mu[0] ** 2) + q * (v[1] + mu[1] ** 2)
    variance = second - mean**2
    sd = np.sqrt(v)
    if np.isinf(nu):
        cdf = norm.cdf(y[:, None], mu, sd)
        density = norm.logpdf(y[:, None], mu, sd)
    else:
        t_scale = sd * np.sqrt((nu - 2) / nu)
        cdf = t.cdf(y[:, None], nu, loc=mu, scale=t_scale)
        density = t.logpdf(y[:, None], nu, loc=mu, scale=t_scale)
    weights = np.column_stack((1 - q, q))
    log_density = logsumexp(np.log(weights) + density, axis=1)
    pit = (weights * cdf).sum(axis=1)
    assert np.all((pit >= 0) & (pit <= 1)) and np.all(variance > 0)
    return add_losses(
        pd.DataFrame(
            dict(
                observed_return_pct=y,
                predicted_high_probability=q,
                predicted_mean_pct=mean,
                predicted_second_moment_pct2=second,
                predicted_variance_pct2=variance,
                negative_log_score=-log_density,
                pit=pit,
                standardized_error=(y - mean) / np.sqrt(variance),
            )
        )
    )


def diagnostics(path, serial=True):
    pit = path.pit.to_numpy()
    eps = 1e-12
    z = norm.ppf(pit.clip(eps, 1 - eps))
    e = path.standardized_error.to_numpy()

    def lb(x):
        return (
            acorr_ljungbox(x, lags=[10], return_df=True).lb_pvalue.iloc[0]
            if serial
            else np.nan
        )

    ks = kstest(pit, "uniform")
    cvm = cramervonmises(pit, "uniform")
    return dict(
        n=len(pit),
        qlike=path.qlike.mean(),
        mse=path.squared_error.mean(),
        mae=path.absolute_error.mean(),
        log_score=path.negative_log_score.mean(),
        pit_mean=pit.mean(),
        pit_ks_stat=ks.statistic,
        pit_ks_p_descriptive=ks.pvalue,
        pit_cvm_stat=cvm.statistic,
        pit_cvm_p_descriptive=cvm.pvalue,
        pit_normal_lb10_p=lb(z),
        pit_normal_squared_lb10_p=lb(z**2),
        pit_normal_clipped=int(((pit < eps) | (pit > 1 - eps)).sum()),
        std_error_mean=e.mean(),
        std_error_sd=e.std(ddof=1),
        std_error_skew=skew(e, bias=False),
        std_error_excess_kurtosis=kurtosis(e, bias=False),
        std_error_abs_gt3=(np.abs(e) > 3).mean(),
        std_error_lb10_p=lb(e),
        std_error_squared_lb10_p=lb(e**2),
    )


def tail_rows(path, key):
    rows = []
    for alpha in (0.01, 0.05):
        lower, upper = path.pit < alpha, path.pit > 1 - alpha
        for tail, hits, nominal in [
            ("lower", lower, alpha),
            ("upper", upper, alpha),
            ("combined", lower | upper, 2 * alpha),
        ]:
            count = int(hits.sum())
            result = binomtest(count, len(hits), nominal)
            ci = result.proportion_ci(method="wilson")
            rows.append(
                dict(
                    **key,
                    tail=tail,
                    alpha_each=alpha,
                    nominal=nominal,
                    n=len(hits),
                    count=count,
                    rate=count / len(hits),
                    wilson95_low=ci.low,
                    wilson95_high=ci.high,
                    iid_binomial_p_descriptive=result.pvalue,
                )
            )
    return rows


def rebase(theta, spec, old, new):
    """Express the same transition model with new predictor means and scales."""
    result = theta.copy()
    k = len(columns(spec))
    for origin in (0, k):
        for j, key in enumerate(columns(spec)[1:], start=1):
            old_mu, old_sd = old[key]
            new_mu, new_sd = new[key]
            result[origin] += theta[origin + j] * (new_mu - old_mu) / old_sd
            result[origin + j] = theta[origin + j] * new_sd / old_sd
    return result


def fit_window(y, x, spec, family, original, alternative, seed):
    """Fixed multistart recipes with common bounds and the Stage 14C likelihood."""
    k = x.shape[1]
    is_t = family == "Student-t"
    limits = np.array(bounds(k, is_t))
    zeros = np.zeros(2 * k)
    typical = max(float(np.var(y)), 0.25)
    starts = [("archive_same_family", original), ("archive_other_family", alternative)]
    for entry, persist, ratio in [
        (0.03, 0.94, 5.0),
        (0.12, 0.95, 3.0),
        (0.02, 0.75, 9.0),
    ]:
        basic = np.r_[zeros, np.mean(y), np.mean(y), np.log(typical / 2), np.log(ratio)]
        basic[[0, k]] = np.log([entry / (1 - entry), persist / (1 - persist)])
        starts.append(
            (
                f"entry_{entry:g}_persist_{persist:g}",
                np.r_[basic, np.log(5.0)] if is_t else basic,
            )
        )
    rng = np.random.default_rng(seed)
    starts.append(("archive_jitter", original + rng.normal(0, 0.35, len(original))))
    objective = lambda p: -likelihood(y, x, p, gaussian=not is_t)[0]
    attempts = []
    fits = []
    for name, p in starts:
        p = np.clip(p, limits[:, 0] + 1e-7, limits[:, 1] - 1e-7)
        result = minimize(
            objective,
            p,
            method="L-BFGS-B",
            bounds=limits,
            options=dict(maxiter=550, ftol=5e-12, gtol=1e-6, maxls=40),
        )
        valid = (
            result.success and np.isfinite(result.fun) and np.isfinite(result.x).all()
        )
        attempts.append(
            dict(
                start=name,
                converged=valid,
                llf=-result.fun,
                iterations=result.nit,
                message=str(result.message),
            )
        )
        if valid:
            fits.append((result.fun, result.x))
    if not fits:
        raise RuntimeError(f"No converged {spec} {family} fit: {attempts}")
    best = min(fits, key=lambda f: f[0])
    return best[1], attempts


def curvature(y, x, theta, family):
    objective = lambda p: -likelihood(y, x, p, gaussian=(family == "Gaussian"))[0]
    info = hessian(objective, theta)
    eigs = np.linalg.eigvalsh(info)
    if eigs[0] <= 0:
        return None, eigs[0], math.inf
    return np.linalg.inv(info), eigs[0], eigs[-1] / eigs[0]


def effect_rows(theta, covariance, spec, raw_reference, scalers, key):
    k = len(columns(spec))
    rows = []
    reference = matrix(raw_reference, scalers, spec)
    for j, predictor in enumerate(columns(spec)[1:], start=1):
        scenario = np.tile(np.median(reference, axis=0), (2, 1))
        scenario[:, j] = np.quantile(reference[:, j], [0.10, 0.90])
        for state, transition in [(0, "low_to_high"), (1, "high_to_high")]:
            b = theta[state * k : (state + 1) * k]
            lo, hi = expit(scenario @ b)
            g = 100 * (hi * (1 - hi) * scenario[1] - lo * (1 - lo) * scenario[0])
            cov = (
                None
                if covariance is None
                else covariance[
                    state * k : (state + 1) * k, state * k : (state + 1) * k
                ]
            )
            var = np.nan if cov is None else g @ cov @ g
            se = np.sqrt(var) if var > 0 else np.nan
            estimate = 100 * (hi - lo)
            rows.append(
                dict(
                    **key,
                    predictor=predictor,
                    transition=transition,
                    raw_p10=raw_reference[PREDICTORS[predictor]].quantile(0.1),
                    raw_p90=raw_reference[PREDICTORS[predictor]].quantile(0.9),
                    probability_p10=lo,
                    probability_p90=hi,
                    effect_pp=estimate,
                    delta_se_pp=se,
                    delta95_low=estimate - 1.96 * se,
                    delta95_high=estimate + 1.96 * se,
                    endpoint_near_boundary=min(lo, 1 - lo, hi, 1 - hi) < 0.001,
                )
            )
    return rows


def fit_summary(y, x, theta, family, key, frame, attempts=None):
    k = x.shape[1]
    ll, _, filtered, _ = forward(y, x, theta, family)
    mu, v = emissions(theta, k)
    transitions = expit(np.column_stack((x @ theta[:k], x @ theta[k : 2 * k])))
    representative = expit(
        np.quantile(x, [0.1, 0.5, 0.9], axis=0)
        @ np.column_stack((theta[:k], theta[k : 2 * k]))
    )
    interval = bounds(k, family == "Student-t")
    names = parameter_names(key["spec"], family)
    hits = [
        n
        for n, p, (lo, hi) in zip(names, theta, interval)
        if min(p - lo, hi - p) < 1e-5
    ]
    cov, min_eig, condition = curvature(y, x, theta, family)
    return dict(
        **key,
        n=len(y),
        start=frame.date.min(),
        end=frame.date.max(),
        df=nu_value(theta, family),
        llf=ll,
        aic=-2 * ll + 2 * len(theta),
        bic=-2 * ll + len(theta) * np.log(len(y)),
        low_mean=mu[0],
        high_mean=mu[1],
        low_sd=np.sqrt(v[0]),
        high_sd=np.sqrt(v[1]),
        sd_ratio=np.sqrt(v[1] / v[0]),
        filtered_high_occupancy=filtered.mean(),
        mean_low_to_high=transitions[:, 0].mean(),
        mean_high_to_high=transitions[:, 1].mean(),
        min_transition_probability=np.minimum(transitions, 1 - transitions).min(),
        representative_near_boundary=np.minimum(
            representative, 1 - representative
        ).min()
        < 0.001,
        hessian_min_eigenvalue=min_eig,
        hessian_condition=condition,
        covariance_valid=cov is not None,
        bound_parameters=" | ".join(hits),
        attempted_starts=len(attempts or []),
        converged_starts=sum(a["converged"] for a in attempts or []),
    ), cov


def matched_pair_rows(paths, key, bootstrap_seed):
    g, s = (paths[f] for f in FAMILIES)
    assert g.date.equals(s.date) and g.observed_return_pct.equals(s.observed_return_pct)
    columns = ["qlike", "negative_log_score", "squared_error", "absolute_error"]
    diffs = (s[columns] - g[columns]).to_numpy()
    result = []
    for block in (5, 10, 20):
        draws = block_means(
            diffs, np.ones(len(diffs), bool), seed=bootstrap_seed + block, block=block
        )
        point = diffs.mean(axis=0)
        lo, hi = 2 * point - np.quantile(draws, [0.975, 0.025], axis=0)
        result.extend(
            dict(
                **key,
                metric=column,
                n=len(g),
                student_minus_gaussian=estimate,
                basic95_low=lower,
                basic95_high=upper,
                block=block,
                draws=len(draws),
            )
            for column, estimate, lower, upper in zip(columns, point, lo, hi)
        )
    return result


def regime_comparison(paths, fits, y, x, key):
    g, s = (paths[f] for f in FAMILIES)
    qg, qs = (p.predicted_high_probability.to_numpy() for p in (g, s))
    fg, fs = (p.filtered_high_probability.to_numpy() for p in (g, s))
    intersection = ((qg > 0.5) & (qs > 0.5)).sum()
    union = ((qg > 0.5) | (qs > 0.5)).sum()
    regime = dict(
        **key,
        n=len(y),
        gaussian_predicted_high_mean=qg.mean(),
        student_predicted_high_mean=qs.mean(),
        gaussian_filtered_high_mean=fg.mean(),
        student_filtered_high_mean=fs.mean(),
        predicted_high_pearson=np.corrcoef(qg, qs)[0, 1],
        filtered_high_pearson=np.corrcoef(fg, fs)[0, 1],
        predicted_high_mae=np.mean(np.abs(qg - qs)),
        high_classification_agreement=((qg > 0.5) == (qs > 0.5)).mean(),
        high_classification_jaccard=intersection / union if union else np.nan,
    )
    hybrids = []
    cells = {}
    for family, own in paths.items():
        theta = fits[family]
        for density in FAMILIES:
            nu = nu_value(fits[density], density)
            scored = predictive_path(
                y, own.predicted_high_probability.to_numpy(), theta, x.shape[1], nu
            )
            assert np.allclose(scored.qlike, own.qlike, atol=1e-12)
            if family == density:
                assert np.allclose(
                    scored.negative_log_score, own.negative_log_score, atol=1e-12
                )
            cells[family, density] = scored.negative_log_score.mean()
            hybrids.append(
                dict(
                    **key,
                    frozen_regime_path=family,
                    emission_density=density,
                    qlike=scored.qlike.mean(),
                    log_score=scored.negative_log_score.mean(),
                    pit_ks_stat=kstest(scored.pit, "uniform").statistic,
                    lower_01=(scored.pit < 0.01).mean(),
                    upper_01=(scored.pit > 0.99).mean(),
                )
            )
    a, b, c, d = (cells[g, s] for g in FAMILIES for s in FAMILIES)
    regime.update(
        student_minus_gaussian_log_score=d - a,
        frozen_density_component=((b - a) + (d - c)) / 2,
        fitted_regime_component=((c - a) + (d - b)) / 2,
    )
    return regime, hybrids


def score(y, x, date, theta, family, boundary):
    ll, q, f, log_density = forward(y, x, theta, family)
    assert np.isclose(ll, log_density.sum(), rtol=1e-12)
    altered = y.copy()
    altered[boundary] += 40
    _, altered_q, _, _ = forward(altered, x, theta, family)
    assert np.array_equal(q[: boundary + 1], altered_q[: boundary + 1])
    p = predictive_path(y, q, theta, x.shape[1], nu_value(theta, family))
    assert np.allclose(p.negative_log_score, -log_density, atol=1e-9, rtol=1e-12)
    return p.assign(date=date.to_numpy(), filtered_high_probability=f)


def execute():
    OUT.mkdir(parents=True, exist_ok=True)
    archived_parameters = pd.read_csv(BASE / "student_t_model_parameters.csv")
    archived_paths = pd.read_csv(
        BASE / "validation_forecast_paths.csv", parse_dates=["date"]
    )
    archived_fits = pd.read_csv(BASE / "gaussian_vs_student_t.csv")
    archived_effects = [
        pd.read_csv(BASE / f"{variable}_transition_contrasts.csv")
        for variable in ("gpr", "vix")
    ]
    fits, parameters, scaling, attempts, effects, diag, tails, pairs = (
        [] for _ in range(8)
    )
    paths, overlaps, hybrids, test_masks, common_validation = [], [], [], [], []
    matched_dates = None
    for market in MARKETS:
        p = panel(market)
        dates = pd.Index(p.loc[p.split.eq("validation"), "date"])
        matched_dates = (
            dates if matched_dates is None else matched_dates.intersection(dates)
        )

    def record(
        frame, scalers, market, spec, family, window, theta, reference, trials=None
    ):
        y = frame[f"{market.lower()}_return_pct"].to_numpy()
        x = matrix(frame, scalers, spec)
        key = dict(benchmark=market, spec=spec, family=family, fit_window=window)
        row, cov = fit_summary(y, x, theta, family, key, frame, trials)
        fits.append(row)
        effects.extend(effect_rows(theta, cov, spec, reference, scalers, key))
        parameters.extend(
            dict(**key, parameter=p, estimate=v)
            for p, v in zip(parameter_names(spec, family), theta)
        )
        scaling.extend(
            dict(**key, predictor=p, fit_mean=mu, fit_sd=sd)
            for p, (mu, sd) in scalers.items()
        )
        attempts.extend(dict(**key, **r) for r in trials or [])
        return row

    for m_idx, market in enumerate(MARKETS):
        data = panel(market)
        train = data.loc[data.split.eq("train")]
        val = data.loc[data.split.eq("validation")]
        baseline = data.loc[~data.split.eq("test")]
        train_scale = scale(train)
        target = data[f"{market.lower()}_return_pct"].to_numpy()
        test_grid = []
        for s_idx, spec in enumerate(("M4", "M5")):
            orig = {}
            primary = {}
            for family in FAMILIES:
                label = spec if family == "Gaussian" else spec + "-t"
                old = archived_parameters.query(
                    "benchmark == @market and model == @label"
                )
                theta = (
                    old.set_index("parameter")
                    .loc[parameter_names(spec, family), "estimate"]
                    .to_numpy()
                )
                orig[family] = theta
                row = record(
                    train,
                    train_scale,
                    market,
                    spec,
                    family,
                    "archive_2000–2015",
                    theta,
                    train,
                )
                ref = archived_fits.query(
                    "benchmark == @market and model == @label"
                ).iloc[0]
                assert np.isclose(row["llf"], ref.llf, rtol=0, atol=2e-6)
                assert np.isclose(
                    row["filtered_high_occupancy"],
                    ref.filtered_high_occupancy,
                    atol=1e-8,
                )
                for archive_effect, predictor, transition in zip(
                    archived_effects, ("gpr", "vix"), ("low_to_high", "high_to_high")
                ):
                    a = archive_effect.query("benchmark == @market and model == @label")
                    if len(a):
                        actual = next(
                            e
                            for e in reversed(effects)
                            if e["predictor"] == predictor
                            and e["transition"] == transition
                        )
                        assert np.isclose(
                            actual["effect_pp"], a.effect_pp.iloc[0], atol=1e-7
                        )
                x = matrix(baseline, train_scale, spec)
                p = score(
                    target[: len(baseline)], x, baseline.date, theta, family, len(train)
                )
                for period, sub in [
                    ("training", p.iloc[: len(train)]),
                    ("validation", p.iloc[len(train) :]),
                ]:
                    key = dict(
                        benchmark=market,
                        spec=spec,
                        family=family,
                        period=period,
                        fit_window="archive_2000–2015",
                    )
                    if period == "validation":
                        primary[family] = sub
                        ref = archived_paths.query(
                            "benchmark == @market and model == @label"
                        ).reset_index(drop=True)
                        assert sub.date.reset_index(drop=True).equals(
                            val.date.reset_index(drop=True)
                        )
                        assert sub.date.reset_index(drop=True).equals(ref.date)
                        for column in [
                            "predicted_high_probability",
                            "predicted_second_moment_pct2",
                            "pit",
                            "qlike",
                            "negative_log_score",
                        ]:
                            assert np.allclose(
                                sub[column], ref[column], atol=1e-7, rtol=1e-8
                            ), column
                        both = sub.loc[sub.date.isin(matched_dates)]
                        assert pd.Index(both.date).equals(matched_dates)
                        common_validation.append(dict(**key, **diagnostics(both)))
                    paths.append(sub.assign(**key))
                    diag.append(dict(**key, **diagnostics(sub)))
                    tails.extend(tail_rows(sub, key))
            key = dict(
                benchmark=market,
                spec=spec,
                period="validation",
                fit_window="archive_2000–2015",
            )
            pairs.extend(
                matched_pair_rows(primary, key, 15300 + 100 * m_idx + 30 * s_idx)
            )
            regime, hybrid = regime_comparison(
                primary,
                orig,
                target[len(train) : len(baseline)],
                matrix(val, train_scale, spec),
                key,
            )
            overlaps.append(regime)
            hybrids.extend(hybrid)

            for w_idx, (window, (first, last)) in enumerate(WINDOWS.items()):
                frame = data.loc[data.date.dt.year.between(int(first), int(last))]
                scalers = scale(frame)
                y = frame[f"{market.lower()}_return_pct"].to_numpy()
                x = matrix(frame, scalers, spec)
                for f_idx, family in enumerate(FAMILIES):
                    own = rebase(orig[family], spec, train_scale, scalers)
                    other = rebase(
                        orig[FAMILIES[1 - f_idx]], spec, train_scale, scalers
                    )
                    other = (
                        other[:-1]
                        if family == "Gaussian"
                        else np.r_[other, np.log(5.0)]
                    )
                    theta, trials = fit_window(
                        y,
                        x,
                        spec,
                        family,
                        own,
                        other,
                        15100 + 100 * m_idx + 40 * s_idx + 4 * w_idx + f_idx,
                    )
                    row = record(
                        frame,
                        scalers,
                        market,
                        spec,
                        family,
                        window,
                        theta,
                        train,
                        trials,
                    )
                    print(
                        market, spec, family, window, f"ll={row['llf']:.2f}", flush=True
                    )
                    if window == "multistart_2000–2015":
                        assert row["llf"] >= forward(y, x, own, family)[0] - 1e-5
                        p = score(
                            target[: len(baseline)],
                            matrix(baseline, scalers, spec),
                            baseline.date,
                            theta,
                            family,
                            len(train),
                        ).iloc[len(train) :]
                        key = dict(
                            benchmark=market,
                            spec=spec,
                            family=family,
                            period="validation",
                            fit_window=window,
                        )
                        paths.append(p.assign(**key))
                        diag.append(dict(**key, **diagnostics(p)))
                        tails.extend(tail_rows(p, key))
                    if window == "2000–2019":
                        p = score(
                            target,
                            matrix(data, scalers, spec),
                            data.date,
                            theta,
                            family,
                            len(baseline),
                        )
                        test = p.iloc[len(baseline) :].copy()
                        key = dict(
                            benchmark=market,
                            spec=spec,
                            family=family,
                            period="exploratory_test",
                            fit_window=window,
                        )
                        paths.append(test.assign(**key))
                        test_grid.append(
                            test.assign(
                                model=spec if family == "Gaussian" else spec + "-t"
                            )
                        )
                        for scenario, keep in masks(test.date).items():
                            sub = test.loc[keep]
                            contiguous = np.all(np.diff(np.flatnonzero(keep)) == 1)
                            diag.append(
                                dict(
                                    **key,
                                    scenario=scenario,
                                    **diagnostics(sub, serial=contiguous),
                                )
                            )
                            tails.extend(tail_rows(sub, dict(**key, scenario=scenario)))
        rows, _, _ = sensitivity_table(
            pd.concat(test_grid), market, "stage15_refits_to_2019"
        )
        test_masks.extend(rows)

    for name, records in {
        "conditional_fit": fits,
        "conditional_parameters": parameters,
        "conditional_scaling": scaling,
        "conditional_fit_attempts": attempts,
        "transition_effect_stability": effects,
        "conditional_diagnostics": diag,
        "predictive_tail_calibration": tails,
        "validation_paired_scores": pairs,
        "common_date_validation_diagnostics": common_validation,
        "regime_overlap_and_decomposition": overlaps,
        "frozen_regime_densities": hybrids,
        "exploratory_density_test_sensitivity": test_masks,
    }.items():
        save(name, pd.DataFrame(records))
    save("conditional_predictive_paths", pd.concat(paths, ignore_index=True))


if __name__ == "__main__":
    execute()
