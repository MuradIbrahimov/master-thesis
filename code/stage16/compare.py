"""Empirical comparison, probability contrasts and one-step forecast ledgers."""

import argparse

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm, t

from estimate import (
    KKT_TOL,
    MARKETS,
    OPTIONS,
    PREDICTORS,
    ROOT,
    SEED,
    WINDOWS,
    boundary,
    check_path,
    design,
    existing,
    projected_gradient,
    sample,
)
from model import TERMS, evaluate, limits, names, unpack
from validate import write
from audit_forecasts import (
    LOSSES,
    TABLES,
    add_losses,
    block_means,
    masks,
    sensitivity_table,
)
from conditional import diagnostics, tail_rows


def affected_hessian(y, x, theta, student):
    scale = 2e-5 * np.maximum(np.abs(theta), 1.0)
    cols = []
    for i, amplitude in enumerate(scale):
        offset = np.zeros(len(theta))
        offset[i] = amplitude
        a = evaluate(y, x, theta + offset, student)[1]
        b = evaluate(y, x, theta - offset, student)[1]
        cols.append((b - a) / (2 * amplitude))
    hessian = np.array(cols).T
    return (hessian + hessian.T) / 2


def predictive(frame, market, window, model, family, theta, x):
    k = x.shape[1]
    student = family == "T"
    y = frame[f"{market.lower()}_return_pct"].to_numpy()
    ll, _, raw = evaluate(y, x, theta, student, keep=True)
    mu = unpack(theta, k)[0]
    q = np.c_[1 - raw[:, 0], raw[:, 0]]
    variance = raw[:, 2:4]
    mean = q @ mu
    second = (q * (variance + mu**2)).sum(axis=1)
    var = second - mean**2
    if student:
        nu = 2 + np.exp(theta[-1])
        sd = np.sqrt(variance * (nu - 2) / nu)
        cdf = t.cdf(y[:, None], nu, loc=mu, scale=sd)
    else:
        cdf = norm.cdf(y[:, None], mu, np.sqrt(variance))
    pit = (q * cdf).sum(axis=1)
    path = pd.DataFrame(
        dict(
            market=market,
            window=window,
            model=f"{model}-{family}",
            date=frame.date.to_numpy(),
            period=frame.split.to_numpy(),
            return_information_through=frame.date.shift().to_numpy(),
            vix_reference_date=frame.vix_lag_source_date.to_numpy(),
            gpr_reference_date=(frame.date - pd.Timedelta(days=1)).to_numpy(),
            price_gap_days=frame.observation_gap_calendar_days.to_numpy(),
            observed_return_pct=y,
            predicted_high=raw[:, 0],
            filtered_high=raw[:, 1],
            state_low_variance=variance[:, 0],
            state_high_variance=variance[:, 1],
            low_to_high=raw[:, 5],
            high_to_high=raw[:, 6],
            predicted_mean_pct=mean,
            predicted_variance_pct2=var,
            predicted_second_moment_pct2=second,
            log_predictive_density=raw[:, 4],
            negative_log_score=-raw[:, 4],
            pit=pit,
            standardized_error=(y - mean) / np.sqrt(var),
        )
    )
    return ll, add_losses(path)


def diagnostics_fit(result, train, scale, training, theta, x):
    model, family = (result[p] for p in ("model", "family"))
    y = training.observed_return_pct.to_numpy()
    student = family == "T"
    k = x.shape[1]
    pars = names(k, TERMS[model], student)
    mu, v, omega, alpha, beta = unpack(theta, k)
    active = boundary(theta, limits(k, student))
    # Avoid numerical Hessian extrapolation through a zero-slack volatility or slope constraint.
    eig_min = condition = np.nan
    covariance = None
    if not active.any():
        hess = affected_hessian(y, x, theta, student)
        eig = np.linalg.eigvalsh(hess)
        eig_min = eig.min()
        if eig_min > 1e-6:
            condition = eig.max() / eig_min
            if condition < 1e7:
                covariance = np.linalg.inv(hess)
    status = (
        "regular_hessian"
        if covariance is not None
        else ("active_parameter_bound" if active.any() else "weak_hessian")
    )
    p = training[["low_to_high", "high_to_high"]].to_numpy()
    occ = training.filtered_high.mean()
    path_sep = np.mean(
        np.abs(np.log(training.state_high_variance / training.state_low_variance))
    )
    lv, hv = (
        training.state_low_variance.to_numpy(),
        training.state_high_variance.to_numpy(),
    )
    ll = result["best"]["llf"]
    accepted = [a for a in result["attempts"] if a["valid"]]
    close_opt = [a for a in accepted if a["llf"] >= ll - 0.1]
    optimized_spread = max(a["llf"] for a in accepted) - min(a["llf"] for a in accepted)
    ref_diff = np.sqrt(v[1] / v[0])
    xmed = np.array(
        [1.0]
        + [
            (train[PREDICTORS[name]].median() - scale[name][0]) / scale[name][1]
            for name in TERMS[model]
        ]
    )
    p_med = expit(theta[: 2 * k].reshape(2, k) @ xmed)
    p_matrix = np.c_[1 - p_med, p_med]
    stationary = np.array([1 - p_med[1], p_med[0]])
    stationary /= stationary.sum()
    operator = np.zeros((4, 4))
    intercept = np.zeros(4)
    for current in range(2):
        for component in range(2):
            row = 2 * current + component
            intercept[row] = stationary[current] * omega[component]
            for previous in range(2):
                pr = p_matrix[previous, current]
                operator[row, 2 * previous + previous] += pr * alpha[component]
                operator[row, 2 * previous + component] += pr * beta[component]
                intercept[row] += (
                    pr
                    * alpha[component]
                    * stationary[previous]
                    * (mu[previous] - mu[component]) ** 2
                )
    radius = max(abs(np.linalg.eigvals(operator)))
    actual_state_variances = (
        np.linalg.solve(np.eye(4) - operator, intercept)[[0, 3]] / stationary
    )
    # Expected spell lengths are exact only in MG0, and constant-covariate scenarios for MG4/5.
    row = dict(
        training_n=len(y),
        training_start=result["start"],
        training_end=result["end"],
        status="valid_density_fit",
        llf=ll,
        parameters=len(theta),
        aic=2 * len(theta) - 2 * ll,
        bic=len(theta) * np.log(len(y)) - 2 * ll,
        df=2 + np.exp(theta[-1]) if student else np.inf,
        high_filtered_occupancy=occ,
        high_predicted_occupancy=training.predicted_high.mean(),
        crossing_fraction=(lv > hv).mean(),
        ref_sd_ratio=ref_diff,
        mean_abs_log_variance_gap=path_sep,
        p01_mean=p[:, 0].mean(),
        p11_mean=p[:, 1].mean(),
        p01_at_median=p_med[0],
        p11_at_median=p_med[1],
        low_spell_at_frozen_median=1 / p_med[0],
        high_spell_at_frozen_median=1 / (1 - p_med[1]),
        min_transition_probability=np.minimum(p, 1 - p).min(),
        transition_boundary_share=(np.minimum(p, 1 - p) < 0.001).any(axis=1).mean(),
        ambiguous_labels=bool(ref_diff < 1.15 or occ < 0.05 or occ > 0.95),
        near_integrated=bool((alpha + beta >= 0.995).any()),
        valid_starts=len(accepted),
        total_starts=result["attempted"],
        near_best_starts=len(close_opt),
        llf_spread=optimized_spread,
        near_best_occupancy_range=max(a["high_filtered"] for a in close_opt)
        - min(a["high_filtered"] for a in close_opt),
        near_best_crossing_range=max(a["crossing_fraction"] for a in close_opt)
        - min(a["crossing_fraction"] for a in close_opt),
        second_moment_radius_frozen_median=radius,
        boundary=" | ".join(np.array(pars)[active]),
        hessian_min_eigenvalue=eig_min,
        hessian_condition=condition,
        inference_status=status,
        covariance_available=covariance is not None,
    )
    state = []
    for j, s in enumerate(("low", "high")):
        weights = training.filtered_high if j else 1 - training.filtered_high
        series = training[f"state_{s}_variance"]
        state.append(
            dict(
                state=s,
                mean_pct=mu[j],
                reference_variance=v[j],
                reference_sd_pct=np.sqrt(v[j]),
                omega=omega[j],
                alpha=alpha[j],
                beta=beta[j],
                persistence=alpha[j] + beta[j],
                implied_state_variance_frozen_median=actual_state_variances[j],
                average_conditional_variance=series.mean(),
                filtered_weighted_variance=np.average(series, weights=weights),
                instantaneous_sd_p10=np.sqrt(series.quantile(0.10)),
                instantaneous_sd_p50=np.sqrt(series.quantile(0.5)),
                instantaneous_sd_p90=np.sqrt(series.quantile(0.90)),
            )
        )
    return row, state, covariance


def common_mean_check(market, family):
    _, train, scale = sample(market, "primary")
    y = train[f"{market.lower()}_return_pct"].to_numpy()
    x = design(train, scale, "MG0")
    r = existing(market, "primary", "MG0", family)
    student = family == "T"
    retained = np.delete(np.arange(10 + student), 6)
    full_bound = limits(1, student)[retained]

    def extend(p):
        return np.insert(p, 6, p[2])

    def objective(p):
        ll, grads, _ = evaluate(y, x, extend(p), student)
        grads[2] += grads[6]
        return -ll / len(y), -grads[retained] / len(y)

    if not r or not r["best"]:
        return []
    candidates = sorted(
        [a for a in r["attempts"] if a["valid"]], key=lambda a: -a["llf"]
    )
    rows = []
    switch_ll = r["best"]["llf"]
    for i, a in enumerate(candidates[:4]):
        solved = minimize(
            objective,
            np.asarray(a["theta"])[retained],
            jac=True,
            bounds=full_bound,
            method="L-BFGS-B",
            options=OPTIONS,
        )
        theta = extend(solved.x)
        ll, _, path = evaluate(y, x, theta, student, keep=True)
        pg = projected_gradient(solved.x, solved.jac, full_bound)
        rows.append(
            dict(
                market=market,
                family=family,
                start=i,
                common_mean=theta[2],
                llf=ll,
                lr_switching=2 * (switch_ll - ll),
                bic_switching_minus_common=np.log(len(y)) - 2 * (switch_ll - ll),
                success=bool(solved.success and pg <= KKT_TOL and check_path(path)),
                projected_grad=pg,
                message=str(solved.message),
            )
        )
    return rows


def contrasts(theta, spec, scale, train, comparison, covariance, identification, seed):
    k = 1 + len(TERMS[spec])
    terms = TERMS[spec]
    rng = np.random.default_rng(seed)
    rows = []
    for reference, sample_frame in [
        ("own_training", train),
        ("primary_training", comparison),
    ]:
        if reference == "primary_training" and train.date.equals(comparison.date):
            continue
        for p in terms:
            at = np.ones((2, k))
            col = PREDICTORS[p]
            lo, hi = sample_frame[col].quantile([0.1, 0.9])
            for j, pred in enumerate(terms, start=1):
                a, b = scale[pred]
                values = (
                    np.array([lo, hi])
                    if pred == p
                    else sample_frame[PREDICTORS[pred]].median()
                )
                at[:, j] = (values - a) / b
            for origin, direction, sign in (
                (0, "entry", 1),
                (1, "persistence", 1),
                (1, "exit", -1),
            ):
                band = slice(origin * k, (origin + 1) * k)
                coefficient = theta[band]
                ph0, ph1 = expit(at @ coefficient)
                boundary_case = min(ph0, 1 - ph0, ph1, 1 - ph1) < 0.001
                flag = "usable_local_approximation"
                if covariance is None or boundary_case or identification:
                    flag = "no_interval_" + (
                        "active_or_weak_fit"
                        if covariance is None
                        else (
                            "transition_endpoint"
                            if boundary_case
                            else "ambiguous_regime"
                        )
                    )
                point = 100 * sign * (ph1 - ph0)
                low = high = se = delta_low = delta_high = np.nan
                if flag == "usable_local_approximation":
                    cov = covariance[band, band]
                    draws = rng.multivariate_normal(coefficient, cov, size=12000)
                    # Transform probabilities before taking quantiles to preserve [-100, 100].
                    lo_sim, hi_sim = expit(draws @ at.T).T
                    low, high = np.quantile(
                        100 * sign * (hi_sim - lo_sim), [0.025, 0.975]
                    )
                    g = 100 * sign * (ph1 * (1 - ph1) * at[1] - ph0 * (1 - ph0) * at[0])
                    se = np.sqrt(g @ cov @ g)
                    delta_low, delta_high = point - 1.96 * se, point + 1.96 * se
                if sign < 0:
                    ph0, ph1 = 1 - ph0, 1 - ph1
                rows.append(
                    dict(
                        reference=reference,
                        predictor=p,
                        direction=direction,
                        raw_p10=lo,
                        raw_p90=hi,
                        probability_p10=ph0,
                        probability_p90=ph1,
                        contrast_pp=point,
                        local_transformed95_low=low,
                        local_transformed95_high=high,
                        delta_se=se,
                        delta95_low=delta_low,
                        delta95_high=delta_high,
                        scenario_boundary=boundary_case,
                        inference_flag=flag,
                    )
                )
    return rows


def archived_path(market, period):
    file = TABLES / (
        "05_forecasts.csv" if market == "Brent" else "06_wti_forecasts.csv"
    )
    label = period if market == "Brent" else f"wti_{period}"
    path = (
        pd.read_csv(file, parse_dates=["date"])
        .query('period == @label and model in ["M1","M3","M4","M5"]')
        .copy()
    )
    all_rows = []
    for model, p in path.groupby("model"):
        q = p.predicted_high_probability.to_numpy()
        w = np.c_[1 - q, q]
        mu = np.linalg.lstsq(w, p.predicted_mean_pct, rcond=None)[0]
        v = np.linalg.lstsq(w, p.predicted_second_moment_pct2, rcond=None)[0] - mu**2
        actual = p.observed_return_pct.to_numpy()
        logpdf = logsumexp(
            np.log(w) + norm.logpdf(actual[:, None], mu, np.sqrt(v)), axis=1
        )
        assert np.allclose(logpdf, p.log_predictive_density, rtol=2e-9, atol=2e-8)
        all_rows.append(
            p.assign(
                market=market,
                period=period,
                predicted_high=q,
                log_predictive_density=logpdf,
                pit=(w * norm.cdf(actual[:, None], mu, np.sqrt(v))).sum(axis=1),
                standardized_error=(actual - p.predicted_mean_pct)
                / np.sqrt(p.predicted_variance_pct2),
            )
        )
    family = pd.read_csv(
        ROOT / "results/stage15/conditional_predictive_paths.csv", parse_dates=["date"]
    )
    condition = (
        (family.fit_window.str.startswith("archive") & family.period.eq("validation"))
        if period == "validation"
        else (family.period.eq("exploratory_test") & family.fit_window.eq("2000–2019"))
    )
    t_markov = family.loc[
        family.benchmark.eq(market) & family.family.eq("Student-t") & condition
    ]
    t_markov = t_markov.assign(
        market=market,
        period=period,
        model=t_markov.spec + "-t",
        predicted_high=t_markov.predicted_high_probability,
        log_predictive_density=-t_markov.negative_log_score,
    )
    return pd.concat([*all_rows, t_markov], ignore_index=True)


def garch_path(market, period):
    window = "primary" if period == "validation" else "through2019"
    data, train, _ = sample(market, window)
    evals = data.loc[data.split.eq(period)]
    y, y_eval = (d[f"{market.lower()}_return_pct"].to_numpy() for d in (train, evals))
    brent = pd.read_csv(TABLES / "05_fitted_parameters.csv").query("period == @period")
    wti = pd.read_csv(ROOT / "results/stage15/garch_control_fit.csv").query(
        'benchmark == "WTI"'
    )
    fits, paths, insample = [], [], []
    for family, dist, label in (("G", "normal", "B1"), ("T", "t", "B1-t")):
        mod = arch_model(
            y, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False
        )
        if market == "Brent":
            ref = brent.query("model == @label").set_index("parameter").estimate
            fit = mod.fix(ref.to_numpy())
        elif period == "validation":
            tag = "Gaussian" if family == "G" else "Student-t"
            row = wti.query("family == @tag").iloc[0]
            fit = mod.fix(
                row[
                    ["mu", "omega", "alpha", "beta"] + (["df"] if family == "T" else [])
                ].to_numpy(float)
            )
        else:
            fit = mod.fit(disp="off", options={"maxiter": 1000, "ftol": 1e-10})
            assert fit.convergence_flag == 0
        mu, omega, alpha, beta = (
            fit.params[c] for c in ("mu", "omega", "alpha[1]", "beta[1]")
        )
        nu = fit.params.get("nu", np.inf)

        def view(dates, target, variance, subset):
            z = (target - mu) / np.sqrt(variance)
            if family == "G":
                pit, ll = norm.cdf(z), norm.logpdf(z) - np.log(variance) / 2
            else:
                scale = np.sqrt((nu - 2) / nu)
                pit, ll = (
                    t.cdf(z / scale, nu),
                    t.logpdf(z / scale, nu) - np.log(scale) - np.log(variance) / 2,
                )
            return add_losses(
                pd.DataFrame(
                    dict(
                        market=market,
                        period=subset,
                        model=label,
                        date=dates.to_numpy(),
                        observed_return_pct=target,
                        predicted_mean_pct=mu,
                        predicted_variance_pct2=variance,
                        predicted_second_moment_pct2=variance + mu**2,
                        pit=pit,
                        log_predictive_density=ll,
                        negative_log_score=-ll,
                        standardized_error=z,
                    )
                )
            )

        h = fit.conditional_volatility[-1] ** 2
        variance = []
        for prev in np.r_[y[-1], y_eval[:-1]]:
            h = omega + alpha * (prev - mu) ** 2 + beta * h
            variance.append(h)
        path = view(evals.date, y_eval, np.asarray(variance), period)
        train_p = view(train.date, y, fit.conditional_volatility**2, "training")
        assert np.isclose(
            train_p.log_predictive_density.sum(), fit.loglikelihood, atol=1e-6
        )
        if market == "Brent":
            ref = pd.read_csv(TABLES / "05_forecasts.csv", parse_dates=["date"]).query(
                "model == @label and period == @period"
            )
            assert np.array_equal(path.date, ref.date) and np.allclose(
                path.qlike, ref.qlike
            )
            assert np.allclose(path.negative_log_score, ref.negative_log_score)
        fits.append(
            dict(
                market=market,
                window=window,
                model=label,
                n=len(y),
                llf=fit.loglikelihood,
                aic=fit.aic,
                bic=fit.bic,
                mean_pct=mu,
                omega=omega,
                alpha=alpha,
                beta=beta,
                df=nu,
            )
        )
        paths.append(path)
        insample.append(train_p)
    return pd.concat(paths), fits, pd.concat(insample)


def pairs(path, market, window, candidates=None):
    if candidates is None:
        candidates = [
            ("MG0-G", "B1"),
            ("MG0-T", "B1-t"),
            ("MG4-G", "M4"),
            ("MG5-G", "M5"),
            ("MG4-T", "M4-t"),
            ("MG5-T", "M5-t"),
            ("MG0-T", "MG0-G"),
            ("MG4-T", "MG4-G"),
            ("MG5-T", "MG5-G"),
            ("MG5-G", "MG4-G"),
            ("MG5-T", "MG4-T"),
            ("MG4-G", "MG0-G"),
            ("MG4-T", "MG0-T"),
            ("MG5-G", "B1"),
            ("MG5-T", "B1-t"),
        ]
    grid = path.pivot(index="date", columns="model", values=list(LOSSES.values()))
    assert grid.notna().all().all()
    keys, vectors, rows = [], [], []
    for left, right in candidates:
        if {left, right}.issubset(path.model.unique()):
            for metric, column in LOSSES.items():
                keys.append((left, right, metric))
                vectors.append((grid[column][left] - grid[column][right]).to_numpy())
    diffs = np.array(vectors).T
    for block in (5, 10, 20):
        boot = block_means(
            diffs, np.ones(len(diffs), bool), SEED + block, block=block, draws=4000
        )
        means = diffs.mean(axis=0)
        low, high = 2 * means - np.quantile(boot, [0.975, 0.025], axis=0)
        for (left, right, loss), point, a, b in zip(keys, means, low, high):
            rows.append(
                dict(
                    market=market,
                    window=window,
                    left=left,
                    right=right,
                    metric=loss,
                    n=len(grid),
                    left_minus_right=point,
                    basic95_low=a,
                    basic95_high=b,
                    block=block,
                    draws=len(boot),
                )
            )
    return rows


def execute():
    fits, parameters, attempt_rows, states, effect, scaling, predictions, nested = (
        [] for _ in range(8)
    )
    for market in MARKETS:
        _, primary, _ = sample(market, "primary")
        for window in WINDOWS:
            data, train, scale = sample(market, window)
            eligible = data.loc[data.date.ge(train.date.min())]
            ending = "test" if window == "through2019" else "validation"
            if ending == "validation":
                eligible = eligible.loc[~eligible.split.eq("test")]
            for p, (mu, sd) in scale.items():
                scaling.append(
                    dict(
                        market=market,
                        window=window,
                        predictor=p,
                        mean=mu,
                        sd=sd,
                        n=len(train),
                    )
                )
            for spec in TERMS:
                for family in ("G", "T"):
                    r = existing(market, window, spec, family)
                    key = dict(
                        market=market,
                        window=window,
                        model=f"{spec}-{family}",
                        spec=spec,
                        family=family,
                    )
                    if not r:
                        fits.append(dict(**key, status="checkpoint_missing"))
                        continue
                    attempt_rows.extend(dict(**key, **a) for a in r["attempts"])
                    if r["best"] is None:
                        fits.append(dict(**key, status="no_valid_optimum"))
                        continue
                    theta = np.array(r["best"]["theta"])
                    x = design(eligible, scale, spec)
                    _, path = predictive(
                        eligible, market, window, spec, family, theta, x
                    )
                    in_train = path.loc[path.date.le(train.date.max())]
                    assert np.isclose(
                        in_train.log_predictive_density.sum(),
                        r["best"]["llf"],
                        rtol=0,
                        atol=1e-6,
                    )
                    fitrow, metrics, covariance = diagnostics_fit(
                        r, train, scale, in_train, theta, x[: len(train)]
                    )
                    fits.append(dict(**key, **fitrow))
                    states.extend(dict(**key, **p) for p in metrics)
                    parameters.extend(
                        dict(**key, parameter=p, estimate=v)
                        for p, v in zip(
                            names(x.shape[1], TERMS[spec], family == "T"), theta
                        )
                    )
                    effect.extend(
                        dict(**key, **row)
                        for row in contrasts(
                            theta,
                            spec,
                            scale,
                            train,
                            primary,
                            covariance,
                            fitrow["ambiguous_labels"]
                            or fitrow["near_best_occupancy_range"] > 0.15,
                            r["seed"] + 300,
                        )
                    )
                    predictions.extend(
                        [
                            in_train.assign(period="training"),
                            path.loc[path.period.eq(ending)],
                        ]
                    )
    fit_table = pd.DataFrame(fits)
    write("model_fits", fit_table)
    for name, entries in [
        ("model_parameters", parameters),
        ("optimization_starts", attempt_rows),
        ("state_characteristics", states),
        ("transition_effects", effect),
        ("training_scaling", scaling),
    ]:
        write(name, entries)
    for (market, window, family), group in fit_table.groupby(
        ["market", "window", "family"]
    ):
        s = group.loc[group.status.eq("valid_density_fit")].set_index("spec")
        if {"MG4", "MG5"} <= set(s.index):
            a, b = s.loc["MG4"], s.loc["MG5"]
            lr = 2 * (b.llf - a.llf)
            nested.append(
                dict(
                    market=market,
                    window=window,
                    family=family,
                    n=a.training_n,
                    likelihood_ratio=lr,
                    delta_aic=b.aic - a.aic,
                    delta_bic=b.bic - a.bic,
                    nonnested_optimizer_failure=lr < -1e-5,
                )
            )
    write("nested_fits", nested)
    write(
        "common_mean_sensitivity",
        [r for m in MARKETS for f in ("G", "T") for r in common_mean_check(m, f)],
    )

    new = pd.concat(predictions, ignore_index=True)
    write("forecast_paths", new)
    regression_paths, benchmark_fits, garch_train = [], [], []
    for market in MARKETS:
        for period in ("validation", "test"):
            archive = archived_path(market, period)
            gpath, gs, in_sample = garch_path(market, period)
            regression_paths.extend([archive, gpath])
            benchmark_fits.extend(gs)
            if period == "validation":
                garch_train.append(in_sample)
    refs = pd.concat(regression_paths)
    write(
        "benchmark_forecast_paths",
        refs[
            [
                "market",
                "period",
                "date",
                "model",
                "observed_return_pct",
                "predicted_high",
                "predicted_mean_pct",
                "predicted_variance_pct2",
                "predicted_second_moment_pct2",
                "negative_log_score",
                "log_predictive_density",
                "pit",
                "qlike",
                "squared_error",
                "absolute_error",
            ]
        ],
    )
    write("garch_benchmark_fits", benchmark_fits)
    diag_rows, tail, comparison, sensitivity, overlap, window_comparison = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for market in MARKETS:
        for window in WINDOWS:
            period = "test" if window == "through2019" else "validation"
            own = new.query(
                "market == @market and window == @window and period == @period"
            )
            benchmark = refs.query("market == @market and period == @period")
            scored = pd.concat([own, benchmark]) if window != "short" else own
            if period == "test":
                rows, _, _ = sensitivity_table(
                    scored, market, "through2019", pairs=False
                )
                sensitivity.extend(rows)
            else:
                comparison.extend(pairs(scored, market, window))
            for name, path in scored.groupby("model"):
                scenarios = (
                    masks(path.date)
                    if period == "test"
                    else {"validation": np.ones(len(path), bool)}
                )
                for scenario, keep in scenarios.items():
                    q = path.loc[keep]
                    key = dict(
                        market=market,
                        window=window,
                        period=period,
                        model=name,
                        scenario=scenario,
                    )
                    diag_rows.append(
                        dict(
                            **key,
                            **diagnostics(
                                q, serial=np.all(np.diff(np.flatnonzero(keep)) == 1)
                            ),
                        )
                    )
                    tail.extend(tail_rows(q, key))
            if window == "primary":
                basis = scored.pivot(
                    index="date", columns="model", values="predicted_high"
                )
                other = new.query(
                    'market == @market and window == "short" and period == "validation"'
                )
                short = other.pivot(
                    index="date", columns="model", values="predicted_high"
                )
                links = [
                    (name + "_short", name)
                    for name in own.model.unique()
                    if name in short
                ]
                window_comparison.extend(
                    pairs(
                        pd.concat([own, other.assign(model=other.model + "_short")]),
                        market,
                        "short_vs_primary",
                        candidates=links,
                    )
                )
                for name in own.model.unique():
                    against = ["M1", "M5", "M5-t"] + ([name] if name in short else [])
                    for i, candidate in enumerate(against):
                        alt = short[candidate] if i == 3 else basis[candidate]
                        q = basis[name]
                        q, alt = q.align(alt, join="inner")
                        overlap.append(
                            dict(
                                market=market,
                                model=name,
                                comparison=candidate + ("_short" if i == 3 else ""),
                                n=len(q),
                                high_probability_correlation=q.corr(alt),
                                high_probability_mae=(q - alt).abs().mean(),
                                classification_agreement=(
                                    q.gt(0.5) == alt.gt(0.5)
                                ).mean(),
                            )
                        )
    training_diag = pd.concat([new.query('period == "training"'), *garch_train])
    for (market, window, name), path in training_diag.assign(
        window=training_diag.window.fillna("primary")
    ).groupby(["market", "window", "model"]):
        key = dict(
            market=market,
            window=window,
            period="training",
            model=name,
            scenario="training",
        )
        diag_rows.append(dict(**key, **diagnostics(path)))
        tail.extend(tail_rows(path, key))
    archived = pd.read_csv(
        ROOT / "results/stage15/conditional_predictive_paths.csv", parse_dates=["date"]
    ).query('period == "training" and fit_window.str.startswith("archive")')
    for (market, spec, family), part in archived.groupby(
        ["benchmark", "spec", "family"]
    ):
        key = dict(
            market=market,
            window="primary",
            period="training",
            model=spec if family == "Gaussian" else spec + "-t",
            scenario="training",
        )
        diag_rows.append(dict(**key, **diagnostics(part)))
        tail.extend(tail_rows(part, key))
    original_markov = (
        pd.read_csv(TABLES / "06_brent_wti_model_comparison.csv")
        .rename(
            columns={
                "benchmark": "market",
                "observations": "n",
                "log_likelihood": "llf",
            }
        )
        .assign(source="Stages 04/06")
    )
    t_markov = (
        pd.read_csv(ROOT / "results/14c_heavy_tail/gaussian_vs_student_t.csv")
        .query('model.str.endswith("-t")')
        .rename(columns={"benchmark": "market", "training_n": "n"})
        .assign(source="Stage 14C")
    )
    baseline_garch = (
        pd.DataFrame(benchmark_fits)
        .query('window == "primary"')
        .assign(source="Stages 05/15")
    )
    msgarch = (
        fit_table.query('window == "primary"')
        .rename(columns={"training_n": "n"})
        .assign(source="Stage 16")
    )
    ic = pd.concat(
        [original_markov, t_markov, baseline_garch, msgarch], ignore_index=True
    )
    write(
        "primary_training_model_comparison",
        ic[["market", "model", "n", "source", "llf", "aic", "bic"]],
    )
    for name, rows in [
        ("forecast_and_residual_diagnostics", diag_rows),
        ("tail_calibration", tail),
        ("validation_paired_losses", comparison),
        ("test_sensitivity", sensitivity),
        ("regime_overlap", overlap),
        ("window_paired_losses", window_comparison),
    ]:
        write(name, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--standard", action="store_true")
    if parser.parse_args().standard:
        rows = []
        for market in MARKETS:
            data, train, scale = sample(market, "primary")
            data = data.loc[~data.split.eq("test")]
            garch, _, _ = garch_path(market, "validation")
            reference = archived_path(market, "validation")
            for family in ("G", "T"):
                r = existing(market, "primary", "MG0", family)
                if r["best"] is None:
                    rows.append(
                        dict(
                            market=market,
                            model=f"MG0-{family}",
                            status="no_valid_optimum",
                        )
                    )
                    continue
                _, path = predictive(
                    data,
                    market,
                    "primary",
                    "MG0",
                    family,
                    np.array(r["best"]["theta"]),
                    design(data, scale, "MG0"),
                )
                rows.append(
                    dict(
                        market=market,
                        model=f"MG0-{family}",
                        status="valid_density_fit",
                        training_ll=r["best"]["llf"],
                        **diagnostics(path.loc[path.period.eq("validation")]),
                    )
                )
            for name, path in pd.concat(
                [garch, reference.query('model == "M1"')]
            ).groupby("model"):
                rows.append(
                    dict(
                        market=market,
                        model=name,
                        status="archived_or_replayed_baseline",
                        **diagnostics(path),
                    )
                )
        write("standard_model_review", rows)
    else:
        execute()
