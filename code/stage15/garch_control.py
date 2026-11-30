"""Conditional distribution check with a GARCH volatility specification."""

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import norm, t

from audit_forecasts import MARKETS, OUT, TABLES, add_losses, panel, save
from conditional import FAMILIES, diagnostics, matched_pair_rows, tail_rows


def execute():
    OUT.mkdir(parents=True, exist_ok=True)
    fits, summaries, tails, pairs = [], [], [], []
    archived = pd.read_csv(TABLES / "05_fitted_parameters.csv").query(
        'period == "validation"'
    )
    archived_path = pd.read_csv(
        TABLES / "05_forecasts.csv", parse_dates=["date"]
    ).query('period == "validation"')
    archived_fit = pd.read_csv(TABLES / "05_fit_diagnostics.csv").query(
        'period == "validation"'
    )
    for j, market in enumerate(MARKETS):
        original = panel(market)
        training, validation = (
            original.loc[original.split.eq(s)] for s in ("train", "validation")
        )
        response = f"{market.lower()}_return_pct"
        y, actual = (df[response].to_numpy() for df in (training, validation))
        matched = {}
        for family, label, distribution in zip(
            FAMILIES, ("B1", "B1-t"), ("normal", "t")
        ):
            model = arch_model(
                y,
                mean="Constant",
                vol="GARCH",
                p=1,
                q=1,
                dist=distribution,
                rescale=False,
            )
            if market == "Brent":
                estimates = (
                    archived.loc[archived.model.eq(label)]
                    .set_index("parameter")
                    .estimate
                )
                order = (
                    model.parameter_names()
                    + model.volatility.parameter_names()
                    + model.distribution.parameter_names()
                )
                result = model.fix(estimates.loc[order])
                ref = archived_fit.loc[archived_fit.model.eq(label)].iloc[0]
                assert np.isclose(result.loglikelihood, ref.llf, rtol=0, atol=2e-6)
            else:
                result = model.fit(disp="off", options={"maxiter": 1000, "ftol": 1e-10})
                assert result.convergence_flag == 0
            p = result.params
            mu, omega, alpha, beta = (
                p[n] for n in ("mu", "omega", "alpha[1]", "beta[1]")
            )
            nu = p.get("nu", np.inf)
            h = float(result.conditional_volatility[-1] ** 2)
            assert (
                omega > 0
                and min(alpha, beta) >= 0
                and alpha + beta <= 1 + 1e-7
                and nu > 2
            )
            variance = []
            for previous_y in np.r_[y[-1], actual[:-1]]:
                h = omega + alpha * (previous_y - mu) ** 2 + beta * h
                variance.append(h)
            variance = np.asarray(variance)
            z = (actual - mu) / np.sqrt(variance)
            if family == "Gaussian":
                pit, logdensity = norm.cdf(z), norm.logpdf(z) - 0.5 * np.log(variance)
            else:
                standard_scale = np.sqrt((nu - 2) / nu)
                pit = t.cdf(z / standard_scale, nu)
                logdensity = (
                    t.logpdf(z / standard_scale, nu)
                    - np.log(standard_scale)
                    - 0.5 * np.log(variance)
                )
            path = add_losses(
                pd.DataFrame(
                    dict(
                        date=validation.date.to_numpy(),
                        observed_return_pct=actual,
                        predicted_mean_pct=mu,
                        predicted_second_moment_pct2=variance + mu**2,
                        predicted_variance_pct2=variance,
                        pit=pit,
                        standardized_error=z,
                        negative_log_score=-logdensity,
                    )
                )
            )
            if market == "Brent":
                ref = archived_path.loc[archived_path.model.eq(label)].reset_index(
                    drop=True
                )
                assert ref.date.equals(path.date)
                for column in (
                    "predicted_variance_pct2",
                    "qlike",
                    "negative_log_score",
                ):
                    assert np.allclose(ref[column], path[column], atol=1e-8, rtol=1e-9)
            key = dict(
                benchmark=market,
                spec="GARCH(1,1)",
                family=family,
                period="validation",
                fit_window="2000–2015",
            )
            matched[family] = path
            fits.append(
                dict(
                    **key,
                    fit_source="Stage 05 archive"
                    if market == "Brent"
                    else "Stage 15 fit",
                    n=len(y),
                    mu=mu,
                    omega=omega,
                    alpha=alpha,
                    beta=beta,
                    persistence=alpha + beta,
                    df=nu,
                    llf=result.loglikelihood,
                    aic=result.aic,
                    bic=result.bic,
                )
            )
            summaries.append(dict(**key, **diagnostics(path)))
            tails.extend(tail_rows(path, key))
        label = dict(
            benchmark=market,
            spec="GARCH(1,1)",
            period="validation",
            fit_window="2000–2015",
        )
        pairs.extend(matched_pair_rows(matched, label, 15900 + j * 100))
    for name, records in {
        "garch_control_fit": fits,
        "garch_control_validation": summaries,
        "garch_control_tail_calibration": tails,
        "garch_control_paired_scores": pairs,
    }.items():
        save(name, pd.DataFrame(records))


if __name__ == "__main__":
    execute()
