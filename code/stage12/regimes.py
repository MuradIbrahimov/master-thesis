"""Fixed-parameter, forward-filtered Brent/WTI M1 state probabilities."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
SEEDS = (1201, 1202, 1203)


def params_from_stage05(period):
    d = pd.read_csv(ROOT / "results/tables/05_fitted_parameters.csv")
    p = d.loc[d.period.eq(period) & d.model.eq("M1")].set_index("parameter").estimate
    names = ("p[0->0]", "p[1->0]", "const[0]", "const[1]", "sigma2[0]", "sigma2[1]")
    return np.array([p[x] for x in names], float)


def fit_wti(y, period, attempts):
    model = MarkovRegression(
        y, k_regimes=2, trend="c", switching_trend=True, switching_variance=True
    )
    valid = []
    for seed in SEEDS:
        np.random.seed(seed)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = model.fit(
                    em_iter=10, search_reps=8, search_iter=10, maxiter=500, disp=False
                )
            p = dict(zip(res.model.param_names, res.params))
            good = bool(
                res.mle_retvals.get("converged", False)
                and np.isfinite(res.llf)
                and p["sigma2[0]"] > 0
                and p["sigma2[1]"] > 0
            )
            attempts.append(
                dict(
                    oil="wti",
                    period=period,
                    seed=seed,
                    valid=good,
                    llf=res.llf,
                    warnings=" | ".join(str(w.message) for w in caught),
                    error="",
                )
            )
            if good:
                valid.append(res)
        except Exception as exc:
            attempts.append(
                dict(
                    oil="wti",
                    period=period,
                    seed=seed,
                    valid=False,
                    llf=np.nan,
                    warnings="",
                    error=repr(exc),
                )
            )
    if not valid:
        raise RuntimeError(f"WTI {period} no valid M1 fit")
    best = max(valid, key=lambda r: r.llf)
    return np.asarray(best.params, float), best.model.param_names


def filtered_path(y, raw_params, param_names):
    p = dict(zip(param_names, raw_params))
    order = np.argsort([p["sigma2[0]"], p["sigma2[1]"]])
    P = np.array([[p["p[0->0]"], 1 - p["p[0->0]"]], [p["p[1->0]"], 1 - p["p[1->0]"]]])[
        np.ix_(order, order)
    ]
    mu = np.array([p[f"const[{j}]"] for j in order])
    var = np.array([p[f"sigma2[{j}]"] for j in order])
    assert np.all(P >= 0) and np.allclose(P.sum(axis=1), 1)
    # Stationary prior: pi P = pi.
    pi = np.array([P[1, 0], P[0, 1]]) / (P[1, 0] + P[0, 1])
    posterior = []
    for value in y:
        prior = pi @ P
        logweight = np.log(prior) + norm.logpdf(value, loc=mu, scale=np.sqrt(var))
        pi = np.exp(logweight - logsumexp(logweight))
        posterior.append(pi.copy())
    result = np.asarray(posterior)
    assert np.allclose(result.sum(axis=1), 1, atol=1e-9)
    return result, P, mu, var


def main():
    attempts = []
    parameters = []
    paths = []
    common = pd.read_csv(DATA / "common_market_returns.csv", parse_dates=["date"])
    for oil in ("brent", "wti"):
        d = pd.read_csv(DATA / f"{oil}_price_return_audit.csv", parse_dates=["date"])
        d = d.loc[d.valid].sort_values("date")
        y = d.return_pct.to_numpy(float)
        for period, end in (("validation", "2015-12-31"), ("later", "2019-12-31")):
            fit = d.date.le(end)
            if oil == "brent":
                params = params_from_stage05(
                    "validation" if period == "validation" else "test"
                )
                names = (
                    "p[0->0]",
                    "p[1->0]",
                    "const[0]",
                    "const[1]",
                    "sigma2[0]",
                    "sigma2[1]",
                )
                fit_source = "saved Stage05 M1 parameters"
            else:
                params, names = fit_wti(y[fit.to_numpy()], period, attempts)
                fit_source = "Stage12 WTI M1 multistart fit"
            states, P, mu, var = filtered_path(y, params, names)
            for name, value in zip(names, params):
                parameters.append(
                    dict(
                        oil=oil,
                        period=period,
                        fit_end=end,
                        parameter=name,
                        estimate=value,
                        source=fit_source,
                    )
                )
            part = pd.DataFrame(
                {
                    "oil": oil,
                    "parameter_period": period,
                    "date": d.date,
                    "filtered_low": states[:, 0],
                    "filtered_high": states[:, 1],
                    "fit_end": end,
                    "source_return_pct": y,
                }
            )
            paths.append(part)
            # Compare hand recursion with statsmodels on the exact original fitting sample.
            if oil == "brent" and period == "validation":
                original = pd.read_csv(
                    ROOT / "data/processed/01_brent_complete_case.csv"
                )
                original = original.loc[original.date.le(end)]
                train_y = original.brent_return_pct.to_numpy(float)
                check_model = MarkovRegression(
                    train_y,
                    k_regimes=2,
                    trend="c",
                    switching_trend=True,
                    switching_variance=True,
                )
                lib = check_model.filter(params)
                hand, _, _, _ = filtered_path(train_y, params, names)
                lib_filter = np.asarray(lib.filtered_marginal_probabilities)[
                    :, np.argsort([params[4], params[5]])
                ]
                assert np.allclose(hand, lib_filter, atol=2e-6)
            print(
                oil,
                period,
                "filter-source n through fit date",
                int(fit.sum()),
                "sd",
                np.sqrt(var),
                "P",
                P.tolist(),
                flush=True,
            )
    paths = pd.concat(paths, ignore_index=True)
    paths.to_csv(
        DATA / "filtered_regime_probabilities.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(parameters).to_csv(OUT / "regime_parameters.csv", index=False)
    pd.DataFrame(attempts).to_csv(OUT / "regime_fit_attempts.csv", index=False)
    ledger = []
    for oil in ("brent", "wti"):
        for split in ("train", "validation", "later"):
            c = common.loc[common.split.eq(split), ["date"]].sort_values("date")
            p = paths.loc[
                paths.oil.eq(oil)
                & paths.parameter_period.eq(
                    "later" if split == "later" else "validation"
                )
            ]
            p = p.sort_values("date").rename(columns={"date": "source_date"})
            aligned = pd.merge_asof(
                c,
                p,
                left_on="date",
                right_on="source_date",
                direction="backward",
                allow_exact_matches=False,
            )
            assert aligned.source_date.lt(aligned.date).all()
            aligned["split"] = split
            ledger.append(aligned)
    pd.concat(ledger, ignore_index=True).to_csv(
        OUT / "regime_predictor_ledger.csv", index=False, float_format="%.12g"
    )
    (OUT / "regime_metadata.json").write_text(
        json.dumps(
            dict(
                observation="two-state Gaussian, switching mean and variance, constant origin-row transitions",
                forecasting_state="previous oil return's filtered posterior only; no smoothed probabilities",
                validation_fit_end="2015-12-31",
                later_fit_end="2019-12-31",
                brent_source="saved Stage05 M1 fit",
                wti_source="new same-specification multistart fits",
                brent_parameter_fit_counts={"validation": 3699, "later": 4698},
                brent_filter_source_counts={"validation": 3750, "later": 4770},
                wti_parameter_fit_counts={"validation": 3640, "later": 4641},
                fit_path_consistency="each later forecast refit uses the through-2019 filtered probability path for all historical feature rows",
                train_feature_caveat="training probabilities use full training-fit M1 parameters; held-out validation/test do not estimate on their outcomes",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
