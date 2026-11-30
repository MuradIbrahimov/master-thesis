"""Saved-parameter numerical conditioning and bounded scenario uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import expit
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage11a_ovx"
SPECS = {
    "M4_new": ("vix",),
    "M5_new": ("vix", "gpr"),
    "M6_new": ("vix", "ovx"),
    "M7_new": ("vix", "ovx", "gpr"),
}


def run():
    numeric = []
    intervals = []
    for oil in ("brent", "wti"):
        sample = pd.read_csv(OUT / f"11a_{oil}_matched_sample.csv")
        fitrows = pd.read_csv(OUT / f"11a_{oil}_model_fit.csv")
        params = pd.read_csv(OUT / f"11a_{oil}_parameters.csv")
        scales = pd.read_csv(OUT / f"11a_{oil}_scaling.csv")
        for case in (f"{oil}_validation", f"{oil}_later"):
            est = sample.loc[
                sample.split.eq("train")
                if case.endswith("validation")
                else sample.split.ne("test")
            ].reset_index(drop=True)
            scaling = scales.loc[scales.case.eq(case)].set_index("predictor")
            for name, spec in SPECS.items():
                X = np.column_stack(
                    [np.ones(len(est))]
                    + [
                        (est[f"{k}_lag"] - scaling.loc[k, "mean"])
                        / scaling.loc[k, "sd"]
                        for k in spec
                    ]
                )
                mod = MarkovRegression(
                    est.return_pct.to_numpy(float),
                    k_regimes=2,
                    trend="c",
                    switching_trend=True,
                    switching_variance=True,
                    exog_tvtp=X,
                )
                pmap = (
                    params.loc[params.case.eq(case) & params.model.eq(name)]
                    .set_index("parameter")
                    .estimate
                )
                p = np.array([pmap.loc[k] for k in mod.param_names])
                result = mod.filter(p)
                cov = np.asarray(result.cov_params(), float)
                eig = (
                    np.linalg.eigvalsh(cov)
                    if np.isfinite(cov).all()
                    else np.full(len(p), np.nan)
                )
                positive = np.isfinite(eig).all() and eig.min() > 0
                cond = float(eig.max() / eig.min()) if positive else np.nan
                transition = np.asarray(result.regime_transition)
                order = np.argsort([pmap.loc[f"sigma2[{j}]"] for j in (0, 1)])
                filtered = np.asarray(result.filtered_marginal_probabilities)[:, order]
                fit_row = fitrows.loc[
                    fitrows.case.eq(case) & fitrows.model.eq(name)
                ].iloc[0]
                assert abs(result.llf - fit_row.llf) < 0.002
                numeric.append(
                    dict(
                        oil=oil,
                        case=case,
                        model=name,
                        n=len(est),
                        covariance_finite=bool(np.isfinite(cov).all()),
                        covariance_min_eigen=float(np.nanmin(eig)),
                        covariance_condition_number=cond,
                        missing_standard_errors=int(np.isnan(result.bse).sum()),
                        min_transition=float(transition.min()),
                        near_boundary_fraction=float((transition < 1e-4).mean()),
                        min_state_occupancy=float(filtered.mean(axis=0).min()),
                        ll_discrepancy=float(result.llf - fit_row.llf),
                    )
                )
                if not case.endswith("validation"):
                    continue
                levels = {
                    k: np.quantile(est[f"{k}_lag"], [0.1, 0.5, 0.9]) for k in spec
                }
                raworder = np.argsort([pmap.loc[f"sigma2[{j}]"] for j in (0, 1)])
                kcols = X.shape[1]
                transition_indices = [
                    mod.param_names.index(f"p[{i}->0].tvtp{j}")
                    for j in range(kcols)
                    for i in (0, 1)
                ]
                trans_mu = p[transition_indices]
                trans_cov = cov[np.ix_(transition_indices, transition_indices)]
                teig = (
                    np.linalg.eigvalsh(trans_cov)
                    if np.isfinite(trans_cov).all()
                    else np.full(len(trans_mu), np.nan)
                )
                draw_ok = np.isfinite(teig).all() and teig.min() > -1e-9
                draws = (
                    np.random.default_rng(
                        np.random.SeedSequence(
                            [
                                1112030,
                                0 if oil == "brent" else 1,
                                list(SPECS).index(name),
                            ]
                        )
                    ).multivariate_normal(
                        trans_mu, trans_cov, size=10000, check_valid="raise"
                    )
                    if draw_ok
                    else None
                )
                for focal in spec:
                    Xlo = np.array(
                        [1.0]
                        + [
                            (
                                levels[key][0 if key == focal else 1]
                                - scaling.loc[key, "mean"]
                            )
                            / scaling.loc[key, "sd"]
                            for key in spec
                        ]
                    )
                    Xhi = np.array(
                        [1.0]
                        + [
                            (
                                levels[key][2 if key == focal else 1]
                                - scaling.loc[key, "mean"]
                            )
                            / scaling.loc[key, "sd"]
                            for key in spec
                        ]
                    )
                    for label, origin, dest in (
                        ("low_to_high", int(raworder[0]), int(raworder[1])),
                        ("high_to_high", int(raworder[1]), int(raworder[1])),
                    ):
                        if draws is None:
                            intervals.append(
                                dict(
                                    oil=oil,
                                    case=case,
                                    model=name,
                                    predictor=focal,
                                    transition=label,
                                    bounded_ci95_low_pp=np.nan,
                                    bounded_ci95_high_pp=np.nan,
                                    draws=0,
                                    status="unavailable covariance",
                                )
                            )
                            continue
                        ix = [
                            transition_indices.index(
                                mod.param_names.index(f"p[{origin}->0].tvtp{j}")
                            )
                            for j in range(kcols)
                        ]
                        low = expit(draws[:, ix] @ Xlo)
                        high = expit(draws[:, ix] @ Xhi)
                        if dest == 1:
                            low = 1 - low
                            high = 1 - high
                        contrasts = 100 * (high - low)
                        lo, hi = np.quantile(contrasts, [0.025, 0.975])
                        intervals.append(
                            dict(
                                oil=oil,
                                case=case,
                                model=name,
                                predictor=focal,
                                transition=label,
                                bounded_ci95_low_pp=lo,
                                bounded_ci95_high_pp=hi,
                                draws=len(draws),
                                status="asymptotic covariance draws; conditional; boundary caution",
                            )
                        )
    pd.DataFrame(numeric).to_csv(
        OUT / "11a_covariance_diagnostics.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(intervals).to_csv(
        OUT / "11a_bounded_scenario_intervals.csv", index=False, float_format="%.12g"
    )
    print("Numerical diagnostics and bounded intervals saved")


if __name__ == "__main__":
    run()
