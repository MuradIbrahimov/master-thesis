"""Chronological, embargoed ridge-logistic cross-market stress forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
BASE = tuple(
    f"{m}_{s}"
    for m in ("brent", "wti", "gas", "xle")
    for s in ("last_abs", "abs5", "sd20")
)
SPECS = {
    "B0": BASE,
    "B1": BASE + ("vix_lag", "ovx_lag"),
    "C1": BASE + ("vix_lag", "ovx_lag", "tci", "brent_to_gas", "oil_to_xle"),
    "C2": BASE + ("vix_lag", "ovx_lag", "brent_prior_high_prob"),
    "C3": BASE
    + (
        "vix_lag",
        "ovx_lag",
        "tci",
        "brent_to_gas",
        "oil_to_xle",
        "brent_prior_high_prob",
    ),
}
CS = (0.03, 0.3, 3.0)


def fit(frame, columns, C):
    x = frame[list(columns)].to_numpy(float)
    y = frame.stress_5obs.to_numpy(float)
    if not np.isfinite(x).all() or y.min() == y.max():
        raise ValueError("invalid fit matrix or one-class labels")
    mu = x.mean(0)
    sd = x.std(0, ddof=0)
    sd = np.where(sd > 1e-10, sd, 1.0)
    z = (x - mu) / sd
    initial = np.r_[logit(np.clip(y.mean(), 1e-6, 1 - 1e-6)), np.zeros(x.shape[1])]

    def objective(b):
        eta = b[0] + z @ b[1:]
        p = expit(eta)
        return (
            float(
                np.logaddexp(0, eta).sum() - y @ eta + np.square(b[1:]).sum() / (2 * C)
            ),
            np.r_[np.sum(p - y), z.T @ (p - y) + b[1:] / C],
        )

    result = minimize(
        objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 400}
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return dict(
        beta=result.x, mu=mu, sd=sd, objective=float(result.fun), iterations=result.nit
    )


def predict(model, frame, columns):
    x = frame[list(columns)].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("invalid forecast matrix")
    p = expit(model["beta"][0] + ((x - model["mu"]) / model["sd"]) @ model["beta"][1:])
    assert np.isfinite(p).all() and np.all((p > 0) & (p < 1))
    return p


def choose_c(train):
    rows = []
    for C in CS:
        for year in (2013, 2015):
            block = train.loc[train.forecast_date.dt.year.eq(year)]
            hist = train.loc[train.target_last_date.lt(block.forecast_date.min())]
            assert len(hist) > 300 and len(block) > 100
            model = fit(hist, SPECS["B1"], C)
            prob = predict(model, block, SPECS["B1"])
            rows.append(
                dict(
                    C=C,
                    year=year,
                    fit_n=len(hist),
                    n=len(block),
                    events=int(block.stress_5obs.sum()),
                    brier=float(
                        np.square(prob - block.stress_5obs.to_numpy(float)).mean()
                    ),
                    max_label_date=hist.target_last_date.max(),
                    first_forecast_date=block.forecast_date.min(),
                )
            )
    cv = pd.DataFrame(rows)
    totals = cv.groupby("C").apply(
        lambda f: float(np.average(f.brier, weights=f.n)), include_groups=False
    )
    chosen = float(totals.idxmin())
    cv["weighted_mean_brier"] = cv.C.map(totals)
    cv["selected"] = cv.C.eq(chosen)
    return chosen, cv


def forecast(panel, specs=SPECS, case="primary", train_start="2000-01-01", save=False):
    panel = panel.loc[panel.eligible & panel.forecast_date.ge(train_start)].copy()
    panel = panel.sort_values("forecast_date").reset_index(drop=True)
    assert panel.forecast_date.is_unique
    later_panel = panel.copy()
    later_panel["brent_prior_high_prob"] = later_panel.brent_prior_high_prob_laterfit
    later_panel["brent_regime_source_date"] = later_panel.brent_laterfit_source_date
    assert later_panel.brent_regime_source_date.lt(later_panel.forecast_date).all()
    C, cv = choose_c(panel.loc[panel.split.eq("train")])
    output = []
    fits = []
    evals = panel.loc[panel.split.isin(("validation", "later"))].copy()
    evals["quarter"] = evals.forecast_date.dt.to_period("Q").astype(str)
    for (split, quarter), block in evals.groupby(["split", "quarter"], sort=True):
        first = block.forecast_date.min()
        allowed = (
            ("train",) if split == "validation" else ("train", "validation", "later")
        )
        fit_panel = panel if split == "validation" else later_panel
        hist = fit_panel.loc[
            fit_panel.split.isin(allowed) & fit_panel.target_last_date.lt(first)
        ]
        assert len(hist) > 500 and hist.stress_5obs.nunique() == 2
        assert hist.target_last_date.max() < first and hist.forecast_date.max() < first
        for name, cols in specs.items():
            fitted = fit(hist, cols, C)
            probs = predict(fitted, block, cols)
            for row, p in zip(block.itertuples(), probs):
                output.append(
                    dict(
                        case=case,
                        split=split,
                        model=name,
                        forecast_date=row.forecast_date,
                        target_first_date=row.target_first_date,
                        target_last_date=row.target_last_date,
                        stress_5obs=row.stress_5obs,
                        probability=float(p),
                        future_mean_squared_return_pct2=row.future_mean_squared_return_pct2,
                        fit_n=len(hist),
                        fit_events=int(hist.stress_5obs.sum()),
                        fit_max_label_date=hist.target_last_date.max(),
                        quarter=quarter,
                        connectedness_source_date=row.connectedness_source_date,
                        brent_regime_source_date=row.brent_regime_source_date,
                        vix_source_date=row.vix_source_date,
                        ovx_source_date=row.ovx_source_date,
                    )
                )
            fits.append(
                dict(
                    case=case,
                    split=split,
                    quarter=quarter,
                    model=name,
                    C=C,
                    fit_n=len(hist),
                    fit_events=int(hist.stress_5obs.sum()),
                    fit_max_label_date=hist.target_last_date.max(),
                    first_forecast_date=first,
                    columns=json.dumps(cols),
                    mean=json.dumps(fitted["mu"].tolist()),
                    sd=json.dumps(fitted["sd"].tolist()),
                    beta=json.dumps(fitted["beta"].tolist()),
                    objective=fitted["objective"],
                    iterations=fitted["iterations"],
                    converged=True,
                )
            )
    pred = pd.DataFrame(output)
    fitlog = pd.DataFrame(fits)
    assert pred.groupby(["split", "forecast_date"]).model.nunique().eq(len(specs)).all()
    assert pred.fit_max_label_date.lt(pred.forecast_date).all()
    assert pred.target_first_date.gt(pred.forecast_date).all()
    if save:
        pred.to_csv(OUT / "model_predictions.csv", index=False, float_format="%.12g")
        fitlog.to_csv(OUT / "model_fit_log.csv", index=False)
        cv.to_csv(OUT / "hyperparameter_selection.csv", index=False)
        (OUT / "forecast_metadata.json").write_text(
            json.dumps(
                dict(
                    C_grid=CS,
                    selected_C=C,
                    specifications={k: list(v) for k, v in specs.items()},
                    target="next five matched observations average gas/XLE squared percentage returns over training threshold",
                    update="quarterly expanding; only target windows ended before first quarter forecast date",
                    validation_fits="training labels only",
                    later_fits="training, validation, and matured later labels; no future labels",
                    regime_feature_refit="validation uses through-2015 M1 filtered path throughout; later uses through-2019 M1 filtered path throughout historical fit and evaluation rows",
                    predictor_scaling="each fit uses only its historical labels",
                    training_start=train_start,
                    counts={
                        k[0]: int(v)
                        for k, v in pred.groupby(["split", "model"]).size().items()
                        if k[1] == "B0"
                    },
                ),
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    return pred, fitlog, cv


def main():
    panel = pd.read_csv(
        DATA / "forecast_panel.csv",
        parse_dates=[
            "forecast_date",
            "target_first_date",
            "target_last_date",
            "connectedness_source_date",
            "brent_regime_source_date",
            "wti_regime_source_date",
            "brent_laterfit_source_date",
            "wti_laterfit_source_date",
            "vix_source_date",
            "ovx_source_date",
        ],
    )
    pred, _, cv = forecast(panel, save=True)
    print(
        "selected C",
        cv.loc[cv.selected, "C"].iloc[0],
        "forecast counts",
        pred.groupby(["split", "model"]).size().to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    main()
