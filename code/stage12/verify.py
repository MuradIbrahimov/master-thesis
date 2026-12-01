"""Independent arithmetic and information-timing checks; preserve failed checks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
MARKETS = ("brent", "wti", "gas", "xle")
checks = []


def check(name, passed, detail=""):
    checks.append(
        dict(check=name, status="PASS" if bool(passed) else "FAIL", detail=str(detail))
    )


def independent_fevd(block, horizon=10):
    arr = np.asarray(block, float)
    z = (arr - arr.mean(0)) / arr.std(0, ddof=0)
    lag = np.c_[np.ones(len(z) - 1), z[:-1]]
    coef = np.linalg.solve(lag.T @ lag, lag.T @ z[1:])
    a = coef[1:].T
    err = z[1:] - lag @ coef
    covariance = err.T @ err / (len(z) - 1 - lag.shape[1])
    cumulative = np.zeros((4, 4))
    diag = np.zeros(4)
    power = np.eye(4)
    for _ in range(horizon):
        v = power @ covariance
        cumulative += v * v / np.diag(covariance)[None, :]
        diag += np.diag(power @ covariance @ power.T)
        power = power @ a
    raw = cumulative / diag[:, None]
    return raw / raw.sum(axis=1)[:, None], max(abs(np.linalg.eigvals(a)))


def main():
    common = pd.read_csv(DATA / "common_market_returns.csv", parse_dates=["date"])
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
    rolling = pd.read_csv(
        OUT / "rolling_connectedness.csv",
        parse_dates=["date", "window_start", "window_end"],
    )
    p = pd.read_csv(
        OUT / "model_predictions.csv",
        parse_dates=[
            "forecast_date",
            "target_first_date",
            "target_last_date",
            "fit_max_label_date",
            "connectedness_source_date",
            "brent_regime_source_date",
            "vix_source_date",
            "ovx_source_date",
        ],
    )
    fits = pd.read_csv(
        OUT / "model_fit_log.csv",
        parse_dates=["fit_max_label_date", "first_forecast_date"],
    )
    check(
        "common dates unique and increasing",
        common.date.is_unique and common.date.is_monotonic_increasing,
        len(common),
    )
    for market, key in (("brent", "DCOILBRENTEU"), ("wti", "DCOILWTICO")):
        raw = pd.read_csv(
            ROOT / f"data/raw/{key}.csv", parse_dates=["observation_date"]
        )
        audit = pd.read_csv(
            DATA / f"{market}_price_return_audit.csv", parse_dates=["date"]
        )
        sample = audit.loc[
            audit.date.isin(
                pd.to_datetime(["2000-01-10", "2020-04-20", "2020-04-22", "2026-10-26"])
            )
        ]
        match = sample.merge(
            raw[["observation_date", key]],
            left_on="date",
            right_on="observation_date",
            validate="one_to_one",
        )
        check(
            f"{market} original raw price match",
            len(match) == len(sample)
            and np.allclose(match.price, match[key], equal_nan=True),
        )
    gas_raw = pd.read_excel(DATA / "RNGWHHDd.xls", sheet_name="Data 1", header=2)
    gas_raw.columns = ["date", "price"]
    gas_raw.date = pd.to_datetime(gas_raw.date)
    gas_saved = pd.read_csv(DATA / "henry_hub_eia_prices.csv", parse_dates=["date"])
    gas_match = gas_saved.merge(gas_raw, on="date", validate="one_to_one")
    check(
        "Henry Hub original EIA workbook price match",
        len(gas_match) == len(gas_saved)
        and np.allclose(
            gas_match.henry_hub_usd_per_mmbtu, gas_match.price, equal_nan=True
        ),
    )
    xle_raw = json.loads((DATA / "XLE_yahoo_chart.json").read_text(encoding="utf-8"))[
        "chart"
    ]["result"][0]
    xle_dates = (
        pd.to_datetime(xle_raw["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .tz_localize(None)
        .normalize()
    )
    xle_saved = pd.read_csv(DATA / "xle_adjusted_prices.csv", parse_dates=["date"])
    xle_map = pd.Series(
        xle_raw["indicators"]["adjclose"][0]["adjclose"], index=xle_dates
    )
    xle_calc = xle_map.loc[xle_saved.date].to_numpy(float)
    check(
        "XLE original adjusted-price JSON match",
        np.allclose(
            xle_calc,
            xle_saved.xle_adjclose_usd_total_return_basis,
            rtol=1e-10,
            atol=1e-8,
        ),
    )
    check(
        "four-market intersection and no return imputation",
        all(common[f"{m}_return_pct"].notna().all() for m in MARKETS)
        and all(
            common.date.isin(
                pd.read_csv(
                    DATA / f"{m}_price_return_audit.csv", parse_dates=["date"]
                ).date
            ).all()
            for m in MARKETS
        ),
    )
    for market in MARKETS:
        audit = pd.read_csv(
            DATA / f"{market}_price_return_audit.csv",
            parse_dates=["date", "previous_date"],
        )
        valid = audit.loc[audit.valid]
        rawcalc = 100 * np.log(
            valid.price.to_numpy(float) / valid.previous_price.to_numpy(float)
        )
        check(
            f"{market} positive-pair return reconstruction",
            (valid.price.gt(0) & valid.previous_price.gt(0)).all()
            and np.max(np.abs(rawcalc - valid.return_pct.to_numpy(float))) < 1e-8,
            len(valid),
        )
        match = common[["date", f"{market}_return_pct"]].merge(
            valid[["date", "return_pct"]], on="date", validate="one_to_one"
        )
        check(
            f"{market} common-date return equality",
            len(match) == len(common)
            and np.max(abs(match[f"{market}_return_pct"] - match.return_pct)) < 1e-8,
        )
    wti = pd.read_csv(DATA / "wti_price_return_audit.csv", parse_dates=["date"])
    example = wti.set_index("date").loc[
        pd.to_datetime(["2020-04-20", "2020-04-21", "2020-04-22"])
    ]
    check(
        "WTI negative-price treatment",
        list(example.valid.astype(bool)) == [False, False, True],
    )
    check(
        "rolling VAR window endpoints",
        len(rolling) == len(common) - 251
        and (
            rolling.window_n.eq(252)
            & rolling.horizon.eq(10)
            & rolling.spectral_radius.lt(1)
        ).all()
        and rolling.window_start.iloc[0] == common.date.iloc[0]
        and rolling.window_end.iloc[0] == common.date.iloc[251],
    )
    check(
        "FEVD normalized and directional identities",
        rolling.max_row_sum_error.max() < 1e-9
        and np.max(abs(rolling[[f"{m}_net" for m in MARKETS]].sum(axis=1))) < 1e-8
        and np.max(
            abs(rolling[[f"{m}_received" for m in MARKETS]].sum(axis=1) - rolling.tci)
        )
        < 1e-8,
    )
    values = np.abs(common[[f"{m}_return_pct" for m in MARKETS]].to_numpy(float))
    for index in (251, 1251, len(common) - 1):
        theta, rho = independent_fevd(values[index - 251 : index + 1])
        row = rolling.loc[rolling.date.eq(common.date.iloc[index])]
        check(
            f"independent FEVD TCI date {index}",
            len(row) == 1
            and abs(100 * (theta.sum() - np.trace(theta)) / 4 - row.tci.iloc[0]) < 1e-8
            and rho < 1,
        )
        perm = [2, 0, 3, 1]
        alt, _ = independent_fevd(values[index - 251 : index + 1][:, perm])
        inverse = np.argsort(perm)
        check(
            f"FEVD reorder date {index}",
            np.max(abs(theta - alt[np.ix_(inverse, inverse)])) < 1e-9,
        )
    check(
        "lagged predictor dates and future targets",
        panel.loc[panel.eligible, "connectedness_source_date"]
        .le(panel.loc[panel.eligible, "forecast_date"] - pd.Timedelta(days=7))
        .all()
        and panel.loc[panel.eligible, "brent_regime_source_date"]
        .lt(panel.loc[panel.eligible, "forecast_date"])
        .all()
        and panel.loc[panel.eligible, "wti_regime_source_date"]
        .lt(panel.loc[panel.eligible, "forecast_date"])
        .all()
        and panel.loc[panel.eligible, "vix_source_date"]
        .le(panel.loc[panel.eligible, "forecast_date"] - pd.Timedelta(days=2))
        .all()
        and panel.loc[panel.eligible, "ovx_source_date"]
        .le(panel.loc[panel.eligible, "forecast_date"] - pd.Timedelta(days=2))
        .all()
        and panel.loc[panel.eligible, "target_first_date"]
        .gt(panel.loc[panel.eligible, "forecast_date"])
        .all(),
    )
    regimes = pd.read_csv(DATA / "filtered_regime_probabilities.csv")
    params = pd.read_csv(OUT / "regime_parameters.csv")
    for oil in ("brent", "wti"):
        for period in ("validation", "later"):
            par = (
                params.loc[params.oil.eq(oil) & params.period.eq(period)]
                .set_index("parameter")
                .estimate
            )
            order = np.argsort([par["sigma2[0]"], par["sigma2[1]"]])
            transition = np.array(
                [
                    [par["p[0->0]"], 1 - par["p[0->0]"]],
                    [par["p[1->0]"], 1 - par["p[1->0]"]],
                ]
            )[np.ix_(order, order)]
            means = np.array([par[f"const[{j}]"] for j in order])
            sds = np.sqrt([par[f"sigma2[{j}]"] for j in order])
            previous = np.array([transition[1, 0], transition[0, 1]]) / (
                transition[1, 0] + transition[0, 1]
            )
            q = regimes.loc[
                regimes.oil.eq(oil) & regimes.parameter_period.eq(period)
            ].head(100)
            maxstateerr = 0.0
            for value, expected in zip(q.source_return_pct, q.filtered_high):
                predictive = previous @ transition
                density = norm.pdf(value, loc=means, scale=sds)
                posterior = predictive * density
                posterior = posterior / posterior.sum()
                maxstateerr = max(maxstateerr, abs(posterior[1] - expected))
                previous = posterior
            check(
                f"independent filtered-state recursion {oil} {period}",
                maxstateerr < 1e-8,
                maxstateerr,
            )
    allsq = (
        common.gas_return_pct.to_numpy(float) ** 2
        + common.xle_return_pct.to_numpy(float) ** 2
    ) / 2
    target = panel.set_index("forecast_date")
    positions = np.searchsorted(common.date.to_numpy(), target.index.to_numpy())
    reconstructed = np.array([allsq[i + 1 : i + 6].mean() for i in positions])
    check(
        "future five matched-observation target",
        np.max(
            abs(reconstructed - target.future_mean_squared_return_pct2.to_numpy(float))
        )
        < 1e-8,
    )
    all_targets = pd.read_csv(
        DATA / "stress_targets.csv", parse_dates=["target_last_date"]
    )
    basis = all_targets.loc[
        all_targets.target_last_date.le("2011-12-31"), "future_mean_squared_return_pct2"
    ]
    check(
        "training-only stress threshold",
        abs(basis.quantile(0.9) - panel.threshold_pct2.iloc[0]) < 1e-8
        and (
            panel.stress_5obs.to_numpy(int)
            == (panel.future_mean_squared_return_pct2 > panel.threshold_pct2).to_numpy(
                int
            )
        ).all(),
    )
    check(
        "all models same forecast dates",
        p.groupby(["split", "forecast_date"]).model.nunique().eq(5).all()
        and p.groupby("model").size().nunique() == 1,
    )
    check(
        "embargo and fixed-source timestamps",
        p.fit_max_label_date.lt(p.forecast_date).all()
        and p.target_first_date.gt(p.forecast_date).all()
        and p.connectedness_source_date.le(
            p.forecast_date - pd.Timedelta(days=7)
        ).all(),
    )
    check(
        "strict finite probabilities",
        p.probability.between(0, 1, inclusive="neither").all()
        and np.isfinite(p.probability).all(),
    )
    panel_index = panel.set_index("forecast_date")
    maxerr = 0.0
    for fitrow in fits.itertuples():
        block = p.loc[
            p.split.eq(fitrow.split)
            & p.quarter.eq(fitrow.quarter)
            & p.model.eq(fitrow.model)
        ]
        columns = json.loads(fitrow.columns)
        xframe = panel_index.loc[block.forecast_date].copy()
        if fitrow.split == "later":
            xframe["brent_prior_high_prob"] = xframe.brent_prior_high_prob_laterfit
            check(
                f"later fit coherent 2019 state path {fitrow.quarter} {fitrow.model}",
                xframe.brent_laterfit_source_date.lt(xframe.index.to_series()).all(),
            )
        x = xframe[columns].to_numpy(float)
        mu = np.array(json.loads(fitrow.mean))
        sd = np.array(json.loads(fitrow.sd))
        beta = np.array(json.loads(fitrow.beta))
        calc = expit(beta[0] + ((x - mu) / sd) @ beta[1:])
        maxerr = max(
            maxerr, float(np.max(abs(calc - block.probability.to_numpy(float))))
        )
        if fitrow.split == "validation":
            check(
                f"validation fit train-only {fitrow.quarter} {fitrow.model}",
                fitrow.fit_max_label_date <= pd.Timestamp("2015-12-31"),
            )
    check("forecast probabilities reproduced from saved fits", maxerr < 1e-8, maxerr)
    perf = pd.read_csv(OUT / "model_performance.csv")
    for row in perf.itertuples():
        q = p.loc[p.split.eq(row.split) & p.model.eq(row.model)]
        yy = q.stress_5obs.to_numpy(float)
        prob = q.probability.to_numpy(float)
        b = np.mean((prob - yy) ** 2)
        ll = np.mean(-(yy * np.log(prob) + (1 - yy) * np.log1p(-prob)))
        check(
            f"score {row.split} {row.model}",
            len(q) == row.n
            and abs(b - row.brier) < 1e-9
            and abs(ll - row.log_loss) < 1e-9,
        )
    pairs = pd.read_csv(OUT / "paired_comparisons.csv")
    for row in pairs.itertuples():
        q = p.loc[p.split.eq(row.split)].pivot(
            index="forecast_date", columns="model", values="probability"
        )
        y = (
            p.loc[p.split.eq(row.split) & p.model.eq(row.left)]
            .set_index("forecast_date")
            .loc[q.index, "stress_5obs"]
            .to_numpy(float)
        )
        a = q[row.left].to_numpy(float)
        b = q[row.right].to_numpy(float)
        if row.metric == "brier":
            d = (a - y) ** 2 - (b - y) ** 2
        else:
            d = -(y * np.log(a) + (1 - y) * np.log1p(-a)) + (
                y * np.log(b) + (1 - y) * np.log1p(-b)
            )
        check(
            f"paired mean {row.split} {row.left}-{row.right} {row.metric} block{row.block_length}",
            abs(d.mean() - row.mean_left_minus_right) < 1e-9,
        )
    # Recreate one interval from fresh draws using the recorded seed construction.
    row = pairs.loc[
        pairs.split.eq("validation")
        & pairs.left.eq("C1")
        & pairs.metric.eq("brier")
        & pairs.block_length.eq(10)
    ].iloc[0]
    q = p.loc[p.split.eq("validation")].pivot(
        index="forecast_date", columns="model", values="probability"
    )
    y = (
        p.loc[p.split.eq("validation") & p.model.eq("C1")]
        .set_index("forecast_date")
        .loc[q.index, "stress_5obs"]
        .to_numpy(float)
    )
    d = (q.C1.to_numpy() - y) ** 2 - (q.B1.to_numpy() - y) ** 2
    n = len(d)
    block = int(row.block_length)
    rng = np.random.default_rng(np.random.SeedSequence([int(row.seed), 0, 0, 0, block]))
    starts = rng.integers(0, n, size=(int(row.reps), math.ceil(n / block)))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(int(row.reps), -1)[
        :, :n
    ]
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    mean = d.mean()
    centered = (d - mean)[idx].mean(axis=1)
    pval = min(
        1.0,
        (1 + 2 * min(np.sum(centered >= mean), np.sum(centered <= mean)))
        / (int(row.reps) + 1),
    )
    check(
        "independent paired block-bootstrap interval and p",
        abs(2 * mean - hi - row.basic_ci95_low) < 1e-9
        and abs(2 * mean - lo - row.basic_ci95_high) < 1e-9
        and abs(pval - row.equal_tail_p) < 1e-9,
    )
    result = pd.DataFrame(checks)
    result.to_csv(OUT / "verification_results.csv", index=False)
    print(result.status.value_counts().to_dict(), flush=True)
    if result.status.eq("FAIL").any():
        raise AssertionError(
            result.loc[result.status.eq("FAIL")].to_string(index=False)
        )


if __name__ == "__main__":
    main()
