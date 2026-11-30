"""Independent Stage 11A checks from saved inputs, parameters and forecast paths.

No Stage 11A analysis or bootstrap functions are imported. Reports explicit
PASS/FAIL/UNRESOLVED; publication timing for revised GPR stays unresolved.
"""

from __future__ import annotations

import hashlib
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from scipy.stats import beta, norm, t as student_t
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from arch import arch_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage11a_ovx"
SPECS = {
    "M4_new": ("vix",),
    "M5_new": ("vix", "gpr"),
    "M6_new": ("vix", "ovx"),
    "M7_new": ("vix", "ovx", "gpr"),
}
checks = []


def check(name, status, evidence):
    checks.append(dict(check=name, status=status, evidence=evidence))


def markdown_table(frame):
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in row)
            + " |"
        )
    return "\n".join(lines)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def get_fit(oil, case, name, est, scales, params):
    spec = SPECS[name]
    X = np.column_stack(
        [np.ones(len(est))]
        + [
            (est[f"{k}_lag"].to_numpy(float) - scales.loc[k, "mean"])
            / scales.loc[k, "sd"]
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
    filt = mod.filter(p, cov_type="none")
    order = np.argsort([pmap.loc[f"sigma2[{j}]"] for j in (0, 1)])
    means = np.array([pmap.loc[f"const[{j}]"] for j in order])
    vars_ = np.array([pmap.loc[f"sigma2[{j}]"] for j in order])
    return dict(
        params=p,
        names=list(mod.param_names),
        filter=filt,
        order=order,
        means=means,
        vars=vars_,
        last=np.asarray(filt.filtered_marginal_probabilities)[-1, order],
    )


def matrix(fit, row, scales, name):
    x = np.array(
        [1.0]
        + [
            (row[f"{k}_lag"] - scales.loc[k, "mean"]) / scales.loc[k, "sd"]
            for k in SPECS[name]
        ]
    )
    p = fit["params"]
    names = fit["names"]
    z = np.array(
        [
            sum(p[names.index(f"p[{i}->0].tvtp{j}")] * x[j] for j in range(len(x)))
            for i in (0, 1)
        ]
    )
    q0 = expit(z)
    raw = np.column_stack([q0, 1 - q0])
    order = fit["order"]
    return raw[np.ix_(order, order)]


def replay_first_bootstrap(oil, pair, saved):
    """Independent first-draw regeneration, including four MLE starts."""
    pairs = {
        "H6": ("M4_new", "M6_new"),
        "H7": ("M6_new", "M7_new"),
        "OVX_beyond_GPR": ("M5_new", "M7_new"),
    }
    r, f = pairs[pair]
    sample = pd.read_csv(OUT / f"11a_{oil}_matched_sample.csv")
    est = sample.loc[sample.split.eq("train")].reset_index(drop=True)
    params = pd.read_csv(OUT / f"11a_{oil}_parameters.csv")
    scales = pd.read_csv(OUT / f"11a_{oil}_scaling.csv")
    scales = scales.loc[scales.case.eq(f"{oil}_validation")].set_index("predictor")

    def prepare(name):
        X = np.column_stack(
            [np.ones(len(est))]
            + [
                (est[f"{k}_lag"] - scales.loc[k, "mean"]) / scales.loc[k, "sd"]
                for k in SPECS[name]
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
            params.loc[params.case.eq(f"{oil}_validation") & params.model.eq(name)]
            .set_index("parameter")
            .estimate
        )
        p = np.array([pmap.loc[key] for key in mod.param_names])
        return X, list(mod.param_names), p

    Xr, nr, pr = prepare(r)
    Xf, nf, pf = prepare(f)
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [1112027, 0 if oil == "brent" else 1, list(pairs).index(pair), 0]
        )
    )
    logits = np.column_stack(
        [
            sum(
                pr[nr.index(f"p[{origin}->0].tvtp{j}")] * Xr[:, j]
                for j in range(Xr.shape[1])
            )
            for origin in (0, 1)
        ]
    )
    probs = expit(logits)
    P = np.stack([probs, 1 - probs], axis=2)
    pi_high = P[0, 0, 1] / (P[0, 0, 1] + P[0, 1, 0])
    states = np.empty(len(est), int)
    states[0] = rng.choice(2, p=[1 - pi_high, pi_high])
    for i in range(1, len(est)):
        states[i] = rng.choice(2, p=P[i, states[i - 1]])
    means = np.array([pr[nr.index(f"const[{i}]")] for i in (0, 1)])
    sd = np.sqrt([pr[nr.index(f"sigma2[{i}]")] for i in (0, 1)])
    y = rng.normal(means[states], sd[states])
    jitter = pr.copy()
    ntrans = 2 * Xr.shape[1]
    jitter[:ntrans] += rng.normal(0, 0.08, ntrans)
    jitter[ntrans : ntrans + 2] += rng.normal(0, 0.15, 2)
    embed = np.array([dict(zip(nr, pr)).get(k, 0.0) for k in nf])

    def best(X, starts):
        mod = MarkovRegression(
            y,
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_variance=True,
            exog_tvtp=X,
        )
        vals = []
        for start in starts:
            result = mod.fit(
                start_params=start,
                transformed=True,
                em_iter=0,
                search_reps=0,
                maxiter=180,
                disp=False,
                cov_type="none",
            )
            if result.mle_retvals.get("converged", False):
                vals.append(result.llf)
        return max(vals)

    llr = best(Xr, [pr, jitter])
    llf = best(Xf, [embed, pf])
    return max(abs(llr - saved.ll_restricted), abs(llf - saved.ll_full))


def verify_oil(oil):
    d = pd.read_csv(
        OUT / f"11a_{oil}_matched_sample.csv",
        parse_dates=[
            "date",
            "previous_observed_date",
            "vix_source_date",
            "ovx_source_date",
            "gpr_source_date",
        ],
    )
    ledger = pd.read_csv(
        OUT / f"11a_{oil}_return_predictor_ledger.csv", parse_dates=["date"]
    )
    assert d.date.is_monotonic_increasing and d.date.is_unique
    assert d.date.equals(ledger.loc[ledger.matched, "date"].reset_index(drop=True))
    check(
        f"{oil}: matched sample",
        "PASS",
        f"{len(d)} dates are exactly ledger-matched; no duplicate date",
    )
    if oil == "wti":
        audit = pd.read_csv(
            ROOT / "data/processed/01_wti_price_return_audit.csv", parse_dates=["date"]
        )
        crisis = audit.loc[audit.date.between("2020-04-20", "2020-04-22")].set_index(
            "date"
        )
        assert pd.isna(crisis.loc[pd.Timestamp("2020-04-20"), "wti_return_pct"])
        assert pd.isna(crisis.loc[pd.Timestamp("2020-04-21"), "wti_return_pct"])
        assert np.isfinite(crisis.loc[pd.Timestamp("2020-04-22"), "wti_return_pct"])
        assert not d.date.isin(pd.to_datetime(["2020-04-20", "2020-04-21"])).any()
        assert d.date.eq(pd.Timestamp("2020-04-22")).any()
        check(
            "WTI nonpositive-price handling",
            "PASS",
            "20 and 21 April 2020 undefined; 22 April retained",
        )
    assert (d.previous_observed_date < d.date).all()
    assert (
        d.observation_gap_calendar_days == (d.date - d.previous_observed_date).dt.days
    ).all()
    assert (d.vix_source_date <= d.date - pd.Timedelta(days=2)).all()
    assert (d.ovx_source_date <= d.date - pd.Timedelta(days=2)).all()
    assert (d.vix_age_calendar_days <= 7).all() and (d.ovx_age_calendar_days <= 7).all()
    assert (d.gpr_source_date == d.date - pd.Timedelta(days=7)).all()
    check(
        f"{oil}: observation and predictor dates",
        "PASS",
        "Previous oil price and market quotes precede target; market quotes at least two calendar days old; GPR source date t-7",
    )
    check(
        f"{oil}: historical GPR release proof",
        "UNRESOLVED",
        "Revised GPR date is not a verified publication timestamp or point-in-time vintage",
    )
    check(
        f"{oil}: intraday market publication proof",
        "UNRESOLVED",
        "Exact historical OVX/VIX dissemination timestamps and oil quote cutoff were not established; conservative two-calendar-day lag used",
    )
    rawv = (
        pd.read_csv(ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"])
        .set_index("observation_date")
        .VIXCLS
    )
    rawo = (
        pd.read_csv(OUT / "11a_ovx_fred_download.csv", parse_dates=["observation_date"])
        .set_index("observation_date")
        .OVXCLS
    )
    rawg = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    rawg = pd.Series(
        pd.to_numeric(rawg.GPRD, errors="coerce").to_numpy(),
        index=pd.to_datetime(rawg.DAY.astype(str), format="%Y%m%d"),
    )
    assert np.allclose(d.vix_lag, d.vix_source_date.map(rawv), atol=1e-10)
    assert np.allclose(d.ovx_lag, d.ovx_source_date.map(rawo), atol=1e-10)
    assert np.allclose(d.gpr_lag, d.gpr_source_date.map(rawg), atol=1e-5)
    check(
        f"{oil}: predictor source values",
        "PASS",
        "Every lagged VIX, OVX and GPR value matches its dated source row",
    )
    params = pd.read_csv(OUT / f"11a_{oil}_parameters.csv")
    fits = pd.read_csv(OUT / f"11a_{oil}_model_fit.csv")
    scale = pd.read_csv(OUT / f"11a_{oil}_scaling.csv")
    forecasts = pd.read_csv(
        OUT / f"11a_{oil}_forecasts.csv", parse_dates=["date", "information_through"]
    )
    perf = pd.read_csv(OUT / f"11a_{oil}_performance.csv")
    pair = pd.read_csv(OUT / f"11a_{oil}_paired_qlike.csv")
    scenarios = pd.read_csv(OUT / f"11a_{oil}_transition_scenarios.csv")
    assert (
        "smoothed"
        not in (ROOT / "code/stage11a_ovx/analysis.py")
        .read_text(encoding="utf-8")
        .lower()
    )
    check(
        f"{oil}: smoothed-state exclusion",
        "PASS",
        "No smoothed-state reference in forecasting implementation; verifier reconstructs from filtered posterior",
    )
    assert set(forecasts.model) == set(SPECS) | {"B1", "B1-t"}
    assert (
        forecasts.predicted_variance_pct2.gt(0).all()
        and forecasts.predicted_second_moment_pct2.gt(0).all()
    )
    assert (
        np.isfinite(
            forecasts[
                [
                    "predicted_variance_pct2",
                    "predicted_second_moment_pct2",
                    "qlike",
                    "negative_log_score",
                ]
            ]
        )
        .all()
        .all()
    )
    check(
        f"{oil}: finite predictive values",
        "PASS",
        "Every saved variance and second moment is finite and positive; all QLIKE and log scores finite",
    )
    for period in ("validation", "test"):
        ev = d.loc[d.split.eq(period)].reset_index(drop=True)
        case = f"{oil}_{'validation' if period == 'validation' else 'later'}"
        est = d.loc[
            d.split.eq("train") if period == "validation" else d.date.lt("2020-01-01")
        ].reset_index(drop=True)
        s = scale.loc[scale.case.eq(case)].set_index("predictor")
        for k in ("vix", "ovx", "gpr"):
            x = est[f"{k}_lag"]
            assert np.isclose(x.mean(), s.loc[k, "mean"], atol=1e-9)
            assert np.isclose(x.std(ddof=0), s.loc[k, "sd"], atol=1e-9)
            assert pd.Timestamp(s.loc[k, "last_date"]) < ev.date.min()
        check(
            f"{oil} {period}: training-only scaling",
            "PASS",
            f"All three means and SDs use {len(est)} fitting rows ending {est.date.max().date()}",
        )
        block = forecasts.loc[forecasts.period.eq(period)]
        assert block.groupby("date").model.nunique().eq(6).all()
        assert all(
            block.loc[block.model.eq(m), "date"].reset_index(drop=True).equals(ev.date)
            for m in set(block.model)
        )
        assert (block.information_through < block.date).all()
        check(
            f"{oil} {period}: identical forecast dates",
            "PASS",
            f"Six models on {len(ev)} exact dates",
        )
        max_ll = 0.0
        max_q = 0.0
        max_second = 0.0
        max_prob = 0.0
        for name in SPECS:
            fit = get_fit(oil, case, name, est, s, params)
            llrow = fits.loc[fits.case.eq(case) & fits.model.eq(name)].iloc[0]
            max_ll = max(max_ll, abs(fit["filter"].llf - llrow.llf))
            assert len(fit["params"]) == llrow.k and np.isclose(
                -2 * fit["filter"].llf + 2 * llrow.k, llrow.aic, atol=0.002
            )
            assert np.isclose(
                -2 * fit["filter"].llf + llrow.k * np.log(len(est)),
                llrow.bic,
                atol=0.002,
            )
            assert fit["vars"][0] < fit["vars"][1]
            state = fit["last"].copy()
            rows = block.loc[block.model.eq(name)].reset_index(drop=True)
            for i, erow in ev.iterrows():
                P = matrix(fit, erow, s, name)
                assert (
                    np.isfinite(P).all()
                    and P.min() >= 0
                    and P.max() <= 1
                    and np.allclose(P.sum(axis=1), 1, atol=1e-10)
                )
                q = state @ P
                mu = float(q @ fit["means"])
                second = float(q @ (fit["vars"] + fit["means"] ** 2))
                variance = second - mu**2
                rec = rows.iloc[i]
                max_prob = max(
                    max_prob,
                    abs(q[0] - rec.predicted_low_probability),
                    abs(q[1] - rec.predicted_high_probability),
                )
                max_second = max(
                    max_second,
                    abs(second - rec.predicted_second_moment_pct2),
                    abs(variance - rec.predicted_variance_pct2),
                )
                y = erow.return_pct
                qlike = np.log(second) + y * y / second
                max_q = max(max_q, abs(qlike - rec.qlike))
                lw = np.log(q) + norm.logpdf(y, fit["means"], np.sqrt(fit["vars"]))
                assert np.isclose(-logsumexp(lw), rec.negative_log_score, atol=1e-7)
                state = np.exp(lw - logsumexp(lw))
            assert max_prob < 2e-5 and max_second < 2e-4 and max_q < 2e-4
        check(
            f"{oil} {period}: Markov likelihood and orientation",
            "PASS",
            f"Maximum saved-parameter LL error {max_ll:.3g}; origin-row transitions normalized, state 0 lower variance",
        )
        check(
            f"{oil} {period}: sequential filtering",
            "PASS",
            f"Max predicted probability error {max_prob:.3g}; second-moment error {max_second:.3g}; QLIKE error {max_q:.3g}",
        )
        for name in ("B1", "B1-t"):
            pmap = (
                params.loc[params.case.eq(case) & params.model.eq(name)]
                .set_index("parameter")
                .estimate
            )
            p = pd.Series(pmap)
            mod = arch_model(
                est.return_pct.to_numpy(float),
                mean="Constant",
                vol="GARCH",
                p=1,
                o=0,
                q=1,
                dist="t" if name == "B1-t" else "normal",
                rescale=False,
            )
            fixed = mod.fix(p)
            h = float(np.asarray(fixed.conditional_volatility)[-1] ** 2)
            previous = float(est.return_pct.iloc[-1])
            rows = block.loc[block.model.eq(name)].reset_index(drop=True)
            for i, erow in ev.iterrows():
                h = float(
                    p["omega"]
                    + p["alpha[1]"] * (previous - p["mu"]) ** 2
                    + p["beta[1]"] * h
                )
                second = h + p["mu"] ** 2
                assert np.isclose(
                    second, rows.predicted_second_moment_pct2.iloc[i], atol=1e-5
                )
                assert np.isclose(
                    np.log(second) + erow.return_pct**2 / second,
                    rows.qlike.iloc[i],
                    atol=1e-6,
                )
                if name == "B1":
                    logd = norm.logpdf(erow.return_pct, p["mu"], np.sqrt(h))
                else:
                    nu = p["nu"]
                    z = (
                        (erow.return_pct - p["mu"])
                        / np.sqrt(h)
                        * np.sqrt(nu / (nu - 2))
                    )
                    logd = (
                        student_t.logpdf(z, nu)
                        + 0.5 * np.log(nu / (nu - 2))
                        - 0.5 * np.log(h)
                    )
                assert np.isclose(-logd, rows.negative_log_score.iloc[i], atol=1e-7)
                previous = float(erow.return_pct)
        check(
            f"{oil} {period}: GARCH recursion",
            "PASS",
            "Both Gaussian and standardized Student-t variance paths reproduce with prior residual and h only",
        )
        for m, g in block.groupby("model"):
            row = perf.loc[perf.period.eq(period) & perf.model.eq(m)].iloc[0]
            assert np.isclose(g.qlike.mean(), row.qlike, atol=1e-9)
            assert np.isclose(g.squared_error.mean(), row.mse, atol=1e-6)
            assert np.isclose(g.negative_log_score.mean(), row.log_score, atol=1e-9)
        wide = block.pivot(index="date", columns="model", values="qlike")
        for rec in pair.loc[pair.period.eq(period)].itertuples():
            assert rec.n == len(wide)
            assert np.isclose(
                (wide[rec.left] - wide[rec.right]).mean(),
                rec.mean_qlike_left_minus_right,
                atol=1e-9,
            )
        check(
            f"{oil} {period}: losses and pair matching",
            "PASS",
            "QLIKE, MSE, log-score means and all saved paired differences independently recompute",
        )
        for length in (5, 10, 20):
            seed = np.random.SeedSequence(
                [
                    1112026,
                    11 if oil == "brent" else 12,
                    1 if period == "validation" else 2,
                    length,
                ]
            )
            rng = np.random.default_rng(seed)
            n = len(wide)
            starts = rng.integers(0, n, size=(3000, math.ceil(n / length)))
            indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(3000, -1)[
                :, :n
            ]
            for rec in pair.loc[
                pair.period.eq(period) & pair.block_length.eq(length)
            ].itertuples():
                loss_diff = (wide[rec.left] - wide[rec.right]).to_numpy(float)
                observed = loss_diff.mean()
                boot = loss_diff[indices].mean(axis=1)
                lower, upper = np.quantile(boot, [0.025, 0.975])
                centered = (loss_diff - observed)[indices].mean(axis=1)
                p = min(
                    1,
                    (
                        1
                        + 2
                        * min(
                            (centered >= observed).sum(), (centered <= observed).sum()
                        )
                    )
                    / 3001,
                )
                assert np.isclose(2 * observed - upper, rec.basic_ci95_low, atol=1e-8)
                assert np.isclose(2 * observed - lower, rec.basic_ci95_high, atol=1e-8)
                assert np.isclose(p, rec.equal_tail_p, atol=1e-8)
        check(
            f"{oil} {period}: block-bootstrap intervals",
            "PASS",
            "All saved 5/10/20-length paired basic intervals and equal-tail p-values reproduce from seeds",
        )
        if period == "validation":
            for rec in scenarios.itertuples():
                name = rec.model
                f = get_fit(oil, case, name, est, s, params)
                levels = {
                    k: np.quantile(est[f"{k}_lag"], [0.1, 0.5, 0.9])
                    for k in SPECS[name]
                }
                low = {
                    f"{k}_lag": levels[k][0 if k == rec.predictor else 1]
                    for k in SPECS[name]
                }
                high = {
                    f"{k}_lag": levels[k][2 if k == rec.predictor else 1]
                    for k in SPECS[name]
                }
                cell = (0, 1) if rec.transition == "low_to_high" else (1, 1)
                a = matrix(f, low, s, name)[cell]
                b = matrix(f, high, s, name)[cell]
                assert np.isclose(a, rec.probability_p10, atol=1e-8)
                assert np.isclose(b, rec.probability_p90, atol=1e-8)
                assert np.isclose(100 * (b - a), rec.contrast_pp, atol=1e-6)
            check(
                f"{oil}: transition contrasts",
                "PASS",
                f"All {len(scenarios)} percentile contrasts recompute from saved parameters and training quantiles",
            )


def verify_robustness():
    fit = pd.read_csv(OUT / "11a_robustness_model_fit.csv")
    perf = pd.read_csv(OUT / "11a_robustness_validation_performance.csv")
    pair = pd.read_csv(OUT / "11a_robustness_paired_qlike.csv")
    scale = pd.read_csv(OUT / "11a_robustness_scaling.csv")
    for case in perf.case.unique():
        f = pd.read_csv(
            OUT / f"11a_{case}_validation_forecasts.csv",
            parse_dates=["date", "information_through"],
        )
        assert f.groupby("date").model.nunique().eq(6).all()
        assert (f.information_through < f.date).all()
        n = f.date.nunique()
        assert perf.loc[perf.case.eq(case), "n"].eq(n).all()
        names = fit.loc[fit.case.eq(f"brent_{case}_validation")]
        assert names.n.nunique() == 1 and names.end.max() < str(f.date.min().date())
        scales = scale.loc[scale.case.eq(f"brent_{case}_validation")]
        assert (pd.to_datetime(scales.last_date) < f.date.min()).all()
        wide = f.pivot(index="date", columns="model", values="qlike")
        for rec in pair.loc[pair.case.eq(case)].itertuples():
            assert rec.n == n and np.isclose(
                (wide[rec.left] - wide[rec.right]).mean(),
                rec.mean_qlike_left_minus_right,
                atol=1e-9,
            )
        check(
            f"robustness {case}: dates and losses",
            "PASS",
            f"Six models on {n} identical validation dates; fitting/scaling ends before evaluation; paired means match",
        )


def main(original_code_root: Path | None = None):
    original = pd.read_csv(OUT / "11a_original_input_hashes.csv")
    mismatch = []
    for row in original.itertuples():
        root = (
            original_code_root
            if original_code_root and row.path.startswith("code/")
            else ROOT
        )
        p = root / row.path
        if not p.exists() or (row.exists and sha(p) != row.sha256):
            mismatch.append(row.path)
    check(
        "Zero original-file changes",
        "PASS" if not mismatch else "FAIL",
        "Hashes unchanged" if not mismatch else "; ".join(mismatch),
    )
    for oil in ("brent", "wti"):
        verify_oil(oil)
    verify_robustness()
    for oil in ("brent", "wti"):
        for pair in ("H6", "H7", "OVX_beyond_GPR"):
            p = OUT / f"11a_{oil}_{pair}_lr_bootstrap_summary.csv"
            if not p.exists():
                check(
                    f"{oil} {pair}: parametric bootstrap",
                    "UNRESOLVED",
                    "No completed replication file",
                )
                continue
            summary = pd.read_csv(p).iloc[0]
            reps = pd.read_csv(OUT / f"11a_{oil}_{pair}_lr_bootstrap_replications.csv")
            valid = reps.loc[reps.valid]
            tail = int((valid.lr >= summary.observed_lr).sum())
            n = len(valid)
            prob = (tail + 1) / (n + 1)
            mc = np.sqrt(prob * (1 - prob) / (n + 1))
            lo = 0.0 if tail == 0 else beta.ppf(0.025, tail, n - tail + 1)
            hi = 1.0 if tail == n else beta.ppf(0.975, tail + 1, n - tail)
            ok = (
                len(valid) == summary.valid
                and tail == summary.exceedances
                and np.isclose(prob, summary.add_one_p)
                and np.isclose(mc, summary.mc_se)
                and np.isclose(lo, summary.binomial_ci95_low)
                and np.isclose(hi, summary.binomial_ci95_high)
            )
            check(
                f"{oil} {pair}: parametric bootstrap arithmetic",
                "PASS" if ok else "FAIL",
                f"{len(valid)} valid of {len(reps)} attempts; {tail} exceedances",
            )
            check(
                f"{oil} {pair}: bootstrap target",
                "PASS" if summary.valid >= summary.target_valid else "UNRESOLVED",
                f"{summary.valid} valid; target {summary.target_valid}",
            )
            seed_ok = all(
                str(row.seed_components).endswith(f"|{row.replication}")
                for row in reps.itertuples()
            )
            check(
                f"{oil} {pair}: saved seed mapping",
                "PASS" if seed_ok else "FAIL",
                "Unique replication ids and deterministic seed components"
                if seed_ok
                else "Invalid seed ledger",
            )
            if summary.valid >= summary.target_valid and reps.replication.eq(0).any():
                discrepancy = replay_first_bootstrap(
                    oil, pair, reps.loc[reps.replication.eq(0)].iloc[0]
                )
                check(
                    f"{oil} {pair}: first-draw replay",
                    "PASS" if discrepancy < 0.005 else "FAIL",
                    f"Independent seeded simulation and four refits: max LL discrepancy {discrepancy:.6g}",
                )
            else:
                check(
                    f"{oil} {pair}: first-draw replay",
                    "UNRESOLVED",
                    "Final target not yet completed",
                )
    frame = pd.DataFrame(checks)
    frame.to_csv(OUT / "11a_independent_verification_checklist.csv", index=False)
    report = (
        "# Independent Stage 11A verification\n\n"
        + markdown_table(frame)
        + "\n\nGPR point-in-time publication remains UNRESOLVED; no real-time inference is claimed. Saved-seed mapping checks are not a fresh stochastic refit of every bootstrap draw.\n"
    )
    (ROOT / "reports/stage11a_ovx/11a_independent_verification.md").write_text(
        report, encoding="utf-8"
    )
    print(frame.status.value_counts().to_dict())
    if (frame.status == "FAIL").any():
        raise RuntimeError("Stage 11A verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-code-root", type=Path)
    main(parser.parse_args().original_code_root)
