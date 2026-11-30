"""Stage 10 supplementary inference from preserved thesis results.

Runs the Stage 09 M4-null simulation/refit algorithm with new deterministic
seed streams, and computes descriptive loss/robustness summaries from saved
forecasts. Writes only within results/10_statistical_strengthening/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.stats import beta
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "10_statistical_strengthening"
LR_SEED = 10112026
BLOCK_SEED = 10112027
N_BLOCK = 3000
BOOTSTRAP_MAXITER = 140  # unchanged Stage 09 setting
SPECS = {"M4": ("vix",), "M5": ("gpr", "vix")}


def _simulate_markov(fit, transitions, rng):
    """Stage 09 simulation, conditional on fixed predictors and stationary P0."""
    P = transitions
    assert P.shape[1:] == (2, 2) and np.allclose(P.sum(axis=2), 1)
    n = len(P)
    states = np.empty(n, int)
    p01, p10 = P[0, 0, 1], P[0, 1, 0]
    pi_high = p01 / (p01 + p10)
    states[0] = rng.choice(2, p=[1 - pi_high, pi_high])
    for t in range(1, n):
        states[t] = rng.choice(2, p=P[t, states[t - 1]])
    return rng.normal(fit["means"][states], np.sqrt(fit["variances"][states]))


def _sim_transition_path(fit, columns, n):
    X = np.column_stack(
        [np.ones(n)] + [columns[key][0] for key in SPECS[fit["diag"]["model"]]]
    )
    raw = np.asarray(fit["model"].regime_transition_matrix(fit["params"], exog_tvtp=X))
    order = fit["order"]
    P = raw.transpose(2, 1, 0)[:, order][:, :, order]
    assert P.shape == (n, 2, 2) and np.allclose(P.sum(axis=2), 1, atol=1e-9)
    return P


def _embedded_null(m4):
    p = np.asarray(m4["params"])
    names = list(m4["result"].model.param_names)
    assert names[:4] == [
        "p[0->0].tvtp0",
        "p[1->0].tvtp0",
        "p[0->0].tvtp1",
        "p[1->0].tvtp1",
    ]
    return np.r_[p[:2], 0.0, 0.0, p[2:4], p[4:]]


def _refit_sim(name, y, columns, starts, rep, experiment):
    X = np.column_stack([np.ones(len(y))] + [columns[key][0] for key in SPECS[name]])
    mod = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X,
    )
    attempts, winners = [], []
    for start_id, start in enumerate(starts):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = mod.fit(
                    start_params=start,
                    transformed=True,
                    em_iter=0,
                    search_reps=0,
                    maxiter=BOOTSTRAP_MAXITER,
                    disp=False,
                    cov_type="none",
                )
            p = pd.Series(res.params, index=res.model.param_names)
            valid = bool(
                res.mle_retvals.get("converged", False)
                and np.isfinite(res.llf)
                and np.isfinite(res.params).all()
                and all(p[f"sigma2[{j}]"] > 0 for j in (0, 1))
            )
            if valid:
                raw = np.asarray(res.regime_transition)
                valid = (
                    np.isfinite(raw).all()
                    and raw.min() >= -1e-10
                    and raw.max() <= 1 + 1e-10
                    and np.allclose(raw.sum(axis=0), 1, atol=1e-8)
                )
            attempts.append(
                dict(
                    experiment=experiment,
                    replication=rep,
                    model=name,
                    start=start_id,
                    converged=valid,
                    llf=res.llf,
                    warnings=" | ".join(
                        f"{w.category.__name__}: {w.message}" for w in caught
                    ),
                    error="",
                )
            )
            if valid:
                winners.append((res.llf, res))
        except Exception as exc:
            attempts.append(
                dict(
                    experiment=experiment,
                    replication=rep,
                    model=name,
                    start=start_id,
                    converged=False,
                    llf=np.nan,
                    warnings="",
                    error=repr(exc),
                )
            )
    if not winners:
        return None, attempts
    return max(winners, key=lambda item: item[0])[1], attempts


def read(name, **kw):
    return pd.read_csv(ROOT / "results" / "tables" / name, **kw)


def csv(frame, name):
    frame.to_csv(OUT / name, index=False, float_format="%.12g", date_format="%Y-%m-%d")


def load_bootstrap_basis():
    d = pd.read_csv(ROOT / "data" / "processed" / "01_brent_complete_case.csv")
    train = d.loc[d.split.eq("train")].reset_index(drop=True)
    y = train.brent_return_pct.to_numpy(float)
    columns = {}
    for key, name in (
        ("gpr", "gpr_lag1_calendar_day"),
        ("vix", "vix_lag1_observation"),
    ):
        x = train[name].to_numpy(float)
        columns[key] = ((x - x.mean()) / x.std(ddof=0), None)
    saved = read("05_fitted_parameters.csv")
    fits = {}
    for name, spec in (("M4", ("vix",)), ("M5", ("gpr", "vix"))):
        X = np.column_stack([np.ones(len(y))] + [columns[k][0] for k in spec])
        mod = MarkovRegression(
            y,
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_variance=True,
            exog_tvtp=X,
        )
        rows = saved.loc[saved.period.eq("validation") & saved.model.eq(name)]
        pmap = rows.set_index("parameter").estimate.to_dict()
        p = np.array([pmap[k] for k in mod.param_names])
        res = mod.filter(p, cov_type="none")
        order = np.argsort([pmap[f"sigma2[{j}]"] for j in (0, 1)])
        fits[name] = dict(
            model=mod,
            result=res,
            params=p,
            order=order,
            means=np.array([pmap[f"const[{j}]"] for j in order]),
            variances=np.array([pmap[f"sigma2[{j}]"] for j in order]),
            diag={"model": name},
        )
    observed = 2 * (fits["M5"]["result"].llf - fits["M4"]["result"].llf)
    stage09_lr = float(read("09_m4_m5_likelihood_ratio.csv").lr.iloc[0])
    assert abs(observed - stage09_lr) < 0.001
    return train, columns, fits, observed, stage09_lr


def one_lr(attempt, columns, fits, P4, null_start, observed):
    rng = np.random.default_rng(np.random.SeedSequence([LR_SEED, attempt]))
    tic = time.perf_counter()
    y = _simulate_markov(fits["M4"], P4, rng)
    m4 = fits["M4"]["params"]
    jitter = np.r_[
        rng.normal(0, 0.08, 4), rng.normal(0, 0.08, 2), rng.normal(0, 0.15, 2)
    ]
    r4, a4 = _refit_sim(
        "M4", y, columns, [m4, m4 + jitter], attempt, "stage10_lr_under_m4"
    )
    r5, a5 = _refit_sim(
        "M5",
        y,
        columns,
        [null_start, fits["M5"]["params"]],
        attempt,
        "stage10_lr_under_m4",
    )
    lr = float(2 * (r5.llf - r4.llf)) if r4 is not None and r5 is not None else np.nan
    valid = bool(np.isfinite(lr) and lr >= -0.02)
    elapsed = time.perf_counter() - tic
    row = dict(
        attempt=attempt,
        seed_stream=f"SeedSequence([{LR_SEED},{attempt}])",
        valid=valid,
        ll_m4=np.nan if r4 is None else float(r4.llf),
        ll_m5=np.nan if r5 is None else float(r5.llf),
        lr=lr,
        exceeds_observed=bool(lr >= observed) if valid else np.nan,
        runtime_seconds=elapsed,
        warnings=" | ".join(x["warnings"] for x in a4 + a5 if x["warnings"]),
        errors=" | ".join(x["error"] for x in a4 + a5 if x["error"]),
    )
    for a in a4 + a5:
        a["attempt"] = attempt
        a["seed_stream"] = row["seed_stream"]
        a["runtime_seconds_replication"] = elapsed
    return row, a4 + a5


def bootstrap(target, benchmark=False):
    train, columns, fits, observed, stage09_lr = load_bootstrap_basis()
    P4 = _sim_transition_path(fits["M4"], columns, len(train))
    null_start = _embedded_null(fits["M4"])
    ledger_path = OUT / "10_lr_bootstrap_replications.csv"
    attempts_path = OUT / "10_lr_bootstrap_fit_attempts.csv"
    if not benchmark and ledger_path.exists():
        rows = pd.read_csv(ledger_path).to_dict("records")
        attempts = pd.read_csv(attempts_path).to_dict("records")
    else:
        rows, attempts = [], []
    start_attempt = len(rows)
    max_attempts = max(target + 100, int(target * 1.1))
    while sum(bool(x["valid"]) for x in rows) < target and len(rows) < max_attempts:
        row, a = one_lr(start_attempt, columns, fits, P4, null_start, observed)
        rows.append(row)
        attempts.extend(a)
        start_attempt += 1
        print(
            f"LR attempt {start_attempt}: valid={row['valid']} LR={row['lr']:.5f} "
            f"seconds={row['runtime_seconds']:.2f}",
            flush=True,
        )
        if not benchmark:
            csv(pd.DataFrame(rows), "10_lr_bootstrap_replications.csv")
            csv(pd.DataFrame(attempts), "10_lr_bootstrap_fit_attempts.csv")
            summarize_lr(pd.DataFrame(rows), observed, stage09_lr)
    if benchmark:
        csv(pd.DataFrame(rows), "10_lr_benchmark_replications.csv")
        csv(pd.DataFrame(attempts), "10_lr_benchmark_fit_attempts.csv")
    else:
        summarize_lr(pd.DataFrame(rows), observed, stage09_lr)
    return rows


_WORKER_STATE = None


def _init_bootstrap_worker():
    global _WORKER_STATE
    train, columns, fits, observed, stage09_lr = load_bootstrap_basis()
    P4 = _sim_transition_path(fits["M4"], columns, len(train))
    null_start = _embedded_null(fits["M4"])
    _WORKER_STATE = (columns, fits, P4, null_start, observed)


def _bootstrap_worker(attempt):
    return one_lr(attempt, *_WORKER_STATE)


def bootstrap_parallel(target, workers=8, batch_size=40):
    _, _, _, observed, stage09_lr = load_bootstrap_basis()
    ledger_path = OUT / "10_lr_bootstrap_replications.csv"
    attempts_path = OUT / "10_lr_bootstrap_fit_attempts.csv"
    if ledger_path.exists():
        rows = pd.read_csv(ledger_path).to_dict("records")
        attempts = pd.read_csv(attempts_path).to_dict("records")
    else:
        rows, attempts = [], []
    assert [int(x["attempt"]) for x in rows] == list(range(len(rows)))
    max_attempts = max(target + 100, int(target * 1.1))
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_bootstrap_worker
    ) as pool:
        while sum(bool(x["valid"]) for x in rows) < target and len(rows) < max_attempts:
            start = len(rows)
            end = min(start + batch_size, max_attempts)
            for row, a in pool.map(_bootstrap_worker, range(start, end)):
                rows.append(row)
                attempts.extend(a)
            csv(pd.DataFrame(rows), "10_lr_bootstrap_replications.csv")
            csv(pd.DataFrame(attempts), "10_lr_bootstrap_fit_attempts.csv")
            result = summarize_lr(pd.DataFrame(rows), observed, stage09_lr)
            print(
                f"LR checkpoint: attempted={result['attempted']} valid={result['valid']} "
                f"failed={result['failed']} exceedances={result['exceedances']} "
                f"p={result['add_one_p']:.6f}",
                flush=True,
            )
    return rows


def replay_legacy_first():
    train, columns, fits, observed, _ = load_bootstrap_basis()
    P4 = _sim_transition_path(fits["M4"], columns, len(train))
    rng = np.random.default_rng(9092026)
    y = _simulate_markov(fits["M4"], P4, rng)
    m4 = fits["M4"]["params"]
    jitter = np.r_[
        rng.normal(0, 0.08, 4), rng.normal(0, 0.08, 2), rng.normal(0, 0.15, 2)
    ]
    r4, a4 = _refit_sim("M4", y, columns, [m4, m4 + jitter], 0, "legacy_replay")
    r5, a5 = _refit_sim(
        "M5",
        y,
        columns,
        [_embedded_null(fits["M4"]), fits["M5"]["params"]],
        0,
        "legacy_replay",
    )
    assert r4 is not None and r5 is not None
    new_lr = 2 * (r5.llf - r4.llf)
    old = (
        read("09_parametric_bootstrap_replications.csv")
        .query("experiment == 'lr_under_m4'")
        .iloc[0]
    )
    row = dict(
        stage09_first_lr=float(old.lr),
        stage10_replay_first_lr=float(new_lr),
        absolute_difference=abs(float(old.lr) - new_lr),
        stage09_ll_m4=float(old.ll_m4),
        stage10_ll_m4=float(r4.llf),
        stage09_ll_m5=float(old.ll_m5),
        stage10_ll_m5=float(r5.llf),
        observed_lr=observed,
        valid=bool(abs(float(old.lr) - new_lr) < 0.01),
    )
    csv(pd.DataFrame([row]), "10_legacy_first_replication_replay.csv")
    csv(pd.DataFrame(a4 + a5), "10_legacy_first_replication_attempts.csv")
    assert row["valid"], row
    print(json.dumps(row, indent=2))
    return row


def summarize_lr(rows, observed, stage09_lr):
    valid = rows.loc[rows.valid.eq(True)]
    values = valid.lr.to_numpy(float)
    n = len(values)
    k = int((values >= observed).sum())
    p = (k + 1) / (n + 1) if n else np.nan
    # Conditional binomial interval for the true exceedance probability.
    ci_low = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    ci_high = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    record = dict(
        observed_lr=observed,
        stage09_observed_lr=stage09_lr,
        attempted=len(rows),
        valid=n,
        failed=len(rows) - n,
        exceedances=k,
        add_one_p=p,
        monte_carlo_se=math.sqrt(p * (1 - p) / (n + 1)) if n else np.nan,
        binomial_ci95_low=ci_low if n else np.nan,
        binomial_ci95_high=ci_high if n else np.nan,
        lr_p50=np.median(values) if n else np.nan,
        lr_p90=np.quantile(values, 0.9) if n else np.nan,
        lr_p95=np.quantile(values, 0.95) if n else np.nan,
        lr_p99=np.quantile(values, 0.99) if n else np.nan,
        lr_max=np.max(values) if n else np.nan,
        total_runtime_seconds=rows.runtime_seconds.sum(),
    )
    csv(pd.DataFrame([record]), "10_lr_bootstrap_summary.csv")
    prior = read("09_parametric_bootstrap_replications.csv")
    prior = prior.loc[prior.experiment.eq("lr_under_m4") & prior.valid.eq(True)]
    prior_n = len(prior)
    prior_k = int((prior.lr >= stage09_lr).sum())
    assert prior_n == 120 and prior_k == 0
    comparison = [
        dict(
            experiment="archived_stage09",
            valid=prior_n,
            exceedances=prior_k,
            observed_lr=stage09_lr,
            add_one_p=(prior_k + 1) / (prior_n + 1),
            binomial_ci95_low=0.0,
            binomial_ci95_high=beta.ppf(0.975, prior_k + 1, prior_n - prior_k),
            lr_p95=prior.lr.quantile(0.95),
            lr_p99=prior.lr.quantile(0.99),
            lr_max=prior.lr.max(),
        ),
        dict(
            experiment="new_stage10",
            valid=n,
            exceedances=k,
            observed_lr=observed,
            add_one_p=p,
            binomial_ci95_low=ci_low if n else np.nan,
            binomial_ci95_high=ci_high if n else np.nan,
            lr_p95=record["lr_p95"],
            lr_p99=record["lr_p99"],
            lr_max=record["lr_max"],
        ),
    ]
    csv(pd.DataFrame(comparison), "10_lr_bootstrap_comparison.csv")
    return record


def _paired_paths(file_name, period):
    x = read(file_name, parse_dates=["date"])
    x = x.loc[x.period.eq(period)].copy()
    assert x.groupby("date").observed_return_pct.nunique().eq(1).all()
    wide = x.pivot(index="date", columns="model", values="qlike").sort_index()
    assert wide.notna().all().all() and wide.index.is_unique
    return x, wide


def block_length_sensitivity():
    specs = [
        (
            "Brent",
            "05_forecasts.csv",
            "validation",
            [("M5", "M1"), ("M5", "M4"), ("M5", "B1"), ("M5", "B1-t")],
        ),
        (
            "Brent",
            "05_forecasts.csv",
            "test",
            [("M5", "M1"), ("M5", "M4"), ("M5", "B1"), ("M5", "B1-t")],
        ),
        ("WTI", "06_wti_forecasts.csv", "wti_validation", [("M5", "M4"), ("M1", "M4")]),
        ("WTI", "06_wti_forecasts.csv", "wti_test", [("M5", "M4"), ("M1", "M4")]),
    ]
    rows = []
    for group, (oil, filename, period, pairs) in enumerate(specs):
        _, wide = _paired_paths(filename, period)
        n = len(wide)
        for block in (5, 10, 20):
            seed = np.random.SeedSequence([BLOCK_SEED, group, block])
            starts = np.random.default_rng(seed).integers(
                0, n, size=(N_BLOCK, math.ceil(n / block))
            )
            indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(
                N_BLOCK, -1
            )[:, :n]
            for left, right in pairs:
                diff = (wide[left] - wide[right]).to_numpy(float)
                observed = float(diff.mean())
                boot = diff[indices].mean(axis=1)
                lo, hi = 2 * observed - np.quantile(boot, [0.975, 0.025])
                # Equal tails of the centered bootstrap null; this matches
                # inversion of the basic interval even when tails are skewed.
                lower = (1 + int(np.sum(boot <= 2 * observed))) / (N_BLOCK + 1)
                upper = (1 + int(np.sum(boot >= 2 * observed))) / (N_BLOCK + 1)
                p_equal = min(1.0, 2 * min(lower, upper))
                rows.append(
                    dict(
                        oil=oil,
                        period=period,
                        start_date=wide.index.min(),
                        end_date=wide.index.max(),
                        n=n,
                        left=left,
                        right=right,
                        loss_difference="QLIKE(left) - QLIKE(right)",
                        mean_difference=observed,
                        block_length=block,
                        replications=N_BLOCK,
                        seed_stream=f"SeedSequence([{BLOCK_SEED},{group},{block}])",
                        basic_ci95_low=lo,
                        basic_ci95_high=hi,
                        equal_tail_p=p_equal,
                        interval_includes_zero=bool(lo <= 0 <= hi),
                        positive_favors="right model",
                    )
                )
    table = pd.DataFrame(rows)
    assert len(table) == 36
    for key, g in table.groupby(["oil", "period", "left", "right"]):
        assert (
            g.n.nunique() == 1
            and g.mean_difference.max() - g.mean_difference.min() < 1e-12
        )
    table["conclusion_changes_across_lengths"] = table.groupby(
        ["oil", "period", "left", "right"]
    ).interval_includes_zero.transform(lambda s: s.nunique() > 1)
    csv(table, "10_block_length_sensitivity.csv")
    return table


def event_dependence():
    x, wide = _paired_paths("05_forecasts.csv", "test")
    assert len(wide) == 1712
    labels = pd.Series(
        np.where(
            wide.index.year == 2020,
            "2020",
            np.where(wide.index.year == 2022, "2022", "other_years"),
        ),
        index=wide.index,
    )
    subsets = ["2020", "2022", "other_years", "full_test"]
    rows, contributions = [], []
    for comparator in ("M4", "M1", "B1", "B1-t"):
        d = wide["M5"] - wide[comparator]
        full_mean = float(d.mean())
        for label in subsets:
            idx = wide.index if label == "full_test" else wide.index[labels.eq(label)]
            a, b = wide.loc[idx, "M5"], wide.loc[idx, comparator]
            mean = float((a - b).mean())
            contribution = (
                float((a - b).sum() / len(wide)) if label != "full_test" else full_mean
            )
            rows.append(
                dict(
                    subset=label,
                    n=len(idx),
                    start_date=idx.min(),
                    end_date=idx.max(),
                    left="M5",
                    right=comparator,
                    m5_qlike=a.mean(),
                    comparator_qlike=b.mean(),
                    mean_m5_minus_comparator=mean,
                    numerical_advantage="M5" if mean < 0 else comparator,
                    additive_contribution_to_full_mean=contribution,
                )
            )
            if label != "full_test":
                contributions.append(
                    dict(
                        pair=f"M5 - {comparator}",
                        subset=label,
                        n=len(idx),
                        subset_mean=mean,
                        weight=len(idx) / len(wide),
                        contribution=contribution,
                        full_test_mean=full_mean,
                    )
                )
        assert np.isclose(
            sum(
                z["contribution"]
                for z in contributions
                if z["pair"] == f"M5 - {comparator}"
            ),
            full_mean,
            atol=1e-12,
        )
    comp = pd.DataFrame(rows)
    contrib = pd.DataFrame(contributions)
    csv(comp, "10_event_period_comparisons.csv")
    csv(contrib, "10_event_paired_loss_contributions.csv")
    test = x.loc[x.model.eq("M5")].sort_values("date")
    cutoff = test.observed_return_pct.abs().quantile(0.99)
    top_dates = test.loc[test.observed_return_pct.abs().ge(cutoff), "date"]
    assert len(top_dates) == 18 and test.date.is_unique
    extreme = []
    old = read("05_extreme_return_impact.csv").set_index("model")
    for model in ("M5", "B1", "B1-t", "M1", "M4"):
        part = x.loc[x.model.eq(model)].sort_values("date")
        assert part.date.tolist() == test.date.tolist()
        selected = part.date.isin(top_dates)
        total = part.qlike.sum()
        share = float(part.loc[selected, "qlike"].sum() / total)
        assert abs(share - old.loc[model, "top_one_percent_qlike_sum_share"]) < 1e-10
        extreme.append(
            dict(
                model=model,
                full_n=len(part),
                top_n=int(selected.sum()),
                absolute_return_p99_cutoff_pct=cutoff,
                top_qlike_sum=float(part.loc[selected, "qlike"].sum()),
                full_qlike_sum=float(total),
                top_qlike_sum_share=share,
                qlike_full=float(part.qlike.mean()),
                qlike_remaining_descriptive=float(part.loc[~selected, "qlike"].mean()),
            )
        )
    csv(pd.DataFrame(extreme), "10_extreme_loss_contributions.csv")
    return comp, contrib, pd.DataFrame(extreme)


def robustness_paired_validation():
    """Matched M5-M4 validation loss uncertainty for saved sensitivities."""
    original = read("05_forecasts.csv", parse_dates=["date"])
    original = original.loc[original.period.eq("validation")]
    base_dates = set(original.date)
    cases = [
        ("Primary Brent", "05_forecasts.csv", "validation", None),
        ("WTI benchmark", "06_wti_forecasts.csv", "wti_validation", None),
        (
            "Brent 2007 start",
            "05_2007_start_validation_forecasts.csv",
            "validation_2007_start",
            None,
        ),
        (
            "GPR five-calendar-day lag",
            "06_gpr_lag5_calendar_days_validation_forecasts.csv",
            "gpr_lag5_calendar_days",
            "base_m4",
        ),
        (
            "GPR seven-calendar-day lag",
            "09_gpr_7day_proxy_validation_forecasts.csv",
            "gpr_7_calendar_day_proxy_validation",
            "base_m4",
        ),
        ("Log(1+GPR)", "06_gpr_log1p_validation_forecasts.csv", "gpr_log1p", "base_m4"),
        (
            "VIX previous quote, original dates",
            "09_vix_lag_only_validation_forecasts.csv",
            "vix_lag_only_validation",
            "original_dates",
        ),
        (
            "VIX previous quote, expanded dates",
            "09_vix_lag_only_validation_forecasts.csv",
            "vix_lag_only_validation",
            None,
        ),
        (
            "Calendar-gap exposure",
            "09_gap_exposure_validation_forecasts.csv",
            "gap_exposure_validation",
            None,
        ),
        (
            "VIX five-observation lag",
            "06_vix_lag5_observations_validation_forecasts.csv",
            "vix_lag5_observations",
            None,
        ),
    ]
    rows = []
    for j, (label, file_name, period, mode) in enumerate(cases):
        x = read(file_name, parse_dates=["date"])
        x = x.loc[x.period.eq(period)]
        if mode == "original_dates":
            x = x.loc[x.date.isin(base_dates)]
        if mode == "base_m4":
            x = pd.concat([x, original.loc[original.model.eq("M4")]], ignore_index=True)
        wide = x.pivot(index="date", columns="model", values="qlike").sort_index()
        assert wide[["M4", "M5"]].notna().all().all()
        assert x.groupby("date").observed_return_pct.nunique().eq(1).all()
        diff = (wide.M5 - wide.M4).to_numpy(float)
        n = len(diff)
        block = 10
        rng = np.random.default_rng(np.random.SeedSequence([10112029, j]))
        starts = rng.integers(0, n, size=(N_BLOCK, math.ceil(n / block)))
        idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(N_BLOCK, -1)[:, :n]
        boot = diff[idx].mean(axis=1)
        mean = float(diff.mean())
        lo, hi = 2 * mean - np.quantile(boot, [0.975, 0.025])
        lower = (1 + int(np.sum(boot <= 2 * mean))) / (N_BLOCK + 1)
        upper = (1 + int(np.sum(boot >= 2 * mean))) / (N_BLOCK + 1)
        rows.append(
            dict(
                case=label,
                validation_n=n,
                mean_m5_minus_m4=mean,
                basic_ci95_low=lo,
                basic_ci95_high=hi,
                equal_tail_p=min(1.0, 2 * min(lower, upper)),
                interval_includes_zero=bool(lo <= 0 <= hi),
                block_length=block,
                replications=N_BLOCK,
                seed_stream=f"SeedSequence([10112029,{j}])",
                date_set="expanded_1020"
                if "expanded" in label
                else "wti_1000"
                if label == "WTI benchmark"
                else "original_999",
            )
        )
    table = pd.DataFrame(rows)
    assert len(table) == 10
    csv(table, "10_robustness_paired_validation.csv")
    return table


def robustness_comparison():
    s06 = read("06_transition_scenarios.csv")
    original_effect_points = read("06_effect_comparison.csv")
    s09 = read("09_sensitivity_transition_contrasts.csv")
    primary = read("05_performance.csv")
    wti = read("06_wti_forecast_performance.csv")
    early = read("06_early_sample_performance.csv")
    alt = read("06_alternative_lag_performance.csv")
    trans = read("06_gpr_transform_performance.csv")
    vix = read("09_vix_lag_only_validation_performance.csv")
    gap = read("09_gap_exposure_validation_performance.csv")
    seven = read("09_gpr_7day_proxy_validation_performance.csv")
    brent_train = 3699
    wti_train = 3633
    data = pd.read_csv(
        ROOT / "data/processed/01_brent_complete_case.csv", parse_dates=["date"]
    )
    short_train = int((data.split.eq("train") & data.date.ge("2007-01-01")).sum())

    def perf(frame, model, **filters):
        for col, value in filters.items():
            frame = frame.loc[frame[col].eq(value)]
        v = frame.loc[frame.model.eq(model)]
        assert len(v) == 1, (model, filters, len(v))
        return float(v.qlike.iloc[0]), int(v.n.iloc[0])

    cases = [
        dict(
            case="Primary Brent",
            source="06:brent_original",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train,
            predictors="GPR previous calendar day; VIX previous quote",
            evaluation="original_999",
            p4=perf(primary, "M4", period="validation"),
            p5=perf(primary, "M5", period="validation"),
        ),
        dict(
            case="WTI benchmark",
            source="06:wti_training",
            oil="WTI",
            training="2000-2015",
            train_n=wti_train,
            predictors="Original GPR/VIX lags",
            evaluation="wti_1000",
            p4=perf(wti, "M4", period="wti_validation"),
            p5=perf(wti, "M5", period="wti_validation"),
        ),
        dict(
            case="Brent 2007 start",
            source="06:brent_2007_training",
            oil="Brent",
            training="2007-2015",
            train_n=short_train,
            predictors="Original GPR/VIX lags",
            evaluation="original_999",
            p4=perf(early, "M4", period="validation_2007_start"),
            p5=perf(early, "M5", period="validation_2007_start"),
        ),
        dict(
            case="GPR five-calendar-day lag",
            source="06:gpr_lag5_calendar_days",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train,
            predictors="GPR five calendar days; VIX original lag",
            evaluation="original_999",
            p4=perf(primary, "M4", period="validation"),
            p5=perf(alt, "M5", period="gpr_lag5_calendar_days"),
        ),
        dict(
            case="GPR seven-calendar-day lag",
            source="09:gpr_7day_proxy",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train,
            predictors="GPR seven calendar days, revised series; VIX original lag",
            evaluation="original_999",
            p4=perf(primary, "M4", period="validation"),
            p5=perf(seven, "M5"),
        ),
        dict(
            case="Log(1+GPR)",
            source="06:gpr_log1p",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train,
            predictors="log(1+GPR) previous calendar day; VIX original lag",
            evaluation="original_999",
            p4=perf(primary, "M4", period="validation"),
            p5=perf(trans, "M5", period="gpr_log1p"),
        ),
        dict(
            case="VIX previous quote, original dates",
            source="09:vix_lag_only",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train + 51,
            predictors="Strict earlier as-of VIX; original GPR lag",
            evaluation="original_999",
            p4=perf(vix, "M4", evaluation_set="original_999_dates"),
            p5=perf(vix, "M5", evaluation_set="original_999_dates"),
        ),
        dict(
            case="VIX previous quote, expanded dates",
            source="09:vix_lag_only",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train + 51,
            predictors="Strict earlier as-of VIX; original GPR lag",
            evaluation="expanded_1020",
            p4=perf(vix, "M4", evaluation_set="all_1020_dates"),
            p5=perf(vix, "M5", evaluation_set="all_1020_dates"),
        ),
        dict(
            case="Calendar-gap exposure",
            source="09:gap_exposure",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train,
            predictors="Original lags; returns divided by sqrt(weekday exposure)",
            evaluation="original_999",
            p4=perf(gap, "M4"),
            p5=perf(gap, "M5"),
        ),
        dict(
            case="VIX five-observation lag",
            source="06:vix_lag5_observations",
            oil="Brent",
            training="2000-2015",
            train_n=brent_train,
            predictors="Original GPR lag; VIX five observed quotations",
            evaluation="original_999",
            p4=perf(alt, "M4", period="vix_lag5_observations"),
            p5=perf(alt, "M5", period="vix_lag5_observations"),
        ),
    ]
    paired = pd.read_csv(OUT / "10_robustness_paired_validation.csv").set_index("case")
    rows = []
    for c in cases:
        source, key = c["source"].split(":")
        scenarios = (
            s06.loc[s06.case.eq(key)] if source == "06" else s09.loc[s09.case.eq(key)]
        )
        n4, n5 = c["p4"][1], c["p5"][1]
        assert n4 == n5
        row = dict(
            case=c["case"],
            oil=c["oil"],
            training=c["training"],
            train_n=c["train_n"],
            predictor_definition=c["predictors"],
            validation_dates=c["evaluation"],
            validation_n=n4,
            m4_validation_qlike=c["p4"][0],
            m5_validation_qlike=c["p5"][0],
            m5_minus_m4_qlike=c["p5"][0] - c["p4"][0],
            source_tables=(
                "06_transition_scenarios.csv"
                if source == "06"
                else "09_sensitivity_transition_contrasts.csv"
            ),
        )
        auxiliary = {
            "Primary Brent": (
                perf(primary, "M1", period="validation")[0],
                perf(primary, "M3", period="validation")[0],
            ),
            "WTI benchmark": (
                perf(wti, "M1", period="wti_validation")[0],
                perf(wti, "M3", period="wti_validation")[0],
            ),
            "Brent 2007 start": (
                perf(early, "M1", period="validation_2007_start")[0],
                perf(early, "M3", period="validation_2007_start")[0],
            ),
            "GPR five-calendar-day lag": (
                np.nan,
                perf(alt, "M3", period="gpr_lag5_calendar_days")[0],
            ),
            "VIX previous quote, original dates": (
                perf(vix, "M1", evaluation_set="original_999_dates")[0],
                np.nan,
            ),
            "VIX previous quote, expanded dates": (
                perf(vix, "M1", evaluation_set="all_1020_dates")[0],
                np.nan,
            ),
            "Calendar-gap exposure": (perf(gap, "M1")[0], np.nan),
        }
        row["m1_validation_qlike"], row["m3_validation_qlike"] = auxiliary.get(
            c["case"], (np.nan, np.nan)
        )
        for model, predictor, trans_name, prefix in [
            ("M3", "gpr", "low_to_high", "m3_gpr_entry"),
            ("M4", "vix", "high_to_high", "m4_vix_stay"),
            ("M5", "gpr", "low_to_high", "m5_gpr_entry"),
            ("M5", "vix", "high_to_high", "m5_vix_stay"),
        ]:
            subset = scenarios.loc[
                scenarios.model.eq(model)
                & scenarios.predictor.eq(predictor)
                & scenarios.transition.eq(trans_name)
            ]
            if len(subset) == 1:
                z = subset.iloc[0]
                lo = float(z.delta_ci95_low if source == "06" else z.ci95_low)
                hi = float(z.delta_ci95_high if source == "06" else z.ci95_high)
                val = float(z.p90_minus_p10 if source == "06" else z.difference)
                row[prefix + "_pp"] = 100 * val
                row[prefix + "_ci_low_pp"] = 100 * lo
                row[prefix + "_ci_high_pp"] = 100 * hi
                row[prefix + "_ci_excludes_zero"] = bool(lo > 0 or hi < 0)
            else:
                assert len(subset) == 0
                for suffix in ("_pp", "_ci_low_pp", "_ci_high_pp", "_ci_excludes_zero"):
                    row[prefix + suffix] = np.nan
                # Original M3/M4 point contrasts were saved, but their delta
                # intervals were not. Preserve point evidence without
                # inventing uncertainty bounds. M4 is unchanged by GPR-only
                # timing/transformation alternatives.
                if c["case"] == "Primary Brent" or (
                    model == "M4"
                    and c["case"]
                    in (
                        "GPR five-calendar-day lag",
                        "GPR seven-calendar-day lag",
                        "Log(1+GPR)",
                    )
                ):
                    prior = original_effect_points.loc[
                        original_effect_points.case.eq("brent_original")
                        & original_effect_points.model.eq(model)
                        & original_effect_points.predictor.eq(predictor)
                        & original_effect_points.transition.eq(trans_name)
                    ]
                    if len(prior) == 1:
                        row[prefix + "_pp"] = 100 * float(prior.p90_minus_p10.iloc[0])
                        if "06_effect_comparison.csv" not in row["source_tables"]:
                            row["source_tables"] += ";06_effect_comparison.csv"
        u = paired.loc[c["case"]]
        assert u.validation_n == n4 and np.isclose(
            u.mean_m5_minus_m4, row["m5_minus_m4_qlike"], atol=1e-9
        )
        row["paired_m5_minus_m4_ci95_low"] = float(u.basic_ci95_low)
        row["paired_m5_minus_m4_ci95_high"] = float(u.basic_ci95_high)
        row["paired_m5_minus_m4_equal_tail_p"] = float(u.equal_tail_p)
        row["paired_forecast_inference"] = (
            "95% basic interval includes zero"
            if u.interval_includes_zero
            else "95% basic interval excludes zero; exploratory sensitivity"
        )
        row["qualification"] = (
            "Different validation dates from original 999; compare only within row"
            if c["evaluation"] == "expanded_1020"
            else "Same revised GPR series; not verified real-time"
            if "seven" in c["case"].lower()
            else "Changes training history as well as gap coverage"
            if "2007" in c["case"]
            else "Distributional sensitivity; not irregular-time dynamics"
            if "gap" in c["case"].lower()
            else "Conditional association and descriptive forecast scores"
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    csv(table, "10_robustness_comparison.csv")

    def effect(row, prefix):
        v = row[prefix + "_pp"]
        if pd.isna(v):
            return "—"
        if pd.isna(row[prefix + "_ci_low_pp"]):
            return f"{v:+.2f} [CI unavailable]"
        return (
            f"{v:+.2f} [{row[prefix + '_ci_low_pp']:+.2f},"
            f" {row[prefix + '_ci_high_pp']:+.2f}]"
        )

    lines = [
        "# Stage 10 consolidated robustness comparison",
        "",
        "All transition entries are p90−p10 **percentage-point** contrasts with 95% delta-method intervals. "
        "Positive QLIKE differences mean M5 has higher loss than M4. Each M4/M5 score pair uses "
        "identical validation dates *within its row*. The original 999-date and expanded 1,020-date "
        "scores must not be compared across rows as matched losses. Values are recovered from saved "
        "Stage 05/06/09 tables, not newly estimated in Stage 10.",
        "",
        "| Specification | Oil; train n | GPR entry M3 | VIX stay M4 | GPR entry M5 | VIX stay M5 | Validation n; M4 / M5 QLIKE | M5−M4 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['case']} | {row['oil']}; {row['train_n']:,} | "
            f"{effect(row, 'm3_gpr_entry')} | {effect(row, 'm4_vix_stay')} | "
            f"{effect(row, 'm5_gpr_entry')} | {effect(row, 'm5_vix_stay')} | "
            f"{row['validation_n']:,}; {row['m4_validation_qlike']:.4f} / "
            f"{row['m5_validation_qlike']:.4f} | {row['m5_minus_m4_qlike']:+.4f} |"
        )
    lines += [
        "",
        "Additional directly saved M1/M3 validation QLIKE values: primary Brent "
        "M1/M3 = 2.4420/2.4478; WTI = 2.5179/2.5201; 2007-start Brent = "
        "2.4463/2.4468. Other available M1/M3 values appear in the CSV, with "
        "unestimated combinations left blank.",
        "",
        "**Reading the evidence.** An interval excluding zero describes a conditional transition association "
        "in that fitted model. A smaller validation QLIKE is a numerical forecast advantage. Neither "
        "alone establishes a statistically reliable forecasting gain; matched ten-observation-block "
        "paired intervals for every row are in `10_robustness_paired_validation.csv`, with block-length "
        "checks for primary pairs in `10_block_length_sensitivity.csv`. GPR values are revised historical data, "
        "including the five- and seven-calendar-day variants; these are not verified real-time predictors.",
        "",
        "The primary Brent M5 GPR and VIX intervals exclude zero, but the WTI M5 and 2007-start "
        "intervals cross zero. Alternative lag and log transformations retain positive conditional "
        "Brent associations; percentile shifts across transformations are not equivalent absolute shocks. "
        "The 2007 start changes historical economic conditions as well as early-price coverage. "
        "The calendar-gap sensitivity changes the return distribution, not the observation-step state clock. "
        "M5 validation QLIKE is higher than M4 in the primary, WTI, alternative timing, transformed-GPR "
        "and restored-VIX rows. The tiny 2007-start and gap-exposure numerical gains require their "
        "own paired intervals; all ten supplementary ten-block intervals include zero. No row "
        "establishes a robust M5 forecasting advantage beyond M4.",
        "",
        "**Source tables:** `results/tables/06_transition_scenarios.csv`, "
        "`06_effect_comparison.csv` (original M3/M4 point contrasts, intervals unavailable), "
        "`06_alternative_lag_performance.csv`, `06_early_sample_performance.csv`, "
        "`06_gpr_transform_performance.csv`, `06_wti_forecast_performance.csv`, "
        "`09_sensitivity_transition_contrasts.csv`, "
        "`09_vix_lag_only_validation_performance.csv`, "
        "`09_gpr_7day_proxy_validation_performance.csv`, "
        "`09_gap_exposure_validation_performance.csv`, and `05_performance.csv`. "
        "The exact per-row source key and underlying numerical fields are in the CSV.",
        "",
    ]
    (OUT / "10_robustness_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return table


def effect_interval_mc_assessment():
    saved = read("09_parametric_bootstrap_replications.csv")
    source = saved.loc[saved.experiment.eq("effect_under_m5") & saved.valid.eq(True)]
    assert len(source) == 120
    original = read("09_parametric_bootstrap_summary.csv").set_index("experiment")
    rng = np.random.default_rng(10112028)
    rows = []
    for col in ("gpr_low_high", "vix_high_high"):
        v = source[col].to_numpy(float)
        q = np.quantile(v, [0.025, 0.975])
        assert np.allclose(
            q,
            original.loc[col, ["bootstrap_ci95_low", "bootstrap_ci95_high"]].to_numpy(
                float
            ),
            atol=1e-10,
        )
        # Monte Carlo precision of the empirical percentile *endpoints* only.
        # This resamples the already generated 120 effects; it is not a new
        # return-simulation/refit experiment or a new parameter interval.
        replicate_q = np.quantile(
            rng.choice(v, size=(5000, len(v)), replace=True), [0.025, 0.975], axis=1
        ).T
        rows.append(
            dict(
                effect=col,
                original_valid=120,
                original_ci_low=q[0],
                original_ci_high=q[1],
                endpoint_low_mc_se=replicate_q[:, 0].std(ddof=1),
                endpoint_high_mc_se=replicate_q[:, 1].std(ddof=1),
                endpoint_low_mc_range_95_low=np.quantile(replicate_q[:, 0], 0.025),
                endpoint_low_mc_range_95_high=np.quantile(replicate_q[:, 0], 0.975),
                endpoint_high_mc_range_95_low=np.quantile(replicate_q[:, 1], 0.025),
                endpoint_high_mc_range_95_high=np.quantile(replicate_q[:, 1], 0.975),
                seed=10112028,
                secondary_resamples=5000,
            )
        )
    out = pd.DataFrame(rows)
    csv(out, "10_effect_interval_mc_assessment.csv")
    return out


def m2_review():
    transition = read("03_correction_m2_transition_matrix.csv")
    regimes = read("03_correction_m2_regimes.csv")
    params = read("03_correction_m2_parameters.csv")
    starts = read("03_correction_m2_ten_starts.csv")
    P = transition[["Low", "Medium", "High"]].to_numpy(float)
    assert P.shape == (3, 3) and np.allclose(P.sum(axis=1), 1, atol=1e-9)
    assert regimes.sd.is_monotonic_increasing
    row = params.loc[params.parameter.eq("p[2->0]")].iloc[0]
    assert np.isclose(P[2, 0], row.estimate, atol=1e-25) and pd.isna(row.std_error)
    assert starts.converged.eq(True).all() and len(starts) == 10
    assert np.allclose(1 / (1 - np.diag(P)), regimes.expected_duration, atol=1e-8)
    d = pd.read_csv(ROOT / "data/processed/01_brent_complete_case.csv")
    y = d.loc[d.split.eq("train"), "brent_return_pct"].to_numpy(float)
    mod = MarkovRegression(
        y, k_regimes=3, trend="c", switching_trend=True, switching_variance=True
    )
    pmap = params.set_index("parameter").estimate.to_dict()
    saved_params = np.array([pmap[k] for k in mod.param_names])
    # Filter/covariance evaluation at the archived optimum, not re-estimation.
    res = mod.filter(saved_params, cov_type="approx")
    cov = np.asarray(res.cov_params(), float)
    assert np.isclose(res.llf, starts.log_likelihood.max(), atol=1e-8)
    assert np.isnan(res.bse[2]) and cov[2, 2] < 0
    record = dict(
        states=3,
        transition_rows="origin",
        transition_columns="destination",
        high_to_low_probability=float(P[2, 0]),
        high_to_low_se_available=False,
        high_to_low_approx_cov_diagonal=float(cov[2, 2]),
        approx_cov_min_eigenvalue=float(np.linalg.eigvalsh((cov + cov.T) / 2).min()),
        sd_pct=regimes.sd.tolist(),
        smoothed_occupancy=regimes.mean_smoothed_occupancy.tolist(),
        converged_starts=len(starts),
        ll_spread=float(starts.log_likelihood.max() - starts.log_likelihood.min()),
    )
    (OUT / "10_m2_review.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    return record


def summaries():
    block = block_length_sensitivity()
    events, contributions, extreme = event_dependence()
    robustness_paired = robustness_paired_validation()
    robustness = robustness_comparison()
    effects = effect_interval_mc_assessment()
    m2 = m2_review()
    names = [
        "05_forecasts.csv",
        "06_wti_forecasts.csv",
        "06_transition_scenarios.csv",
        "06_effect_comparison.csv",
        "05_2007_start_validation_forecasts.csv",
        "06_gpr_lag5_calendar_days_validation_forecasts.csv",
        "06_gpr_log1p_validation_forecasts.csv",
        "06_vix_lag5_observations_validation_forecasts.csv",
        "09_vix_lag_only_validation_forecasts.csv",
        "09_gpr_7day_proxy_validation_forecasts.csv",
        "09_gap_exposure_validation_forecasts.csv",
        "06_alternative_lag_performance.csv",
        "06_early_sample_performance.csv",
        "06_gpr_transform_performance.csv",
        "09_sensitivity_transition_contrasts.csv",
        "09_vix_lag_only_validation_performance.csv",
        "09_gpr_7day_proxy_validation_performance.csv",
        "09_gap_exposure_validation_performance.csv",
        "09_parametric_bootstrap_replications.csv",
        "03_correction_m2_parameters.csv",
        "03_correction_m2_transition_matrix.csv",
    ]
    csv(
        pd.DataFrame(
            [
                dict(
                    file=x,
                    sha256=hashlib.sha256(
                        (ROOT / "results" / "tables" / x).read_bytes()
                    ).hexdigest(),
                )
                for x in names
            ]
        ),
        "10_input_hashes.csv",
    )
    manifest = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        statsmodels=statsmodels.__version__,
        lr_seed_stream_base=LR_SEED,
        block_seed_stream_base=BLOCK_SEED,
        robustness_paired_seed_base=10112029,
        effect_endpoint_seed=10112028,
        block_replications=N_BLOCK,
        block_lengths=[5, 10, 20],
        original_stage09_seed=9092026,
        original_stage09_refit_maxiter=140,
        stage10_refit_maxiter=BOOTSTRAP_MAXITER,
        stage10_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    (OUT / "10_environment.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            dict(
                block_rows=len(block),
                event_rows=len(events),
                contribution_rows=len(contributions),
                extreme_rows=len(extreme),
                robustness_rows=len(robustness),
                robustness_paired_rows=len(robustness_paired),
                effect_mc_rows=len(effects),
                m2_high_low=m2["high_to_low_probability"],
            ),
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=[
            "benchmark",
            "bootstrap",
            "bootstrap_parallel",
            "summaries",
            "replay",
            "refresh_lr_summary",
        ],
    )
    parser.add_argument("--target", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "benchmark":
        bootstrap(args.target, benchmark=True)
    elif args.mode == "bootstrap":
        bootstrap(args.target)
    elif args.mode == "bootstrap_parallel":
        bootstrap_parallel(args.target, args.workers)
    elif args.mode == "replay":
        replay_legacy_first()
    elif args.mode == "refresh_lr_summary":
        _, _, _, observed, stage09_lr = load_bootstrap_basis()
        rows = pd.read_csv(OUT / "10_lr_bootstrap_replications.csv")
        print(json.dumps(summarize_lr(rows, observed, stage09_lr), indent=2))
    else:
        summaries()


if __name__ == "__main__":
    main()
