"""Conditional parametric nested-LR bootstrap for the pinned Stage 11A sample.

The observed exogenous path is fixed. Each simulated return path is refit with
two starts per model; every attempt, warning and elapsed time is saved. This
program can resume a partially completed replication ledger.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, chi2
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage11a_ovx"
SPECS = {
    "M4_new": ("vix",),
    "M5_new": ("vix", "gpr"),
    "M6_new": ("vix", "ovx"),
    "M7_new": ("vix", "ovx", "gpr"),
}
PAIRS = {
    "H6": ("M4_new", "M6_new"),
    "H7": ("M6_new", "M7_new"),
    "OVX_beyond_GPR": ("M5_new", "M7_new"),
}
SEED = 1112027
MAXITER = 180


def load(oil, pair):
    train = pd.read_csv(OUT / f"11a_{oil}_matched_sample.csv")
    train = train.loc[train.split.eq("train")].reset_index(drop=True)
    scales = pd.read_csv(OUT / f"11a_{oil}_scaling.csv")
    scales = scales.loc[scales.case.eq(f"{oil}_validation")].set_index("predictor")
    pars = pd.read_csv(OUT / f"11a_{oil}_parameters.csv")
    pars = pars.loc[pars.case.eq(f"{oil}_validation")]
    fits = {}
    for name in PAIRS[pair]:
        spec = SPECS[name]
        X = np.column_stack(
            [np.ones(len(train))]
            + [
                (train[f"{key}_lag"] - scales.loc[key, "mean"]) / scales.loc[key, "sd"]
                for key in spec
            ]
        )
        mod = MarkovRegression(
            train.return_pct.to_numpy(float),
            k_regimes=2,
            trend="c",
            switching_trend=True,
            switching_variance=True,
            exog_tvtp=X,
        )
        pmap = pars.loc[pars.model.eq(name)].set_index("parameter").estimate
        p = np.array([pmap.loc[k] for k in mod.param_names], float)
        ll = mod.loglike(p)
        fit_row = (
            pd.read_csv(OUT / f"11a_{oil}_model_fit.csv")
            .set_index(["case", "model"])
            .loc[(f"{oil}_validation", name)]
        )
        assert abs(ll - fit_row.llf) < 0.002
        fits[name] = dict(X=X, params=p, names=list(mod.param_names), llf=ll)
    restricted, full = PAIRS[pair]
    observed = 2 * (fits[full]["llf"] - fits[restricted]["llf"])
    assert observed >= -0.02
    return train, fits, observed


def transitions(fit):
    X, p, names = fit["X"], fit["params"], fit["names"]
    cols = []
    for i in (0, 1):
        z = sum(
            p[names.index(f"p[{i}->0].tvtp{j}")] * X[:, j] for j in range(X.shape[1])
        )
        cols.append(1 / (1 + np.exp(-z)))
    low = np.column_stack(cols)
    P = np.stack([low, 1 - low], axis=2)
    assert np.allclose(P.sum(axis=2), 1, atol=1e-10)
    return P


def embedded_start(restricted, full):
    rm = dict(zip(restricted["names"], restricted["params"]))
    return np.array([rm.get(k, 0.0) for k in full["names"]], float)


def simulate(fit, P, rng):
    pmap = dict(zip(fit["names"], fit["params"]))
    p01, p10 = P[0, 0, 1], P[0, 1, 0]
    high = p01 / (p01 + p10)
    states = np.empty(len(P), int)
    states[0] = rng.choice(2, p=[1 - high, high])
    for t in range(1, len(P)):
        states[t] = rng.choice(2, p=P[t, states[t - 1]])
    means = np.array([pmap[f"const[{j}]"] for j in (0, 1)])
    sd = np.sqrt([pmap[f"sigma2[{j}]"] for j in (0, 1)])
    return rng.normal(means[states], sd[states])


def fit_sim(y, X, name, starts, rep, oil, pair):
    mod = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X,
    )
    attempts = []
    good = []
    for index, start in enumerate(starts):
        tic = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = mod.fit(
                    start_params=start,
                    transformed=True,
                    em_iter=0,
                    search_reps=0,
                    maxiter=MAXITER,
                    disp=False,
                    cov_type="none",
                )
            pmap = dict(zip(mod.param_names, res.params))
            valid = bool(
                res.mle_retvals.get("converged", False)
                and np.isfinite(res.llf)
                and np.isfinite(res.params).all()
                and pmap["sigma2[0]"] > 0
                and pmap["sigma2[1]"] > 0
            )
            if valid:
                raw = np.asarray(res.regime_transition)
                valid = bool(
                    np.isfinite(raw).all()
                    and raw.min() >= -1e-10
                    and raw.max() <= 1 + 1e-10
                    and np.allclose(raw.sum(axis=0), 1, atol=1e-8)
                )
            if valid:
                good.append(float(res.llf))
            attempts.append(
                dict(
                    oil=oil,
                    pair=pair,
                    replication=rep,
                    model=name,
                    start=index,
                    valid=valid,
                    llf=float(res.llf),
                    iterations=str(res.mle_retvals.get("iterations", "")),
                    warnings=" | ".join(
                        f"{w.category.__name__}:{w.message}" for w in caught
                    ),
                    error="",
                    runtime_seconds=time.perf_counter() - tic,
                )
            )
        except Exception as exc:
            attempts.append(
                dict(
                    oil=oil,
                    pair=pair,
                    replication=rep,
                    model=name,
                    start=index,
                    valid=False,
                    llf=np.nan,
                    iterations="",
                    warnings="",
                    error=repr(exc),
                    runtime_seconds=time.perf_counter() - tic,
                )
            )
    return max(good) if good else np.nan, attempts


def one(task):
    oil, pair, rep, fits, P, observed = task
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [SEED, 0 if oil == "brent" else 1, list(PAIRS).index(pair), rep]
        )
    )
    tic = time.perf_counter()
    r, f = PAIRS[pair]
    y = simulate(fits[r], P, rng)
    base = fits[r]["params"]
    jitter = base.copy()
    ntrans = 2 * fits[r]["X"].shape[1]
    jitter[:ntrans] += rng.normal(0, 0.08, ntrans)
    jitter[ntrans : ntrans + 2] += rng.normal(0, 0.15, 2)
    llr, a1 = fit_sim(y, fits[r]["X"], r, [base, jitter], rep, oil, pair)
    llf, a2 = fit_sim(
        y,
        fits[f]["X"],
        f,
        [embedded_start(fits[r], fits[f]), fits[f]["params"]],
        rep,
        oil,
        pair,
    )
    lr = 2 * (llf - llr) if np.isfinite(llf) and np.isfinite(llr) else np.nan
    valid = bool(np.isfinite(lr) and lr >= -0.02)
    row = dict(
        oil=oil,
        pair=pair,
        replication=rep,
        valid=valid,
        ll_restricted=llr,
        ll_full=llf,
        lr=lr,
        exceeded=bool(valid and lr >= observed),
        runtime_seconds=time.perf_counter() - tic,
        seed_components=f"{SEED}|{0 if oil == 'brent' else 1}|{list(PAIRS).index(pair)}|{rep}",
    )
    return row, a1 + a2


def summarize(oil, pair, observed, rows, attempts, target):
    data = pd.DataFrame(rows).sort_values("replication")
    att = pd.DataFrame(attempts).sort_values(["replication", "model", "start"])
    data.to_csv(
        OUT / f"11a_{oil}_{pair}_lr_bootstrap_replications.csv",
        index=False,
        float_format="%.12g",
    )
    att.to_csv(
        OUT / f"11a_{oil}_{pair}_lr_bootstrap_fit_attempts.csv",
        index=False,
        float_format="%.12g",
    )
    good = data.loc[data.valid]
    n = len(good)
    tail = int(good.exceeded.sum())
    p = (tail + 1) / (n + 1) if n else np.nan
    mc = np.sqrt(p * (1 - p) / (n + 1)) if n else np.nan
    ci = (
        (
            (0.0 if tail == 0 else beta.ppf(0.025, tail, n - tail + 1)),
            (1.0 if tail == n else beta.ppf(0.975, tail + 1, n - tail)),
        )
        if n
        else (np.nan, np.nan)
    )
    result = dict(
        oil=oil,
        pair=pair,
        restricted=PAIRS[pair][0],
        full=PAIRS[pair][1],
        target_valid=target,
        attempted=len(data),
        valid=n,
        failed=len(data) - n,
        observed_lr=observed,
        exceedances=tail,
        add_one_p=p,
        mc_se=mc,
        binomial_ci95_low=ci[0],
        binomial_ci95_high=ci[1],
        nominal_chi2_p=chi2.sf(max(observed, 0), 2),
        lr_p50=float(good.lr.quantile(0.5)) if n else np.nan,
        lr_p95=float(good.lr.quantile(0.95)) if n else np.nan,
        runtime_sum_seconds=float(data.runtime_seconds.sum()),
    )
    pd.DataFrame([result]).to_csv(
        OUT / f"11a_{oil}_{pair}_lr_bootstrap_summary.csv",
        index=False,
        float_format="%.12g",
    )
    return result


def run(oil, pair, target, workers, batch):
    _, fits, observed = load(oil, pair)
    r, _ = PAIRS[pair]
    P = transitions(fits[r])
    path = OUT / f"11a_{oil}_{pair}_lr_bootstrap_replications.csv"
    apath = OUT / f"11a_{oil}_{pair}_lr_bootstrap_fit_attempts.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    attempts = pd.read_csv(apath).to_dict("records") if apath.exists() else []
    assert len({int(x["replication"]) for x in rows}) == len(rows)
    next_rep = max((int(x["replication"]) for x in rows), default=-1) + 1
    while sum(bool(x["valid"]) for x in rows) < target and next_rep < target + max(
        100, int(0.2 * target)
    ):
        ids = list(range(next_rep, next_rep + batch))
        next_rep += len(ids)
        tasks = [(oil, pair, i, fits, P, observed) for i in ids]
        if workers == 1:
            out = list(map(one, tasks))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                out = list(pool.map(one, tasks))
        for row, att in out:
            rows.append(row)
            attempts.extend(att)
        result = summarize(oil, pair, observed, rows, attempts, target)
        print(json.dumps(result), flush=True)
    result = summarize(oil, pair, observed, rows, attempts, target)
    if result["valid"] < target:
        raise RuntimeError(f"Target valid not attained: {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("oil", choices=["brent", "wti"])
    parser.add_argument("pair", choices=list(PAIRS))
    parser.add_argument("--target", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    run(args.oil, args.pair, args.target, args.workers, args.batch)
