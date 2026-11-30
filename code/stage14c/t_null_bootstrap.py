"""Bounded M4-t-null parametric LR bootstrap, separate from Gaussian Stage 10."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage14"))
from simulate import SEED  # noqa: E402
from oil_models import samples  # noqa: E402
from student_t_markov import design, fit  # noqa: E402

OUT = ROOT / "results/14c_heavy_tail"
CHECK = OUT / "bootstrap_checkpoints"


def saved_theta(benchmark, model):
    table = pd.read_csv(OUT / "student_t_model_parameters.csv")
    g = table.loc[table.benchmark.eq(benchmark) & table.model.eq(model + "-t")]
    return g.loc[~g.parameter.eq("df"), "estimate"].to_numpy(float)


def embedded_null(theta4):
    # M4-t order: low[intercept,VIX], high[intercept,VIX], means, log variances, log(df-2).
    return np.r_[theta4[0], 0.0, theta4[1], theta4[2], 0.0, theta4[3], theta4[4:]]


def simulate(theta, x, rng):
    n = len(x)
    k = x.shape[1]
    p01 = expit(x @ theta[:k])
    p11 = expit(x @ theta[k : 2 * k])
    states = np.empty(n, dtype=np.int8)
    states[0] = int(rng.random() < p01[0] / (p01[0] + 1 - p11[0]))
    u = rng.random(n)
    for t in range(1, n):
        states[t] = int(u[t] < (p01[t] if states[t - 1] == 0 else p11[t]))
    nu = 2 + math.exp(theta[-1])
    mu = theta[2 * k : 2 * k + 2]
    v0 = math.exp(theta[2 * k + 2])
    variances = np.array([v0, v0 * math.exp(theta[2 * k + 3])])
    z = rng.standard_t(nu, n) * math.sqrt((nu - 2) / nu)
    return mu[states] + np.sqrt(variances[states]) * z


def one(task):
    benchmark, draw = task
    train, _, response, _, scaled, _ = samples(benchmark)
    x4 = design(scaled["gpr"], scaled["vix"], "M4")
    x5 = design(scaled["gpr"], scaled["vix"], "M5")
    theta4 = saved_theta(benchmark, "M4")
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [SEED, 14, 3, 1 if benchmark == "Brent" else 2, draw, 31]
        )
    )
    y = simulate(theta4, x4, rng)
    base = SEED + (1 if benchmark == "Brent" else 2) * 100000 + draw * 2
    r4 = fit(
        y,
        x4,
        "M4",
        theta4,
        df="estimated",
        starts=2,
        maxiter=200,
        seed=base,
        compute_covariance=False,
    )
    r5 = fit(
        y,
        x5,
        "M5",
        embedded_null(theta4),
        df="estimated",
        starts=2,
        maxiter=200,
        seed=base + 1,
        compute_covariance=False,
    )
    valid = bool(
        r4["valid"]
        and r5["valid"]
        and np.isfinite(r4["llf"])
        and np.isfinite(r5["llf"])
        and 2 * (r5["llf"] - r4["llf"]) >= -0.02
    )
    return dict(
        benchmark=benchmark,
        draw=draw,
        valid=valid,
        lr=float(2 * (r5["llf"] - r4["llf"])) if r4["valid"] and r5["valid"] else None,
        ll_m4=float(r4["llf"]) if r4["valid"] else None,
        ll_m5=float(r5["llf"]) if r5["valid"] else None,
        m4_converged=sum(a["converged"] for a in r4["attempts"]),
        m5_converged=sum(a["converged"] for a in r5["attempts"]),
        m4_warnings=[a["warnings"] for a in r4["attempts"] if a["warnings"]],
        m5_warnings=[a["warnings"] for a in r5["attempts"] if a["warnings"]],
        return_seed=f"SeedSequence([{SEED},14,3,{1 if benchmark == 'Brent' else 2},{draw},31])",
        optimizer_seed_base=base,
    )


def run(draws, workers):
    CHECK.mkdir(parents=True, exist_ok=True)
    tasks = [
        (b, i)
        for b in ("Brent", "WTI")
        for i in range(draws)
        if not (CHECK / f"{b}_{i:03d}.json").exists()
    ]
    print(f"new t-null bootstrap draws={len(tasks)}", flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row, task in zip(pool.map(one, tasks), tasks):
                b, i = task
                target = CHECK / f"{b}_{i:03d}.json"
                temp = target.with_suffix(".json.tmp")
                temp.write_text(
                    json.dumps(row, allow_nan=False) + "\n", encoding="utf-8"
                )
                os.replace(temp, target)
                if i % 10 == 0 or not row["valid"]:
                    print(b, i, "valid", row["valid"], flush=True)
    summarize(draws)


def summarize(draws):
    nested = pd.read_csv(OUT / "gpr_nested_model_comparison.csv")
    rows = []
    summary = []
    for benchmark in ("Brent", "WTI"):
        obs = float(
            nested.loc[
                nested.benchmark.eq(benchmark) & nested.family.eq("Student-t"), "lr"
            ].iloc[0]
        )
        items = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(CHECK.glob(f"{benchmark}_*.json"))
        ]
        rows.extend(items)
        good = [r for r in items if r["valid"] and r["draw"] < draws]
        count = len(good)
        exceed = sum(r["lr"] >= obs for r in good)
        completed = count >= draws
        p = (exceed + 1) / (count + 1) if completed else math.nan
        summary.append(
            dict(
                benchmark=benchmark,
                observed_lr=obs,
                target_valid=draws,
                attempted=len([r for r in items if r["draw"] < draws]),
                valid=count,
                invalid=len([r for r in items if r["draw"] < draws]) - count,
                exceedances=exceed,
                add_one_p=p,
                status="complete_conditional_pilot"
                if completed
                else "incomplete_no_pvalue",
            )
        )
    pd.DataFrame(rows).to_csv(
        OUT / "student_t_null_bootstrap_draws.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(summary).to_csv(
        OUT / "student_t_null_bootstrap_summary.csv", index=False, float_format="%.12g"
    )
    nested.loc[nested.family.eq("Student-t"), "student_t_null_bootstrap_status"] = [
        next(r["status"] for r in summary if r["benchmark"] == b)
        for b in nested.loc[nested.family.eq("Student-t"), "benchmark"]
    ]
    nested["student_t_null_bootstrap_p"] = [
        next(r["add_one_p"] for r in summary if r["benchmark"] == row.benchmark)
        if row.family == "Student-t"
        else math.nan
        for row in nested.itertuples()
    ]
    nested["student_t_null_bootstrap_valid_draws"] = [
        next(r["valid"] for r in summary if r["benchmark"] == row.benchmark)
        if row.family == "Student-t"
        else math.nan
        for row in nested.itertuples()
    ]
    nested.to_csv(
        OUT / "gpr_nested_model_comparison.csv", index=False, float_format="%.12g"
    )
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=99)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run(args.draws, args.workers)
