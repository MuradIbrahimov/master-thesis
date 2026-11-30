"""Paired B-DGP Student-t estimator experiment with per-replication checkpoints."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage14"))
from simulate import basis, generate, SEED  # noqa: E402
from student_t_markov import design, from_statsmodels, fit, delta  # noqa: E402

OUT = ROOT / "results/14c_heavy_tail"
CHECK = OUT / "simulation_checkpoints"


def one(rep):
    _, cols, fits, _, p4, p5, garch = basis()
    y, *_ = generate("B", rep, fits, p4, p5, garch)
    x = design(cols["gpr"][0], cols["vix"][0], "M5")
    initial = from_statsmodels(fits["M5"], "M5")
    fixed = fit(y, x, "M5", initial, df=5.0, starts=2, seed=SEED + rep + 14000)
    estimated = fit(
        y,
        x,
        "M5",
        fixed["theta"] if fixed["valid"] else initial,
        df="estimated",
        starts=2,
        seed=SEED + rep + 15000,
    )
    rows = []
    for label, item in (("t_fixed_true_df5", fixed), ("t_estimated_df", estimated)):
        if not item["valid"]:
            rows.append(
                dict(
                    replication=rep,
                    estimator=label,
                    valid=False,
                    attempts=item["attempts"],
                )
            )
            continue
        interval = (
            delta(item["theta"], item["covariance"], x, "M5", "gpr_entry")
            if item["covariance_valid"]
            else {}
        )
        low = interval.get("low_pp", math.nan)
        high = interval.get("high_pp", math.nan)
        rows.append(
            dict(
                replication=rep,
                estimator=label,
                valid=True,
                theta=item["theta"].tolist(),
                nu=item["nu"],
                llf=item["llf"],
                effect_pp=interval.get("effect_pp", math.nan),
                se_pp=interval.get("se_pp", math.nan),
                ci95_low=low,
                ci95_high=high,
                coverage=bool(low <= 0 <= high)
                if np.isfinite(low) and np.isfinite(high)
                else None,
                ci_width_pp=high - low,
                covariance_valid=item["covariance_valid"],
                hessian_condition=item["hessian_condition"],
                hessian_eigen_min=item["hessian_eigen_min"],
                min_transition_probability=item["min_transition_probability"],
                representative_near=item["representative_near"],
                ll_spread=item["ll_spread"],
                attempts=item["attempts"],
            )
        )
    return rows


def run(target, workers):
    CHECK.mkdir(parents=True, exist_ok=True)
    existing = {int(p.stem.split("_")[1]) for p in CHECK.glob("B_*.json")}
    tasks = [r for r in range(target) if r not in existing]
    print(f"target={target}, saved={len(existing)}, new={len(tasks)}", flush=True)
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rows, rep in zip(pool.map(one, tasks), tasks):
                path = CHECK / f"B_{rep:03d}.json"
                temp = path.with_suffix(".json.tmp")

                def safe(value):
                    if isinstance(value, dict):
                        return {str(k): safe(v) for k, v in value.items()}
                    if isinstance(value, (list, tuple)):
                        return [safe(v) for v in value]
                    if isinstance(value, (np.bool_,)):
                        return bool(value)
                    if isinstance(value, (np.integer,)):
                        return int(value)
                    if isinstance(value, (float, np.floating)):
                        return float(value) if np.isfinite(value) else None
                    return value

                temp.write_text(
                    json.dumps(safe(rows), allow_nan=False) + "\n", encoding="utf-8"
                )
                os.replace(temp, path)
                print(
                    f"B/{rep} fixed={rows[0]['valid']} estimated={rows[1]['valid']}",
                    flush=True,
                )
    summarize(target)


def wilson(k, n):
    z = 1.959963984540054
    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z / (1 + z * z / n) * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
    )
    return center - half, center + half


def summarize(target):
    rows = []
    original = pd.read_csv(ROOT / "results/14_simulation/outer_replications_400.csv")
    base = original.loc[
        original.dgp.eq("B") & original.replication.lt(target)
    ].set_index("replication")
    for rep in range(target):
        path = CHECK / f"B_{rep:03d}.json"
        if not path.exists():
            continue
        item = base.loc[rep]
        rows.append(
            dict(
                replication=rep,
                estimator="gaussian_m5",
                valid=bool(item.valid),
                effect_pp=float(item.estimate_pp),
                se_pp=float(item.se_pp),
                ci95_low=float(item.ci95_low),
                ci95_high=float(item.ci95_high),
                coverage=bool(item.covers),
                ci_width_pp=float(item.width_pp),
                covariance_valid=bool(item.interval_valid),
                nu=math.inf,
                llf=float(item.ll_m5),
            )
        )
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    flattened = []
    for item in rows:
        copy = {k: v for k, v in item.items() if k not in ("theta", "attempts")}
        if "attempts" in item:
            copy["converged_starts"] = sum(
                bool(a["converged"]) for a in item["attempts"]
            )
            copy["total_starts"] = len(item["attempts"])
            copy["warning_count"] = sum(bool(a["warnings"]) for a in item["attempts"])
        flattened.append(copy)
    frame = pd.DataFrame(flattened).sort_values(["replication", "estimator"])
    frame.to_csv(
        OUT / "student_t_estimator_validation.csv", index=False, float_format="%.12g"
    )
    summary = []
    for label, g in frame.groupby("estimator"):
        valid = g.loc[g.valid.eq(True) & g.effect_pp.notna()]
        ci = valid.loc[valid.covariance_valid.eq(True)]
        e = valid.effect_pp.to_numpy(float)
        n = len(valid)
        nc = len(ci)
        k = int(ci.coverage.astype(bool).sum())
        lo, hi = wilson(k, nc) if nc else (math.nan, math.nan)
        summary.append(
            dict(
                estimator=label,
                requested=target,
                completed=len(g),
                valid=n,
                interval_valid=nc,
                mean_bias_pp=float(e.mean()) if n else math.nan,
                bias_mcse_pp=float(e.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan,
                rmse_pp=float(np.sqrt(np.mean(e**2))) if n else math.nan,
                coverage=k / nc if nc else math.nan,
                coverage_wilson95_low=lo,
                coverage_wilson95_high=hi,
                mean_ci_width_pp=float(ci.ci_width_pp.mean()) if nc else math.nan,
                median_ci_width_pp=float(ci.ci_width_pp.median()) if nc else math.nan,
                covariance_failures=n - nc,
                optimizer_failures=len(g) - n,
            )
        )
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 14, 14, target]))
    pivot = frame.pivot(
        index="replication", columns="estimator", values=["effect_pp", "coverage"]
    )
    paired = pivot.dropna()
    for label in ("t_fixed_true_df5", "t_estimated_df"):
        if label not in paired.effect_pp:
            continue
        a = paired.effect_pp["gaussian_m5"].to_numpy(float)
        b = paired.effect_pp[label].to_numpy(float)
        ca = paired.coverage["gaussian_m5"].to_numpy(float)
        cb = paired.coverage[label].to_numpy(float)
        idx = rng.integers(0, len(a), size=(5000, len(a)))
        d = np.sqrt(np.mean(b[idx] ** 2, axis=1)) - np.sqrt(
            np.mean(a[idx] ** 2, axis=1)
        )
        cd = np.mean(cb[idx] - ca[idx], axis=1)
        summary.append(
            dict(
                estimator=label + "_minus_gaussian_paired",
                requested=target,
                completed=len(a),
                rmse_difference_pp=float(
                    np.sqrt(np.mean(b**2)) - np.sqrt(np.mean(a**2))
                ),
                rmse_diff95_low=float(np.quantile(d, 0.025)),
                rmse_diff95_high=float(np.quantile(d, 0.975)),
                coverage_difference=float(np.mean(cb - ca)),
                coverage_diff95_low=float(np.quantile(cd, 0.025)),
                coverage_diff95_high=float(np.quantile(cd, 0.975)),
            )
        )
    pd.DataFrame(summary).to_csv(
        OUT / "simulation_estimator_comparison.csv", index=False, float_format="%.12g"
    )
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=30)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    run(args.target, args.workers)
