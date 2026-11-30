"""Pilot delta-method interval coverage for simulated Markov transition effects."""

from __future__ import annotations

import argparse
import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from simulate import OUT, basis, generate, old, transition_contrast, write_csv


def one(task):
    dgp, rep = task
    _, columns, fits, _, p4, p5, garch = basis()
    y, _, _, _, _ = generate(dgp, rep, fits, p4, p5, garch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r5, attempts = old._refit_sim(
            "M5",
            y,
            columns,
            [old._embedded_null(fits["M4"]), fits["M5"]["params"]],
            rep,
            dgp,
        )
        if r5 is None:
            return dict(dgp=dgp, replication=rep, valid=False, error="M5 fit failed")
        # At the same fitted parameters, request the Stage 09 numerical Hessian
        # covariance convention. No additional parameter optimization occurs.
        try:
            approximate = r5.model.filter(r5.params, cov_type="approx")
            cov = np.asarray(approximate.cov_params())
            p = np.asarray(r5.params).copy()
            effect = transition_contrast(r5, columns)[0]
            gradient = np.empty(len(p))
            for j in range(len(p)):
                step = 1e-5 * max(1.0, abs(p[j]))
                plus = p.copy()
                minus = p.copy()
                plus[j] += step
                minus[j] -= step
                ep = transition_contrast(
                    r5.model.filter(plus, cov_type="none"), columns
                )[0]
                em = transition_contrast(
                    r5.model.filter(minus, cov_type="none"), columns
                )[0]
                gradient[j] = (ep - em) / (2 * step)
            variance = float(gradient @ cov @ gradient)
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError(f"invalid delta variance {variance}")
            se = math.sqrt(variance)
            true = (
                transition_contrast(fits["M5"]["result"], columns)[0]
                if dgp == "D"
                else 0.0
            )
            lo, hi = effect - 1.96 * se, effect + 1.96 * se
            return dict(
                dgp=dgp,
                replication=rep,
                valid=True,
                estimate_pp=effect,
                true_pp=true,
                se_pp=se,
                ci95_low=lo,
                ci95_high=hi,
                covers=bool(lo <= true <= hi),
                width_pp=hi - lo,
                warning_count=len(caught),
                error="",
            )
        except Exception as exc:
            return dict(
                dgp=dgp,
                replication=rep,
                valid=False,
                error=repr(exc),
                warning_count=len(caught),
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgps", default="A,B,D,E")
    ap.add_argument("--target", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    path = OUT / "interval_replications.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    keys = {(r["dgp"], int(r["replication"])) for r in rows}
    outer = pd.read_csv(OUT / "monte_carlo_replications.csv")
    tasks = [
        (d, int(rep))
        for d in args.dgps.split(",")
        for rep in range(args.target)
        if (d, rep) not in keys
        and bool(
            outer.loc[outer.dgp.eq(d) & outer.replication.eq(rep), "valid"].iloc[0]
        )
    ]
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(one, tasks):
                rows.append(row)
                write_csv(
                    pd.DataFrame(rows).sort_values(["dgp", "replication"]),
                    "interval_replications.csv",
                )
                print(
                    f"CI {row['dgp']}/{row['replication']}: valid={row['valid']}",
                    flush=True,
                )
    group = []
    for d, frame in pd.DataFrame(rows).groupby("dgp"):
        good = frame.loc[frame.valid.eq(True)]
        if len(good):
            n = len(good)
            k = int(good.covers.sum())
            z = 1.959963984540054
            den = 1 + z * z / n
            center = (k / n + z * z / (2 * n)) / den
            half = z / den * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
            group.append(
                dict(
                    dgp=d,
                    attempted=len(frame),
                    valid=len(good),
                    failed=len(frame) - len(good),
                    coverage=float(good.covers.mean()),
                    coverage_wilson95_low=center - half,
                    coverage_wilson95_high=center + half,
                    mean_width_pp=float(good.width_pp.mean()),
                    method="Stage 09 approximate-Hessian delta, unadjusted 95%",
                )
            )
    if group:
        write_csv(pd.DataFrame(group), "confidence_interval_coverage.csv")


if __name__ == "__main__":
    main()
