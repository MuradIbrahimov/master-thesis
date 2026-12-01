"""Nested M4-null bootstrap for selected completed Stage 14 outer replications.

This is a computational pilot. A row is never reused as a complete p-value
until the requested number of valid inner refits is reached.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from simulate import OUT, SEED, DGP_CODES, basis, generate, old, rng_for, write_csv


def fitted_outer_null(dgp, rep):
    _, columns, fits, _, p4, p5, garch = basis()
    y, _, _, _, _ = generate(dgp, rep, fits, p4, p5, garch)
    rng = rng_for(dgp, rep, 41)
    m4 = fits["M4"]["params"]
    jitter = np.r_[
        rng.normal(0, 0.08, 4), rng.normal(0, 0.08, 2), rng.normal(0, 0.15, 2)
    ]
    r4, attempts = old._refit_sim("M4", y, columns, [m4, m4 + jitter], rep, dgp)
    if r4 is None:
        raise RuntimeError(f"Outer M4 failed: {dgp}/{rep}")
    return np.asarray(r4.params), float(r4.llf), attempts


def one_inner(task):
    dgp, rep, inner, outer_p = task
    _, columns, fits, _, _, _, _ = basis()
    draw_rng = rng_for(dgp, rep, 31, inner)
    start_rng = rng_for(dgp, rep, 41, inner + 1)
    n = len(columns["vix"][0])
    X4 = np.column_stack([np.ones(n), columns["vix"][0]])
    mod4 = MarkovRegression(
        np.zeros(n),
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X4,
    )
    raw = np.asarray(mod4.regime_transition_matrix(outer_p, exog_tvtp=X4))
    order = np.argsort(
        [outer_p[mod4.param_names.index(f"sigma2[{j}]")] for j in (0, 1)]
    )
    path = raw.transpose(2, 1, 0)[:, order][:, :, order]
    fit = dict(
        means=np.array([outer_p[mod4.param_names.index(f"const[{j}]")] for j in order]),
        variances=np.array(
            [outer_p[mod4.param_names.index(f"sigma2[{j}]")] for j in order]
        ),
    )
    y = old._simulate_markov(fit, path, draw_rng)
    jitter = np.r_[
        start_rng.normal(0, 0.08, 4),
        start_rng.normal(0, 0.08, 2),
        start_rng.normal(0, 0.15, 2),
    ]
    tic = time.perf_counter()
    r4, a4 = old._refit_sim(
        "M4", y, columns, [outer_p, outer_p + jitter], inner, f"{dgp}_{rep}_inner"
    )
    null = np.r_[outer_p[:2], 0.0, 0.0, outer_p[2:4], outer_p[4:]]
    r5, a5 = old._refit_sim(
        "M5", y, columns, [null, fits["M5"]["params"]], inner, f"{dgp}_{rep}_inner"
    )
    lr = 2 * (r5.llf - r4.llf) if r4 is not None and r5 is not None else np.nan
    valid = bool(np.isfinite(lr) and lr >= -0.02)
    return dict(
        dgp=dgp,
        replication=rep,
        inner=inner,
        return_seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},31,{inner}])",
        optimizer_seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},41,{inner + 1}])",
        valid=valid,
        lr=lr,
        ll_m4=float(r4.llf) if r4 is not None else np.nan,
        ll_m5=float(r5.llf) if r5 is not None else np.nan,
        failed_starts=sum(not a["converged"] for a in a4 + a5),
        total_starts=len(a4 + a5),
        warnings=" | ".join(str(a["warnings"]) for a in a4 + a5 if a["warnings"]),
        runtime_seconds=time.perf_counter() - tic,
    )


def run(dgps, outer_limit, inner_target, workers):
    outer = pd.read_csv(OUT / "monte_carlo_replications.csv")
    assert not outer.duplicated(["dgp", "replication"]).any()
    dest = OUT / "bootstrap_test_results.csv"
    rows = pd.read_csv(dest).to_dict("records") if dest.exists() else []
    keys = {(r["dgp"], int(r["replication"]), int(r["inner"])) for r in rows}
    for dgp in dgps:
        selected = (
            outer.loc[outer.dgp.eq(dgp) & outer.valid.eq(True)]
            .sort_values("replication")
            .head(outer_limit)
        )
        for record in selected.itertuples():
            rep = int(record.replication)
            existing = pd.DataFrame(
                [r for r in rows if r["dgp"] == dgp and int(r["replication"]) == rep]
            )
            if len(existing) and int(existing.valid.sum()) >= inner_target:
                continue
            params, ll, _ = fitted_outer_null(dgp, rep)
            assert abs(ll - record.ll_m4) < 1e-5
            start = 0 if not len(existing) else int(existing.inner.max()) + 1
            # One exact batch; a later invocation resumes any invalid shortfall.
            stop = (
                start
                + inner_target
                - (int(existing.valid.sum()) if len(existing) else 0)
            )
            tasks = [
                (dgp, rep, i, params)
                for i in range(start, stop)
                if (dgp, rep, i) not in keys
            ]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(one_inner, tasks):
                    rows.append(row)
                    keys.add((dgp, rep, int(row["inner"])))
                    write_csv(
                        pd.DataFrame(rows).sort_values(["dgp", "replication", "inner"]),
                        "bootstrap_test_results.csv",
                    )
                    valid = pd.DataFrame(
                        [
                            r
                            for r in rows
                            if r["dgp"] == dgp
                            and int(r["replication"]) == rep
                            and r["valid"] == True
                        ]
                    )
                    if (
                        row["inner"] % 10 == 0
                        or len(valid) >= inner_target
                        or not row["valid"]
                    ):
                        print(
                            f"inner {dgp}/{rep}/{row['inner']}: valid={row['valid']} ({len(valid)}/{inner_target})",
                            flush=True,
                        )
            if len(valid) < inner_target:
                print(
                    f"Incomplete inner bootstrap for {dgp}/{rep}: {len(valid)}/{inner_target}",
                    flush=True,
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgps", default="A")
    ap.add_argument("--outer-limit", type=int, default=1)
    ap.add_argument("--inner-target", type=int, default=49)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    run(args.dgps.split(","), args.outer_limit, args.inner_target, args.workers)


if __name__ == "__main__":
    main()
