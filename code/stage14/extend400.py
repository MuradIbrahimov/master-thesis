"""Stage 14B exploratory 400-replication effect/coverage extension.

The Stage 14 pilot was inspected before this extension. Pilot fits are imported
from immutable ledgers; only replication IDs 30..399 are simulated and fitted.
Each new replication has one atomic JSON checkpoint, enabling exact resumption.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import chi2

from simulate import (
    OUT,
    DGP_CODES,
    SEED,
    basis,
    generate,
    old,
    rng_for,
    transition_contrast,
)

CHECKPOINTS = OUT / "checkpoints_400"
DGPS = ("A", "B", "D", "E")
TARGET = 400
_BASIS = None


def init_worker():
    global _BASIS
    _BASIS = basis()


def probabilities(result, columns, model, order):
    """Return long-form transition diagnostics in economic low/high ordering."""
    p = np.asarray(result.params)
    names = result.model.param_names
    n = len(columns["gpr"][0])
    g = columns["gpr"][0]
    v = columns["vix"][0]
    qg = np.quantile(g, [0.1, 0.5, 0.9])
    qv = np.quantile(v, [0.1, 0.5, 0.9])
    if model == "M4":
        X = np.column_stack([np.ones(n), v])
    else:
        X = np.column_stack([np.ones(n), g, v])
    raw = np.asarray(result.model.regime_transition_matrix(p, exog_tvtp=X))
    P = raw.transpose(2, 1, 0)[:, order][:, :, order]
    assert P.shape == (n, 2, 2) and np.allclose(P.sum(axis=2), 1, atol=1e-9)
    assert np.isfinite(P).all() and P.min() >= -1e-10 and P.max() <= 1 + 1e-10
    output = []
    for origin in (0, 1):
        raw_origin = int(order[origin])
        coefficient_prefix = f"p[{raw_origin}->0].tvtp"
        coeff = [
            float(p[names.index(coefficient_prefix + str(j))])
            for j in range(X.shape[1])
        ]

        def high(xg, xv):
            x = np.array([[1.0, xv]]) if model == "M4" else np.array([[1.0, xg, xv]])
            matrix = np.asarray(result.model.regime_transition_matrix(p, exog_tvtp=x))[
                :, :, 0
            ].T
            return float(matrix[order[origin], order[1]])

        gscenario = [high(x, qv[1]) for x in qg]
        vscenario = [high(qg[1], x) for x in qv]
        representative = np.r_[gscenario, vscenario]
        output.append(
            dict(
                model=model,
                economic_origin=origin,
                raw_origin=raw_origin,
                raw_logit_destination=0,
                low_raw_state=int(order[0]),
                high_raw_state=int(order[1]),
                intercept_to_raw0=coeff[0],
                gpr_coefficient_to_raw0=coeff[1] if model == "M5" else None,
                vix_coefficient_to_raw0=coeff[-1],
                gpr_p10_high=gscenario[0],
                gpr_p50_high=gscenario[1],
                gpr_p90_high=gscenario[2],
                vix_p10_high=vscenario[0],
                vix_p50_high=vscenario[1],
                vix_p90_high=vscenario[2],
                min_observed_any_destination=float(P[:, origin, :].min()),
                max_observed_any_destination=float(P[:, origin, :].max()),
                near_boundary_observed=bool(
                    P[:, origin, :].min() < 0.001 or P[:, origin, :].max() > 0.999
                ),
                near_boundary_representative=bool(
                    np.min(np.minimum(representative, 1 - representative)) < 0.001
                ),
                diagnostics_status="available",
            )
        )
    return output


def interval_and_covariance(result, columns, true):
    """Same approximate-Hessian and central-difference delta convention as pilot."""
    p = np.asarray(result.params).copy()
    effect = transition_contrast(result, columns)[0]
    record = dict(
        model="M5",
        n_parameters=len(p),
        covariance_status="unavailable",
        covariance_missing_count=None,
        covariance_nonfinite=False,
        covariance_non_psd=False,
        covariance_min_eigenvalue=None,
        covariance_max_eigenvalue=None,
        covariance_condition=None,
        delta_variance=None,
        delta_se_pp=None,
        ci95_low=None,
        ci95_high=None,
        interval_width_pp=None,
        interval_extreme_gt20pp=None,
        interval_covers=None,
        estimated_contrast_pp=effect,
        true_contrast_pp=true,
        error="",
    )
    try:
        approx = result.model.filter(p, cov_type="approx")
        cov = np.asarray(approx.cov_params(), dtype=float)
        if cov.shape != (len(p), len(p)):
            raise ValueError(f"covariance shape {cov.shape}")
        missing = int(np.isnan(cov).sum())
        record["covariance_missing_count"] = missing
        record["covariance_nonfinite"] = bool(not np.isfinite(cov).all())
        if record["covariance_nonfinite"]:
            raise ValueError("nonfinite covariance")
        symmetric = (cov + cov.T) / 2
        eig = np.linalg.eigvalsh(symmetric)
        record["covariance_min_eigenvalue"] = float(eig.min())
        record["covariance_max_eigenvalue"] = float(eig.max())
        record["covariance_condition"] = float(np.linalg.cond(symmetric))
        record["covariance_non_psd"] = bool(
            eig.min() < -1e-8 * max(1.0, abs(eig.max()))
        )
        record["covariance_status"] = (
            "available_non_psd" if record["covariance_non_psd"] else "available_psd"
        )
        gradient = np.empty(len(p))
        for j in range(len(p)):
            step = 1e-5 * max(1.0, abs(p[j]))
            plus = p.copy()
            minus = p.copy()
            plus[j] += step
            minus[j] -= step
            ep = transition_contrast(
                result.model.filter(plus, cov_type="none"), columns
            )[0]
            em = transition_contrast(
                result.model.filter(minus, cov_type="none"), columns
            )[0]
            gradient[j] = (ep - em) / (2 * step)
        variance = float(gradient @ cov @ gradient)
        record["delta_variance"] = variance
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(f"invalid delta variance {variance}")
        se = math.sqrt(variance)
        lo, hi = effect - 1.96 * se, effect + 1.96 * se
        record.update(
            delta_se_pp=se,
            ci95_low=lo,
            ci95_high=hi,
            interval_width_pp=hi - lo,
            interval_extreme_gt20pp=bool(hi - lo > 20),
            interval_covers=bool(lo <= true <= hi),
        )
    except Exception as exc:
        record["error"] = repr(exc)
    return record


def one(task):
    dgp, rep = task
    assert rep >= 30
    _, columns, fits, _, p4, p5, garch = _BASIS
    y, states, _, _, contamination = generate(dgp, rep, fits, p4, p5, garch)
    rng = rng_for(dgp, rep, 41)
    m4 = fits["M4"]["params"]
    jitter = np.r_[
        rng.normal(0, 0.08, 4), rng.normal(0, 0.08, 2), rng.normal(0, 0.15, 2)
    ]
    tic = time.perf_counter()
    r4, a4 = old._refit_sim("M4", y, columns, [m4, m4 + jitter], rep, dgp)
    r5, a5 = old._refit_sim(
        "M5",
        y,
        columns,
        [old._embedded_null(fits["M4"]), fits["M5"]["params"]],
        rep,
        dgp,
    )
    ll4 = float(r4.llf) if r4 is not None else math.nan
    ll5 = float(r5.llf) if r5 is not None else math.nan
    lr = 2 * (ll5 - ll4)
    valid = bool(np.isfinite(lr) and lr >= -0.02)
    true = transition_contrast(fits["M5"]["result"], columns)[0] if dgp == "D" else 0.0
    estimate, plo, phi = (
        transition_contrast(r5, columns)
        if r5 is not None
        else (math.nan, math.nan, math.nan)
    )
    boundary = []
    legacy_boundary = False
    reordering = False
    for model, result in (("M4", r4), ("M5", r5)):
        if result is None:
            continue
        p = np.asarray(result.params)
        names = result.model.param_names
        order = np.argsort([p[names.index(f"sigma2[{i}]")] for i in (0, 1)])
        reordering |= bool(not np.array_equal(order, [0, 1]))
        raw = np.asarray(result.regime_transition)
        legacy_boundary |= bool(raw.min() < 0.001 or raw.max() > 0.999)
        boundary.extend(probabilities(result, columns, model, order))
    covariance = (
        interval_and_covariance(r5, columns, true)
        if r5 is not None
        else dict(model="M5", covariance_status="fit_failed", error="M5 fit failed")
    )
    row = dict(
        dgp=dgp,
        replication=rep,
        source="stage14b_new",
        n=len(y),
        return_seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},11,0])",
        optimizer_seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},41,0])",
        valid=valid,
        ll_m4=ll4,
        ll_m5=ll5,
        lr=lr,
        chi2_p=chi2.sf(max(lr, 0), 2) if valid else math.nan,
        estimate_pp=estimate,
        true_pp=true,
        bias_pp=estimate - true if np.isfinite(estimate) else math.nan,
        squared_error_pp2=(estimate - true) ** 2 if np.isfinite(estimate) else math.nan,
        fitted_p10=plo,
        fitted_p90=phi,
        se_pp=covariance.get("delta_se_pp"),
        ci95_low=covariance.get("ci95_low"),
        ci95_high=covariance.get("ci95_high"),
        covers=covariance.get("interval_covers"),
        width_pp=covariance.get("interval_width_pp"),
        interval_valid=bool(covariance.get("delta_se_pp") is not None),
        boundary_full_path=legacy_boundary,
        label_reordering=reordering,
        contamination_count=len(contamination),
        runtime_seconds=time.perf_counter() - tic,
        failed_starts=sum(not a["converged"] for a in a4 + a5),
        total_starts=len(a4 + a5),
        warning_count=sum(bool(a["warnings"]) for a in a4 + a5),
        fit_error_count=sum(bool(a["error"]) for a in a4 + a5),
    )
    parameters = {
        model: dict(
            names=list(result.model.param_names),
            values=np.asarray(result.params).tolist(),
        )
        for model, result in (("M4", r4), ("M5", r5))
        if result is not None
    }
    return dict(
        row=row,
        boundary=boundary,
        covariance=covariance,
        parameters=parameters,
        attempts=a4 + a5,
        contamination=contamination,
    )


def checkpoint_path(dgp, rep):
    return CHECKPOINTS / f"{dgp}_{rep:04d}.json"


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def run(dgps, target, workers):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    pilot = pd.read_csv(OUT / "monte_carlo_replications.csv")
    intervals = pd.read_csv(OUT / "interval_replications.csv")
    for dgp in dgps:
        assert pilot.loc[pilot.dgp.eq(dgp), "replication"].tolist() == list(
            range(30)
        ), dgp
        if dgp != "B8":
            assert intervals.loc[intervals.dgp.eq(dgp), "replication"].tolist() == list(
                range(30)
            ), dgp
        else:
            # The B8 pilot saved outer estimates, but did not run delta intervals.
            assert intervals.loc[intervals.dgp.eq(dgp), "replication"].empty
    tasks = [
        (dgp, rep)
        for rep in range(30, target)
        for dgp in dgps
        if not checkpoint_path(dgp, rep).exists()
    ]
    print(
        f"new tasks={len(tasks)} existing checkpoints={len(dgps) * (target - 30) - len(tasks)}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for result, task in zip(pool.map(one, tasks), tasks):
            dgp, rep = task
            target_path = checkpoint_path(dgp, rep)
            temp = target_path.with_suffix(".json.tmp")
            temp.write_text(
                json.dumps(json_safe(result), allow_nan=False) + "\n", encoding="utf-8"
            )
            os.replace(temp, target_path)
            row = result["row"]
            print(
                f"{dgp}/{rep} valid={row['valid']} interval={row['interval_valid']} sec={row['runtime_seconds']:.1f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dgps", default="A,B,D,E")
    ap.add_argument("--target", type=int, default=400)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    requested = tuple(args.dgps.split(","))
    assert set(requested).issubset({"A", "B", "D", "E", "B8"})
    run(requested, args.target, args.workers)


if __name__ == "__main__":
    main()
