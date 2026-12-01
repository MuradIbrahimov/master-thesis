"""Independent Stage 14B numerical verification, separate from summary code.

Uses saved fitted parameters, direct logits and an analytic delta gradient.
For new replications it reevaluates the approximate-Hessian covariance at the
saved parameters; this performs no optimization or new simulation fitting.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from simulate import OUT, DGP_CODES, SEED, basis

_BASIS = None


def init_worker():
    global _BASIS
    _BASIS = basis()


def direct_returns(dgp, rep, fits, p4, p5):
    """Independent Markov generator following the fixed Stage 14 seed map."""
    rng = np.random.default_rng(
        np.random.SeedSequence([SEED, DGP_CODES[dgp], rep, 11, 0])
    )
    path = p5 if dgp == "D" else p4
    fit = fits["M5"] if dgp == "D" else fits["M4"]
    n = len(path)
    states = np.empty(n, dtype=int)
    p01 = float(path[0, 0, 1])
    p10 = float(path[0, 1, 0])
    states[0] = int(rng.random() < p01 / (p01 + p10))
    u = rng.random(n)
    for t in range(1, n):
        states[t] = int(u[t] < path[t, states[t - 1], 1])
    if dgp == "B":
        z = rng.standard_t(5, n) * math.sqrt(3 / 5)
    elif dgp == "B8":
        z = rng.standard_t(8, n) * math.sqrt(6 / 8)
    else:
        z = rng.standard_normal(n)
    y = fit["means"][states] + np.sqrt(fit["variances"][states]) * z
    if dgp == "E":
        mask = rng.random(n) < 0.005
        shock = rng.choice([-1, 1], n) * 8 * math.sqrt(float(fit["variances"][1]))
        y = y + np.where(mask, shock, 0)
    return y


def direct_effect(p, names, columns):
    low_raw = int(np.argmin([p[names.index(f"sigma2[{i}]")] for i in (0, 1)]))
    high_raw = 1 - low_raw
    origin = low_raw
    coeff = np.array([p[names.index(f"p[{origin}->0].tvtp{j}")] for j in range(3)])
    g = columns["gpr"][0]
    v = columns["vix"][0]
    g10, g90 = np.quantile(g, [0.1, 0.9])
    vm = float(np.median(v))
    x10 = np.array([1.0, g10, vm])
    x90 = np.array([1.0, g90, vm])
    s10 = expit(coeff @ x10)
    s90 = expit(coeff @ x90)
    sign = 1.0 if high_raw == 0 else -1.0
    # high probability = s when raw destination 0 is high, otherwise 1-s.
    p10 = float(s10 if high_raw == 0 else 1 - s10)
    p90 = float(s90 if high_raw == 0 else 1 - s90)
    effect = 100 * (p90 - p10)
    gradient = np.zeros(len(p))
    d10 = sign * s10 * (1 - s10)
    d90 = sign * s90 * (1 - s90)
    for j in range(3):
        gradient[names.index(f"p[{origin}->0].tvtp{j}")] = 100 * (
            d90 * x90[j] - d10 * x10[j]
        )
    return float(effect), gradient, p10, p90


def verify_one(task):
    dgp, rep, params, expected, expected_cov = task
    _, columns, fits, _, p4, p5, _ = _BASIS
    y = direct_returns(dgp, rep, fits, p4, p5)
    n = len(y)
    p = np.array([v for _, v in params], dtype=float)
    names = [name for name, _ in params]
    X = np.column_stack([np.ones(n), columns["gpr"][0], columns["vix"][0]])
    model = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X,
    )
    if names != list(model.param_names):
        return dict(
            dgp=dgp,
            replication=rep,
            status="FAIL",
            error="parameter names/order mismatch",
        )
    effect, gradient, p10, p90 = direct_effect(p, names, columns)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.filter(p, cov_type="approx")
        cov = np.asarray(result.cov_params(), dtype=float)
    eig = np.linalg.eigvalsh((cov + cov.T) / 2)
    condition = float(np.linalg.cond((cov + cov.T) / 2))
    delta = float(gradient @ cov @ gradient)
    se = math.sqrt(delta) if delta > 0 and np.isfinite(delta) else math.nan
    lo, hi = effect - 1.96 * se, effect + 1.96 * se
    tests = dict(
        effect=abs(effect - expected["estimate_pp"]) < 1e-5,
        p10=abs(p10 - expected["fitted_p10"]) < 1e-8,
        p90=abs(p90 - expected["fitted_p90"]) < 1e-8,
        likelihood=abs(float(result.llf) - expected["ll_m5"]) < 1e-5,
        se=abs(se - expected["se_pp"]) < 0.02
        if expected["se_pp"] is not None
        else not np.isfinite(se),
        low=abs(lo - expected["ci95_low"]) < 0.04
        if expected["ci95_low"] is not None
        else not np.isfinite(lo),
        high=abs(hi - expected["ci95_high"]) < 0.04
        if expected["ci95_high"] is not None
        else not np.isfinite(hi),
        coverage=(lo <= expected["true_pp"] <= hi) == expected["covers"]
        if expected["covers"] is not None
        else True,
    )
    if expected_cov is not None:
        if pd.notna(expected_cov.get("covariance_condition")):
            tests["covariance_condition"] = abs(
                condition - expected_cov["covariance_condition"]
            ) < 0.02 * max(1.0, abs(condition))
        if pd.notna(expected_cov.get("covariance_min_eigenvalue")):
            tests["covariance_min_eigenvalue"] = abs(
                float(eig.min()) - expected_cov["covariance_min_eigenvalue"]
            ) < 0.02 * max(1.0, abs(float(eig.min())))
        tests["covariance_psd_flag"] = bool(
            eig.min() < -1e-8 * max(1.0, abs(eig.max()))
        ) == bool(expected_cov["covariance_non_psd"])
    return dict(
        dgp=dgp,
        replication=rep,
        status="PASS" if all(tests.values()) else "FAIL",
        tests=tests,
        effect_error=effect - expected["estimate_pp"],
        ll_error=float(result.llf) - expected["ll_m5"],
        se_error=se - expected["se_pp"] if expected["se_pp"] is not None else None,
        low_error=lo - expected["ci95_low"]
        if expected["ci95_low"] is not None
        else None,
        high_error=hi - expected["ci95_high"]
        if expected["ci95_high"] is not None
        else None,
        warning_count=len(caught),
    )


def row(status, check, observed, expected, detail=""):
    return dict(
        status=status, check=check, observed=observed, expected=expected, detail=detail
    )


def verify(max_reps=None, workers=12):
    entries = []
    outer = pd.read_csv(OUT / "outer_replications_400.csv")
    coverage = pd.read_csv(OUT / "coverage_400.csv").set_index("dgp")
    bias = pd.read_csv(OUT / "bias_rmse_400.csv").set_index("dgp")
    compare = pd.read_csv(OUT / "dgp_comparisons.csv").set_index("comparison")
    params = pd.read_csv(OUT / "fitted_parameters_400.csv")
    cov = pd.read_csv(OUT / "covariance_diagnostics.csv")
    boundary = pd.read_csv(OUT / "boundary_diagnostics.csv")
    old_outer = pd.read_csv(OUT / "monte_carlo_replications.csv")
    old_interval = pd.read_csv(OUT / "interval_replications.csv")
    _, columns, fits, _, _, _, _ = basis()
    gq = np.quantile(columns["gpr"][0], [0.1, 0.5, 0.9])
    vq = np.quantile(columns["vix"][0], [0.1, 0.5, 0.9])
    parameter_groups = {
        (d, int(r), m): dict(zip(group.parameter, group.estimate.to_numpy(float)))
        for (d, r, m), group in params.groupby(["dgp", "replication", "model"])
    }
    entries.append(
        row(
            "PASS" if not outer.duplicated(["dgp", "replication"]).any() else "FAIL",
            "unique outer keys",
            len(outer),
            len(outer),
        )
    )
    entries.append(
        row(
            "PASS"
            if not params.duplicated(["dgp", "replication", "model", "parameter"]).any()
            else "FAIL",
            "unique parameter keys",
            len(params),
            len(params),
        )
    )
    new_count = int(outer.source.eq("stage14b_new").sum())
    entries.append(
        row(
            "PASS" if len(params) == 18 * new_count else "FAIL",
            "all new M4/M5 parameter vectors saved",
            len(params),
            18 * new_count,
        )
    )
    entries.append(
        row(
            "PASS" if len(cov) == len(outer) else "FAIL",
            "one covariance diagnostic per replication",
            len(cov),
            len(outer),
        )
    )
    entries.append(
        row(
            "PASS" if len(boundary) == 4 * len(outer) else "FAIL",
            "four transition diagnostics per replication",
            len(boundary),
            4 * len(outer),
        )
    )
    boundary_tested = 0
    boundary_fail = 0
    boundary_examples = []
    for b in boundary.loc[boundary.diagnostics_status.eq("available")].itertuples():
        pmap = parameter_groups.get((b.dgp, int(b.replication), b.model))
        if pmap is None:
            boundary_fail += 1
            continue
        origin = int(b.raw_origin)
        coeff = [
            pmap[f"p[{origin}->0].tvtp{j}"] for j in range(2 if b.model == "M4" else 3)
        ]

        def high(g, v):
            eta = coeff[0] + coeff[-1] * v + (coeff[1] * g if b.model == "M5" else 0.0)
            s = expit(eta)
            return float(s if int(b.high_raw_state) == 0 else 1 - s)

        expected_g = np.array([high(v, vq[1]) for v in gq])
        expected_v = np.array([high(gq[1], v) for v in vq])
        observed_g = np.array([b.gpr_p10_high, b.gpr_p50_high, b.gpr_p90_high], float)
        observed_v = np.array([b.vix_p10_high, b.vix_p50_high, b.vix_p90_high], float)
        stream_g = (
            columns["gpr"][0] if b.model == "M5" else np.zeros(len(columns["vix"][0]))
        )
        eta = (
            coeff[0]
            + coeff[-1] * columns["vix"][0]
            + (coeff[1] * stream_g if b.model == "M5" else 0.0)
        )
        pzero = expit(eta)
        minimum = float(min(np.min(pzero), np.min(1 - pzero)))
        representative = np.r_[expected_g, expected_v]
        ok = (
            np.max(np.abs(expected_g - observed_g)) < 1e-8
            and np.max(np.abs(expected_v - observed_v)) < 1e-8
            and abs(minimum - b.min_observed_any_destination) < 1e-8
            and (minimum < 0.001) == bool(b.near_boundary_observed)
            and (np.min(np.minimum(representative, 1 - representative)) < 0.001)
            == bool(b.near_boundary_representative)
        )
        boundary_tested += 1
        boundary_fail += int(not ok)
        if not ok and len(boundary_examples) < 5:
            boundary_examples.append(
                dict(
                    dgp=b.dgp,
                    replication=b.replication,
                    model=b.model,
                    origin=origin,
                    gpr_max_error=float(np.max(np.abs(expected_g - observed_g))),
                    vix_max_error=float(np.max(np.abs(expected_v - observed_v))),
                    min_error=minimum - b.min_observed_any_destination,
                    expected_representative=bool(
                        np.min(np.minimum(representative, 1 - representative)) < 0.001
                    ),
                    saved_representative=bool(b.near_boundary_representative),
                )
            )
    entries.append(
        row(
            "PASS" if boundary_fail == 0 else "FAIL",
            "representative and observed transition boundary calculations",
            boundary_tested - boundary_fail,
            boundary_tested,
            json.dumps(boundary_examples),
        )
    )
    for dgp, g in outer.groupby("dgp"):
        reps = sorted(g.replication.astype(int).tolist())
        entries.append(
            row(
                "PASS" if reps == list(range(len(reps))) else "FAIL",
                f"{dgp} contiguous unique replications",
                len(reps),
                len(reps),
            )
        )
        if dgp in ("A", "B", "D", "E"):
            entries.append(
                row(
                    "PASS" if len(g) == 400 else "UNRESOLVED",
                    f"{dgp} 400-target completion",
                    len(g),
                    400,
                )
            )
        n = len(g)
        estimated = g.loc[g.valid.eq(True) & np.isfinite(g.estimate_pp)]
        ci = estimated.loc[estimated.interval_valid.eq(True)]
        if not len(ci):
            continue
        k = int(ci.covers.astype(bool).sum())
        z = 1.959963984540054
        den = 1 + z * z / len(ci)
        center = (k / len(ci) + z * z / (2 * len(ci))) / den
        half = (
            z
            / den
            * math.sqrt(
                (k / len(ci)) * (1 - k / len(ci)) / len(ci) + z * z / (4 * len(ci) ** 2)
            )
        )
        calculated = dict(
            estimated_valid=len(estimated),
            interval_valid=len(ci),
            covers=k,
            coverage=k / len(ci),
            wilson95_low=center - half,
            wilson95_high=center + half,
        )
        for key, val in calculated.items():
            saved = float(coverage.loc[dgp, key])
            entries.append(
                row(
                    "PASS" if abs(saved - val) < 1e-8 else "FAIL",
                    f"{dgp} {key}",
                    val,
                    saved,
                )
            )
        error = (estimated.estimate_pp - estimated.true_pp).to_numpy(float)
        values = dict(
            mean_bias_pp=float(error.mean()),
            bias_mcse_pp=float(error.std(ddof=1) / math.sqrt(len(error))),
            rmse_pp=float(np.sqrt(np.mean(error**2))),
        )
        for key, val in values.items():
            saved = float(bias.loc[dgp, key])
            entries.append(
                row(
                    "PASS" if abs(saved - val) < 1e-8 else "FAIL",
                    f"{dgp} {key}",
                    val,
                    saved,
                )
            )
        arithmetic = (
            np.max(np.abs(g.bias_pp - (g.estimate_pp - g.true_pp))) < 1e-8
            and np.max(np.abs(g.squared_error_pp2 - (g.estimate_pp - g.true_pp) ** 2))
            < 1e-7
            and np.max(np.abs(ci.ci95_low - (ci.estimate_pp - 1.96 * ci.se_pp))) < 1e-7
            and np.max(np.abs(ci.ci95_high - (ci.estimate_pp + 1.96 * ci.se_pp))) < 1e-7
            and bool(
                (
                    ci.covers.astype(bool)
                    == ((ci.ci95_low <= ci.true_pp) & (ci.true_pp <= ci.ci95_high))
                ).all()
            )
        )
        entries.append(
            row(
                "PASS" if arithmetic else "FAIL",
                f"{dgp} per-rep bias/squared-error/CI arithmetic",
                len(g),
                len(g),
            )
        )
        pilot = g.loc[g.replication.lt(30)].set_index("replication")
        archived = old_outer.loc[old_outer.dgp.eq(dgp)].set_index("replication")
        matched = all(
            np.allclose(pilot[x], archived[y], atol=1e-8)
            for x, y in (
                ("estimate_pp", "estimated_contrast_pp"),
                ("ll_m4", "ll_m4"),
                ("ll_m5", "ll_m5"),
            )
        )
        ci_archive = old_interval.loc[old_interval.dgp.eq(dgp)].set_index("replication")
        if len(ci_archive):
            matched &= bool(np.allclose(pilot.ci95_low, ci_archive.ci95_low, atol=1e-8))
        else:
            # Stage 14 did not calculate B8 pilot delta intervals. Keep those
            # completed outer fits, and mark their interval fields unavailable.
            matched &= bool(pilot.ci95_low.isna().all())
        entries.append(
            row("PASS" if matched else "FAIL", f"{dgp} pilot unchanged", len(pilot), 30)
        )
        seed_ok = True
        for r in g.itertuples():
            prefix = f"SeedSequence([{SEED},{DGP_CODES[dgp]},{int(r.replication)}"
            seed_ok &= r.return_seed_stream == prefix + ",11,0])"
            seed_ok &= r.optimizer_seed_stream == prefix + ",41,0])"
        entries.append(
            row("PASS" if seed_ok else "FAIL", f"{dgp} seed map", len(g), len(g))
        )
    # Direct logits recover the true D effect without calling transition_contrast.
    p = np.asarray(fits["M5"]["params"])
    names = list(fits["M5"]["model"].param_names)
    true, _, _, _ = direct_effect(p, names, columns)
    saved_true = float(bias.loc["D", "true_contrast_pp"])
    entries.append(
        row(
            "PASS" if abs(true - saved_true) < 1e-8 else "FAIL",
            "true D contrast",
            true,
            saved_true,
        )
    )
    entries.append(
        row(
            "PASS"
            if all(
                abs(float(bias.loc[d, "true_contrast_pp"])) < 1e-12
                for d in ("A", "B", "E")
            )
            else "FAIL",
            "null true contrasts",
            0,
            0,
        )
    )
    # Independent resampling, not the summarize400 bootstrap_metric function.
    resamples = {}
    for dgp in ("A", "B", "D", "E", "B8"):
        if dgp not in set(outer.dgp):
            continue
        g = outer.loc[outer.dgp.eq(dgp) & outer.valid.eq(True)]
        g_interval = g.loc[g.interval_valid.eq(True)]
        error = (g.estimate_pp - g.true_pp).to_numpy(float)
        cover = g_interval.covers.astype(bool).to_numpy(float)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 400, DGP_CODES[dgp]]))
        draw = rng.integers(0, len(g), size=(5000, len(g)))
        rmse = np.sqrt((error[draw] ** 2).mean(axis=1))
        if len(cover) == len(g):
            c = cover[draw].mean(axis=1)
        else:
            cover_rng = np.random.default_rng(
                np.random.SeedSequence([SEED, 401, DGP_CODES[dgp]])
            )
            cover_draw = cover_rng.integers(0, len(cover), size=(5000, len(cover)))
            c = cover[cover_draw].mean(axis=1)
        resamples[dgp] = (rmse, c)
        lo, hi = np.quantile(rmse, [0.025, 0.975])
        entries.append(
            row(
                "PASS"
                if abs(lo - bias.loc[dgp, "rmse_bootstrap95_low"]) < 1e-8
                and abs(hi - bias.loc[dgp, "rmse_bootstrap95_high"]) < 1e-8
                else "FAIL",
                f"{dgp} RMSE bootstrap bounds",
                f"{lo},{hi}",
                f"{bias.loc[dgp, 'rmse_bootstrap95_low']},{bias.loc[dgp, 'rmse_bootstrap95_high']}",
            )
        )
    for target in ("B", "E"):
        if target not in resamples:
            continue
        ar, ac = resamples["A"]
        tr, tc = resamples[target]
        rdiff = tr - ar
        cdiff = tc - ac
        direct_rmse = (
            bias.loc[target, "rmse_complete_interval_sample_pp"]
            - bias.loc["A", "rmse_complete_interval_sample_pp"]
        )
        direct_coverage = (
            coverage.loc[target, "coverage"] - coverage.loc["A", "coverage"]
        )
        entries.append(
            row(
                "PASS"
                if abs(direct_rmse - compare.loc[target + "-A", "rmse_difference_pp"])
                < 1e-8
                else "FAIL",
                f"{target}-A RMSE point difference",
                direct_rmse,
                compare.loc[target + "-A", "rmse_difference_pp"],
            )
        )
        entries.append(
            row(
                "PASS"
                if abs(
                    direct_coverage - compare.loc[target + "-A", "coverage_difference"]
                )
                < 1e-8
                else "FAIL",
                f"{target}-A coverage point difference",
                direct_coverage,
                compare.loc[target + "-A", "coverage_difference"],
            )
        )
        for stem, draw in (("rmse_difference", rdiff), ("coverage_difference", cdiff)):
            lo, hi = np.quantile(draw, [0.025, 0.975])
            saved_lo = compare.loc[target + "-A", stem + "_bootstrap95_low"]
            saved_hi = compare.loc[target + "-A", stem + "_bootstrap95_high"]
            entries.append(
                row(
                    "PASS"
                    if abs(lo - saved_lo) < 1e-8 and abs(hi - saved_hi) < 1e-8
                    else "FAIL",
                    f"{target}-A {stem} interval",
                    f"{lo},{hi}",
                    f"{saved_lo},{saved_hi}",
                )
            )
    tasks = []
    index = outer.set_index(["dgp", "replication"])
    cov_index = cov.set_index(["dgp", "replication"])
    for (dgp, rep), grp in params.loc[params.model.eq("M5")].groupby(
        ["dgp", "replication"]
    ):
        if max_reps is not None and int(rep) >= max_reps:
            continue
        spec = list(zip(grp.parameter.tolist(), grp.estimate.to_numpy(float)))
        record = index.loc[(dgp, rep)].to_dict()
        expected_cov = (
            cov_index.loc[(dgp, rep)].to_dict()
            if (dgp, rep) in cov_index.index
            else None
        )
        tasks.append((dgp, int(rep), spec, record, expected_cov))
    detail = []
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as pool:
        for result in pool.map(verify_one, tasks):
            detail.append(result)
            if len(detail) % 100 == 0:
                print(
                    f"verified fitted covariance {len(detail)}/{len(tasks)}", flush=True
                )
    pd.DataFrame(
        [{**d, "tests": json.dumps(d.get("tests", {}))} for d in detail]
    ).to_csv(OUT / "verification_400_replications.csv", index=False)
    failures = [d for d in detail if d["status"] != "PASS"]
    for failed in failures:
        entries.append(
            row(
                "FAIL",
                f"fitted verification {failed['dgp']}/{failed['replication']}",
                json.dumps(failed.get("tests", {})),
                "all checks true",
                json.dumps(failed),
            )
        )
    entries.append(
        row(
            "PASS" if not failures else "FAIL",
            "fitted logits, likelihood and analytic delta intervals",
            len(detail) - len(failures),
            len(detail),
            json.dumps(failures[:5]),
        )
    )
    if len(detail) < len(outer.loc[outer.source.eq("stage14b_new")]):
        entries.append(
            row(
                "UNRESOLVED",
                "full fitted-parameter verification",
                len(detail),
                len(outer.loc[outer.source.eq("stage14b_new")]),
            )
        )
    pilot_missing = len(outer.loc[outer.source.eq("stage14_pilot_saved")])
    entries.append(
        row(
            "UNRESOLVED",
            "pilot full covariance matrices not archived",
            pilot_missing,
            0,
            "pilot interval endpoints and aggregate arithmetic verified; no pilot fits restarted",
        )
    )
    frame = pd.DataFrame(entries)
    frame.to_csv(OUT / "verification_400.csv", index=False)
    print(frame.status.value_counts().to_dict())
    return not frame.status.eq("FAIL").any()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-reps", type=int)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    raise SystemExit(0 if verify(args.max_reps, args.workers) else 1)


if __name__ == "__main__":
    main()
