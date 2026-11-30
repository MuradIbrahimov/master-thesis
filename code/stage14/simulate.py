"""Stage 14 conditional Monte Carlo pilot. Writes only Stage 14 paths.

The optimizer and validity rules are imported unchanged from Stage 10.
Every row is keyed by (DGP, replication); seeds depend only on that key.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/14_simulation"
DATA = ROOT / "data/stage14"
spec = importlib.util.spec_from_file_location(
    "thesis_stage10", ROOT / "code/stage10_statistical_strengthening.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

SEED = 14112026
DGP_CODES = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "B8": 6}
CONFIG = {
    "design_fixed_before_results": True,
    "primary_n": 3699,
    "covariates": "Observed Stage 05 Brent training GPR/VIX paths, fixed and in original order",
    "models": "Gaussian two-state M4 VIX and M5 GPR+VIX; switching means and variances",
    "dgp": {
        "A": "M4 Gaussian, true GPR coefficient zero",
        "B": "M4 standardized Student-t, df=5, true GPR coefficient zero",
        "C": "stationary Student-t GARCH(1,1), df=6.2988838513, no states or GPR",
        "D": "M5 Gaussian, original-sized true GPR effect",
        "E": "M4 Gaussian plus 0.5% independent contamination, signed 8 times high-state SD",
        "B8": "prespecified sensitivity: M4 standardized Student-t, df=8",
    },
    "garch": "Original B1-t alpha=0.0382656; beta capped at 0.94; omega calibrated to training variance; burnin=2000",
    "contamination_probability": 0.005,
    "contamination_magnitude": "independent signed 8*sqrt(M4 high-state variance)",
    "outer_pilot_target_per_dgp": 30,
    "inner_pipeline_target": 49,
    "main_target_outer": 400,
    "main_target_inner_valid": 199,
    "optimizer": "Stage10 _refit_sim, 2 starts/model, maxiter=140, cov_type=none",
    "lr_validity": "both fits valid, LR finite and >= -0.02 (Stage 10)",
    "rejection": "add-one M4-null conditional parametric bootstrap p <= 0.05",
    "seed_base": SEED,
    "seed_streams": {"return": 11, "outer": 21, "inner": 31, "optimizer": 41},
}


def write_csv(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / name
    temp = target.with_suffix(target.suffix + ".tmp")
    df.to_csv(temp, index=False, float_format="%.12g")
    for attempt in range(8):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.1 * (attempt + 1))


def save_design() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "simulation_design.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == CONFIG
    else:
        path.write_text(json.dumps(CONFIG, indent=2) + "\n", encoding="utf-8")


def rng_for(dgp, rep, stream, inner=0):
    return np.random.default_rng(
        np.random.SeedSequence([SEED, DGP_CODES[dgp], rep, stream, inner])
    )


def basis():
    train, columns, fits, observed, _ = old.load_bootstrap_basis()
    assert len(train) == CONFIG["primary_n"] and train.split.eq("train").all()
    assert np.all(
        np.diff(pd.to_datetime(train.date).to_numpy()) > np.timedelta64(0, "ns")
    )
    p4 = old._sim_transition_path(fits["M4"], columns, len(train))
    p5 = old._sim_transition_path(fits["M5"], columns, len(train))
    assert np.allclose(p4.sum(axis=2), 1) and np.allclose(p5.sum(axis=2), 1)
    assert np.array_equal(fits["M4"]["order"], [0, 1])
    assert np.array_equal(fits["M5"]["order"], [0, 1])
    g = pd.read_csv(ROOT / "results/tables/03_correction_garch_t_parameters.csv")
    gp = g.set_index("parameter").estimate.to_dict()
    beta = min(float(gp["beta[1]"]), 0.94)
    alpha = float(gp["alpha[1]"])
    var_target = float(np.var(train.brent_return_pct, ddof=0))
    garch = dict(
        mu=float(gp["mu"]),
        alpha=alpha,
        beta=beta,
        omega=var_target * (1 - alpha - beta),
        nu=float(gp["nu"]),
        unconditional_variance=var_target,
        burnin=2000,
    )
    assert 0 < alpha + beta < 1 and garch["nu"] > 2 and garch["omega"] > 0
    return train, columns, fits, observed, p4, p5, garch


def markov_draw(fit, path, rng, df=None):
    n = len(path)
    states = np.empty(n, dtype=np.int8)
    p01, p10 = path[0, 0, 1], path[0, 1, 0]
    states[0] = int(rng.random() < p01 / (p01 + p10))
    u = rng.random(n)
    for t in range(1, n):
        states[t] = int(u[t] < path[t, states[t - 1], 1])
    if df is None:
        z = rng.standard_normal(n)
    else:
        z = rng.standard_t(df, n) * math.sqrt((df - 2) / df)
    y = fit["means"][states] + np.sqrt(fit["variances"][states]) * z
    return y, states, z


def garch_draw(garch, n, rng):
    burn = garch["burnin"]
    total = n + burn
    z = rng.standard_t(garch["nu"], total) * math.sqrt((garch["nu"] - 2) / garch["nu"])
    y = np.empty(total)
    h = np.empty(total)
    h[0] = garch["unconditional_variance"]
    y[0] = garch["mu"] + math.sqrt(h[0]) * z[0]
    for t in range(1, total):
        h[t] = (
            garch["omega"]
            + garch["alpha"] * (y[t - 1] - garch["mu"]) ** 2
            + garch["beta"] * h[t - 1]
        )
        y[t] = garch["mu"] + math.sqrt(h[t]) * z[t]
    return y[burn:], h[burn:], z[burn:]


def generate(dgp, rep, fits, p4, p5, garch):
    rng = rng_for(dgp, rep, 11)
    if dgp == "C":
        y, h, z = garch_draw(garch, len(p4), rng)
        return y, None, z, h, []
    fit, path = (fits["M5"], p5) if dgp == "D" else (fits["M4"], p4)
    df = 5 if dgp == "B" else 8 if dgp == "B8" else None
    y, states, z = markov_draw(fit, path, rng, df)
    contaminated = []
    if dgp == "E":
        mask = rng.random(len(y)) < CONFIG["contamination_probability"]
        shock = rng.choice([-1, 1], len(y)) * 8 * math.sqrt(fit["variances"][1])
        y = y + np.where(mask, shock, 0)
        contaminated = [
            {"index": int(i), "shock_pct": float(shock[i])}
            for i in np.flatnonzero(mask)
        ]
    return y, states, z, None, contaminated


def transition_contrast(result, columns):
    p = np.asarray(result.params)
    names = result.model.param_names
    sigma = [p[names.index(f"sigma2[{j}]")] for j in (0, 1)]
    order = np.argsort(sigma)
    g = columns["gpr"][0]
    v = columns["vix"][0]
    vref = float(np.median(v))
    probs = []
    for xg in np.quantile(g, [0.1, 0.9]):
        X = np.array([[1.0, xg, vref]])
        raw = np.asarray(result.model.regime_transition_matrix(p, exog_tvtp=X))
        P = raw[:, :, 0].T[order][:, order]
        probs.append(float(P[0, 1]))
    return 100 * (probs[1] - probs[0]), probs[0], probs[1]


def calibrate():
    save_design()
    train, columns, fits, observed, p4, p5, garch = basis()
    rows = []
    for name in ("M4", "M5"):
        fit = fits[name]
        for pname, value in zip(fit["model"].param_names, fit["params"]):
            rows.append(
                dict(
                    source="results/tables/05_fitted_parameters.csv, validation",
                    model=name,
                    parameter=pname,
                    value=float(value),
                )
            )
    for pname, value in garch.items():
        rows.append(
            dict(
                source="results/tables/03_correction_garch_t_parameters.csv; calibrated beta/omega",
                model="C",
                parameter=pname,
                value=float(value),
            )
        )
    true_effect, p10, p90 = transition_contrast(fits["M5"]["result"], columns)
    rows.extend(
        [
            dict(
                source="observed training GPR p10/p90, VIX median",
                model="D",
                parameter="true_gpr_entry_contrast_pp",
                value=true_effect,
            ),
            dict(
                source="Stage 10 saved M4/M5 fits",
                model="original",
                parameter="observed_lr",
                value=observed,
            ),
        ]
    )
    write_csv(pd.DataFrame(rows), "calibration_parameters.csv")
    return true_effect


def validate():
    true_effect = calibrate()
    _, columns, fits, _, p4, p5, garch = basis()
    rows = []

    def check(name, ok, value):
        rows.append(dict(check=name, status="PASS" if ok else "FAIL", value=value))

    check(
        "M4 transition stochastic",
        bool(np.allclose(p4.sum(axis=2), 1) and np.min(p4) >= 0),
        float(np.min(p4)),
    )
    check(
        "M5 transition stochastic",
        bool(np.allclose(p5.sum(axis=2), 1) and np.min(p5) >= 0),
        float(np.min(p5)),
    )
    check("M4 no direct GPR", bool("gpr" not in old.SPECS["M4"]), old.SPECS["M4"])
    check(
        "M5 true GPR entry contrast near original",
        bool(3.4 < true_effect < 3.8),
        true_effect,
    )
    check(
        "low/high state variances",
        bool(all(f["variances"][0] < f["variances"][1] for f in fits.values())),
        [f["variances"].tolist() for f in fits.values()],
    )
    check(
        "Student-t unit-variance formula",
        bool(abs(5 / (5 - 2) * (5 - 2) / 5 - 1) < 1e-12),
        1.0,
    )
    check(
        "GARCH stationarity",
        bool(garch["alpha"] + garch["beta"] < 1),
        garch["alpha"] + garch["beta"],
    )
    for dgp in ("A", "B", "C", "D", "E", "B8"):
        y, states, z, h, contamination = generate(dgp, 0, fits, p4, p5, garch)
        y2, states2, z2, h2, contamination2 = generate(dgp, 0, fits, p4, p5, garch)
        check(
            f"{dgp} reproducible",
            bool(
                np.array_equal(y, y2)
                and np.array_equal(z, z2)
                and contamination == contamination2
            ),
            len(y),
        )
        check(
            f"{dgp} finite", bool(np.isfinite(y).all() and np.isfinite(z).all()), len(y)
        )
        if states is not None:
            check(
                f"{dgp} states present",
                bool(
                    np.array_equal(states, states2) and set(np.unique(states)) == {0, 1}
                ),
                np.bincount(states).tolist(),
            )
            if dgp != "E":
                base = fits["M5"] if dgp == "D" else fits["M4"]
                empirical = [
                    float(np.mean((y[states == j] - base["means"][j]) ** 2))
                    for j in (0, 1)
                ]
                check(
                    f"{dgp} state innovation variances",
                    bool(
                        all(
                            abs(empirical[j] / base["variances"][j] - 1) < 0.25
                            for j in (0, 1)
                        )
                    ),
                    empirical,
                )
        else:
            check("C has no latent states", states is None, "none")
            check(
                "C GARCH recursion",
                bool(
                    np.allclose(
                        h[1:],
                        garch["omega"]
                        + garch["alpha"] * (y[:-1] - garch["mu"]) ** 2
                        + garch["beta"] * h[:-1],
                    )
                ),
                float(np.min(h)),
            )
    write_csv(pd.DataFrame(rows), "simulator_validation.csv")
    assert all(row["status"] == "PASS" for row in rows), rows
    return rows


def fit_outer(task):
    dgp, rep = task
    _, columns, fits, observed, p4, p5, garch = basis()
    y, states, z, h, contaminated = generate(dgp, rep, fits, p4, p5, garch)
    rng = rng_for(dgp, rep, 41)
    m4 = fits["M4"]["params"]
    jitter = np.r_[
        rng.normal(0, 0.08, 4), rng.normal(0, 0.08, 2), rng.normal(0, 0.15, 2)
    ]
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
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
    contrast, plo, phi = (
        transition_contrast(r5, columns)
        if r5 is not None
        else (math.nan, math.nan, math.nan)
    )
    true_contrast = (
        transition_contrast(fits["M5"]["result"], columns)[0] if dgp == "D" else 0.0
    )
    boundary = False
    ordering = False
    for r in (r4, r5):
        if r is None:
            continue
        p = np.asarray(r.params)
        names = r.model.param_names
        order = np.argsort([p[names.index(f"sigma2[{i}]")] for i in (0, 1)])
        ordering |= bool(not np.array_equal(order, [0, 1]))
        path = np.asarray(r.regime_transition)
        boundary |= bool(np.min(path) < 0.001 or np.max(path) > 0.999)
    accuracy = brier = math.nan
    if dgp == "D" and r5 is not None and states is not None:
        order = np.argsort(
            [r5.params[r5.model.param_names.index(f"sigma2[{i}]")] for i in (0, 1)]
        )
        filtered = np.asarray(r5.filtered_marginal_probabilities)[:, order[1]]
        predicted = np.asarray(r5.predicted_marginal_probabilities)[:, order[1]]
        accuracy = float(np.mean((filtered >= 0.5) == states))
        brier = float(np.mean((predicted - states) ** 2))
    row = dict(
        dgp=dgp,
        replication=rep,
        seed_stream=f"SeedSequence([{SEED},{DGP_CODES[dgp]},{rep},...])",
        n=len(y),
        valid=valid,
        ll_m4=ll4,
        ll_m5=ll5,
        lr=lr,
        chi2_p=chi2.sf(max(lr, 0), 2) if valid else math.nan,
        estimated_contrast_pp=contrast,
        true_contrast_pp=true_contrast,
        fitted_p10=plo,
        fitted_p90=phi,
        boundary=boundary,
        label_reordering=ordering,
        filtered_state_accuracy=accuracy,
        predictive_state_brier=brier,
        contamination_count=len(contaminated),
        runtime_seconds=time.perf_counter() - start,
        warnings=" | ".join(str(w.message) for w in caught),
        failed_starts=sum(not a["converged"] for a in a4 + a5),
        total_starts=len(a4 + a5),
    )
    attempts = [dict(dgp=dgp, **a) for a in a4 + a5]
    return row, attempts, contaminated


def run_outer(target: int, dgps: list[str], workers: int) -> None:
    validate()
    DATA.mkdir(parents=True, exist_ok=True)
    path = OUT / "monte_carlo_replications.csv"
    prior = pd.read_csv(path) if path.exists() else pd.DataFrame()
    completed = set(zip(prior.dgp, prior.replication)) if len(prior) else set()
    tasks = [(d, i) for d in dgps for i in range(target) if (d, i) not in completed]
    rows = prior.to_dict("records") if len(prior) else []
    diagnostics_path = OUT / "optimizer_diagnostics.csv"
    diag = (
        pd.read_csv(diagnostics_path).to_dict("records")
        if diagnostics_path.exists()
        else []
    )
    contaminations_path = DATA / "contamination_events.csv"
    contamination_rows = (
        pd.read_csv(contaminations_path).to_dict("records")
        if contaminations_path.exists()
        else []
    )
    if tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for row, attempts, contaminated in pool.map(fit_outer, tasks):
                rows.append(row)
                diag.extend(attempts)
                contamination_rows.extend(
                    dict(dgp=row["dgp"], replication=row["replication"], **item)
                    for item in contaminated
                )
                write_csv(
                    pd.DataFrame(rows).sort_values(["dgp", "replication"]),
                    "monte_carlo_replications.csv",
                )
                write_csv(pd.DataFrame(diag), "optimizer_diagnostics.csv")
                if contamination_rows:
                    tmp = contaminations_path.with_suffix(".tmp")
                    pd.DataFrame(contamination_rows).to_csv(tmp, index=False)
                    os.replace(tmp, contaminations_path)
                print(
                    f"outer {row['dgp']} {row['replication']}: LR={row['lr']:.4f}, valid={row['valid']}, sec={row['runtime_seconds']:.1f}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["validate", "outer"])
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--dgps", default="A,B,D,C,E")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "validate":
        rows = validate()
        print(f"Simulator checks: {len(rows)} passed")
    else:
        run_outer(args.target, args.dgps.split(","), args.workers)


if __name__ == "__main__":
    main()
