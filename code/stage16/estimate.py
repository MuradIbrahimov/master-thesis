"""Deterministic multistart MS-GARCH estimates and atomic checkpoints."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import tempfile
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit

from model import PERSISTENCE_CAP, TERMS, canonical, evaluate, expand, limits, names
from validate import OUT, ROOT

sys.path.insert(0, str(ROOT / "code/stage15"))
from audit_forecasts import MARKETS, panel

SEED = 161129
OPTIONS = dict(maxiter=700, ftol=3e-12, gtol=1e-7, maxls=40, maxcor=15)
KKT_TOL = 8e-5  # max projected gradient of negative log likelihood per observation
BOUND_TOL = 2e-5
WINDOWS = {"primary": (2000, 2015), "short": (2007, 2015), "through2019": (2000, 2019)}
PREDICTORS = {"vix": "vix_lag1_observation", "gpr": "gpr_lag1_calendar_day"}
FAMILIES = {"G": False, "T": True}
BASE_STARTS = 8
CACHE_SCHEMA = 1


def sample(market, window):
    data = panel(market)
    start, end = WINDOWS[window]
    train = data.loc[data.date.dt.year.between(start, end)]
    scaling = {
        p: (train[c].mean(), train[c].std(ddof=0)) for p, c in PREDICTORS.items()
    }
    return data, train, scaling


def design(frame, scaling, spec):
    z = [np.ones(len(frame))]
    for p in TERMS[spec]:
        mu, sd = scaling[p]
        z.append((frame[PREDICTORS[p]].to_numpy() - mu) / sd)
    return np.ascontiguousarray(np.column_stack(z), dtype=float)


def check_path(path):
    return (
        path.size > 0
        and np.isfinite(path).all()
        and (path[:, 2:4] > 0).all()
        and ((path[:, [0, 1, 5, 6]] >= 0) & (path[:, [0, 1, 5, 6]] <= 1)).all()
    )


def boundary(p, bound):
    return np.minimum(p - bound[:, 0], bound[:, 1] - p) <= BOUND_TOL


def projected_gradient(p, grad, bound):
    active_lower = (p - bound[:, 0] < 1e-7) & (grad > 0)
    active_upper = (bound[:, 1] - p < 1e-7) & (grad < 0)
    return np.max(np.abs(np.where(active_lower | active_upper, 0.0, grad)))


def initial_values(y, spec, student, seed, warm, n_starts):
    k = 1 + len(TERMS[spec])
    rng = np.random.default_rng(seed)
    estimates = [(name, np.asarray(value).copy()) for name, value in warm]
    v = max(np.var(y), 0.15)
    mu = float(np.mean(y))
    grid = [
        (0.035, 0.96, 0.48, 2.3, 0.85, 0.90, 0.12, 0.15),
        (0.17, 0.97, 0.36, 1.8, 0.72, 0.96, 0.22, 0.13),
        (0.09, 0.85, 0.60, 2.6, 0.95, 0.55, 0.06, 0.55),
        (0.04, 0.70, 0.75, 2.8, 0.98, 0.33, 0.055, 0.68),
        (0.23, 0.74, 0.67, 1.63, 0.965, 0.96, 0.07, 0.11),
        (0.32, 0.55, 0.49, 2.05, 0.98, 0.985, 0.10, 0.16),
        (0.05, 0.985, 0.55, 1.53, 0.48, 0.975, 0.28, 0.077),
        (0.11, 0.89, 0.72, 3.01, 0.97, 0.96, 0.08, 0.40),
    ]
    for i, (a, b, lo, hi, p0, p1, f0, f1) in enumerate(grid[:n_starts]):
        transition = np.zeros((2, k))
        transition[:, 0] = logit([a, b])
        if k > 1:
            transition[:, 1:] = rng.normal(0, 0.25, (2, k - 1))
        basic = np.r_[
            transition.ravel(),
            mu + rng.normal(0, 0.08),
            np.log(v * lo),
            p0,
            f0,
            mu + rng.normal(0, 0.13),
            np.log(v * hi),
            p1,
            f1,
        ]
        estimates.append(
            (
                f"grid_{i}",
                np.r_[basic, np.log([3.0, 5.0, 9.0, 15.0][i % 4])]
                if student
                else basic,
            )
        )
    return estimates


def fit(
    y,
    x,
    spec,
    student,
    seed,
    warm=(),
    n_starts=BASE_STARTS,
    options=None,
    polish=True,
    prior=(),
    persistence_cap=PERSISTENCE_CAP,
):
    k = x.shape[1]
    bound = limits(k, student, cap=persistence_cap)
    pname = names(k, TERMS[spec], student)
    opts = OPTIONS if options is None else options

    def objective(par):
        ll, grad, _ = evaluate(y, x, par, student)
        return -ll / len(y), -grad / len(y)

    guesses = initial_values(y, spec, student, seed, warm, n_starts)
    records = list(prior)

    def attempt(label, first, rescale):
        start = time.perf_counter()
        first = np.clip(first, bound[:, 0] + 1e-8, bound[:, 1] - 1e-8)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if rescale:
                _, base_grad = objective(first)
                curvature = np.empty(len(first))
                for j in range(len(first)):
                    delta = np.zeros(len(first))
                    delta[j] = (
                        (-1 if first[j] > bound[j].mean() else 1)
                        * 1e-5
                        * max(1.0, abs(first[j]))
                    )
                    curvature[j] = (
                        objective(first + delta)[1][j] - base_grad[j]
                    ) / delta[j]
                units = np.clip(
                    1 / np.sqrt(np.maximum(np.abs(curvature), 0.01)), 0.001, 10
                )

                def transformed(q):
                    f, g = objective(first + units * q)
                    return f, units * g

                result = minimize(
                    transformed,
                    np.zeros_like(first),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=(bound - first[:, None]) / units[:, None],
                    options={**opts, "maxiter": 2400, "ftol": 5e-14, "gtol": 1e-8},
                )
                fitted = first + units * result.x
            else:
                result = minimize(
                    objective,
                    first,
                    jac=True,
                    method="L-BFGS-B",
                    bounds=bound,
                    options=opts,
                )
                fitted = result.x
        theta = canonical(fitted, k)
        ll, grad, path = evaluate(y, x, theta, student, keep=True)
        kkt = projected_gradient(theta, -grad / len(y), bound)
        valid = bool(
            result.success and np.isfinite(ll) and check_path(path) and kkt <= KKT_TOL
        )
        records.append(
            dict(
                start=label,
                optimizer_success=bool(result.success),
                valid=valid,
                llf=float(ll),
                projected_grad=float(kkt),
                iterations=int(result.nit),
                evaluations=int(result.nfev),
                elapsed_seconds=time.perf_counter() - start,
                warnings=" | ".join(str(w.message) for w in caught),
                message=str(result.message),
                boundary=" | ".join(np.array(pname)[boundary(theta, bound)]),
                high_filtered=float(path[:, 1].mean()),
                crossing_fraction=float((path[:, 2] > path[:, 3]).mean()),
                initial=first.tolist(),
                theta=theta.tolist(),
            )
        )

    for label, first in guesses:
        attempt(label, first, False)
    if polish and records:
        valid_ll = max((r["llf"] for r in records if r["valid"]), default=-np.inf)
        rejected = [r for r in records if not r["valid"] and r["llf"] > valid_ll + 0.01]
        ordered = sorted(rejected, key=lambda v: (-v["llf"], v["projected_grad"]))
        for i, p in enumerate(ordered[:2]):
            attempt(f"curvature_polish_{i}_{p['start']}", np.array(p["theta"]), True)
    candidates = [r for r in records if r["valid"]]
    best = max(candidates, key=lambda r: r["llf"]) if candidates else None
    return dict(
        seed=seed,
        attempted=len(records),
        valid_count=len(candidates),
        best=best,
        attempts=records,
    )


def checkpoint_path(market, window, spec, family):
    return OUT / "checkpoints" / f"{market}_{window}_{spec}-{family}.json"


def save_checkpoint(path: Path, result: dict) -> None:
    """Write a complete record before atomically replacing the destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json.dumps(result, indent=2) + "\n")
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def existing(market: str, window: str, spec: str, family: str) -> dict | None:
    """Read archived or new fits for evidence replay."""
    path = checkpoint_path(market, window, spec, family)
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return record


def fingerprint(y: np.ndarray, x: np.ndarray) -> str:
    """Keep the original input digest reproducible by the independent verifier."""
    return hashlib.sha256(y.tobytes() + x.tobytes()).hexdigest()


@lru_cache(maxsize=1)
def source_versions() -> dict[str, str]:
    sources = (
        Path(__file__),
        Path(__file__).with_name("model.py"),
        ROOT / "code/stage15/audit_forecasts.py",
    )
    return {
        path.name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in sources
    }


def configuration_fingerprint(spec: str, family: str, window: str) -> str:
    """Identify the model, starting grid, optimizer, bounds and numerical stack."""
    configuration = {
        "schema": CACHE_SCHEMA,
        "specification": spec,
        "family": family,
        "student": FAMILIES[family],
        "window": WINDOWS[window],
        "terms": TERMS[spec],
        "predictors": PREDICTORS,
        "optimizer": OPTIONS,
        "persistence_cap": PERSISTENCE_CAP,
        "kkt_tolerance": KKT_TOL,
        "bound_tolerance": BOUND_TOL,
        "base_starts": BASE_STARTS,
        "seed": SEED,
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "numba", "pandas")
        },
        "sources": source_versions(),
    }
    return hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()


def cached_estimate(market: str, window: str, spec: str, family: str) -> dict | None:
    """Validate cached and warm-start fits before reusing them in estimation."""
    record = existing(market, window, spec, family)
    if record is None:
        return None
    _, train, scale = sample(market, window)
    y = train[f"{market.lower()}_return_pct"].to_numpy()
    x = design(train, scale, spec)
    if record.get("input_fingerprint") != fingerprint(y, x) or record.get(
        "configuration_fingerprint"
    ) != configuration_fingerprint(spec, family, window):
        path = checkpoint_path(market, window, spec, family)
        raise RuntimeError(
            f"Stale or archival fit at {path}. Start estimation in a fresh run directory."
        )
    return record


def gate_passed(stage):
    df = pd.read_csv(OUT / f"validation_{stage}.csv")
    if df.status.eq("FAIL").any() or not df.loc[df.required, "status"].eq("PASS").all():
        raise RuntimeError(f"{stage} numerical gate failed")
    if stage == "standard":
        external = df.loc[df.check.str.startswith("R MSGARCH"), "status"]
        if len(external) != 6 or not external.eq("PASS").all():
            raise RuntimeError(
                "Matched external MSGARCH benchmark is required for the empirical pipeline"
            )


def fit_cell(market: str, window: str, spec: str, family: str) -> dict:
    cached = cached_estimate(market, window, spec, family)
    if cached is not None:
        return cached
    _, train, scale = sample(market, window)
    y = train[f"{market.lower()}_return_pct"].to_numpy()
    x = design(train, scale, spec)
    digest = fingerprint(y, x)
    student = FAMILIES[family]
    plan = []
    if spec != "MG0":
        for prev in ("MG0",) if spec == "MG4" else ("MG4", "MG0"):
            lower = cached_estimate(market, window, prev, family)
            if lower and lower["best"]:
                plan.append(
                    (
                        f"embedded_{prev}",
                        expand(np.array(lower["best"]["theta"]), prev, spec),
                    )
                )
    if family == "T":
        gaussian = cached_estimate(market, window, spec, "G")
        if gaussian and gaussian["best"]:
            plan.extend(
                (f"gaussian_df_{df}", np.r_[gaussian["best"]["theta"], np.log(df - 2)])
                for df in (5.0, 9.0)
            )
    offset = 10000 * list(MARKETS).index(market) + 1000 * list(WINDOWS).index(window)
    seed = (
        SEED
        + offset
        + 100 * list(TERMS).index(spec)
        + 10 * list(FAMILIES).index(family)
    )
    result = fit(y, x, spec, student, seed, plan, polish=False)
    # A valid higher-likelihood restart is required if a nested optimum was missed.
    reference = (
        cached_estimate(market, window, "MG4", family)
        if spec == "MG5"
        else (cached_estimate(market, window, "MG0", family) if spec == "MG4" else None)
    )
    if (
        reference
        and reference["best"]
        and (
            not result["best"]
            or result["best"]["llf"] < reference["best"]["llf"] - 1e-6
        )
    ):
        previous_spec = "MG4" if spec == "MG5" else "MG0"
        start = expand(np.array(reference["best"]["theta"]), previous_spec, spec)
        retry = fit(
            y,
            x,
            spec,
            student,
            seed + 1,
            [("embedded_retry", start)],
            3,
            options={**OPTIONS, "maxiter": 1600},
            polish=False,
        )
        primary = result["attempts"] + retry["attempts"]
        good = [p for p in primary if p["valid"]]
        result.update(
            attempts=primary,
            attempted=len(primary),
            valid_count=len(good),
            best=max(good, key=lambda r: r["llf"]) if good else None,
        )
    result.update(
        market=market,
        window=window,
        model=spec,
        family=family,
        training_n=len(y),
        start=str(train.date.min().date()),
        end=str(train.date.max().date()),
        input_fingerprint=digest,
        configuration_fingerprint=configuration_fingerprint(spec, family, window),
        scale=scale,
    )
    save_checkpoint(checkpoint_path(market, window, spec, family), result)
    return result


def run(group, only_window=None):
    gate_passed("standard")
    if group != "standard":
        gate_passed("tvtp")
    windows = (
        ("primary",)
        if group in ("standard", "tvtp")
        else (tuple(WINDOWS) if group == "refine" else ("short", "through2019"))
    )
    if only_window:
        windows = tuple(w for w in windows if w == only_window)
    specs = (
        ("MG0",)
        if group == "standard"
        else (("MG4", "MG5") if group == "tvtp" else tuple(TERMS))
    )
    for window in windows:
        for market in MARKETS:
            for spec in specs:
                for family in FAMILIES:
                    if group == "refine":
                        r = cached_estimate(market, window, spec, family)
                        if not r:
                            continue
                        _, train, scale = sample(market, window)
                        x = design(train, scale, spec)
                        y = train[f"{market.lower()}_return_pct"].to_numpy()
                        refit = fit(
                            y,
                            x,
                            spec,
                            FAMILIES[family],
                            r["seed"],
                            n_starts=0,
                            prior=r["attempts"],
                        )
                        r.update(refit)
                        save_checkpoint(
                            checkpoint_path(market, window, spec, family), r
                        )
                    else:
                        r = fit_cell(market, window, spec, family)
                    picked = r["best"]
                    desc = (
                        f"LL={picked['llf']:.6f} {picked['boundary']}"
                        if picked
                        else "NO VALID OPTIMUM"
                    )
                    print(
                        market,
                        window,
                        f"{spec}-{family}",
                        f"{r['valid_count']}/{r['attempted']}",
                        desc,
                        flush=True,
                    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["standard", "tvtp", "robustness", "refine"])
    ap.add_argument("--window", choices=WINDOWS)
    args = ap.parse_args()
    run(args.group, args.window)
