"""Deterministic matched estimation through the Stage 16 analytic score."""

import argparse
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache

# Limit BLAS threads separately for each spawned estimation process.
for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from design import (
    CASES,
    LOCAL,
    MARKETS,
    ROOT,
    SEED,
    frame_for,
    histories,
    save_json,
    spec_grid,
)

sys.path.insert(0, str(ROOT / "code/stage16"))
import model as haas
from estimate import initial_values, projected_gradient

FIT_OPTIONS = dict(maxiter=760, ftol=2e-12, gtol=1e-7, maxls=40, maxcor=12)
BOOT_OPTIONS = dict(maxiter=350, ftol=8e-11, gtol=4e-7, maxls=32, maxcor=10)
KKT_TOL = 8e-5
BOOT_KKT = 1.6e-4
CACHE = LOCAL / "fits"


@njit(cache=False)
def segment_filter(y, x, full, cuts, student, nu, c, dc, keep):
    total = 0.0
    score = np.zeros(len(full))
    path = np.empty((len(y) if keep else 0, 7))
    for j in range(len(cuts) - 1):
        a, b = cuts[j], cuts[j + 1]
        ll, grad, raw = haas._filter(y[a:b], x[a:b], full, student, nu, c, dc, keep)
        total += ll
        score += grad
        if keep:
            path[a:b] = raw
    return total, score, path


@dataclass
class Layout:
    kind: str
    terms: tuple
    student: bool

    def __post_init__(self):
        self.k = len(self.terms) + 1
        size = 2 * self.k + 8 + int(self.student)
        state0 = 2 * self.k
        if self.kind == "MG":
            self.slots = np.arange(size)
            names = haas.names(self.k, self.terms, self.student)
            self.labels = tuple(names)
        elif self.kind == "MS":
            self.slots = np.r_[
                np.arange(state0),
                state0,
                state0 + 1,
                -1,
                -1,
                state0 + 2,
                state0 + 3,
                -1,
                -1,
                [state0 + 4] if self.student else [],
            ].astype(int)
            self.labels = tuple(
                haas.names(self.k, self.terms, False)[:state0]
                + ["low_mean", "low_log_variance", "high_mean", "high_log_variance"]
                + (["log_df_minus_2"] if self.student else [])
            )
        else:
            state = [0, 1, -1, -1] if self.kind == "CV" else [0, 1, 2, 3]
            self.slots = np.r_[
                -1,
                -1,
                state,
                state,
                [[2, 4][self.kind == "GARCH"]] if self.student else [],
            ].astype(int)
            self.labels = (
                ("mean", "log_reference_variance")
                + (("garch_persistence", "arch_share") if self.kind == "GARCH" else ())
                + (("log_df_minus_2",) if self.student else ())
            )
        self.used = self.slots >= 0
        self.extract = np.array(
            [np.flatnonzero(self.slots == i)[0] for i in range(len(self.labels))]
        )
        self.bound = haas.limits(self.k, self.student)[self.extract]

    def expanded(self, compact):
        full = np.zeros(len(self.slots))
        full[self.used] = compact[self.slots[self.used]]
        return full

    def compact(self, full):
        return np.asarray(full)[self.extract]

    def ordered(self, compact):
        if self.kind not in {"MS", "MG"}:
            return compact.copy()
        return self.compact(haas.canonical(self.expanded(compact), self.k))

    def likelihood(self, y, x, theta, cuts, keep=False):
        full = self.expanded(theta)
        nu = 2 + np.exp(full[-1]) if self.student else np.inf
        c = (
            gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            if self.student
            else 0.0
        )
        dc = (
            0.5 * (digamma((nu + 1) / 2) - digamma(nu / 2) - 1 / (nu - 2))
            if self.student
            else 0.0
        )
        ll, score, raw = segment_filter(y, x, full, cuts, self.student, nu, c, dc, keep)
        return (
            ll,
            np.bincount(
                self.slots[self.used], weights=score[self.used], minlength=len(theta)
            ),
            raw,
        )

    def simulate(self, x, theta, cuts, seed):
        sequences = np.random.SeedSequence(seed).spawn(len(cuts) - 1)
        full = self.expanded(theta)
        return np.concatenate(
            [
                haas.simulate(x[a:b], full, self.student, s.generate_state(4))[0]
                for a, b, s in zip(cuts[:-1], cuts[1:], sequences)
            ]
        )


def embed(compact, old, new):
    full = old.expanded(compact)
    src = full[: 2 * old.k].reshape(2, old.k)
    trans = np.zeros((2, new.k))
    for ix, key in enumerate(("intercept", *old.terms)):
        trans[:, ("intercept", *new.terms).index(key)] = src[:, ix]
    return new.compact(np.r_[trans.ravel(), full[2 * old.k :]])


def arrays(frame, terms, scaling=None):
    if scaling is None:
        scaling = {
            p: [float(frame[p].mean()), float(frame[p].std(ddof=0))] for p in terms
        }
    if not all(np.isfinite(s) and s > 1e-12 for _, s in scaling.values()):
        raise ValueError(f"Constant or nonfinite predictor: {terms}")
    x = np.ascontiguousarray(
        np.column_stack(
            [
                np.ones(len(frame)),
                *((frame[p] - scaling[p][0]) / scaling[p][1] for p in terms),
            ]
        ),
        dtype=float,
    )
    y = np.ascontiguousarray(frame.y, dtype=float)
    change = (
        np.flatnonzero(frame.segment.to_numpy()[1:] != frame.segment.to_numpy()[:-1])
        + 1
    )
    cuts = np.r_[0, change, len(frame)]
    return y, x, cuts, scaling


def starts(layout, y, seed, grid):
    key = "stage19:" + ",".join(layout.terms)
    haas.TERMS[key] = layout.terms
    candidates = initial_values(y, key, layout.student, seed, [], max(grid, 1))[:grid]
    if layout.kind in {"CV", "GARCH"}:
        # Tie the two states to a single GARCH or constant-variance process.
        for _, full in candidates:
            full[2] = np.mean(y)
            full[3] = np.log(max(np.var(y), 0.1))
    return [(label, layout.compact(full)) for label, full in candidates]


def fit_point(layout, y, x, cuts, seed, warm=(), grid=4, bootstrap=False):
    settings = BOOT_OPTIONS if bootstrap else FIT_OPTIONS
    limit = BOOT_KKT if bootstrap else KKT_TOL
    bound = layout.bound
    best = None
    records = []

    def objective(p):
        likelihood, score, _ = layout.likelihood(y, x, p, cuts)
        return -likelihood / len(y), -score / len(y)

    def attempt(label, p, refine=False):
        nonlocal best
        p = np.clip(p, bound[:, 0] + 1e-10, bound[:, 1] - 1e-10)
        unit = np.ones(len(p))
        if refine:
            gradient = objective(p)[1]
            for j in range(len(p)):
                z = p.copy()
                h = 1e-5 * max(1, abs(p[j])) * (1 if p[j] < bound[j].mean() else -1)
                z[j] += h
                curv = (objective(z)[1][j] - gradient[j]) / h
                unit[j] = np.clip(1 / np.sqrt(max(abs(curv), 0.01)), 0.001, 10)

        def rescaled(q):
            f, g = objective(p + unit * q)
            return f, unit * g

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            opt = minimize(
                rescaled,
                np.zeros(len(p)),
                jac=True,
                method="L-BFGS-B",
                bounds=(bound - p[:, None]) / unit[:, None],
                options=settings
                if not refine
                else {**settings, "maxiter": 1600, "ftol": 5e-14},
            )
        theta = layout.ordered(p + unit * opt.x)
        loss, g = objective(theta)
        gradient = float(projected_gradient(theta, g, bound))
        valid = bool(
            np.isfinite(loss)
            and np.isfinite(gradient)
            and opt.success
            and gradient <= limit
        )
        ll = float(-loss * len(y))
        near = np.minimum(theta - bound[:, 0], bound[:, 1] - theta) <= 2e-5
        rec = {
            "start": label,
            "ll": ll if np.isfinite(ll) else None,
            "valid": valid,
            "optimizer_success": bool(opt.success),
            "projected_gradient": gradient if np.isfinite(gradient) else None,
            "score_inf_per_observation": float(np.abs(g).max())
            if np.isfinite(g).all()
            else None,
            "status": str(opt.message),
            "iterations": int(opt.nit),
            "evaluations": int(opt.nfev),
            "boundary": " | ".join(np.asarray(layout.labels)[near]),
            "warnings": " | ".join(str(w.message) for w in caught),
            "theta": theta.tolist(),
        }
        records.append(rec)
        if valid and (best is None or ll > best["ll"]):
            best = rec

    for name, value in [*warm, *starts(layout, y, seed, grid)]:
        attempt(name, value)
    if not bootstrap:
        finite = [row for row in records if row["ll"] is not None]
        if finite:
            highest = max(finite, key=lambda row: row["ll"])
            if best is None or (
                not highest["valid"] and highest["ll"] > best["ll"] + 0.005
            ):
                attempt("curvature_polish", np.array(highest["theta"]), True)
    return dict(best=best, attempts=records)


@lru_cache(maxsize=1)
def code_fingerprint():
    source = [
        ROOT / "code/stage19/fit_models.py",
        ROOT / "code/stage19/design.py",
        ROOT / "code/stage16/model.py",
        ROOT / "code/stage16/estimate.py",
    ]
    metadata = {
        "code": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source
        },
        "dependencies": {
            n: importlib.metadata.version(n)
            for n in ("numpy", "pandas", "scipy", "numba")
        },
        "primary_options": FIT_OPTIONS,
        "bootstrap_options": BOOT_OPTIONS,
        "score_tolerance": KKT_TOL,
    }
    return metadata


def fingerprint(layout, train, y, x, cuts, warm, grid):
    digest = hashlib.sha256(
        json.dumps(
            [code_fingerprint(), layout.kind, layout.terms, layout.student, grid, SEED],
            sort_keys=True,
        ).encode()
    )
    for data in (
        train.date.astype("int64").to_numpy(),
        train.origin.astype("int64").to_numpy(),
        y,
        x,
        cuts,
    ):
        digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
        digest.update(data.tobytes())
    for label, theta in warm:
        digest.update(label.encode())
        digest.update(np.asarray(theta).tobytes())
    return digest.hexdigest()


def empirical(layout, train, warm, grid):
    y, x, cuts, scaling = arrays(train, layout.terms)
    key = fingerprint(layout, train, y, x, cuts, warm, grid)
    path = CACHE / f"{key}.json"
    if path.exists():
        record = json.loads(path.read_bytes())
        if record["fingerprint"] != key:
            raise ValueError("Cache fingerprint conflict")
        return record
    result = fit_point(layout, y, x, cuts, [SEED, int(key[:8], 16)], warm, grid)
    record = {"fingerprint": key, "scaling": scaling, **result}
    save_json(path, record)
    return record


def index_file(market, case, family, phase):
    return LOCAL / "jobs" / f"{market}_{case}_{family}_{phase}.json"


DATA_BY_MARKET = {}


def initialize():
    DATA_BY_MARKET.update(histories())


def fit_job(job):
    market, case, family, phase = job
    frame = frame_for(DATA_BY_MARKET[market], case)
    train = frame.loc[frame.split.eq("training")]
    used = tuple(
        (kind, tag, terms)
        for kind, tag, terms in spec_grid(case, family)
        if (kind == "MG") == (phase == "garch")
    )
    rows = []
    previous = []
    for kind, tag, terms in used:
        kind = tag if kind == "bench" else kind
        layout = Layout(kind, terms, family == "T")
        if len(train) < 150 or any(train[p].std(ddof=0) <= 1e-12 for p in terms):
            rows.append(
                dict(
                    kind=kind,
                    tag=tag,
                    terms=terms,
                    status="infeasible sample or constant control",
                )
            )
            continue
        parents = [
            (old_tag, old, p)
            for old_tag, old, p in previous
            if old.kind == layout.kind and set(old.terms) < set(layout.terms)
        ]
        warm = list(
            (f"nested_{old_tag}", embed(p, old, layout)) for old_tag, old, p in parents
        )
        result = empirical(layout, train, warm, 4 if case.group != "sensitivity" else 3)
        best = result["best"]
        rows.append(
            dict(
                kind=kind,
                tag=tag,
                terms=terms,
                fingerprint=result["fingerprint"],
                status="valid" if best else "no converged solution",
            )
        )
        if best:
            previous.append((tag, layout, np.array(best["theta"])))
    path = index_file(market, case.name, family, phase)
    save_json(
        path,
        dict(market=market, case=case.name, family=family, phase=phase, models=rows),
    )
    return (
        market,
        case.name,
        family,
        phase,
        sum(row["status"] == "valid" for row in rows),
        len(rows),
    )


def run(phase, workers):
    CACHE.mkdir(parents=True, exist_ok=True)
    (LOCAL / "jobs").mkdir(exist_ok=True)
    grid = [
        (market, case, family, phase)
        for case in CASES
        for family in ("T", "G")
        for market in MARKETS
        if any(
            (kind == "MG") == (phase == "garch")
            for kind, _, _ in spec_grid(case, family)
        )
    ]
    if workers == 1:
        initialize()
        for job in grid:
            print(*fit_job(job), flush=True)
        return
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=initialize
    ) as pool:
        for answer in pool.map(fit_job, grid, chunksize=1):
            print(*answer, flush=True)


def read_job(market, case, family, phase):
    return json.loads(index_file(market, case, family, phase).read_bytes())


def fit_record(row):
    return (
        json.loads((CACHE / f"{row['fingerprint']}.json").read_bytes())
        if "fingerprint" in row
        else None
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fixed", "garch"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.phase, args.workers)


if __name__ == "__main__":
    main()
