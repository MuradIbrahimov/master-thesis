"""Independent numerical benchmarks and the gate for empirical estimation."""

import argparse
import itertools
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.special import expit, logsumexp
from scipy.stats import norm, t
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from arch.univariate import GARCH

from model import canonical, evaluate, expand, transitions

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage16"
NUM_TOL = 2e-9


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, float_format="%.13g")


def fixture(student, k=1):
    coefficients = np.zeros((2, k))
    coefficients[:, 0] = [-2.1, 2.4]
    if k > 1:
        coefficients[:, 1:] = np.array([[0.62, -0.26], [-0.36, 0.44]])[:, : k - 1]
    return np.r_[
        coefficients.ravel(),
        0.03,
        math.log(1.3),
        0.91,
        0.12,
        -0.19,
        math.log(9.2),
        0.85,
        0.26,
        [math.log(5.0)] if student else [],
    ]


def independent_components(y, x, theta, student):
    k = x.shape[1]
    p = np.clip(
        expit(np.einsum("ij,kj->ik", x, theta[: 2 * k].reshape(2, k))), 1e-12, 1 - 1e-12
    )
    matrices = np.stack((1 - p, p), axis=-1)
    prior = np.array([p[0, 1] - 1, -p[0, 0]])
    prior /= prior.sum()
    mu, logv, persistence, share = theta[2 * k : 2 * k + 8].reshape(2, 4).T
    reference = np.exp(logv)
    h = np.tile(reference, (len(y), 1))
    for s in range(2):
        a, b = persistence[s] * share[s], persistence[s] * (1 - share[s])
        constant = (1 - a - b) * reference[s]
        h[1:, s] = lfilter(
            [1], [1, -b], constant + a * (y[:-1] - mu[s]) ** 2, zi=[b * reference[s]]
        )[0]
    if student:
        nu = 2 + np.exp(theta[-1])
        sd = np.sqrt(h * (nu - 2) / nu)
        density, pit = (
            t.logpdf(y[:, None], nu, loc=mu, scale=sd),
            t.cdf(y[:, None], nu, loc=mu, scale=sd),
        )
    else:
        sd = np.sqrt(h)
        density, pit = norm.logpdf(y[:, None], mu, sd), norm.cdf(y[:, None], mu, sd)
    return matrices, prior, h, density, pit


def reference(y, x, theta, student):
    matrices, prior, h, density, cdf = independent_components(y, x, theta, student)
    output = np.empty((len(y), 8))
    for i, logf in enumerate(density):
        # Per-observation rescaling avoids underflow before normalization.
        scale = max(logf)
        mass = prior * np.exp(logf - scale)
        filtered = mass / mass.sum()
        output[i] = (
            prior[1],
            filtered[1],
            *h[i],
            np.log(mass.sum()) + scale,
            matrices[i, 0, 1],
            matrices[i, 1, 1],
            prior @ cdf[i],
        )
        if i + 1 < len(y):
            prior = filtered @ matrices[i + 1]
    return output


def enumerate_states(y, x, theta, student):
    matrices, stationary, h, density, _ = independent_components(y, x, theta, student)
    rows = []
    previous = 0.0
    for n in range(1, len(y) + 1):
        logs, last = [], []
        for states in itertools.product([0, 1], repeat=n):
            logjoint = math.log(stationary[states[0]])
            for i, state in enumerate(states):
                if i:
                    logjoint += math.log(matrices[i, states[i - 1], state])
                logjoint += density[i, state]
            logs.append(logjoint)
            last.append(states[-1])
        joint = logsumexp(logs)
        f = np.exp(np.asarray(logs) - joint) @ np.asarray(last)
        q = (
            stationary[1]
            if n == 1
            else rows[-1][1] * matrices[n - 1, 1, 1]
            + (1 - rows[-1][1]) * matrices[n - 1, 0, 1]
        )
        rows.append(
            (
                q,
                f,
                *h[n - 1],
                joint - previous,
                matrices[n - 1, 0, 1],
                matrices[n - 1, 1, 1],
            )
        )
        previous = joint
    return np.array(rows)


def report(rows, check, observed, tolerance, required=True):
    status = (
        "UNRESOLVED"
        if observed is None
        else ("PASS" if observed <= tolerance else "FAIL")
    )
    rows.append(
        dict(
            check=check,
            status=status,
            max_error=observed,
            tolerance=tolerance,
            required=required,
        )
    )


def r_benchmark(rows, rscript):
    # Package conditions on its first value. Set both unconditional reference
    # variances to 3 so a leading sqrt(3) leaves both variance processes at 3.
    # The package and our kernel then score the same remaining observations.
    y = np.array([0.6, -1.7, 0.4, 2.3, -1.1, -0.5, 4.0, -0.42, 0.0, 1.77])
    if not rscript:
        for family in ("norm", "std"):
            report(
                rows,
                f"R MSGARCH {family} fixed parameters",
                None,
                NUM_TOL,
                required=False,
            )
        return
    source = OUT / "msgarch_fixture.csv"
    target = OUT / "msgarch_reference.csv"
    write(
        "msgarch_fixture",
        [
            dict(family=family, return_pct=v)
            for family in ("norm", "std")
            for v in np.r_[np.sqrt(3.0), y]
        ],
    )
    subprocess.run(
        [
            rscript,
            str(Path(__file__).with_name("msgarch_reference.R")),
            str(source),
            str(target),
        ],
        check=True,
    )
    r = pd.read_csv(target)
    for family in ("norm", "std"):
        student = family == "std"
        theta = np.r_[
            np.log(0.07 / 0.93),
            np.log(0.82 / 0.18),
            0.0,
            np.log(3),
            0.94,
            0.06 / 0.94,
            0.0,
            np.log(3),
            0.80,
            0.28 / 0.80,
            [np.log(5)] if student else [],
        ]
        ll, _, path = evaluate(y, np.ones((len(y), 1)), theta, student, keep=True)
        rp = r.loc[r.family.eq(family)]
        report(
            rows,
            f"R MSGARCH {family} fixed parameters log likelihood",
            abs(ll - rp.ll.iloc[0]),
            NUM_TOL,
        )
        report(
            rows,
            f"R MSGARCH {family} transitions",
            np.max(np.abs(rp[["p01", "p10"]].iloc[0] - [0.07, 0.18])),
            NUM_TOL,
        )
        # State() retains its unscored placeholder row before the matched sample.
        report(
            rows,
            f"R MSGARCH {family} predicted and filtered states",
            np.max(
                np.abs(
                    rp[["predicted_high", "filtered_high"]].iloc[1:].to_numpy()
                    - path[:, :2]
                )
            ),
            NUM_TOL,
        )


def gate(rscript=None, stage="standard"):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    y = np.array([1.2, -0.3, 0.0, 5.4, -0.9, -3.1, 2.5])
    for student in (False, True):
        family = "Student-t" if student else "Gaussian"
        for k in (1,) if stage == "standard" else (2, 3):
            x = np.c_[
                np.ones(len(y)),
                np.linspace(-1.4, 1.2, len(y)),
                np.sin(np.arange(len(y))),
            ][:, :k].copy()
            theta = fixture(student, k)
            ll, g, path = evaluate(y, x, theta, student, keep=True)
            rep = enumerate_states(y, x, theta, student)
            report(
                rows,
                f"{family} k={k} exhaustive state path vs joint likelihood and filter",
                np.max(np.abs(path - rep)),
                NUM_TOL,
            )
            matrices = transitions(x, theta)
            report(
                rows,
                f"{family} k={k} valid positive densities, variances and probabilities",
                int(
                    not (
                        np.isfinite(path).all()
                        and (path[:, 2:4] > 0).all()
                        and (matrices > 0).all()
                        and (matrices < 1).all()
                    )
                ),
                0,
            )
            report(
                rows,
                f"{family} k={k} transition row sums",
                np.max(np.abs(matrices.sum(axis=2) - 1)),
                1e-14,
            )
            step = np.eye(len(theta)) * 1e-6
            finite = np.array(
                [
                    (
                        evaluate(y, x, theta + s, student)[0]
                        - evaluate(y, x, theta - s, student)[0]
                    )
                    / 2e-6
                    for s in step
                ]
            )
            report(
                rows,
                f"{family} k={k} analytic likelihood gradient",
                np.max(np.abs(g - finite)),
                2e-6,
            )
            for index in (0, 3, len(y) - 1):
                revised = y.copy()
                revised[index] += 17
                _, _, other = evaluate(revised, x, theta, student, keep=True)
                report(
                    rows,
                    f"{family} k={k} no target leakage at row {index}",
                    np.max(
                        np.abs(
                            path[: index + 1, [0, 2, 3]] - other[: index + 1, [0, 2, 3]]
                        )
                    ),
                    0,
                )
            alternate = theta.copy()
            alternate[2 * k + 1], alternate[2 * k + 5] = (
                alternate[2 * k + 5],
                alternate[2 * k + 1],
            )
            report(
                rows,
                f"{family} k={k} state relabeling likelihood invariant",
                abs(
                    evaluate(y, x, alternate, student)[0]
                    - evaluate(y, x, canonical(alternate, k), student)[0]
                ),
                NUM_TOL,
            )
            if k > 1:
                embedded = expand(fixture(student), "MG0", "MG4" if k == 2 else "MG5")
                q = evaluate(y, x, embedded, student, keep=True)[2]
                r = evaluate(y, x[:, :1].copy(), fixture(student), student, keep=True)[
                    2
                ]
                report(
                    rows,
                    f"{family} k={k} zero slopes recover constant transitions",
                    np.max(np.abs(q - r)),
                    NUM_TOL,
                )

    if stage == "standard":
        x = np.ones((len(y), 1))
        theta = fixture(False)
        theta[6:10] = theta[2:6]
        ll, _, path = evaluate(y, x, theta, keep=True)
        m, v, p, s = theta[2:6]
        v = np.exp(v)
        resid = y - m
        h = GARCH(p=1, q=1).compute_variance(
            np.array([(1 - p) * v, p * s, p * (1 - s)]),
            resid,
            np.empty_like(y),
            v,
            np.tile([1e-12, 1e12], (len(y), 1)),
        )
        report(
            rows,
            "Equivalent one-state limit vs arch sGARCH initialized at reference variance",
            max(
                np.max(np.abs(h - path[:, 2])),
                abs(ll - norm.logpdf(y, m, np.sqrt(h)).sum()),
            ),
            NUM_TOL,
        )
        theta = fixture(False)
        theta[[4, 8]] = 0.0
        ll, _, path = evaluate(y, x, theta, keep=True)
        sm = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
        p = expit(theta[:2])
        sm.initialize_known(np.array([1 - path[0, 0], path[0, 0]]))
        fitted = sm.filter(
            np.r_[1 - p, theta[[2, 6]], np.exp(theta[[3, 7]])], cov_type="none"
        )
        report(
            rows,
            "Zero GARCH dynamics vs statsmodels constant-transition Markov model",
            max(
                abs(ll - fitted.llf),
                np.max(
                    np.abs(path[:, 1] - fitted.filtered_marginal_probabilities[:, 1])
                ),
            ),
            NUM_TOL,
        )
        for nu in (4, 7, 22):
            dist = t(df=nu, scale=np.sqrt((nu - 2) / nu))
            report(
                rows,
                f"Standardized Student-t df={nu} unit density mass and variance",
                max(
                    abs(dist.var() - 1),
                    abs(dist.expect() - 0),
                    abs(dist.expect(lambda z: 1.0) - 1),
                ),
                NUM_TOL,
            )
        r_benchmark(rows, rscript)
    write(f"validation_{stage}", rows)
    for r in rows:
        print(r["status"], r["check"], r["max_error"], flush=True)
    if any(
        r["status"] == "FAIL" or (r["required"] and r["status"] != "PASS") for r in rows
    ):
        raise AssertionError(f"{stage} validation gate failed")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rscript")
    parser.add_argument("--stage", choices=["standard", "tvtp"], default="standard")
    args = parser.parse_args()
    gate(args.rscript, args.stage)
