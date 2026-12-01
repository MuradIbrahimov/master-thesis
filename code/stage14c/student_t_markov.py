"""Two-state TVTP Markov regression with unit-variance Student-t emissions.

State 0 is constrained to lower emission variance than state 1. Transition
logits parameterize destination=high for each origin. Predictors are already
lagged and standardized by the caller. All forecast updates are filtered.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Literal

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit, gammaln

FloatArray = np.ndarray
MarkovModel = Literal["M4", "M5"]


@njit(cache=True)
def _forward(y, x, theta, k, nu, tconst, gaussian, keep):
    n = len(y)
    mu0 = theta[2 * k]
    mu1 = theta[2 * k + 1]
    v0 = math.exp(theta[2 * k + 2])
    v1 = v0 * math.exp(theta[2 * k + 3])
    qpath = np.empty(n)
    fpath = np.empty(n)
    logs = np.empty(n)
    filtered_high = 0.0
    total = 0.0
    for t in range(n):
        eta0 = 0.0
        eta1 = 0.0
        for j in range(k):
            eta0 += theta[j] * x[t, j]
            eta1 += theta[k + j] * x[t, j]
        p01 = (
            1.0 / (1.0 + math.exp(-eta0))
            if eta0 >= 0
            else math.exp(eta0) / (1.0 + math.exp(eta0))
        )
        p11 = (
            1.0 / (1.0 + math.exp(-eta1))
            if eta1 >= 0
            else math.exp(eta1) / (1.0 + math.exp(eta1))
        )
        if t == 0:
            qhigh = p01 / (p01 + 1.0 - p11)
        else:
            qhigh = (1.0 - filtered_high) * p01 + filtered_high * p11
        if qhigh < 1e-300:
            qhigh = 1e-300
        if qhigh > 1.0 - 1e-15:
            qhigh = 1.0 - 1e-15
        e0 = (y[t] - mu0) ** 2 / v0
        e1 = (y[t] - mu1) ** 2 / v1
        if gaussian:
            l0 = -0.5 * (math.log(2 * math.pi * v0) + e0)
            l1 = -0.5 * (math.log(2 * math.pi * v1) + e1)
        else:
            l0 = (
                tconst - 0.5 * math.log(v0) - 0.5 * (nu + 1) * math.log1p(e0 / (nu - 2))
            )
            l1 = (
                tconst - 0.5 * math.log(v1) - 0.5 * (nu + 1) * math.log1p(e1 / (nu - 2))
            )
        a = math.log(1.0 - qhigh) + l0
        b = math.log(qhigh) + l1
        maximum = max(a, b)
        ll = maximum + math.log(math.exp(a - maximum) + math.exp(b - maximum))
        filtered_high = math.exp(b - ll)
        total += ll
        if keep:
            qpath[t] = qhigh
            fpath[t] = filtered_high
            logs[t] = ll
    return total, qpath, fpath, logs


def _tconst(nu):
    return float(
        gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    )


def likelihood(
    y: FloatArray,
    x: FloatArray,
    theta: FloatArray,
    nu_fixed: float | None = None,
    gaussian: bool = False,
    keep: bool = False,
) -> tuple[float, FloatArray | None, FloatArray | None, FloatArray | None]:
    """Return log likelihood and, if requested, predicted and filtered high-state
    probabilities and per-observation log densities.

    Transition coefficients are followed by two means, lower log variance,
    and the log variance ratio. Estimated Student-t df adds log(df - 2).
    """
    y, x = checked_inputs(y, x)
    theta = np.ascontiguousarray(theta, dtype=float)
    parameter_count = 2 * x.shape[1] + 4 + (not gaussian and nu_fixed is None)
    allowed_shapes = {(parameter_count,)}
    if not gaussian and nu_fixed is not None:
        # Replay callers can supply the original estimated-df vector and fix df.
        allowed_shapes.add((parameter_count + 1,))
    if theta.shape not in allowed_shapes:
        raise ValueError(
            f"Expected {parameter_count} transition and emission parameters"
        )
    return _likelihood(y, x, theta, nu_fixed, gaussian, keep)


def checked_inputs(y: FloatArray, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    y = np.ascontiguousarray(y, dtype=float)
    x = np.ascontiguousarray(x, dtype=float)
    if (
        y.ndim != 1
        or x.ndim != 2
        or not y.size
        or x.shape[0] != y.size
        or not x.shape[1]
    ):
        raise ValueError(
            "Provide nonempty one-dimensional returns and a matching design matrix"
        )
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("Returns and transition predictors must be finite")
    return y, x


def _likelihood(y, x, theta, nu_fixed=None, gaussian=False, keep=False):
    k = x.shape[1]
    nu = (
        math.inf
        if gaussian
        else float(nu_fixed if nu_fixed is not None else 2 + math.exp(theta[2 * k + 4]))
    )
    if not gaussian and not 2 < nu <= 1e8:
        return (-math.inf, None, None, None)
    const = 0.0 if gaussian else _tconst(nu)
    ll, q, f, logs = _forward(y, x, theta, k, nu, const, gaussian, keep)
    return float(ll), q if keep else None, f if keep else None, logs if keep else None


def design(gpr: FloatArray | None, vix: FloatArray, model: MarkovModel) -> FloatArray:
    """Construct intercept, optional GPR and VIX columns in parameter order."""
    if model not in {"M4", "M5"}:
        raise ValueError(f"Unsupported transition specification: {model}")
    vix = np.asarray(vix, dtype=float)
    return np.ascontiguousarray(
        np.column_stack(
            [np.ones(len(vix)), gpr, vix] if model == "M5" else [np.ones(len(vix)), vix]
        ),
        dtype=float,
    )


def from_statsmodels(fit, model, nu=None):
    p = np.asarray(fit["params"])
    names = list(fit["model"].param_names)
    k = 3 if model == "M5" else 2
    order = np.argsort([p[names.index(f"sigma2[{j}]")] for j in (0, 1)])
    transition = []
    for origin in order:
        transition.extend(
            [
                -float(p[names.index(f"p[{origin}->0].tvtp{j}")])
                if order[0] == 0
                else float(p[names.index(f"p[{origin}->0].tvtp{j}")])
                for j in range(k)
            ]
        )
    means = [float(p[names.index(f"const[{j}]")]) for j in order]
    variances = [float(p[names.index(f"sigma2[{j}]")]) for j in order]
    values = (
        transition
        + means
        + [math.log(variances[0]), math.log(variances[1] / variances[0])]
    )
    if nu is not None:
        values.append(math.log(nu - 2))
    return np.array(values, dtype=float)


def bounds(k: int, estimated_df: bool) -> list[tuple[float, float]]:
    """Return the original L-BFGS-B bounds in transformed parameter space."""
    result = []
    for _ in range(2):
        result.append((-12.0, 12.0))
        result.extend([(-8.0, 8.0)] * (k - 1))
    result.extend([(-20.0, 20.0), (-20.0, 20.0), (-5.0, 5.0), (0.05, 5.0)])
    if estimated_df:
        result.append((math.log(0.1), math.log(200.0)))
    return result


def contrast(theta, x, model, kind="gpr_entry", gpr=None, vix=None):
    k = x.shape[1]
    if gpr is None:
        gpr = x[:, 1] if model == "M5" else None
    if vix is None:
        vix = x[:, -1]
    if kind == "gpr_entry":
        if model != "M5":
            return 0.0
        vlo = float(np.median(vix))
        lo, hi = np.quantile(gpr, [0.1, 0.9])
        a = float(expit(theta[0] + theta[1] * lo + theta[2] * vlo))
        b = float(expit(theta[0] + theta[1] * hi + theta[2] * vlo))
        return 100 * (b - a)
    if kind == "vix_persistence":
        lo, hi = np.quantile(vix, [0.1, 0.9])
        other = float(np.median(gpr)) if model == "M5" else 0.0
        base = k
        gi = 1 if model == "M5" else None
        vi = k - 1
        a = float(
            expit(
                theta[base]
                + (theta[base + gi] * other if gi else 0.0)
                + theta[base + vi] * lo
            )
        )
        b = float(
            expit(
                theta[base]
                + (theta[base + gi] * other if gi else 0.0)
                + theta[base + vi] * hi
            )
        )
        return 100 * (b - a)
    raise ValueError(kind)


def hessian(fun: Callable[[FloatArray], float], p: FloatArray) -> FloatArray:
    """Central finite differences of the unconstrained local objective.

    The historical stencil can cross the fit bounds. Its inverse, when
    positive definite, is an interior-curvature approximation.
    """
    n = len(p)
    h = np.empty((n, n))
    steps = 1e-4 * np.maximum(1.0, np.abs(p))
    value = fun(p)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = steps[i]
        h[i, i] = (fun(p + ei) - 2 * value + fun(p - ei)) / (steps[i] ** 2)
        for j in range(i):
            ej = np.zeros(n)
            ej[j] = steps[j]
            h[i, j] = h[j, i] = (
                fun(p + ei + ej)
                - fun(p + ei - ej)
                - fun(p - ei + ej)
                + fun(p - ei - ej)
            ) / (4 * steps[i] * steps[j])
    return 0.5 * (h + h.T)


def delta(theta, cov, x, model, kind):
    n = len(theta)
    g = np.empty(n)
    for j in range(n):
        step = 1e-5 * max(1.0, abs(theta[j]))
        plus = theta.copy()
        minus = theta.copy()
        plus[j] += step
        minus[j] -= step
        g[j] = (contrast(plus, x, model, kind) - contrast(minus, x, model, kind)) / (
            2 * step
        )
    effect = contrast(theta, x, model, kind)
    variance = float(g @ cov @ g)
    if variance <= 0 or not np.isfinite(variance):
        return dict(effect_pp=effect, se_pp=math.nan, low_pp=math.nan, high_pp=math.nan)
    se = math.sqrt(variance)
    return dict(
        effect_pp=effect,
        se_pp=se,
        low_pp=effect - 1.96 * se,
        high_pp=effect + 1.96 * se,
    )


def fit(
    y: FloatArray,
    x: FloatArray,
    model: MarkovModel,
    gaussian_start: FloatArray,
    df: float | Literal["estimated"] = "estimated",
    starts: int = 2,
    maxiter: int = 220,
    seed: int = 14112026,
    compute_covariance: bool = True,
) -> dict:
    """Estimate the two-state model with deterministic starts and attempt diagnostics."""
    y, x = checked_inputs(y, x)
    k = x.shape[1]
    if model not in {"M4", "M5"} or k != (3 if model == "M5" else 2):
        raise ValueError("Transition design dimensions do not match the model")
    if starts < 1 or maxiter < 1:
        raise ValueError("Starts and maximum iterations must be positive")
    fixed = None if df == "estimated" else float(df)
    if fixed is not None and not 2 < fixed <= 1e8:
        raise ValueError("Fixed Student-t degrees of freedom must be in (2, 1e8]")
    start = np.asarray(gaussian_start, dtype=float).copy()
    if df == "estimated" and len(start) == 2 * k + 4:
        start = np.r_[start, math.log(5.0 - 2.0)]
    if (
        start.shape != (2 * k + 4 + (df == "estimated"),)
        or not np.isfinite(start).all()
    ):
        raise ValueError(
            "Starting parameters have incorrect dimensions or contain nonfinite values"
        )
    limits = bounds(k, df == "estimated")

    def fun(p):
        ll, _, _, _ = _likelihood(y, x, p, nu_fixed=fixed)
        return -ll if np.isfinite(ll) else 1e50

    rng = np.random.default_rng(seed)
    attempts = []
    candidates = []
    for i in range(starts):
        initial = start.copy()
        if i:
            initial[: 2 * k] += rng.normal(0, 0.15, 2 * k)
            initial[2 * k : 2 * k + 2] += rng.normal(0, 0.1, 2)
            initial[2 * k + 2 : 2 * k + 4] += rng.normal(0, 0.1, 2)
            if df == "estimated":
                initial[-1] = (
                    math.log((8.0 if i == 2 else 12.0) - 2.0)
                    if i >= 2
                    else initial[-1] + rng.normal(0, 0.15)
                )
        initial = np.clip(
            initial, [b[0] + 1e-7 for b in limits], [b[1] - 1e-7 for b in limits]
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = minimize(
                    fun,
                    initial,
                    method="L-BFGS-B",
                    bounds=limits,
                    options=dict(maxiter=maxiter, ftol=1e-10, gtol=1e-5, maxls=30),
                )
                valid = bool(
                    result.success
                    and np.isfinite(result.fun)
                    and np.isfinite(result.x).all()
                )
                attempts.append(
                    dict(
                        start=i,
                        converged=valid,
                        llf=-float(result.fun),
                        message=str(result.message),
                        warnings=" | ".join(str(w.message) for w in caught),
                    )
                )
                if valid:
                    candidates.append(result)
            except (
                ArithmeticError,
                ValueError,
                RuntimeError,
                np.linalg.LinAlgError,
            ) as exc:
                attempts.append(
                    dict(
                        start=i,
                        converged=False,
                        llf=math.nan,
                        message=repr(exc),
                        warnings=" | ".join(str(w.message) for w in caught),
                    )
                )
    if not candidates:
        return dict(valid=False, attempts=attempts)
    winner = min(candidates, key=lambda r: r.fun)
    theta = np.asarray(winner.x)
    if compute_covariance:
        H = hessian(fun, theta)
        eig = np.linalg.eigvalsh(H)
        try:
            cov = np.linalg.inv(H) if np.min(eig) > 0 else None
        except np.linalg.LinAlgError:
            cov = None
    else:
        eig = np.array([math.nan])
        cov = None
    ll, q, f, logs = likelihood(y, x, theta, nu_fixed=fixed, keep=True)
    nu = float(fixed if fixed is not None else 2 + math.exp(theta[-1]))
    p0 = expit(x @ theta[:k])
    p1 = expit(x @ theta[k : 2 * k])
    representative = np.quantile(x, [0.1, 0.5, 0.9], axis=0)
    scenarios = np.r_[
        expit(representative @ theta[:k]), expit(representative @ theta[k : 2 * k])
    ]
    return dict(
        valid=True,
        theta=theta,
        nu=nu,
        llf=ll,
        aic=-2 * ll + 2 * len(theta),
        bic=-2 * ll + len(theta) * math.log(len(y)),
        attempts=attempts,
        ll_spread=max(a["llf"] for a in attempts if a["converged"])
        - min(a["llf"] for a in attempts if a["converged"]),
        hessian_eigen_min=float(eig.min()),
        hessian_condition=float(np.max(eig) / np.min(eig))
        if eig.min() > 0
        else math.inf,
        covariance=cov,
        covariance_valid=cov is not None and np.isfinite(cov).all(),
        qhigh=q,
        filtered_high=f,
        logdensity=logs,
        min_transition_probability=float(
            min(np.min(p0), np.min(1 - p0), np.min(p1), np.min(1 - p1))
        ),
        representative_near=bool(np.min(np.minimum(scenarios, 1 - scenarios)) < 0.001),
    )
