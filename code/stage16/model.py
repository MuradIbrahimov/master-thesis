"""Haas-type parallel GARCH filters with two-state logit transitions."""

import math

import numpy as np
from numba import njit
from scipy.special import digamma, expit, gammaln

TERMS = {"MG0": (), "MG4": ("vix",), "MG5": ("vix", "gpr")}
PERSISTENCE_CAP = 0.9995
EPS = 1e-12


def unpack(theta, k):
    states = theta[2 * k : 2 * k + 8].reshape(2, 4)
    mu, log_reference, persistence, share = states.T
    reference = np.exp(log_reference)
    return (
        mu,
        reference,
        (1 - persistence) * reference,
        persistence * share,
        persistence * (1 - share),
    )


def limits(k, student, cap=PERSISTENCE_CAP):
    row = [(-12.0, 12.0)] + [(-8.0, 8.0)] * (k - 1)
    state = [(-10.0, 10.0), (-5.0, 6.0), (0.0, cap), (0.0, 1.0)]
    return np.array(
        row * 2 + state * 2 + ([(math.log(0.10), math.log(200.0))] if student else [])
    )


def names(k, terms, student):
    return (
        [
            f"{origin}_logit_to_high_{p}"
            for origin in ("low", "high")
            for p in ("intercept", *terms)
        ]
        + [
            f"{state}_{p}"
            for state in ("low", "high")
            for p in (
                "mean",
                "log_reference_variance",
                "garch_persistence",
                "arch_share",
            )
        ]
        + (["log_df_minus_2"] if student else [])
    )


def expand(theta, old, new):
    old_k, new_k = len(TERMS[old]) + 1, len(TERMS[new]) + 1
    transition = np.zeros((2, new_k))
    for i, p in enumerate(("intercept", *TERMS[old])):
        transition[:, ("intercept", *TERMS[new]).index(p)] = theta[: 2 * old_k].reshape(
            2, old_k
        )[:, i]
    return np.r_[transition.ravel(), theta[2 * old_k :]]


def canonical(theta, k):
    if theta[2 * k + 1] <= theta[2 * k + 5]:
        return theta.copy()
    return np.r_[
        -theta[k : 2 * k],
        -theta[:k],
        theta[2 * k + 4 : 2 * k + 8],
        theta[2 * k : 2 * k + 4],
        theta[2 * k + 8 :],
    ]


@njit(cache=True)
def _sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    z = math.exp(x)
    return z / (1 + z)


@njit(cache=True)
def _filter(y, x, theta, student, nu, constant, constant_grad, keep):
    n, k = x.shape
    d = len(theta)
    mu = np.empty(2)
    alpha = np.empty(2)
    beta = np.empty(2)
    omega = np.empty(2)
    h = np.empty(2)
    dw = np.zeros((2, 4))
    da = np.zeros((2, 4))
    db = np.zeros((2, 4))
    dh = np.zeros((2, 4))
    for j in range(2):
        m = 2 * k + 4 * j
        mu[j], logv, persistence, share = theta[m : m + 4]
        v = math.exp(logv)
        h[j] = v
        alpha[j] = persistence * share
        beta[j] = persistence * (1 - share)
        omega[j] = (1 - persistence) * v
        dh[j, 1] = v
        dw[j, 1] = omega[j]
        dw[j, 2] = -v
        da[j, 2] = share
        da[j, 3] = persistence
        db[j, 2] = 1 - share
        db[j, 3] = -persistence

    output = np.empty((n if keep else 0, 7))
    total_grad = np.zeros(d)
    prev_grad = np.zeros(d)
    dq = np.zeros(d)
    dl = np.zeros((2, d))
    log_f = np.zeros(2)
    p = np.zeros(2)
    dp = np.zeros(2)
    posterior = 0.0
    ll = 0.0
    for i in range(n):
        for j in range(2):
            eta = 0.0
            for a in range(k):
                eta += theta[j * k + a] * x[i, a]
            current = _sigmoid(eta)
            p[j] = min(max(current, EPS), 1 - EPS)
            dp[j] = current * (1 - current) if EPS < current < 1 - EPS else 0.0

        if i == 0:
            denom = p[0] + 1 - p[1]
            q = p[0] / denom
            for a in range(k):
                dq[a] = ((1 - q) / denom) * dp[0] * x[i, a]
                dq[k + a] = (q / denom) * dp[1] * x[i, a]
        else:
            q = (1 - posterior) * p[0] + posterior * p[1]
            for a in range(d):
                dq[a] = (p[1] - p[0]) * prev_grad[a]
            for a in range(k):
                dq[a] += (1 - posterior) * dp[0] * x[i, a]
                dq[k + a] += posterior * dp[1] * x[i, a]

        for j in range(2):
            if i:
                err_lag = y[i - 1] - mu[j]
                for a in range(4):
                    dh[j, a] = (
                        dw[j, a]
                        + da[j, a] * err_lag**2
                        + db[j, a] * h[j]
                        + beta[j] * dh[j, a]
                    )
                dh[j, 0] -= 2 * alpha[j] * err_lag
                h[j] = omega[j] + alpha[j] * err_lag**2 + beta[j] * h[j]
            err = y[i] - mu[j]
            z2 = err**2 / h[j]
            m = 2 * k + 4 * j
            if student:
                term = math.log1p(z2 / (nu - 2))
                log_f[j] = constant - 0.5 * math.log(h[j]) - 0.5 * (nu + 1) * term
                multiplier = (nu + 1) / (nu - 2 + z2)
                dl[j, -1] = (nu - 2) * (
                    constant_grad - 0.5 * term + 0.5 * multiplier * z2 / (nu - 2)
                )
            else:
                log_f[j] = -0.5 * (math.log(2 * math.pi * h[j]) + z2)
                multiplier = 1.0
            deriv_h = 0.5 * (multiplier * z2 - 1) / h[j]
            for a in range(4):
                dl[j, m + a] = deriv_h * dh[j, a]
            dl[j, m] += multiplier * err / h[j]

        l0 = math.log1p(-q) + log_f[0]
        l1 = math.log(q) + log_f[1]
        largest = max(l0, l1)
        mixture = largest + math.log(math.exp(l0 - largest) + math.exp(l1 - largest))
        posterior = math.exp(l1 - mixture)
        low = math.exp(l0 - mixture)
        ll += mixture
        for a in range(d):
            d0 = dl[0, a] - dq[a] / (1 - q)
            d1 = dl[1, a] + dq[a] / q
            total_grad[a] += low * d0 + posterior * d1
            prev_grad[a] = low * posterior * (d1 - d0)
        if keep:
            output[i] = q, posterior, h[0], h[1], mixture, p[0], p[1]
    return ll, total_grad, output


def evaluate(y, x, theta, student=False, keep=False):
    nu = 2 + math.exp(theta[-1]) if student else math.inf
    c = (
        float(
            gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
        )
        if student
        else 0.0
    )
    dc = (
        float(0.5 * (digamma((nu + 1) / 2) - digamma(nu / 2) - 1 / (nu - 2)))
        if student
        else 0.0
    )
    return _filter(y, x, theta, student, nu, c, dc, keep)


@njit(cache=True)
def _simulation(x, theta, mu, reference, omega, alpha, beta, uniform, innovation):
    n, k = x.shape
    h = reference.copy()
    y = np.empty(n)
    states = np.empty(n, dtype=np.int64)
    for i in range(n):
        if i:
            eta = 0.0
            for j in range(k):
                eta += x[i, j] * theta[k * states[i - 1] + j]
            q = min(max(_sigmoid(eta), EPS), 1 - EPS)
            for j in range(2):
                h[j] = omega[j] + alpha[j] * (y[i - 1] - mu[j]) ** 2 + beta[j] * h[j]
        else:
            p0 = min(max(_sigmoid(x[i] @ theta[:k]), EPS), 1 - EPS)
            p1 = min(max(_sigmoid(x[i] @ theta[k : 2 * k]), EPS), 1 - EPS)
            q = p0 / (p0 + 1 - p1)
        s = int(uniform[i] < q)
        states[i] = s
        y[i] = mu[s] + math.sqrt(h[s]) * innovation[i]
    return y, states


def simulate(x, theta, student, seed):
    seed = np.random.SeedSequence(seed)
    a, b = (np.random.default_rng(s) for s in seed.spawn(2))
    if student:
        nu = 2 + math.exp(theta[-1])
        innovation = b.standard_t(nu, len(x)) * math.sqrt((nu - 2) / nu)
    else:
        innovation = b.normal(size=len(x))
    return _simulation(
        x, theta, *unpack(theta, x.shape[1]), a.random(len(x)), innovation
    )


def transitions(x, theta):
    k = x.shape[1]
    p = np.clip(expit(x @ theta[: 2 * k].reshape(2, k).T), EPS, 1 - EPS)
    return np.stack((1 - p, p), axis=2)
