"""Rolling stable VAR(1), row-normalized generalized FEVD and spillovers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
MARKETS = ("brent", "wti", "gas", "xle")
SEED = 120012


def gfevd(y, horizon=10, reorder=None):
    """theta[i,j] receives at market i from generalized shock j."""
    x = np.asarray(y, float)
    if reorder is not None:
        x = x[:, reorder]
    scale = x.std(axis=0, ddof=0)
    if np.any(scale <= 1e-10):
        raise ValueError("constant volatility proxy in window")
    z = (x - x.mean(axis=0)) / scale
    X = np.column_stack([np.ones(len(z) - 1), z[:-1]])
    Y = z[1:]
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    A = beta[1:].T
    resid = Y - X @ beta
    sigma = (resid.T @ resid) / (len(z) - 1 - X.shape[1])
    eig = np.linalg.eigvalsh(sigma)
    spectral = float(max(abs(np.linalg.eigvals(A))))
    condition = float(np.linalg.cond(X))
    if eig.min() <= 1e-10 or spectral >= 1 or condition > 1e10:
        raise ValueError(
            f"unstable_or_singular_VAR spectral={spectral:.6g} min_eig={eig.min():.6g} cond={condition:.6g}"
        )
    n = z.shape[1]
    numerator = np.zeros((n, n))
    denominator = np.zeros(n)
    power = np.eye(n)
    for _ in range(horizon):
        impulse = power @ sigma
        numerator += (impulse**2) / np.diag(sigma)[None, :]
        denominator += np.diag(power @ sigma @ power.T)
        power = power @ A
    theta = numerator / denominator[:, None]
    row_sums = theta.sum(axis=1)
    if not np.isfinite(theta).all() or np.any(row_sums <= 0):
        raise ValueError("nonfinite generalized FEVD")
    normalized = theta / row_sums[:, None]
    assert np.allclose(normalized.sum(axis=1), 1, atol=1e-10)
    return normalized, spectral, condition, float(eig.min())


def summarize(theta):
    n = theta.shape[0]
    scaled = 100 * theta / n
    received = scaled.sum(axis=1) - np.diag(scaled)
    transmitted = scaled.sum(axis=0) - np.diag(scaled)
    tci = float(received.sum())
    assert np.isclose(tci, transmitted.sum(), atol=1e-9)
    assert np.isclose(np.sum(transmitted - received), 0, atol=1e-9)
    return tci, received, transmitted, transmitted - received, scaled


def run_variant(frame, window, horizon, proxy, details=False):
    values = frame[[f"{name}_return_pct" for name in MARKETS]].to_numpy(float)
    values = np.abs(values) if proxy == "absolute" else np.square(values)
    rows = []
    directions = []
    failures = []
    for idx in range(window - 1, len(frame)):
        day = frame.date.iloc[idx]
        block = values[idx - window + 1 : idx + 1]
        try:
            theta, rho, cond, mineig = gfevd(block, horizon)
            tci, recv, trans, net, scaled = summarize(theta)
            row = dict(
                date=day,
                window_start=frame.date.iloc[idx - window + 1],
                window_end=day,
                window_n=window,
                horizon=horizon,
                proxy=proxy,
                stable=True,
                tci=tci,
                spectral_radius=rho,
                design_condition=cond,
                min_cov_eigenvalue=mineig,
                max_row_sum_error=float(np.max(np.abs(theta.sum(axis=1) - 1))),
            )
            for j, name in enumerate(MARKETS):
                row[f"{name}_transmitted"] = trans[j]
                row[f"{name}_received"] = recv[j]
                row[f"{name}_net"] = net[j]
            row["brent_to_gas"] = scaled[2, 0]
            row["brent_to_xle"] = scaled[3, 0]
            row["wti_to_xle"] = scaled[3, 1]
            row["oil_to_xle"] = scaled[3, 0] + scaled[3, 1]
            rows.append(row)
            if details:
                for origin in range(4):
                    directions.append(
                        dict(
                            date=day,
                            market=MARKETS[origin],
                            transmitted=trans[origin],
                            received=recv[origin],
                            net=net[origin],
                            connectedness_role="origin_and_destination",
                        )
                    )
                    for dest in range(4):
                        if dest != origin:
                            directions.append(
                                dict(
                                    date=day,
                                    market=MARKETS[origin],
                                    destination=MARKETS[dest],
                                    origin=MARKETS[origin],
                                    pairwise_to_destination=scaled[dest, origin],
                                    pairwise_net_to_destination=scaled[dest, origin]
                                    - scaled[origin, dest],
                                    connectedness_role="pairwise",
                                )
                            )
            if details and idx in (
                window - 1,
                min(window + 500, len(frame) - 1),
                len(frame) - 1,
            ):
                perm = np.array([2, 0, 3, 1])
                alt, _, _, _ = gfevd(block, horizon, reorder=perm)
                inv = np.argsort(perm)
                assert np.allclose(theta, alt[np.ix_(inv, inv)], atol=1e-8)
        except Exception as exc:
            failures.append(
                dict(
                    date=day,
                    window_n=window,
                    horizon=horizon,
                    proxy=proxy,
                    error=repr(exc),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(directions), pd.DataFrame(failures)


def main():
    frame = pd.read_csv(DATA / "common_market_returns.csv", parse_dates=["date"])
    assert frame.date.is_unique and frame.date.is_monotonic_increasing
    primary, directional, fail = run_variant(frame, 252, 10, "absolute", True)
    if primary.empty:
        raise RuntimeError("No stable primary rolling VAR estimates")
    primary.to_csv(OUT / "rolling_connectedness.csv", index=False, float_format="%.12g")
    directional.to_csv(
        OUT / "directional_connectedness.csv", index=False, float_format="%.12g"
    )
    allfail = [fail]
    variants = []
    for window, horizon, proxy in (
        (252, 5, "absolute"),
        (252, 20, "absolute"),
        (500, 10, "absolute"),
        (252, 10, "squared"),
    ):
        result, _, failed = run_variant(frame, window, horizon, proxy)
        variants.append(result)
        allfail.append(failed)
        print(
            "variant",
            window,
            horizon,
            proxy,
            len(result),
            "valid",
            len(failed),
            "failed",
            flush=True,
        )
    pd.concat(variants, ignore_index=True).to_csv(
        OUT / "robustness_connectedness_paths.csv", index=False, float_format="%.12g"
    )
    failures = (
        pd.concat(allfail, ignore_index=True)
        if any(len(f) for f in allfail)
        else pd.DataFrame(columns=["date", "window_n", "horizon", "proxy", "error"])
    )
    failures.to_csv(OUT / "var_failures.csv", index=False)
    (OUT / "connectedness_metadata.json").write_text(
        json.dumps(
            dict(
                market_order=MARKETS,
                primary_window=252,
                VAR_lags=1,
                FEVD_horizon=10,
                proxy="absolute percentage log returns",
                FEVD_orientation="row affected/receiving, column shock/transmitting",
                row_normalization="each generalized FEVD row divided by its unnormalized row sum",
                directional_scale="100/n_markets times each row-normalized FEVD contribution",
                stability="spectral_radius<1, positive residual covariance, condition<1e10",
                primary_valid=len(primary),
                primary_failed=len(fail),
                reordering_checks="three selected dates",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "primary",
        len(primary),
        "failed",
        len(fail),
        "TCI mean",
        primary.tci.mean(),
        flush=True,
    )


if __name__ == "__main__":
    main()
