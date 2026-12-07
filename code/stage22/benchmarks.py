"""Matched econometric predictions and exact fixed-origin horizon expectations."""

import numpy as np
import pandas as pd

from design22 import ROOT, Layout, arrays, fit_point, seed
from fit_models import embed, haas
from summarize import predict

import sys

sys.path.insert(0, str(ROOT / "code/stage15"))
from audit_forecasts import add_losses
from applications import regress

BENCHMARKS = (
    ("GARCH-G", "GARCH", False, ()),
    ("GARCH-T", "GARCH", True, ()),
    ("MS-T", "MS", True, ()),
    ("MS-GARCH-T", "MG", True, ()),
    ("MS-GARCH-VO-T", "MG", True, ("vix", "ovx")),
)


def exact_horizon(mu, omega, alpha, beta, probability, variance, transitions, h):
    """Track E[h_j 1(S=s)] for both states, allowing the two Haas paths to interact."""
    p = np.column_stack([1 - probability, probability])
    q = np.stack([1 - transitions, transitions], axis=-1)
    weighted = variance[:, :, None] * p[:, None, :]
    differences = (mu[:, None] - mu[None, :]) ** 2
    result = np.zeros(len(p))
    for step in range(h):
        state_variance = np.diagonal(weighted, axis1=1, axis2=2)
        result += state_variance.sum(axis=1) + p @ mu**2
        if step + 1 == h:
            break
        innovation = (
            state_variance[:, None, :] + differences[None, :, :] * p[:, None, :]
        )
        predicted = (
            omega[None, :, None] * p[:, None, :]
            + alpha[None, :, None] * innovation
            + beta[None, :, None] * weighted
        )
        weighted = predicted @ q
        p = (p[:, None, :] @ q)[:, 0, :]
    return result / h


def scores(target, prediction):
    return add_losses(
        pd.DataFrame(
            dict(
                observed_return_pct=np.sqrt(target),
                predicted_second_moment_pct2=prediction,
            )
        )
    )


def qlike(target, prediction):
    return float(scores(target, prediction).qlike.mean())


def matched(asset, profile, h, frame, train_mask, selected, columns):
    train = frame.loc[train_mask]
    target = frame.loc[selected]
    fits = []
    output = {
        "Historical": (np.maximum(target.own20.to_numpy(), 1e-8), None),
        "EWMA": (np.maximum(target.ewma.to_numpy(), 1e-8), None),
        "HAR": (regress(train, target, ("own1", "own5", "own20"), h), None),
    }
    earlier = {}
    for tag, kind, student, terms in BENCHMARKS:
        if terms and profile == "history":
            continue
        layout = Layout(kind, terms, student)
        y, x, cuts, scale = arrays(train, terms)
        warm = []
        if terms:
            warm.append(
                (
                    "constant",
                    embed(earlier["MS-GARCH-T"][1], earlier["MS-GARCH-T"][0], layout),
                )
            )
        fit = fit_point(
            layout, y, x, cuts, seed("benchmark", asset, profile, h, tag), warm, grid=5
        )
        assert fit["best"] is not None, (asset, profile, h, tag)
        best = fit["best"]
        coeff = np.asarray(best["theta"])
        earlier[tag] = layout, coeff
        path, *_ = predict(layout, frame, coeff, scale)
        evaluation = path.loc[selected]
        mu, _, omega, alpha, beta = haas.unpack(layout.expanded(coeff), layout.k)
        kwargs = dict(
            mu=mu,
            omega=omega,
            alpha=alpha,
            beta=beta,
            probability=evaluation.state_prior.to_numpy(),
            variance=evaluation[["variance_low", "variance_high"]].to_numpy(),
            transitions=evaluation[["low_to_high", "high_to_high"]].to_numpy(),
        )
        values = exact_horizon(**kwargs, h=h)
        one = exact_horizon(**kwargs, h=1)
        np.testing.assert_allclose(one, evaluation.second_moment, atol=1e-9, rtol=1e-11)
        output[tag] = (values, evaluation.nls.to_numpy() if h == 1 else None)
        fits.append(
            dict(
                model=tag,
                parameters=len(coeff),
                likelihood=best["ll"],
                projected_gradient=best["projected_gradient"],
                fit_boundary=best["boundary"],
                training_n=len(train),
                coefficients=coeff.tolist(),
                scaling=scale,
                valid_starts=sum(r["valid"] for r in fit["attempts"]),
            )
        )
    if "XLE" in asset and profile == "extended":
        for oil, initial in (("WTI", "W"), ("Brent", "B")):
            for add_regime in (False, True):
                group = ("F5" if add_regime else "F4") + (
                    "-Brent" if oil == "Brent" else ""
                )
                # Stage 21's HAR estimator with Stage 22's exactly matched feature dates.
                terms = [
                    v
                    for v in columns[group]
                    if v not in {"own60", "lag_return", "gpr", "garch_feature"}
                ]
                output[f"HAR-X{'3' if add_regime else '2'}-{initial}"] = (
                    regress(train, target, terms, h),
                    None,
                )
    return output, fits
