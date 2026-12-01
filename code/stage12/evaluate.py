"""Matched binary scores and block-bootstrap uncertainty for Stage 12."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/12_connectedness"
MODELS = ("B0", "B1", "C1", "C2", "C3")
PAIRS = (("C1", "B1"), ("C2", "B1"), ("C3", "B1"), ("C3", "C1"), ("C3", "C2"))
SEED = 120512
REPS = 2000
BLOCKS = (10, 20)


def losses(y, p):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log1p(-p))


def discrimination(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return np.nan, np.nan
    ranks = rankdata(p, method="average")
    roc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    q = (
        pd.DataFrame(dict(p=p, y=y))
        .groupby("p", as_index=False)
        .agg(tp=("y", "sum"), n=("y", "size"))
        .sort_values("p", ascending=False)
    )
    tp = q.tp.cumsum().to_numpy()
    seen = q.n.cumsum().to_numpy()
    recall = np.r_[0, tp / n1]
    precision = np.r_[1, tp / seen]
    return roc, float(np.sum(np.diff(recall) * precision[1:]))


def calibration(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if len(y) < 30 or y.min() == y.max():
        return np.nan, np.nan, "insufficient_classes_or_n"
    x = np.column_stack([np.ones(len(y)), logit(np.clip(p, 1e-8, 1 - 1e-8))])

    def obj(b):
        eta = x @ b
        ph = expit(eta)
        return np.logaddexp(0, eta).sum() - y @ eta, x.T @ (ph - y)

    fit = minimize(obj, [0.0, 1.0], method="L-BFGS-B", jac=True, bounds=[(-20, 20)] * 2)
    return (
        (float(fit.x[0]), float(fit.x[1]), "ok")
        if fit.success
        else (np.nan, np.nan, str(fit.message))
    )


def paired(d, split, left, right, metric, block, reps=REPS):
    d = np.asarray(d, float)
    n = len(d)
    mean = float(d.mean())
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                SEED,
                0 if split == "validation" else 1,
                PAIRS.index((left, right)),
                0 if metric == "brier" else 1,
                block,
            ]
        )
    )
    starts = rng.integers(0, n, size=(reps, math.ceil(n / block)))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    centered = (d - mean)[idx].mean(axis=1)
    p = min(
        1.0,
        (1 + 2 * min(np.sum(centered >= mean), np.sum(centered <= mean))) / (reps + 1),
    )
    return dict(
        split=split,
        left=left,
        right=right,
        metric=metric,
        n=n,
        block_length=block,
        reps=reps,
        seed=SEED,
        mean_left_minus_right=mean,
        basic_ci95_low=float(2 * mean - hi),
        basic_ci95_high=float(2 * mean - lo),
        equal_tail_p=float(p),
    )


def score(pred):
    rows = []
    scored = []
    paired_rows = []
    events = []
    for split, block in pred.groupby("split"):
        wide = block.pivot(index="forecast_date", columns="model", values="probability")
        assert list(wide.columns) == list(MODELS) and wide.notna().all().all()
        ywide = block.pivot(
            index="forecast_date", columns="model", values="stress_5obs"
        )
        assert ywide.nunique(axis=1).eq(1).all()
        y = ywide.iloc[:, 0].to_numpy(int)
        loss_vectors = {}
        for name in MODELS:
            part = block.loc[block.model.eq(name)].sort_values("forecast_date")
            assert np.array_equal(part.forecast_date.to_numpy(), wide.index.to_numpy())
            p = part.probability.to_numpy(float)
            bl, ll = losses(y, p)
            loss_vectors[name] = (bl, ll)
            roc, pr = discrimination(y, p)
            cal0, cal1, status = calibration(y, p)
            rows.append(
                dict(
                    split=split,
                    model=name,
                    n=len(y),
                    events=int(y.sum()),
                    prevalence=float(y.mean()),
                    brier=float(bl.mean()),
                    log_loss=float(ll.mean()),
                    roc_auc=roc,
                    pr_auc=pr,
                    calibration_intercept=cal0,
                    calibration_slope=cal1,
                    calibration_status=status,
                    mean_probability=float(p.mean()),
                )
            )
            detail = part[["split", "forecast_date", "model"]].copy()
            detail["brier_loss"] = bl
            detail["log_loss_value"] = ll
            scored.append(detail)
            for label, mask in (
                ("2020", part.forecast_date.dt.year.eq(2020)),
                ("2022", part.forecast_date.dt.year.eq(2022)),
                ("other_years", ~part.forecast_date.dt.year.isin((2020, 2022))),
            ):
                if split != "later" or not mask.any():
                    continue
                yy = y[mask.to_numpy()]
                pp = p[mask.to_numpy()]
                bb, lll = losses(yy, pp)
                r, a = discrimination(yy, pp)
                events.append(
                    dict(
                        period=label,
                        model=name,
                        n=len(yy),
                        events=int(yy.sum()),
                        prevalence=float(yy.mean()),
                        brier=float(bb.mean()),
                        log_loss=float(lll.mean()),
                        roc_auc=r,
                        pr_auc=a,
                    )
                )
        for left, right in PAIRS:
            for k, metric in enumerate(("brier", "log_loss")):
                for length in BLOCKS:
                    paired_rows.append(
                        paired(
                            loss_vectors[left][k] - loss_vectors[right][k],
                            split,
                            left,
                            right,
                            metric,
                            length,
                        )
                    )
    return (
        pd.DataFrame(rows),
        pd.DataFrame(paired_rows),
        pd.concat(scored, ignore_index=True),
        pd.DataFrame(events),
    )


def main():
    p = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    perf, pairs, losses_frame, events = score(p)
    perf.to_csv(OUT / "model_performance.csv", index=False, float_format="%.12g")
    pairs.to_csv(OUT / "paired_comparisons.csv", index=False, float_format="%.12g")
    losses_frame.to_csv(
        OUT / "individual_losses.csv", index=False, float_format="%.12g"
    )
    events.to_csv(OUT / "event_performance.csv", index=False, float_format="%.12g")
    print(
        perf[
            ["split", "model", "n", "events", "brier", "log_loss", "roc_auc", "pr_auc"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
