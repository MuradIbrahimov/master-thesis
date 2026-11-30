"""Independent binary-score calculations and dependence-aware paired intervals."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/11b"
MODELS = ("CF", "B0", "B1", "N1", "N2", "N3")
PAIRS = (("N1", "B1"), ("N2", "B1"), ("N3", "B1"), ("N3", "N1"), ("N3", "N2"))
BLOCKS = (10, 20)
REPS = 2000
SEED = 1112101


def losses(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.square(p - y), -(y * np.log(p) + (1 - y) * np.log1p(-p))


def discrimination(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return np.nan, np.nan, np.nan
    ranks = rankdata(p, method="average")
    roc = (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (
        positives * negatives
    )
    frame = (
        pd.DataFrame({"p": p, "y": y})
        .groupby("p", as_index=False)
        .agg(tp=("y", "sum"), total=("y", "size"))
    )
    frame = frame.sort_values("p", ascending=False)
    tp = frame.tp.cumsum().to_numpy()
    seen = frame.total.cumsum().to_numpy()
    recall = np.r_[0, tp / positives]
    precision = np.r_[1, tp / seen]
    pr_auc = float(np.trapezoid(precision, recall))
    avg_precision = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))
    return float(roc), pr_auc, avg_precision


def calibration(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    if len(y) < 30 or y.min() == y.max():
        return np.nan, np.nan, "not_estimable_single_class_or_small_n"
    x = np.column_stack([np.ones(len(y)), logit(np.clip(p, 1e-8, 1 - 1e-8))])

    def obj(b):
        eta = x @ b
        phat = expit(eta)
        return np.logaddexp(0, eta).sum() - y @ eta, x.T @ (phat - y)

    result = minimize(
        obj, [0.0, 1.0], method="L-BFGS-B", jac=True, bounds=[(-20, 20), (-20, 20)]
    )
    return (
        (float(result.x[0]), float(result.x[1]), "ok")
        if result.success
        else (np.nan, np.nan, str(result.message))
    )


def f1_threshold(frame):
    y = frame.stress_5obs.to_numpy(int)
    p = frame.probability.to_numpy(float)
    choices = []
    for t in np.linspace(0.05, 0.95, 91):
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        choices.append((f1, -abs(t - 0.5), t))
    return float(max(choices)[2])


def paired(a, b, oil, split, left, right, metric, block):
    d = np.asarray(a - b, float)
    n = len(d)
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [
                SEED,
                0 if oil == "brent" else 1,
                0 if split == "validation" else 1,
                list(PAIRS).index((left, right)),
                0 if metric == "brier" else 1,
                block,
            ]
        )
    )
    starts = rng.integers(0, n, size=(REPS, math.ceil(n / block)))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(REPS, -1)[:, :n]
    observed = d.mean()
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    centered = (d - observed)[idx].mean(axis=1)
    p = min(
        1.0,
        (1 + 2 * min(np.sum(centered >= observed), np.sum(centered <= observed)))
        / (REPS + 1),
    )
    return dict(
        oil=oil,
        split=split,
        left=left,
        right=right,
        metric=metric,
        n=n,
        block_length=block,
        reps=REPS,
        seed=SEED,
        mean_left_minus_right=float(observed),
        basic_ci95_low=float(2 * observed - hi),
        basic_ci95_high=float(2 * observed - lo),
        equal_tail_p=float(p),
    )


def main():
    predictions = pd.read_csv(
        OUT / "model_predictions.csv", parse_dates=["forecast_date"]
    )
    predictions = predictions.loc[predictions.case.eq("primary")]
    assert (
        predictions.groupby(["oil", "split", "forecast_date"])
        .model.nunique()
        .eq(len(MODELS))
        .all()
    )
    thresholds = []
    for (oil, name), group in predictions.loc[
        predictions.split.eq("validation")
    ].groupby(["oil", "model"]):
        thresholds.append(
            dict(
                oil=oil,
                model=name,
                threshold=f1_threshold(group),
                selected_on="2020-2022 validation F1",
            )
        )
    threshold_frame = pd.DataFrame(thresholds)
    threshold_frame.to_csv(OUT / "decision_thresholds.csv", index=False)
    rows, comparisons, scored = [], [], []
    for (oil, split), block in predictions.groupby(["oil", "split"]):
        wide_p = block.pivot(
            index="forecast_date", columns="model", values="probability"
        )
        wide_y = block.pivot(
            index="forecast_date", columns="model", values="stress_5obs"
        )
        assert wide_p.notna().all().all() and wide_y.nunique(axis=1).eq(1).all()
        y = wide_y.iloc[:, 0].to_numpy(int)
        loss_vectors = {}
        for name in MODELS:
            part = block.loc[block.model.eq(name)].sort_values("forecast_date")
            p = part.probability.to_numpy(float)
            assert (
                part.forecast_date.to_numpy().tolist()
                == wide_p.index.to_numpy().tolist()
            )
            brier, logloss = losses(y, p)
            loss_vectors[name] = (brier, logloss)
            roc, pr, ap = discrimination(y, p)
            intercept, slope, calstatus = calibration(y, p)
            threshold = float(
                threshold_frame.loc[
                    threshold_frame.oil.eq(oil) & threshold_frame.model.eq(name),
                    "threshold",
                ].iloc[0]
            )
            flags = p >= threshold
            rows.append(
                dict(
                    oil=oil,
                    split=split,
                    model=name,
                    n=len(y),
                    stress_events=int(y.sum()),
                    prevalence=float(y.mean()),
                    brier=float(brier.mean()),
                    log_loss=float(logloss.mean()),
                    roc_auc=roc,
                    pr_auc=pr,
                    average_precision=ap,
                    calibration_intercept=intercept,
                    calibration_slope=slope,
                    calibration_status=calstatus,
                    decision_threshold=threshold,
                    false_positives=int(np.sum(flags & (y == 0))),
                    false_negatives=int(np.sum(~flags & (y == 1))),
                )
            )
            scored.append(
                part[["oil", "split", "forecast_date", "model"]].assign(
                    brier_loss=brier, binary_log_loss=logloss
                )
            )
        for left, right in PAIRS:
            for metric_index, metric in enumerate(("brier", "log_loss")):
                for length in BLOCKS:
                    comparisons.append(
                        paired(
                            loss_vectors[left][metric_index],
                            loss_vectors[right][metric_index],
                            oil,
                            split,
                            left,
                            right,
                            metric,
                            length,
                        )
                    )
    pd.DataFrame(rows).to_csv(
        OUT / "model_performance.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(comparisons).to_csv(
        OUT / "paired_comparisons.csv", index=False, float_format="%.12g"
    )
    pd.concat(scored, ignore_index=True).to_csv(
        OUT / "individual_losses.csv", index=False, float_format="%.12g"
    )
    print(
        pd.DataFrame(rows)[
            ["oil", "split", "model", "n", "stress_events", "brier", "log_loss"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
