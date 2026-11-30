"""Score matched Stage 11B.1 predictions and paired block uncertainty."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage11b"))
from evaluate import calibration, discrimination, f1_threshold, losses, paired

OUT = ROOT / "results/11b1"
MODELS = ("CF", "B0", "B1", "N1")


def main():
    p = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    assert p.groupby(["oil", "split", "forecast_date"]).model.nunique().eq(4).all()
    thresholds = {}
    for key, g in p.loc[p.split.eq("validation")].groupby(["oil", "model"]):
        thresholds[key] = f1_threshold(g)
    rows, pairrows, individual = [], [], []
    for (oil, split), block in p.groupby(["oil", "split"]):
        pivot = block.pivot(
            index="forecast_date", columns="model", values="probability"
        )
        y = (
            block.loc[block.model.eq("B1")]
            .sort_values("forecast_date")
            .stress_5obs.to_numpy(int)
        )
        loss = {}
        for model in MODELS:
            part = block.loc[block.model.eq(model)].sort_values("forecast_date")
            assert part.forecast_date.tolist() == pivot.index.tolist()
            pp = part.probability.to_numpy(float)
            brier, logloss = losses(y, pp)
            loss[model] = (brier, logloss)
            roc, pr, ap = discrimination(y, pp)
            intercept, slope, status = calibration(y, pp)
            t = thresholds[oil, model]
            decision = pp >= t
            rows.append(
                dict(
                    oil=oil,
                    split=split,
                    model=model,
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
                    calibration_status=status,
                    validation_selected_threshold=t,
                    false_positives=int(np.sum(decision & (y == 0))),
                    false_negatives=int(np.sum(~decision & (y == 1))),
                )
            )
            individual.append(
                part[["oil", "split", "model", "forecast_date"]].assign(
                    brier_loss=brier, binary_log_loss=logloss
                )
            )
        for metric_id, metric in enumerate(("brier", "log_loss")):
            for length in (10, 20):
                pairrows.append(
                    paired(
                        loss["N1"][metric_id],
                        loss["B1"][metric_id],
                        oil,
                        split,
                        "N1",
                        "B1",
                        metric,
                        length,
                    )
                )
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "model_performance.csv", index=False, float_format="%.12g")
    pd.DataFrame(pairrows).to_csv(
        OUT / "paired_comparisons.csv", index=False, float_format="%.12g"
    )
    pd.concat(individual, ignore_index=True).to_csv(
        OUT / "individual_losses.csv", index=False, float_format="%.12g"
    )
    print(
        result[
            ["oil", "split", "model", "n", "stress_events", "brier", "log_loss"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
