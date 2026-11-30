"""Compare archived Stage 11B and repaired scores on exactly shared dates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/11b1"


def metrics(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.mean((y - p) ** 2), np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p)))


def main():
    old = pd.read_csv(
        ROOT / "results/11b/model_predictions.csv", parse_dates=["forecast_date"]
    )
    new = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    cols = ["oil", "split", "model", "forecast_date", "stress_5obs", "probability"]
    m = new[cols].merge(
        old[cols],
        on=["oil", "split", "model", "forecast_date"],
        suffixes=("_new", "_old"),
        validate="one_to_one",
    )
    assert m.stress_5obs_new.eq(m.stress_5obs_old).all()
    out = []
    for (oil, split, model), g in m.groupby(["oil", "split", "model"]):
        if model not in ("B0", "B1", "N1"):
            continue
        y = g.stress_5obs_new.to_numpy(float)
        bn, ln = metrics(y, g.probability_new.to_numpy(float))
        bo, lo = metrics(y, g.probability_old.to_numpy(float))
        out.append(
            dict(
                oil=oil,
                split=split,
                model=model,
                shared_dates=len(g),
                corrected_brier=bn,
                archived_brier_on_shared_dates=bo,
                corrected_log_loss=ln,
                archived_log_loss_on_shared_dates=lo,
            )
        )
    pd.DataFrame(out).to_csv(
        OUT / "baseline_matched_comparison.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
