"""Preset exploratory subgroup scores using prior-observed market variables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b1"
OUT = ROOT / "results/11b1"


def score(g, label, oil, split):
    y = g.stress_5obs.to_numpy(float)
    a = g.N1.to_numpy(float)
    b = g.B1.to_numpy(float)
    la = -(y * np.log(a) + (1 - y) * np.log1p(-a))
    lb = -(y * np.log(b) + (1 - y) * np.log1p(-b))
    return dict(
        oil=oil,
        split=split,
        condition=label,
        n=len(g),
        stress_events=int(y.sum()),
        N1_brier=float(np.mean((a - y) ** 2)),
        B1_brier=float(np.mean((b - y) ** 2)),
        N1_minus_B1_brier=float(np.mean((a - y) ** 2 - (b - y) ** 2)),
        N1_log_loss=float(la.mean()),
        B1_log_loss=float(lb.mean()),
        N1_minus_B1_log_loss=float((la - lb).mean()),
    )


def main():
    predictions = pd.read_csv(
        OUT / "model_predictions.csv", parse_dates=["forecast_date"]
    )
    results = []
    thresholds = {}
    for oil in ("brent", "wti"):
        panel = pd.read_csv(
            DATA / f"{oil}_model_panel.csv", parse_dates=["forecast_date"]
        )
        train = panel.loc[panel.eligible & panel.split.eq("train")]
        oil_high = float(train.rolling20_sd.quantile(0.75))
        ovx_high = float(train.ovx_lag.quantile(0.75))
        ovx_median = float(train.ovx_lag.median())
        thresholds[oil] = dict(
            oil_volatility_q75=oil_high, ovx_q75=ovx_high, ovx_median=ovx_median
        )
        frame = predictions.loc[
            predictions.oil.eq(oil) & predictions.model.isin(["B1", "N1"])
        ]
        wide = frame.pivot(
            index=["split", "forecast_date"], columns="model", values="probability"
        ).reset_index()
        y = frame.loc[frame.model.eq("B1"), ["split", "forecast_date", "stress_5obs"]]
        wide = wide.merge(y, on=["split", "forecast_date"], validate="one_to_one")
        wide = wide.merge(
            panel[["forecast_date", "rolling20_sd", "ovx_lag"]],
            on="forecast_date",
            validate="one_to_one",
        )
        for split, block in wide.groupby("split"):
            masks = {
                "all": np.ones(len(block), bool),
                "ordinary_both_below_train_q75": (block.rolling20_sd < oil_high)
                & (block.ovx_lag < ovx_high),
                "elevated_prior_oil_volatility": block.rolling20_sd >= oil_high,
                "elevated_prior_OVX": block.ovx_lag >= ovx_high,
                "low_prior_OVX_below_train_median": block.ovx_lag < ovx_median,
                "calendar_2020": block.forecast_date.dt.year.eq(2020),
                "calendar_2022": block.forecast_date.dt.year.eq(2022),
                "other_calendar_years": ~block.forecast_date.dt.year.isin((2020, 2022)),
            }
            for label, mask in masks.items():
                part = block.loc[mask]
                if len(part):
                    results.append(score(part, label, oil, split))
    pd.DataFrame(results).to_csv(
        OUT / "conditional_sensitivity.csv", index=False, float_format="%.12g"
    )
    (OUT / "conditioning_thresholds.json").write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
