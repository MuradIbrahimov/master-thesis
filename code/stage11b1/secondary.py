"""Clearly separate one-observation absolute-return stress sensitivity."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/stage11b"))
import train_forecast as base
from evaluate import losses, paired
from train import SPECS

DATA = ROOT / "data/stage11b1"
OUT = ROOT / "results/11b1"


def main():
    base.SPECS = SPECS
    predictions = []
    fitlogs = []
    cvlogs = []
    for oil in ("brent", "wti"):
        panel = pd.read_csv(
            DATA / f"{oil}_model_panel.csv",
            parse_dates=[
                "forecast_date",
                "forecast_cutoff_utc",
                "target_window_end_utc",
            ],
        )
        panel = panel.loc[panel.eligible].copy()
        panel["stress_5obs"] = panel.large_next_return.astype(int)
        cs = {}
        for name in SPECS:
            cs[name], cv = base.choose_c(panel, oil, name)
            cvlogs.append(cv)
        p, f = base.forecast(
            panel, oil, cs, case="secondary_one_observation", specs=SPECS
        )
        predictions.append(p)
        fitlogs.append(f)
    p = pd.concat(predictions, ignore_index=True)
    p = p.rename(columns={"stress_5obs": "one_observation_large_abs_return"})
    p.to_csv(OUT / "secondary_predictions.csv", index=False, float_format="%.12g")
    pd.concat(fitlogs, ignore_index=True).to_csv(
        OUT / "secondary_fit_log.csv", index=False
    )
    pd.concat(cvlogs, ignore_index=True).to_csv(
        OUT / "secondary_hyperparameter_selection.csv", index=False
    )
    rows = []
    pairrows = []
    for (oil, split), block in p.groupby(["oil", "split"]):
        y = (
            block.loc[block.model.eq("B1")]
            .sort_values("forecast_date")
            .one_observation_large_abs_return.to_numpy(int)
        )
        loss = {}
        for model, part in block.groupby("model"):
            part = part.sort_values("forecast_date")
            b, l = losses(y, part.probability.to_numpy(float))
            loss[model] = (b, l)
            rows.append(
                dict(
                    oil=oil,
                    split=split,
                    model=model,
                    n=len(y),
                    events=int(y.sum()),
                    brier=float(b.mean()),
                    log_loss=float(l.mean()),
                    outcome="one_observation_large_abs_return",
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
    pd.DataFrame(rows).to_csv(
        OUT / "secondary_performance.csv", index=False, float_format="%.12g"
    )
    pd.DataFrame(pairrows).to_csv(
        OUT / "secondary_paired_comparisons.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
