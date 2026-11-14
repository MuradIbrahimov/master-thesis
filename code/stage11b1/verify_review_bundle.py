"""Check core Stage 11B.1 results using only the compact review ZIP contents."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/11b1"
DATA = ROOT / "data/stage11b1"
SEED = 1112101


def main():
    pred = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    fit = pd.read_csv(OUT / "model_fit_log.csv")
    perf = pd.read_csv(OUT / "model_performance.csv")
    paired = pd.read_csv(OUT / "paired_comparisons.csv")
    checks = 0
    for oil in ("brent", "wti"):
        panel = pd.read_csv(DATA / f"{oil}_model_panel.csv", parse_dates=["forecast_date"])
        target = pd.read_csv(DATA / f"{oil}_stress_targets.csv", parse_dates=["forecast_date"])
        panel = panel.loc[panel.eligible]
        p = pred.loc[pred.oil.eq(oil)]
        f = fit.loc[fit.oil.eq(oil)]
        assert p.groupby(["split", "forecast_date"]).model.nunique().eq(4).all()
        assert p.probability.between(0, 1, inclusive="neither").all()
        assert p.merge(target[["forecast_date", "stress_5obs"]], on="forecast_date",
                       suffixes=("_saved", "_target")).eval("stress_5obs_saved == stress_5obs_target").all()
        assert (pd.to_datetime(p.fit_max_label_end, utc=True) <
                pd.to_datetime(p.forecast_cutoff_utc, utc=True)).all()
        for source in ("latest_news_timestamp_used_utc",):
            assert (pd.to_datetime(p[source], utc=True) <=
                    pd.to_datetime(p.forecast_cutoff_utc, utc=True)).all()
        matched_panel = panel.set_index("forecast_date").loc[p.forecast_date]
        for source in ("news_available_assumed_utc", "vix_available_assumed_utc",
                       "ovx_available_assumed_utc"):
            assert (pd.to_datetime(matched_panel[source].to_numpy(), utc=True) <=
                    pd.to_datetime(p.forecast_cutoff_utc, utc=True)).all()
        assert (pd.to_datetime(p.forecast_cutoff_utc, utc=True) <
                pd.to_datetime(p.target_window_start_utc, utc=True)).all()
        indexed = panel.set_index("forecast_date")
        for row in f.itertuples():
            hist = panel.loc[pd.to_datetime(panel.target_window_end_utc, utc=True) <
                             pd.Timestamp(row.first_forecast_cutoff)]
            block = p.loc[p.model.eq(row.model) & p.split.eq(row.split) &
                          p.quarter.eq(row.quarter)]
            assert len(hist) == row.train_n and int(hist.stress_5obs.sum()) == row.train_events
            if row.model == "CF":
                expected = np.full(len(block), hist.stress_5obs.mean())
            else:
                cols = json.loads(row.columns)
                x = hist[cols].to_numpy(float)
                mu = np.nanmean(x, axis=0)
                x = np.where(np.isfinite(x), x, mu)
                sd = np.std(x, axis=0)
                sd = np.where(sd > 1e-10, sd, 1.0)
                assert np.allclose(mu, json.loads(row.mean), atol=1e-8)
                assert np.allclose(sd, json.loads(row.sd), atol=1e-8)
                x_now = indexed.loc[block.forecast_date, cols].to_numpy(float)
                x_now = np.where(np.isfinite(x_now), x_now, mu)
                beta = np.asarray(json.loads(row.beta), float)
                expected = expit(beta[0] + ((x_now - mu) / sd) @ beta[1:])
            assert np.allclose(expected, block.probability.to_numpy(float), atol=1e-9)
        checks += 1
    for row in perf.itertuples():
        block = pred.loc[pred.oil.eq(row.oil) & pred.split.eq(row.split) &
                         pred.model.eq(row.model)]
        y = block.stress_5obs.to_numpy(float)
        q = block.probability.to_numpy(float)
        assert len(y) == row.n and int(y.sum()) == row.stress_events
        assert np.isclose(np.mean((q - y) ** 2), row.brier, atol=1e-10)
        assert np.isclose(np.mean(-(y * np.log(q) + (1 - y) * np.log1p(-q))),
                          row.log_loss, atol=1e-10)
    checks += 1
    for row in paired.itertuples():
        block = pred.loc[pred.oil.eq(row.oil) & pred.split.eq(row.split)]
        wide = block.pivot(index="forecast_date", columns="model",
                           values=["probability", "stress_5obs"])
        y = wide["stress_5obs"].iloc[:, 0].to_numpy(float)
        a = wide["probability"]["N1"].to_numpy(float)
        b = wide["probability"]["B1"].to_numpy(float)
        if row.metric == "brier":
            d = (a - y) ** 2 - (b - y) ** 2
        else:
            d = -(y * np.log(a) + (1-y) * np.log1p(-a)) + (y * np.log(b) + (1-y) * np.log1p(-b))
        assert np.isclose(d.mean(), row.mean_left_minus_right, atol=1e-10)
        rng = np.random.default_rng(np.random.SeedSequence([SEED,
            0 if row.oil == "brent" else 1, 0 if row.split == "validation" else 1,
            0, 0 if row.metric == "brier" else 1, row.block_length]))
        starts = rng.integers(0, len(d), size=(row.reps, math.ceil(len(d) / row.block_length)))
        ix = ((starts[:, :, None] + np.arange(row.block_length)) % len(d)).reshape(row.reps, -1)[:, :len(d)]
        lo, hi = np.quantile(d[ix].mean(axis=1), [.025, .975])
        assert np.isclose(2*d.mean()-hi, row.basic_ci95_low, atol=1e-9)
        assert np.isclose(2*d.mean()-lo, row.basic_ci95_high, atol=1e-9)
    checks += 1
    print(f"PASS: {checks} grouped checks; {len(fit)} fits, {len(pred)} probabilities, "
          f"{len(perf)} scores, {len(paired)} paired intervals")


if __name__ == "__main__":
    main()
