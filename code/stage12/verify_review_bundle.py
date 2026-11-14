"""Recalculate key Stage 12 tables using only files in the review ZIP."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage12"
OUT = ROOT / "results/12_connectedness"
MODELS = ("B0", "B1", "C1", "C2", "C3")
PAIRS = (("C1", "B1"), ("C2", "B1"), ("C3", "B1"), ("C3", "C1"), ("C3", "C2"))


def main():
    common = pd.read_csv(DATA / "common_market_returns.csv", parse_dates=["date"])
    panel = pd.read_csv(DATA / "forecast_panel.csv", parse_dates=["forecast_date", "target_first_date",
        "target_last_date", "connectedness_source_date", "brent_regime_source_date",
        "brent_laterfit_source_date", "vix_source_date", "ovx_source_date"])
    targets = pd.read_csv(DATA / "stress_targets.csv", parse_dates=["forecast_date", "target_last_date"])
    rolling = pd.read_csv(OUT / "rolling_connectedness.csv", parse_dates=["date", "window_start", "window_end"])
    direction = pd.read_csv(OUT / "directional_connectedness.csv", parse_dates=["date"])
    prediction = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date", "target_first_date",
        "target_last_date", "fit_max_label_date", "connectedness_source_date", "brent_regime_source_date",
        "vix_source_date", "ovx_source_date"])
    fits = pd.read_csv(OUT / "model_fit_log.csv")
    performance = pd.read_csv(OUT / "model_performance.csv")
    comparisons = pd.read_csv(OUT / "paired_comparisons.csv")
    regimes = pd.read_csv(OUT / "regime_connectedness.csv")
    robustness = pd.read_csv(OUT / "robustness_results.csv")
    verification = pd.read_csv(OUT / "verification_results.csv")
    assert len(common) == 5135 and common.date.is_unique and common.date.is_monotonic_increasing
    assert len(rolling) == len(common) - 251 and rolling.spectral_radius.lt(1).all()
    assert rolling.max_row_sum_error.max() < 1e-9
    markets = ("brent", "wti", "gas", "xle")
    assert np.allclose(rolling[[f"{m}_received" for m in markets]].sum(axis=1), rolling.tci, atol=1e-8)
    assert np.allclose(rolling[[f"{m}_net" for m in markets]].sum(axis=1), 0, atol=1e-8)
    market_rows = direction.loc[direction.connectedness_role.eq("origin_and_destination")]
    assert len(market_rows) == 4 * len(rolling)
    for market in markets:
        q = market_rows.loc[market_rows.market.eq(market)].sort_values("date")
        assert np.array_equal(q.date.to_numpy(), rolling.date.to_numpy())
        assert np.allclose(q.net, rolling[f"{market}_net"], atol=1e-8)
    assert len(targets) == len(common) - 5
    expected_threshold = targets.loc[targets.target_last_date.le("2011-12-31"),
                                     "future_mean_squared_return_pct2"].quantile(.9)
    assert abs(expected_threshold - targets.threshold_pct2.iloc[0]) < 1e-8
    assert panel.loc[panel.eligible, "target_first_date"].gt(panel.loc[panel.eligible, "forecast_date"]).all()
    assert panel.loc[panel.eligible, "connectedness_source_date"].le(
        panel.loc[panel.eligible, "forecast_date"] - pd.Timedelta(days=7)).all()
    assert prediction.groupby(["split", "forecast_date"]).model.nunique().eq(5).all()
    assert prediction.fit_max_label_date.lt(prediction.forecast_date).all()
    assert prediction.probability.between(0, 1, inclusive="neither").all()
    indexed = panel.set_index("forecast_date")
    max_probability_error = 0.0
    for row in fits.itertuples():
        q = prediction.loc[prediction.split.eq(row.split) & prediction.quarter.eq(row.quarter)
                           & prediction.model.eq(row.model)]
        x = indexed.loc[q.forecast_date].copy()
        if row.split == "later":
            x["brent_prior_high_prob"] = x.brent_prior_high_prob_laterfit
        columns = json.loads(row.columns)
        mu = np.array(json.loads(row.mean)); sd = np.array(json.loads(row.sd))
        beta = np.array(json.loads(row.beta))
        recalculated = expit(beta[0] + ((x[columns].to_numpy(float)-mu)/sd) @ beta[1:])
        max_probability_error = max(max_probability_error,
                                    float(np.max(np.abs(recalculated-q.probability.to_numpy(float)))))
    assert max_probability_error < 1e-8
    for row in performance.itertuples():
        q = prediction.loc[prediction.split.eq(row.split) & prediction.model.eq(row.model)]
        y = q.stress_5obs.to_numpy(float); p = q.probability.to_numpy(float)
        brier = np.mean((p-y)**2)
        logloss = np.mean(-(y*np.log(p)+(1-y)*np.log1p(-p)))
        assert len(q) == row.n and int(y.sum()) == row.events
        assert abs(brier-row.brier) < 1e-9 and abs(logloss-row.log_loss) < 1e-9
        rr = robustness.loc[robustness.case.eq("primary") & robustness.split.eq(row.split)
                            & robustness.model.eq(row.model)].iloc[0]
        assert abs(rr.brier-row.brier) < 1e-9
    for row in comparisons.itertuples():
        q = prediction.loc[prediction.split.eq(row.split)].pivot(
            index="forecast_date", columns="model", values="probability")
        y = prediction.loc[prediction.split.eq(row.split) & prediction.model.eq(row.left)].set_index(
            "forecast_date").loc[q.index, "stress_5obs"].to_numpy(float)
        a = q[row.left].to_numpy(float); b = q[row.right].to_numpy(float)
        if row.metric == "brier":
            diff = (a-y)**2-(b-y)**2
        else:
            diff = -(y*np.log(a)+(1-y)*np.log1p(-a))+(y*np.log(b)+(1-y)*np.log1p(-b))
        assert abs(diff.mean()-row.mean_left_minus_right) < 1e-9
        rng = np.random.default_rng(np.random.SeedSequence([int(row.seed),
            0 if row.split == "validation" else 1, PAIRS.index((row.left,row.right)),
            0 if row.metric == "brier" else 1, int(row.block_length)]))
        block = int(row.block_length); n = len(diff); reps = int(row.reps)
        starts = rng.integers(0,n,size=(reps,math.ceil(n/block)))
        idx = ((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
        boot = diff[idx].mean(axis=1)
        lo,hi = np.quantile(boot,[.025,.975]); observed = diff.mean()
        centered = (diff-observed)[idx].mean(axis=1)
        pv = min(1.,(1+2*min(np.sum(centered>=observed),
                            np.sum(centered<=observed)))/(reps+1))
        assert abs(2*observed-hi-row.basic_ci95_low) < 1e-9
        assert abs(2*observed-lo-row.basic_ci95_high) < 1e-9
        assert abs(pv-row.equal_tail_p) < 1e-9
    for row in regimes.itertuples():
        q = panel.loc[panel.eligible]
        if row.split != "all_descriptive": q = q.loc[q.split.eq(row.split)]
        if row.state_group == "low_probability": q = q.loc[q.brent_prior_high_prob.le(.2)]
        elif row.state_group == "high_probability": q = q.loc[q.brent_prior_high_prob.ge(.8)]
        else: q = q.loc[q.brent_prior_high_prob.gt(.2) & q.brent_prior_high_prob.lt(.8)]
        assert len(q) == row.n and abs(q.tci.mean()-row.mean_tci) < 1e-8
    assert verification.status.eq("PASS").all()
    print(f"PASS: {len(common)} common dates, {len(rolling)} VAR windows, "
          f"{len(prediction)} forecasts, {len(comparisons)} paired intervals; "
          f"maximum fit-probability error {max_probability_error:.3g}")


if __name__ == "__main__": main()
