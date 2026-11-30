"""Independent Stage 11B.1 source, chronology, fit and score verification."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b1"
OUT = ROOT / "results/11b1"
CHECKS = []


def record(name, status, detail):
    CHECKS.append(dict(check=name, status=status, detail=detail))


def sources():
    rep = pd.read_csv(
        DATA / "representative_month_manifest.csv", dtype={"timestamp_utc": str}
    )
    led = pd.read_csv(OUT / "source_coverage_ledger.csv", dtype={"timestamp_utc": str})
    assert (
        len(rep) == len(led) == 11520
        and rep.timestamp_utc.is_unique
        and led.timestamp_utc.is_unique
    )
    manifest_meta = json.loads(
        (OUT / "manifest_audit.json").read_text(encoding="utf-8")
    )
    assert manifest_meta["archived_success_not_in_manifest"] == 0
    assert led.loc[~led.both_listed, "status"].eq("not_in_official_manifest").all()
    assert led.loc[led.status.eq("ok"), "both_listed"].all()
    record(
        "Official manifest and full-month source ledger",
        "PASS",
        f"{int(led.status.eq('ok').sum())}/11520 full-month windows retrieved",
    )
    old = pd.read_csv(OUT / "missing_request_audit.csv")
    retry = pd.read_csv(OUT / "listed_missing_retry.csv")
    assert len(old) == 324 and old.manifest_status.eq("neither_listed").sum() == 319
    assert len(retry) == 5 and retry.retry_status.eq("failed").all()
    assert (
        old.loc[old.manifest_status.eq("both_listed"), "requested_urls_match_manifest"]
        .astype(str)
        .str.lower()
        .eq("true")
        .all()
    )
    record(
        "Archived 404 classification and retries",
        "PASS",
        "319 absent; five correctly requested but still 404 on retry",
    )
    hist = pd.read_csv(
        OUT / "historical_source_coverage.csv", dtype={"timestamp_utc": str}
    )
    assert len(hist) == 4268 * 8 and hist.timestamp_utc.is_unique
    assert hist.groupby("day").size().eq(8).all()
    record(
        "Historical eight-window inventory",
        "PASS",
        f"{int(hist.status.eq('ok').sum())}/{len(hist)} windows retrieved",
    )
    measured = pd.read_csv(OUT / "full_vs_sampled_measurement.csv")
    summary = pd.read_csv(OUT / "representative_month_summary.csv")
    mention = pd.read_csv(OUT / "mention_duplication_audit.csv")
    assert measured.month.nunique() == 4 and len(summary) == 4
    assert summary.full_conflict_duplicate_fraction.eq(0).all()
    assert mention.duplicate_exact_triples.gt(0).all()
    assert (mention.duplicate_exact_triples <= mention.mention_rows).all()
    record(
        "Full-month event and sampled-day Mention duplication",
        "PASS",
        f"{len(measured)} calendar days and {len(mention)} audited Mention days",
    )


def feature_math():
    d = pd.read_csv(DATA / "corrected_news_features.csv")
    assert d.news_day.is_unique and d.news_day.is_monotonic_increasing
    historical = pd.read_csv(
        OUT / "historical_source_coverage.csv", dtype={"timestamp_utc": str}
    )
    actual = historical.status.eq("ok").groupby(historical.day).sum()
    assert np.array_equal(actual.to_numpy(int), d.windows_ok.to_numpy(int))
    assert (d.loc[d.complete_eight_window_day, "windows_ok"] == 8).all()
    rate = d.conflict_rate_per_1000.where(d.complete_eight_window_day)
    assert np.allclose(rate, d.conflict_rate_1d, equal_nan=True, atol=1e-8)
    three = rate.rolling(3, min_periods=3).mean()
    assert np.allclose(three, d.conflict_rate_3d, equal_nan=True, atol=1e-8)
    assert np.allclose(
        three - three.shift(3), d.conflict_rate_change_3d, equal_nan=True, atol=1e-8
    )
    t = d.threat_count_sampled.where(d.complete_eight_window_day)
    n = d.all_events_sampled.where(d.complete_eight_window_day)
    seven = t.rolling(7, min_periods=7).sum() / n.rolling(7, min_periods=7).sum() * 1000
    assert np.allclose(seven, d.threat_rate_7d, equal_nan=True, atol=1e-8)
    record(
        "Eight-window coverage and past-only 1/3/7-day features",
        "PASS",
        f"{len(d)} dates",
    )
    annotation = pd.read_csv(
        OUT / "classification_annotation.csv", keep_default_na=False
    )
    assert len(annotation) >= 300 and annotation.event_id.is_unique
    assert (
        annotation.ground_truth_category.eq("").all()
        and annotation.source_url.ne("").all()
    )
    record(
        "Unlabeled stratified classification sample",
        "PASS",
        f"{len(annotation)} records, zero generated ground truths",
    )
    record(
        "Oil-specific precision and recall",
        "UNRESOLVED",
        "Independent human labels not yet available; N2/N3 excluded",
    )
    record(
        "Complete historical 96-window coverage",
        "UNRESOLVED",
        "Corrected historical sample uses eight fixed windows/day",
    )


def forecast_math(oil):
    panel = pd.read_csv(DATA / f"{oil}_model_panel.csv", parse_dates=["forecast_date"])
    target = pd.read_csv(
        DATA / f"{oil}_stress_targets.csv", parse_dates=["forecast_date"]
    )
    original = pd.read_csv(
        ROOT / "data/stage11b" / f"{oil}_stress_targets.csv",
        parse_dates=["forecast_date"],
    )
    assert target.equals(original)
    eligible = panel.loc[panel.eligible].copy()
    for a, b in (
        ("latest_news_timestamp_used_utc", "forecast_cutoff_utc"),
        ("news_available_assumed_utc", "forecast_cutoff_utc"),
        ("vix_available_assumed_utc", "forecast_cutoff_utc"),
        ("ovx_available_assumed_utc", "forecast_cutoff_utc"),
        ("forecast_cutoff_utc", "target_window_start_utc"),
    ):
        left = pd.to_datetime(eligible[a], utc=True)
        right = pd.to_datetime(eligible[b], utc=True)
        assert (
            (left < right).all()
            if a in ("latest_news_timestamp_used_utc", "forecast_cutoff_utc")
            else (left <= right).all()
        )
    record(
        f"{oil}: original target and timestamp ordering",
        "PASS",
        f"{len(eligible)} eligible dates",
    )
    pred = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    pred = pred.loc[pred.oil.eq(oil)]
    assert pred.groupby(["split", "forecast_date"]).model.nunique().eq(4).all()
    assert pred.probability.between(0, 1, inclusive="neither").all()
    assert (
        pd.to_datetime(pred.fit_max_label_end, utc=True)
        < pd.to_datetime(pred.forecast_cutoff_utc, utc=True)
    ).all()
    fits = pd.read_csv(OUT / "model_fit_log.csv")
    fits = fits.loc[fits.oil.eq(oil)]
    count = 0
    index = eligible.set_index("forecast_date")
    for row in fits.itertuples():
        cutoff = pd.Timestamp(row.first_forecast_cutoff)
        hist = eligible.loc[
            pd.to_datetime(eligible.target_window_end_utc, utc=True) < cutoff
        ]
        assert len(hist) == row.train_n
        p = pred.loc[
            pred.split.eq(row.split)
            & pred.quarter.eq(row.quarter)
            & pred.model.eq(row.model)
        ]
        if row.model == "CF":
            expected = np.full(len(p), hist.stress_5obs.mean())
        else:
            names = json.loads(row.columns)
            x = hist[names].to_numpy(float)
            mu = np.nanmean(x, axis=0)
            x = np.where(np.isfinite(x), x, mu)
            sd = np.std(x, axis=0)
            sd = np.where(sd > 1e-10, sd, 1.0)
            assert np.allclose(mu, json.loads(row.mean), atol=1e-8)
            assert np.allclose(sd, json.loads(row.sd), atol=1e-8)
            xeval = index.loc[p.forecast_date, names].to_numpy(float)
            xeval = np.where(np.isfinite(xeval), xeval, mu)
            beta = np.array(json.loads(row.beta), float)
            expected = expit(beta[0] + ((xeval - mu) / sd) @ beta[1:])
        assert np.allclose(expected, p.probability.to_numpy(float), atol=1e-9)
        count += len(p)
    assert count == len(pred)
    record(
        f"{oil}: matched dates, mature labels and fitted probability paths",
        "PASS",
        f"{len(fits)} fits; {count} probabilities",
    )


def scores():
    p = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    s = pd.read_csv(OUT / "model_performance.csv")
    for row in s.itertuples():
        d = p.loc[p.oil.eq(row.oil) & p.split.eq(row.split) & p.model.eq(row.model)]
        y = d.stress_5obs.to_numpy(float)
        v = d.probability.to_numpy(float)
        assert len(d) == row.n and int(y.sum()) == row.stress_events
        assert np.isclose(np.mean((y - v) ** 2), row.brier, atol=1e-10)
        assert np.isclose(
            np.mean(-(y * np.log(v) + (1 - y) * np.log1p(-v))), row.log_loss, atol=1e-10
        )
    record("Independent Brier/log-loss arithmetic and counts", "PASS", f"{len(s)} rows")
    pair = pd.read_csv(OUT / "paired_comparisons.csv")
    for row in pair.itertuples():
        d = p.loc[p.oil.eq(row.oil) & p.split.eq(row.split)]
        wide = d.pivot(
            index="forecast_date",
            columns="model",
            values=["probability", "stress_5obs"],
        )
        y = wide["stress_5obs"].iloc[:, 0].to_numpy(float)
        a = wide["probability"]["N1"].to_numpy(float)
        b = wide["probability"]["B1"].to_numpy(float)
        if row.metric == "brier":
            loss = (a - y) ** 2 - (b - y) ** 2
        else:
            loss = -(y * np.log(a) + (1 - y) * np.log1p(-a)) + (
                y * np.log(b) + (1 - y) * np.log1p(-b)
            )
        assert np.isclose(loss.mean(), row.mean_left_minus_right, atol=1e-10)
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    1112101,
                    0 if row.oil == "brent" else 1,
                    0 if row.split == "validation" else 1,
                    0,
                    0 if row.metric == "brier" else 1,
                    row.block_length,
                ]
            )
        )
        starts = rng.integers(
            0, len(loss), size=(row.reps, math.ceil(len(loss) / row.block_length))
        )
        ix = ((starts[:, :, None] + np.arange(row.block_length)) % len(loss)).reshape(
            row.reps, -1
        )[:, : len(loss)]
        lo, hi = np.quantile(loss[ix].mean(axis=1), [0.025, 0.975])
        assert np.isclose(2 * loss.mean() - hi, row.basic_ci95_low, atol=1e-9)
        assert np.isclose(2 * loss.mean() - lo, row.basic_ci95_high, atol=1e-9)
    record(
        "Independent paired block-bootstrap intervals", "PASS", f"{len(pair)} intervals"
    )
    baseline = pd.read_csv(OUT / "baseline_matched_comparison.csv")
    assert baseline.shared_dates.gt(0).all()
    record(
        "Archived-baseline comparison on shared dates", "PASS", f"{len(baseline)} rows"
    )


def secondary_and_conditions():
    p = pd.read_csv(OUT / "secondary_predictions.csv", parse_dates=["forecast_date"])
    perf = pd.read_csv(OUT / "secondary_performance.csv")
    assert p.groupby(["oil", "split", "forecast_date"]).model.nunique().eq(4).all()
    assert p.probability.between(0, 1, inclusive="neither").all()
    for oil in ("brent", "wti"):
        target = pd.read_csv(
            DATA / f"{oil}_stress_targets.csv", parse_dates=["forecast_date"]
        )
        observed = p.loc[p.oil.eq(oil) & p.model.eq("B1")].merge(
            target[["forecast_date", "large_next_return"]],
            on="forecast_date",
            suffixes=("_saved", "_target"),
            validate="one_to_one",
        )
        assert observed.one_observation_large_abs_return.eq(
            observed.large_next_return_target
        ).all()
    for row in perf.itertuples():
        d = p.loc[p.oil.eq(row.oil) & p.split.eq(row.split) & p.model.eq(row.model)]
        y = d.one_observation_large_abs_return.to_numpy(float)
        v = d.probability.to_numpy(float)
        assert len(d) == row.n and int(y.sum()) == row.events
        assert np.isclose(np.mean((y - v) ** 2), row.brier, atol=1e-10)
        assert np.isclose(
            np.mean(-(y * np.log(v) + (1 - y) * np.log1p(-v))), row.log_loss, atol=1e-10
        )
    record(
        "Separate one-observation target and score arithmetic",
        "PASS",
        f"{len(perf)} rows",
    )
    thresholds = json.loads(
        (OUT / "conditioning_thresholds.json").read_text(encoding="utf-8")
    )
    for oil in ("brent", "wti"):
        panel = pd.read_csv(DATA / f"{oil}_model_panel.csv")
        train = panel.loc[panel.eligible & panel.split.eq("train")]
        assert np.isclose(
            train.rolling20_sd.quantile(0.75), thresholds[oil]["oil_volatility_q75"]
        )
        assert np.isclose(train.ovx_lag.quantile(0.75), thresholds[oil]["ovx_q75"])
        assert np.isclose(train.ovx_lag.median(), thresholds[oil]["ovx_median"])
    conditional = pd.read_csv(OUT / "conditional_sensitivity.csv")
    assert conditional.n.gt(0).all()
    record(
        "Past-only conditional thresholds", "PASS", f"{len(conditional)} subgroup rows"
    )


def main():
    for name, fn in (
        ("sources", sources),
        ("features", feature_math),
        ("brent", lambda: forecast_math("brent")),
        ("wti", lambda: forecast_math("wti")),
        ("scores", scores),
        ("secondary_and_conditions", secondary_and_conditions),
    ):
        try:
            fn()
        except Exception as exc:
            record(name, "FAIL", repr(exc))
    record(
        "Exact historical news publication time",
        "UNRESOLVED",
        "DATEADDED is first recorded; source-day+2 availability is a stated proxy",
    )
    frame = pd.DataFrame(CHECKS)
    frame.to_csv(OUT / "verification_results.csv", index=False)
    print(frame.status.value_counts().to_dict())
    if frame.status.eq("FAIL").any():
        raise RuntimeError("Stage 11B.1 verification failed")


if __name__ == "__main__":
    main()
