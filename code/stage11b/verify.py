"""Independent Stage 11B data, timing, forecast and score checks."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b"
OUT = ROOT / "results/11b"
SEED = 1112101
PAIRS = (("N1", "B1"), ("N2", "B1"), ("N3", "B1"), ("N3", "N1"), ("N3", "N2"))
checks = []


def record(name, status, detail):
    checks.append(dict(check=name, status=status, detail=detail))


def verify_sources():
    total_files = total_events = total_conflict = total_missing = 0
    for year in range(2015, 2027):
        manifest = pd.read_csv(
            DATA / "sampled_archive" / f"{year}_file_manifest.csv",
            dtype={"file_timestamp_utc": str},
        )
        event = pd.read_csv(
            DATA / "sampled_archive" / f"{year}_conflict_events.csv.gz",
            usecols=[
                "event_id",
                "date_added_utc",
                "event_root",
                "quad_class",
                "file_timestamp_utc",
            ],
            dtype=str,
        )
        assert manifest.file_timestamp_utc.is_unique
        assert event.event_id.is_unique
        assert event.quad_class.isin(["3", "4"]).all()
        assert event.date_added_utc.str[:8].eq(event.file_timestamp_utc.str[:8]).all()
        assert event.file_timestamp_utc.isin(manifest.file_timestamp_utc).all()
        total_files += len(manifest)
        total_missing += manifest.status.ne("ok").sum()
        total_events += manifest.all_event_rows.sum()
        total_conflict += len(event)
    record(
        "Archive ordering, unique IDs and source timestamps",
        "PASS",
        f"{total_files} selected 15-minute files; {total_missing} missing; {int(total_events)} sampled events; {total_conflict} conflict events",
    )
    record(
        "Complete GDELT daily coverage",
        "UNRESOLVED",
        "Fixed four of 96 15-minute windows per UTC day; counts are sampled-window counts",
    )


def verify_features():
    daily = pd.read_csv(DATA / "daily_news_features.csv", parse_dates=["news_day"])
    assert daily.news_day.is_unique and daily.news_day.is_monotonic_increasing
    assert (daily.loc[daily.complete_four_window_day, "files_ok"] == 4).all()
    assert (daily.conflict_count_sampled <= daily.all_events_sampled).all()
    assert (daily.threat_count_sampled <= daily.conflict_count_sampled).all()
    for count, surprise, prior in (
        ("conflict_count_sampled", "conflict_surprise", "conflict_prior30_mean"),
        (
            "oil_supply_candidate_count_sampled",
            "oil_supply_candidate_surprise",
            "oil_supply_candidate_prior30_mean",
        ),
    ):
        h = daily[count].where(daily.complete_four_window_day).shift(1)
        mu = h.rolling(30, min_periods=20).mean()
        sd = h.rolling(30, min_periods=20).std(ddof=0)
        got = ((daily[count] - mu) / sd.replace(0, np.nan)).fillna(0)
        assert np.allclose(got, daily[surprise], atol=1e-8)
        assert np.allclose(mu, daily[prior], equal_nan=True, atol=1e-8)
    record(
        "Past-only rolling news statistics",
        "PASS",
        f"{len(daily)} daily rows independently recomputed",
    )
    record(
        "Oil-supply URL classification precision",
        "UNRESOLVED",
        "Rule and validation examples saved; no article-level manual truth labels",
    )


def verify_targets(oil):
    target = pd.read_csv(
        DATA / f"{oil}_stress_targets.csv",
        parse_dates=[
            "forecast_date",
            "previous_observed_price_date",
            "target_last_return_date",
        ],
    )
    if oil == "brent":
        raw = pd.read_csv(
            ROOT / "data/processed/01_brent_max.csv", parse_dates=["date"]
        )
        ret = raw.brent_return_pct.to_numpy(float)
        dates = raw.date
    else:
        raw = pd.read_csv(
            ROOT / "data/processed/01_wti_price_return_audit.csv", parse_dates=["date"]
        )
        raw = raw.loc[raw.return_valid.eq(True)]
        ret = raw.wti_return_pct.to_numpy(float)
        dates = raw.date
    index = {pd.Timestamp(x): i for i, x in enumerate(dates)}
    for row in target.itertuples():
        i = index[row.forecast_date]
        window = ret[i : i + 5]
        assert len(window) == 5 and np.isclose(
            np.mean(window**2), row.future_mean_squared_return_pct2, atol=1e-8
        )
        assert np.isclose(abs(window[0]), row.first_abs_return_pct, atol=1e-8)
        assert dates.iloc[i + 4] == row.target_last_return_date
        assert pd.Timestamp(row.previous_observed_price_date) == pd.Timestamp(
            raw.iloc[i].previous_observed_date
        )
    basis = target.loc[target.target_last_return_date.le("2017-12-19")]
    assert np.isclose(
        basis.future_mean_squared_return_pct2.quantile(0.9),
        target.stress_threshold_pct2.iloc[0],
    )
    assert np.isclose(
        basis.first_abs_return_pct.quantile(0.95),
        target.large_abs_threshold_pct.iloc[0],
    )
    assert np.array_equal(
        target.stress_5obs.to_numpy(int),
        (
            target.future_mean_squared_return_pct2 > target.stress_threshold_pct2
        ).to_numpy(int),
    )
    assert np.array_equal(
        target.large_next_return.to_numpy(int),
        (target.first_abs_return_pct > target.large_abs_threshold_pct).to_numpy(int),
    )
    assert (
        pd.to_datetime(target.forecast_cutoff_utc, utc=True)
        < pd.to_datetime(target.target_window_start_utc, utc=True)
    ).all()
    record(
        f"{oil}: stress targets and train-only threshold",
        "PASS",
        f"{len(target)} five-return windows checked",
    )


def verify_panel_and_predictions(oil):
    panel = pd.read_csv(
        DATA / f"{oil}_model_panel.csv",
        parse_dates=[
            "forecast_date",
            "forecast_cutoff_utc",
            "target_window_start_utc",
            "target_window_end_utc",
            "latest_news_timestamp_used_utc",
            "news_available_assumed_utc",
            "vix_available_assumed_utc",
            "ovx_available_assumed_utc",
            "latest_oil_return_date",
            "vix_source_date",
            "ovx_source_date",
        ],
    )
    e = panel.loc[panel.eligible]
    assert e.forecast_date.is_unique and e.forecast_date.is_monotonic_increasing
    assert (e.forecast_cutoff_utc < e.target_window_start_utc).all()
    assert (e.latest_news_timestamp_used_utc < e.forecast_cutoff_utc).all()
    assert (e.news_available_assumed_utc <= e.forecast_cutoff_utc).all()
    assert (e.vix_available_assumed_utc <= e.forecast_cutoff_utc).all()
    assert (e.ovx_available_assumed_utc <= e.forecast_cutoff_utc).all()
    assert (
        e.latest_oil_return_date
        < e.forecast_cutoff_utc.dt.tz_localize(None).dt.normalize()
    ).all()
    assert (
        e.vix_source_date < e.forecast_cutoff_utc.dt.tz_localize(None).dt.normalize()
    ).all()
    assert (
        e.ovx_source_date < e.forecast_cutoff_utc.dt.tz_localize(None).dt.normalize()
    ).all()
    record(
        f"{oil}: predictor and target chronology",
        "PASS",
        f"{len(e)} eligible dated rows",
    )

    pred = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    pred = pred.loc[pred.oil.eq(oil) & pred.case.eq("primary")]
    assert pred.groupby(["split", "forecast_date"]).model.nunique().eq(6).all()
    assert pred.probability.between(0, 1, inclusive="neither").all()
    assert (
        pd.to_datetime(pred.fit_max_label_end, utc=True)
        < pd.to_datetime(pred.forecast_cutoff_utc, utc=True)
    ).all()
    assert set(pred.forecast_date).issubset(set(e.forecast_date))
    record(
        f"{oil}: model dates, probabilities and label embargo",
        "PASS",
        f"{len(pred)} predictions, six per evaluation date",
    )

    fits = pd.read_csv(OUT / "model_fit_log.csv")
    fits = fits.loc[fits.oil.eq(oil) & fits.case.eq("primary")]
    checked_probabilities = 0
    for row in fits.itertuples():
        first = pd.Timestamp(row.first_forecast_cutoff)
        hist = e.loc[pd.to_datetime(e.target_window_end_utc, utc=True).lt(first)]
        assert (
            len(hist) == row.train_n and int(hist.stress_5obs.sum()) == row.train_events
        )
        saved = pred.loc[
            pred.quarter.eq(row.quarter)
            & pred.split.eq(row.split)
            & pred.model.eq(row.model)
        ].sort_values("forecast_date")
        assert len(saved) > 0
        if row.model == "CF":
            assert np.allclose(saved.probability, hist.stress_5obs.mean(), atol=1e-9)
            checked_probabilities += len(saved)
            continue
        names = json.loads(row.columns)
        x = hist[names].to_numpy(float)
        mu = np.nanmean(x, axis=0)
        x = np.where(np.isfinite(x), x, mu)
        sd = np.std(x, axis=0, ddof=0)
        sd = np.where(sd > 1e-10, sd, 1.0)
        assert np.allclose(mu, json.loads(row.mean), atol=1e-8)
        assert np.allclose(sd, json.loads(row.sd), atol=1e-8)
        x_eval = (
            e.set_index("forecast_date").loc[saved.forecast_date, names].to_numpy(float)
        )
        x_eval = np.where(np.isfinite(x_eval), x_eval, mu)
        beta = np.array(json.loads(row.beta), float)
        expected = expit(beta[0] + ((x_eval - mu) / sd) @ beta[1:])
        assert np.allclose(expected, saved.probability.to_numpy(float), atol=1e-9)
        checked_probabilities += len(saved)
    record(
        f"{oil}: train-only scaling, fit counts and probability paths",
        "PASS",
        f"{len(fits)} quarterly model fits and {checked_probabilities} probabilities independently checked",
    )


def verify_scores():
    pred = pd.read_csv(OUT / "model_predictions.csv", parse_dates=["forecast_date"])
    perf = pd.read_csv(OUT / "model_performance.csv")
    paired = pd.read_csv(OUT / "paired_comparisons.csv")
    for row in perf.itertuples():
        sample = pred.loc[
            pred.oil.eq(row.oil) & pred.split.eq(row.split) & pred.model.eq(row.model)
        ].sort_values("forecast_date")
        y = sample.stress_5obs.to_numpy(float)
        p = sample.probability.to_numpy(float)
        b = np.mean((y - p) ** 2)
        log = np.mean(-(y * np.log(p) + (1 - y) * np.log1p(-p)))
        assert len(y) == row.n and int(y.sum()) == row.stress_events
        assert np.isclose(b, row.brier, atol=1e-10) and np.isclose(
            log, row.log_loss, atol=1e-10
        )
    record(
        "Brier, log loss, sample and event counts",
        "PASS",
        f"{len(perf)} model-period rows",
    )
    for row in paired.itertuples():
        block = pred.loc[pred.oil.eq(row.oil) & pred.split.eq(row.split)]
        wide = block.pivot(
            index="forecast_date",
            columns="model",
            values=["probability", "stress_5obs"],
        )
        y = wide["stress_5obs"].iloc[:, 0].to_numpy(float)
        a = wide["probability"][row.left].to_numpy(float)
        b = wide["probability"][row.right].to_numpy(float)
        if row.metric == "brier":
            d = (a - y) ** 2 - (b - y) ** 2
        else:
            d = -(y * np.log(a) + (1 - y) * np.log1p(-a)) + (
                y * np.log(b) + (1 - y) * np.log1p(-b)
            )
        assert len(d) == row.n and np.isclose(
            d.mean(), row.mean_left_minus_right, atol=1e-10
        )
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    SEED,
                    0 if row.oil == "brent" else 1,
                    0 if row.split == "validation" else 1,
                    PAIRS.index((row.left, row.right)),
                    0 if row.metric == "brier" else 1,
                    row.block_length,
                ]
            )
        )
        starts = rng.integers(
            0, len(d), size=(row.reps, math.ceil(len(d) / row.block_length))
        )
        ix = ((starts[:, :, None] + np.arange(row.block_length)) % len(d)).reshape(
            row.reps, -1
        )[:, : len(d)]
        boot = d[ix].mean(axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
        cent = (d - d.mean())[ix].mean(axis=1)
        p = min(
            1,
            (1 + 2 * min(np.sum(cent >= d.mean()), np.sum(cent <= d.mean())))
            / (row.reps + 1),
        )
        assert np.isclose(2 * d.mean() - high, row.basic_ci95_low, atol=1e-9)
        assert np.isclose(2 * d.mean() - low, row.basic_ci95_high, atol=1e-9)
        assert np.isclose(p, row.equal_tail_p, atol=1e-9)
    record(
        "Paired block-bootstrap arithmetic and fixed seeds",
        "PASS",
        f"{len(paired)} comparisons recalculated",
    )


def main():
    for section in (verify_sources, verify_features):
        try:
            section()
        except Exception as exc:
            record(section.__name__, "FAIL", repr(exc))
    for oil in ("brent", "wti"):
        for section in (verify_targets, verify_panel_and_predictions):
            try:
                section(oil)
            except Exception as exc:
                record(f"{oil} {section.__name__}", "FAIL", repr(exc))
    try:
        verify_scores()
    except Exception as exc:
        record("verify_scores", "FAIL", repr(exc))
    diff = subprocess.run(
        ["git", "diff", "--name-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    record(
        "Previously tracked files unchanged",
        "PASS" if not diff else "FAIL",
        diff or "No tracked-file diff",
    )
    record(
        "Exact GDELT publication delay",
        "UNRESOLVED",
        "DATEADDED is a first-recorded timestamp; day+2 availability is a conservative assumption, not a historical publication log",
    )
    frame = pd.DataFrame(checks)
    frame.to_csv(OUT / "verification_results.csv", index=False)
    print(frame.status.value_counts().to_dict())
    if frame.status.eq("FAIL").any():
        raise RuntimeError("Verification failed; inspect verification_results.csv")


if __name__ == "__main__":
    main()
