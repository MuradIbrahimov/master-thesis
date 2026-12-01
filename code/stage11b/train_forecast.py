"""Chronological ridge-logistic early-warning experiment on sampled GDELT windows."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage11b"
OUT = ROOT / "results/11b"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 1112026
CS = (0.03, 0.3, 3.0)
BASE = (
    "last_return",
    "last_abs_return",
    "rolling5_sd",
    "rolling20_sd",
    "rolling20_abs_mean",
    "rolling60_sd",
)
MARKET = ("vix_lag", "ovx_lag")
GENERAL = (
    "conflict_count_sampled",
    "threat_count_sampled",
    "general_conflict_tone",
    "conflict_per_1000_sampled_events",
    "conflict_surprise",
)
OIL_NEWS = ("oil_supply_candidate_count_sampled", "oil_supply_candidate_surprise")
SPECS = {
    "B0": BASE,
    "B1": BASE + MARKET,
    "N1": BASE + MARKET + GENERAL,
    "N2": BASE + MARKET + OIL_NEWS,
    "N3": BASE + MARKET + GENERAL + OIL_NEWS,
}


def returns(oil):
    if oil == "brent":
        d = pd.read_csv(ROOT / "data/processed/01_brent_max.csv", parse_dates=["date"])
        return d[["date", "brent_return_pct"]].rename(
            columns={"brent_return_pct": "return_pct"}
        )
    d = pd.read_csv(
        ROOT / "data/processed/01_wti_price_return_audit.csv", parse_dates=["date"]
    )
    return d.loc[d.return_valid.eq(True), ["date", "wti_return_pct"]].rename(
        columns={"wti_return_pct": "return_pct"}
    )


def market_series(name, extra_days=0):
    path = (
        ROOT / "data/raw/VIXCLS.csv"
        if name == "vix"
        else ROOT / "results/stage11a_ovx/11a_ovx_fred_download.csv"
    )
    key = "VIXCLS" if name == "vix" else "OVXCLS"
    raw = pd.read_csv(path, parse_dates=["observation_date"])
    raw[key] = pd.to_numeric(raw[key], errors="coerce")
    raw = raw.dropna(subset=[key]).sort_values("observation_date")
    raw[f"{name}_available_assumed_utc"] = raw.observation_date.dt.tz_localize(
        "UTC"
    ) + pd.Timedelta(days=2 + extra_days)
    return raw[["observation_date", f"{name}_available_assumed_utc", key]].rename(
        columns={"observation_date": f"{name}_source_date", key: f"{name}_lag"}
    )


def build_panel(oil, news_extra_delay=0):
    targets = pd.read_csv(
        DATA / f"{oil}_stress_targets.csv",
        parse_dates=[
            "forecast_date",
            "target_first_return_date",
            "target_last_return_date",
            "previous_observed_price_date",
        ],
    )
    targets = (
        targets.loc[targets.split.ne("embargo")].sort_values("forecast_date").copy()
    )
    targets["forecast_cutoff_utc"] = pd.to_datetime(
        targets.forecast_cutoff_utc, utc=True
    )
    targets["target_window_start_utc"] = pd.to_datetime(
        targets.target_window_start_utc, utc=True
    )
    targets["target_window_end_utc"] = pd.to_datetime(
        targets.target_window_end_utc, utc=True
    )
    news = pd.read_csv(DATA / "daily_news_features.csv", parse_dates=["news_day"])
    news = news.loc[news.complete_four_window_day.eq(True)].copy()
    news["news_available_assumed_utc"] = pd.to_datetime(
        news.news_available_assumed_utc, utc=True
    ) + pd.Timedelta(days=news_extra_delay)
    news["latest_news_timestamp_used_utc"] = pd.to_datetime(
        news.latest_file_timestamp_utc, format="%Y%m%d%H%M%S", utc=True
    )
    panel = pd.merge_asof(
        targets,
        news.sort_values("news_available_assumed_utc"),
        left_on="forecast_cutoff_utc",
        right_on="news_available_assumed_utc",
        direction="backward",
    )
    for name in MARKET:
        short = name.split("_")[0]
        market = market_series(short)
        panel = pd.merge_asof(
            panel.sort_values("forecast_cutoff_utc"),
            market.sort_values(f"{short}_available_assumed_utc"),
            left_on="forecast_cutoff_utc",
            right_on=f"{short}_available_assumed_utc",
            direction="backward",
        )
    raw_returns = returns(oil).sort_values("date")
    dates = raw_returns.date.to_numpy(dtype="datetime64[ns]")
    values = raw_returns.return_pct.to_numpy(float)
    oil_rows = []
    for cutoff in panel.forecast_cutoff_utc:
        cutoff_day = np.datetime64(cutoff.tz_localize(None).normalize())
        idx = int(np.searchsorted(dates, cutoff_day, side="left"))
        hist = values[:idx]
        if idx < 60:
            oil_rows.append([pd.NaT] + [np.nan] * len(BASE))
            continue
        oil_rows.append(
            [
                pd.Timestamp(dates[idx - 1]),
                hist[-1],
                abs(hist[-1]),
                np.std(hist[-5:], ddof=0),
                np.std(hist[-20:], ddof=0),
                np.mean(np.abs(hist[-20:])),
                np.std(hist[-60:], ddof=0),
            ]
        )
    oil_features = pd.DataFrame(
        oil_rows, columns=["latest_oil_return_date"] + list(BASE)
    )
    panel = pd.concat([panel.reset_index(drop=True), oil_features], axis=1)
    panel["news_age_days"] = (
        panel.forecast_cutoff_utc.dt.tz_localize(None).dt.normalize() - panel.news_day
    ).dt.days
    for short in ("vix", "ovx"):
        panel[f"{short}_age_days"] = (
            panel.forecast_cutoff_utc.dt.tz_localize(None).dt.normalize()
            - panel[f"{short}_source_date"]
        ).dt.days
    eligible = (
        panel.news_age_days.le(7)
        & panel.vix_age_days.le(7)
        & panel.ovx_age_days.le(7)
        & panel.news_age_days.ge(2)
        & panel.vix_age_days.ge(2)
        & panel.ovx_age_days.ge(2)
        & panel.latest_oil_return_date.notna()
    )
    panel["eligible"] = eligible
    panel["exclusion_reason"] = np.where(
        eligible, "", "missing_or_stale_predictor_or_oil_history"
    )
    # Explicitly check physical and information-set ordering before any fit.
    good = panel.loc[eligible]
    assert (good.forecast_cutoff_utc < good.target_window_start_utc).all()
    assert (good.news_available_assumed_utc <= good.forecast_cutoff_utc).all()
    assert (good.latest_news_timestamp_used_utc < good.forecast_cutoff_utc).all()
    assert (good.vix_available_assumed_utc <= good.forecast_cutoff_utc).all()
    assert (good.ovx_available_assumed_utc <= good.forecast_cutoff_utc).all()
    assert (
        good.latest_oil_return_date
        < good.forecast_cutoff_utc.dt.tz_localize(None).dt.normalize()
    ).all()
    return panel.sort_values("forecast_date").reset_index(drop=True)


def fit_ridge(frame, columns, C):
    x = frame[list(columns)].to_numpy(float)
    y = frame.stress_5obs.to_numpy(float)
    mu = np.nanmean(x, axis=0)
    x = np.where(np.isfinite(x), x, mu)
    sd = np.std(x, axis=0, ddof=0)
    sd = np.where(sd > 1e-10, sd, 1.0)
    z = (x - mu) / sd
    prior = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    start = np.r_[logit(prior), np.zeros(z.shape[1])]

    def loss(beta):
        eta = beta[0] + z @ beta[1:]
        p = expit(eta)
        value = (
            np.logaddexp(0, eta).sum() - y @ eta + np.square(beta[1:]).sum() / (2 * C)
        )
        grad = np.r_[np.sum(p - y), z.T @ (p - y) + beta[1:] / C]
        return value, grad

    result = minimize(
        loss, start, method="L-BFGS-B", jac=True, options={"maxiter": 300}
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Ridge logistic failed: {result.message}")
    return dict(
        beta=result.x,
        mean=mu,
        sd=sd,
        objective=float(result.fun),
        train_n=len(y),
        train_events=int(y.sum()),
        max_training_label_end=frame.target_window_end_utc.max(),
    )


def predict(fit, frame, columns):
    x = frame[list(columns)].to_numpy(float)
    x = np.where(np.isfinite(x), x, fit["mean"])
    p = expit(fit["beta"][0] + ((x - fit["mean"]) / fit["sd"]) @ fit["beta"][1:])
    return np.clip(p, 1e-8, 1 - 1e-8)


def choose_c(panel, oil, name):
    records = []
    for C in CS:
        losses = []
        for year in (2018, 2019):
            fold = panel.loc[
                panel.forecast_date.dt.year.eq(year) & panel.split.eq("train")
            ]
            if fold.empty:
                raise RuntimeError(f"No training CV fold {oil} {year}")
            first_cutoff = fold.forecast_cutoff_utc.min()
            hist = panel.loc[
                panel.target_window_end_utc.lt(first_cutoff) & panel.split.eq("train")
            ]
            fit = fit_ridge(hist, SPECS[name], C)
            p = predict(fit, fold, SPECS[name])
            losses.extend(np.square(p - fold.stress_5obs.to_numpy(float)))
            records.append(
                dict(
                    oil=oil,
                    model=name,
                    C=C,
                    fold_year=year,
                    fit_n=len(hist),
                    eval_n=len(fold),
                    brier=np.mean(losses[-len(fold) :]),
                    fit_label_end=hist.target_window_end_utc.max(),
                    fold_first_cutoff=first_cutoff,
                )
            )
        records.append(
            dict(
                oil=oil,
                model=name,
                C=C,
                fold_year="combined",
                fit_n="",
                eval_n=len(losses),
                brier=np.mean(losses),
                fit_label_end="",
                fold_first_cutoff="",
            )
        )
    table = pd.DataFrame(records)
    best = table.loc[table.fold_year.eq("combined")].sort_values(["brier", "C"]).iloc[0]
    return float(best.C), table


def forecast(panel, oil, selected_cs, case="primary", specs=None):
    specs = SPECS if specs is None else specs
    output, fits = [], []
    evaluated = panel.loc[panel.split.isin(("validation", "later"))].copy()
    evaluated["quarter"] = evaluated.forecast_date.dt.to_period("Q").astype(str)
    for (split, quarter), block in evaluated.groupby(["split", "quarter"], sort=True):
        first_cutoff = block.forecast_cutoff_utc.min()
        hist = panel.loc[panel.target_window_end_utc.lt(first_cutoff)].copy()
        assert hist.forecast_date.max() < block.forecast_date.min()
        assert len(hist) > 500 and hist.stress_5obs.nunique() == 2
        prior = float(hist.stress_5obs.mean())
        for name in ("CF",) + tuple(specs):
            if name == "CF":
                probs = np.full(len(block), prior)
                fitted = None
            else:
                fitted = fit_ridge(hist, specs[name], selected_cs[name])
                probs = predict(fitted, block, specs[name])
            for j, row in enumerate(block.itertuples()):
                output.append(
                    dict(
                        oil=oil,
                        case=case,
                        split=split,
                        model=name,
                        forecast_date=row.forecast_date,
                        forecast_cutoff_utc=row.forecast_cutoff_utc,
                        target_window_start_utc=row.target_window_start_utc,
                        target_window_end_utc=row.target_window_end_utc,
                        target_last_return_date=row.target_last_return_date,
                        stress_5obs=row.stress_5obs,
                        large_next_return=row.large_next_return,
                        future_mean_squared_return_pct2=row.future_mean_squared_return_pct2,
                        probability=float(probs[j]),
                        news_day=row.news_day,
                        latest_news_timestamp_used_utc=row.latest_news_timestamp_used_utc,
                        vix_source_date=row.vix_source_date,
                        ovx_source_date=row.ovx_source_date,
                        latest_oil_return_date=row.latest_oil_return_date,
                        fit_max_label_end=hist.target_window_end_utc.max(),
                        fit_n=len(hist),
                        fit_events=int(hist.stress_5obs.sum()),
                        quarter=quarter,
                    )
                )
            fits.append(
                dict(
                    oil=oil,
                    case=case,
                    split=split,
                    quarter=quarter,
                    model=name,
                    C=selected_cs.get(name, ""),
                    train_n=len(hist),
                    train_events=int(hist.stress_5obs.sum()),
                    fit_max_label_end=hist.target_window_end_utc.max(),
                    first_forecast_cutoff=first_cutoff,
                    objective=fitted["objective"] if fitted else "",
                    columns=json.dumps(specs[name]) if fitted else "",
                    mean=json.dumps(fitted["mean"].tolist()) if fitted else "",
                    sd=json.dumps(fitted["sd"].tolist()) if fitted else "",
                    beta=json.dumps(fitted["beta"].tolist()) if fitted else "",
                )
            )
    result = pd.DataFrame(output)
    assert (
        result.groupby(["oil", "split", "forecast_date"])
        .model.nunique()
        .eq(len(specs) + 1)
        .all()
    )
    assert (
        pd.to_datetime(result.fit_max_label_end, utc=True) < result.forecast_cutoff_utc
    ).all()
    return result, pd.DataFrame(fits)


def main():
    all_predictions, all_fits, all_cv, all_audits = [], [], [], []
    for oil in ("brent", "wti"):
        panel = build_panel(oil)
        panel.to_csv(DATA / f"{oil}_model_panel.csv", index=False, float_format="%.12g")
        all_audits.append(
            panel[
                [
                    "oil",
                    "forecast_date",
                    "forecast_cutoff_utc",
                    "target_window_start_utc",
                    "target_window_end_utc",
                    "latest_oil_return_date",
                    "news_day",
                    "latest_news_timestamp_used_utc",
                    "news_available_assumed_utc",
                    "vix_source_date",
                    "vix_available_assumed_utc",
                    "ovx_source_date",
                    "ovx_available_assumed_utc",
                    "eligible",
                    "exclusion_reason",
                    "split",
                ]
            ]
        )
        eligible = panel.loc[panel.eligible].copy()
        chosen = {}
        for name in SPECS:
            chosen[name], record = choose_c(eligible, oil, name)
            all_cv.append(record)
        predictions, fits = forecast(eligible, oil, chosen)
        all_predictions.append(predictions)
        all_fits.append(fits)
        print(oil, len(eligible), "eligible rows", chosen, flush=True)
    pd.concat(all_predictions, ignore_index=True).to_csv(
        OUT / "model_predictions.csv", index=False, float_format="%.12g"
    )
    pd.concat(all_fits, ignore_index=True).to_csv(
        OUT / "model_fit_log.csv", index=False
    )
    pd.concat(all_cv, ignore_index=True).to_csv(
        OUT / "hyperparameter_selection.csv", index=False
    )
    pd.concat(all_audits, ignore_index=True).to_csv(
        OUT / "timestamp_audit.csv", index=False
    )
    metadata = dict(
        seed=SEED,
        C_grid=CS,
        specifications={k: list(v) for k, v in SPECS.items()},
        source_design="four_fixed_15minute_windows_per_utc_day; 4/96 of GDELT 2.0 stream",
        count_interpretation="sampled-window counts, not complete daily global totals",
        source_date="DATEADDED and MentionTimeDate, never event occurrence Day",
        news_available="source UTC day + 2 calendar days at 00:00 UTC",
        market_available="quote UTC date + 2 calendar days at 00:00 UTC; maximum age 7 days",
        cutoff="previous observed oil price reference date minus one calendar day at 00:00 UTC",
        label_maturity="target window end strictly before each quarterly first forecast cutoff",
        threshold_basis_end="2017-12-19",
        target_horizon_retained_observations=5,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
    )
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
