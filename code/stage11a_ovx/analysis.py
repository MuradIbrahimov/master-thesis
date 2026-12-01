"""Stage 11A OVX extension. Writes only Stage 11A paths.

Usage: python code/stage11a_ovx/analysis.py prepare|main|robustness|bootstrap|report
Market quotes are selected strictly before the target by >=2 calendar days,
with an explicit 7-day maximum age. Revised GPR is t-7 calendar days.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
import urllib.request
import warnings
from pathlib import Path

import arch
import numpy as np
import pandas as pd
import scipy
import statsmodels
import xlrd
from arch import arch_model
from scipy.special import expit, logsumexp
from scipy.stats import norm, t as student_t
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage11a_ovx"
REPORT = ROOT / "reports/stage11a_ovx"
OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)
SEED = 1112026
SPECS = {
    "M4_new": ("vix",),
    "M5_new": ("vix", "gpr"),
    "M6_new": ("vix", "ovx"),
    "M7_new": ("vix", "ovx", "gpr"),
}
MARKOV_STARTS = (41, 67, 103)
MARKOV_SETTINGS = dict(em_iter=6, search_reps=4, search_iter=6, maxiter=300, disp=False)
BOOT_BLOCKS = 3000
BLOCK_LENGTHS = (5, 10, 20)
MARKET_LAG_CALENDAR_DAYS = 2
MARKET_MAX_AGE_DAYS = 7
GPR_LAG_CALENDAR_DAYS = 7
OVX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=OVXCLS"


def save(df, name):
    df.to_csv(OUT / name, index=False, date_format="%Y-%m-%d", float_format="%.12g")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline():
    import subprocess

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    files = [
        "code/stage05_forecast.py",
        "code/stage06_robustness.py",
        "code/stage09_final_audit.py",
        "data/processed/01_brent_complete_case.csv",
        "data/processed/01_brent_max.csv",
        "data/processed/01_wti_price_return_audit.csv",
        "data/raw/VIXCLS.csv",
        "data/raw/DCOILBRENTEU.csv",
        "data/raw/DCOILWTICO.csv",
        "data/raw/data_gpr_daily_recent.xls",
        "results/tables/04_model_comparison.csv",
        "results/tables/04_m4_parameters.csv",
        "results/tables/04_m5_parameters.csv",
        "results/tables/09_parametric_bootstrap_summary.csv",
        "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv",
        "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv",
    ]
    rows = [
        dict(
            path=f,
            exists=(ROOT / f).exists(),
            sha256=sha(ROOT / f) if (ROOT / f).exists() else "",
        )
        for f in files
    ]
    save(pd.DataFrame(rows), "11a_original_input_hashes.csv")
    summary = pd.read_csv(ROOT / files[-2])
    reps = pd.read_csv(ROOT / files[-1])
    assert int(summary.valid.iloc[0]) == 2000 and int(summary.exceedances.iloc[0]) == 45
    assert int(reps.valid.sum()) == 2000 and np.isclose(
        summary.add_one_p.iloc[0], 46 / 2001
    )
    (OUT / "11a_baseline.json").write_text(
        json.dumps(
            dict(
                git_commit=commit,
                stage10_reps=2000,
                stage10_exceedances=45,
                stage10_add_one_p=46 / 2001,
                python=platform.python_version(),
                numpy=np.__version__,
                pandas=pd.__version__,
                scipy=scipy.__version__,
                statsmodels=statsmodels.__version__,
                arch=arch.__version__,
                xlrd=xlrd.__version__,
                seeds=dict(fitting=MARKOV_STARTS, base=SEED),
                method=dict(
                    market_lag_calendar_days=MARKET_LAG_CALENDAR_DAYS,
                    market_max_age_days=MARKET_MAX_AGE_DAYS,
                    gpr_lag_calendar_days=GPR_LAG_CALENDAR_DAYS,
                ),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


def get_ovx():
    path = OUT / "11a_ovx_fred_download.csv"
    if not path.exists():
        urllib.request.urlretrieve(OVX_URL, path)
    data = pd.read_csv(path, parse_dates=["observation_date"])
    assert list(data.columns) == ["observation_date", "OVXCLS"]
    data.OVXCLS = pd.to_numeric(data.OVXCLS, errors="coerce")
    assert data.observation_date.min() == pd.Timestamp("2007-05-10")
    meta = dict(
        url=OVX_URL,
        downloaded_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        sha256=sha(path),
        first_date=str(data.observation_date.min().date()),
        last_date=str(data.observation_date.max().date()),
        rows=len(data),
        nonmissing=int(data.OVXCLS.notna().sum()),
        source="FRED / CBOE, daily close, index units",
        version="Stage 11A pinned local CSV",
    )
    (OUT / "11a_ovx_source_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return data


def _asof_market(frame, raw, variable, min_lag=2, max_age=7):
    quotes = raw.copy().rename(
        columns={
            "observation_date": f"{variable}_source_date",
            variable.upper() + "CLS": f"{variable}_lag",
        }
    )
    quotes = quotes.dropna().sort_values(f"{variable}_source_date")
    lookup = frame[["date"]].copy()
    lookup["eligible_date"] = lookup.date - pd.Timedelta(days=min_lag)
    joined = pd.merge_asof(
        lookup.sort_values("eligible_date"),
        quotes,
        left_on="eligible_date",
        right_on=f"{variable}_source_date",
        direction="backward",
    )
    joined = joined.sort_index()
    frame[f"{variable}_lag"] = joined[f"{variable}_lag"].to_numpy()
    frame[f"{variable}_source_date"] = joined[f"{variable}_source_date"].to_numpy()
    frame[f"{variable}_age_calendar_days"] = (
        frame.date - frame[f"{variable}_source_date"]
    ).dt.days
    stale = frame[f"{variable}_age_calendar_days"] > max_age
    frame.loc[stale, f"{variable}_lag"] = np.nan
    frame[f"{variable}_stale"] = stale.fillna(False)
    frame[f"{variable}_assumed_availability_utc"] = (
        frame[f"{variable}_source_date"] + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%dT00:00:00Z")
    assert (
        frame.loc[frame[f"{variable}_lag"].notna(), f"{variable}_source_date"]
        <= frame.loc[frame[f"{variable}_lag"].notna(), "date"]
        - pd.Timedelta(days=min_lag)
    ).all()
    return frame


def prepare_one(oil, ovx, vix, gpr):
    if oil == "brent":
        d = pd.read_csv(
            ROOT / "data/processed/01_brent_max.csv",
            parse_dates=["date", "previous_observed_date"],
        )
        assert d.brent_return_pct.notna().all()
        ret = "brent_return_pct"
    else:
        d = pd.read_csv(
            ROOT / "data/processed/01_wti_price_return_audit.csv",
            parse_dates=["date", "previous_observed_date"],
        )
        d = d.loc[d.wti_return_pct.notna()].copy().reset_index(drop=True)
        d["split"] = np.where(
            d.date < pd.Timestamp("2016-01-01"),
            "train",
            np.where(d.date < pd.Timestamp("2020-01-01"), "validation", "test"),
        )
        ret = "wti_return_pct"
    d = d.loc[d.date.le("2026-10-26")].copy().reset_index(drop=True)
    d["oil"] = oil
    d["return_pct"] = d[ret]
    d["forecast_cutoff_utc"] = d.date.dt.strftime("%Y-%m-%dT00:00:00Z")
    d["gpr_source_date"] = d.date - pd.Timedelta(days=GPR_LAG_CALENDAR_DAYS)
    gpr_series = gpr.set_index("date").gpr
    d["gpr_lag"] = d.gpr_source_date.map(gpr_series)
    d["gpr_same_day_raw"] = d.date.map(gpr_series)
    d["gpr_assumed_availability_utc"] = "UNVERIFIED_REVISED_HISTORY"
    vix_series = vix.set_index("observation_date").VIXCLS
    ovx_series = ovx.set_index("observation_date").OVXCLS
    d["vix_same_day_raw"] = d.date.map(vix_series)
    d["ovx_same_day_raw"] = d.date.map(ovx_series)
    d = _asof_market(d, vix, "vix")
    d = _asof_market(d, ovx, "ovx")
    assert d.date.is_unique and d.date.is_monotonic_increasing
    assert (d.previous_observed_date < d.date).all()
    assert (
        d.observation_gap_calendar_days == (d.date - d.previous_observed_date).dt.days
    ).all()
    assert (d.return_pct == d[ret]).all()
    if oil == "brent":
        assert np.allclose(
            d.return_pct,
            100
            * np.log(
                d.brent_price_usd_per_bbl / d.brent_price_usd_per_bbl_previous_observed
            ),
            atol=1e-8,
        )
    else:
        assert np.allclose(
            d.return_pct,
            100
            * np.log(
                d.wti_price_usd_per_bbl / d.wti_price_usd_per_bbl_previous_observed
            ),
            atol=1e-8,
        )
    d["missing_vix"] = d.vix_lag.isna()
    d["missing_ovx"] = d.ovx_lag.isna()
    d["missing_gpr"] = d.gpr_lag.isna()
    d["matched"] = ~(d.missing_vix | d.missing_ovx | d.missing_gpr)
    d["exclusion_reason"] = d.apply(
        lambda r: " | ".join(
            k
            for k, b in (
                ("vix unavailable or stale", r.missing_vix),
                ("ovx unavailable or stale", r.missing_ovx),
                ("gpr absent", r.missing_gpr),
            )
            if b
        ),
        axis=1,
    )
    d["interval_weekday_exposure"] = np.busday_count(
        d.previous_observed_date.values.astype("datetime64[D]"),
        d.date.values.astype("datetime64[D]"),
    )
    assert (d.interval_weekday_exposure >= 1).all()
    cols = [
        "oil",
        "date",
        "previous_observed_date",
        "observation_gap_calendar_days",
        "interval_weekday_exposure",
        "return_pct",
        "split",
        "forecast_cutoff_utc",
        "vix_same_day_raw",
        "ovx_same_day_raw",
        "gpr_same_day_raw",
        "vix_source_date",
        "vix_assumed_availability_utc",
        "vix_age_calendar_days",
        "vix_lag",
        "ovx_source_date",
        "ovx_assumed_availability_utc",
        "ovx_age_calendar_days",
        "ovx_lag",
        "gpr_source_date",
        "gpr_assumed_availability_utc",
        "gpr_lag",
        "missing_vix",
        "missing_ovx",
        "missing_gpr",
        "vix_stale",
        "ovx_stale",
        "matched",
        "exclusion_reason",
    ]
    save(d[cols], f"11a_{oil}_return_predictor_ledger.csv")
    matched = d.loc[d.matched, cols].copy().reset_index(drop=True)
    assert matched.date.min() >= pd.Timestamp("2007-05-10")
    save(matched, f"11a_{oil}_matched_sample.csv")
    coverage = d.groupby([d.date.dt.year, "split"], as_index=False).agg(
        broad_valid_returns=("date", "size"),
        matched=("matched", "sum"),
        missing_vix=("missing_vix", "sum"),
        missing_ovx=("missing_ovx", "sum"),
        missing_gpr=("missing_gpr", "sum"),
        gap_gt3=("observation_gap_calendar_days", lambda s: int((s > 3).sum())),
    )
    coverage = coverage.rename(columns={"date": "year"})
    save(coverage, f"11a_{oil}_annual_coverage.csv")
    split = d.groupby("split", as_index=False).agg(
        broad_valid_returns=("date", "size"),
        matched=("matched", "sum"),
        missing_vix=("missing_vix", "sum"),
        missing_ovx=("missing_ovx", "sum"),
        missing_gpr=("missing_gpr", "sum"),
    )
    save(split, f"11a_{oil}_split_coverage.csv")
    return d, matched


def prepare():
    baseline()
    ovx = get_ovx()
    vix = pd.read_csv(ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"])
    vix.VIXCLS = pd.to_numeric(vix.VIXCLS, errors="coerce")
    raw = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    gpr = pd.DataFrame(
        {
            "date": pd.to_datetime(raw.DAY.astype(str), format="%Y%m%d"),
            "gpr": pd.to_numeric(raw.GPRD, errors="coerce"),
        }
    )
    assert gpr.date.is_unique and gpr.date.is_monotonic_increasing
    for oil in ("brent", "wti"):
        prepare_one(oil, ovx, vix, gpr)
    text = (
        "# Stage 11A timing and coverage\n\n"
        "FRED OVXCLS and repository VIXCLS are daily close index observations. Their exact historical publication timestamps and oil-price intraday timestamps are not established. For return date t, the primary design selects the latest nonmissing market quote dated no later than t−2 calendar days, capped at seven calendar days of age. This is an explicit prior-quote selection, not interpolation or an unnoticed forward fill. The assumed next-calendar-day 00:00 UTC availability is conservative bookkeeping, not a verified FRED vintage. Forecast cutoff is 00:00 UTC on t.\n\n"
        "Daily recent GPR is the repository's revised historical workbook. The primary value is dated t−7 calendar days. No complete point-in-time vintage or exact publication timestamp was established; the seven-day delay is a proxy and cannot prove real-time availability. Thus every GPR-containing forecast is historical pseudo-out-of-sample.\n\n"
        "The target is a return between immediately consecutive observed positive oil prices, with its calendar and weekday interval recorded. A long gap remains one Markov/GARCH observation step. Same-day market index presence is never required for inclusion. All four Markov models share the same complete VIX/OVX/GPR dates within an oil experiment. The test period ends at 2026-10-26 to preserve the original dataset horizon.\n"
    )
    (REPORT / "11a_feasibility_and_timing.md").write_text(text, encoding="utf-8")
    print("Prepared matched Brent and WTI samples")


def load_sample(oil):
    d = pd.read_csv(
        OUT / f"11a_{oil}_matched_sample.csv",
        parse_dates=[
            "date",
            "previous_observed_date",
            "vix_source_date",
            "ovx_source_date",
            "gpr_source_date",
        ],
    )
    assert (
        d.date.is_unique
        and d.date.is_monotonic_increasing
        and d[["return_pct", "vix_lag", "ovx_lag", "gpr_lag"]].notna().all().all()
    )
    return d


def scaling(est, label):
    rows = []
    out = {}
    for key in ("vix", "ovx", "gpr"):
        x = est[f"{key}_lag"].to_numpy(float)
        mu = float(x.mean())
        sd = float(x.std(ddof=0))
        assert sd > 0
        out[key] = (mu, sd)
        rows.append(
            dict(
                case=label,
                predictor=key,
                mean=mu,
                sd=sd,
                n=len(est),
                first_date=est.date.min(),
                last_date=est.date.max(),
            )
        )
    return out, rows


def design(d, spec, scales):
    return np.column_stack(
        [np.ones(len(d))]
        + [(d[f"{k}_lag"].to_numpy(float) - scales[k][0]) / scales[k][1] for k in spec]
    )


def transition_path(params, names, X, order):
    m = len(X)
    k = X.shape[1]
    logits = np.column_stack(
        [
            sum(params[names.index(f"p[{i}->0].tvtp{j}")] * X[:, j] for j in range(k))
            for i in (0, 1)
        ]
    )
    low = expit(logits)
    P = np.stack([low, 1 - low], axis=2)[:, order][:, :, order]
    assert (
        P.shape == (m, 2, 2)
        and np.isfinite(P).all()
        and P.min() >= 0
        and P.max() <= 1
        and np.allclose(P.sum(axis=2), 1, atol=1e-10)
    )
    return P


def fit_markov(est, name, scales, case, attempts):
    y = est.return_pct.to_numpy(float)
    X = design(est, SPECS[name], scales)
    mod = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X,
    )
    winners = []
    for seed in MARKOV_STARTS:
        np.random.seed(seed)
        tic = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = mod.fit(**MARKOV_SETTINGS)
            valid = bool(
                res.mle_retvals.get("converged", False)
                and np.isfinite(res.llf)
                and np.isfinite(res.params).all()
            )
            p = dict(zip(mod.param_names, res.params))
            valid = valid and all(p[f"sigma2[{j}]"] > 0 for j in (0, 1))
            if valid:
                order = np.argsort([p[f"sigma2[{j}]"] for j in (0, 1)])
                P = transition_path(np.asarray(res.params), mod.param_names, X, order)
                lib = np.asarray(res.regime_transition).transpose(2, 1, 0)[:, order][
                    :, :, order
                ]
                valid = bool(np.allclose(P, lib, atol=1e-8))
            attempts.append(
                dict(
                    case=case,
                    model=name,
                    seed=seed,
                    valid=valid,
                    llf=float(res.llf),
                    iterations=str(res.mle_retvals.get("iterations", "")),
                    warn_count=len(caught),
                    warnings=" | ".join(
                        f"{w.category.__name__}:{w.message}" for w in caught
                    ),
                    error="",
                    runtime_seconds=time.perf_counter() - tic,
                )
            )
            if valid:
                winners.append((res.llf, res))
        except Exception as exc:
            attempts.append(
                dict(
                    case=case,
                    model=name,
                    seed=seed,
                    valid=False,
                    llf=np.nan,
                    iterations="",
                    warn_count=0,
                    warnings="",
                    error=repr(exc),
                    runtime_seconds=time.perf_counter() - tic,
                )
            )
    if not winners:
        raise RuntimeError(f"No valid fit: {case} {name}")
    res = max(winners, key=lambda pair: pair[0])[1]
    p = np.asarray(res.params)
    names = list(mod.param_names)
    order = np.argsort([p[names.index(f"sigma2[{j}]")] for j in (0, 1)])
    X = design(est, SPECS[name], scales)
    P = transition_path(p, names, X, order)
    filt = np.asarray(res.filtered_marginal_probabilities)[:, order]
    pred = np.asarray(res.predicted_marginal_probabilities)[:, order]
    assert np.allclose(filt.sum(axis=1), 1, atol=1e-8) and np.allclose(
        pred.sum(axis=1), 1, atol=1e-8
    )
    for t in (1, len(y) // 2, len(y) - 1):
        assert np.allclose(filt[t - 1] @ P[t], pred[t], atol=1e-7)
    mu = np.array([p[names.index(f"const[{j}]")] for j in order])
    v = np.array([p[names.index(f"sigma2[{j}]")] for j in order])
    logpdf = norm.logpdf(y[:, None], mu, np.sqrt(v))
    assert np.isclose(
        logsumexp(np.log(pred) + logpdf, axis=1).sum(), res.llf, atol=1e-4
    )
    return dict(
        result=res,
        model=mod,
        params=p,
        names=names,
        order=order,
        mu=mu,
        var=v,
        last_filt=filt[-1],
        X=X,
        P=P,
        filtered=filt,
        ll_spread=max(w[0] for w in winners) - min(w[0] for w in winners),
        successful_starts=len(winners),
    )


def fit_garch(est, name, case, attempts):
    y = est.return_pct.to_numpy(float)
    dist = "t" if name == "B1-t" else "normal"
    tic = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = arch_model(
                y, mean="Constant", vol="GARCH", p=1, o=0, q=1, dist=dist, rescale=False
            ).fit(disp="off", show_warning=True, options={"maxiter": 1000})
        p = res.params
        valid = bool(
            res.convergence_flag == 0
            and np.isfinite(p).all()
            and p["omega"] > 0
            and p["alpha[1]"] >= 0
            and p["beta[1]"] >= 0
            and (dist == "normal" or p["nu"] > 2)
        )
        attempts.append(
            dict(
                case=case,
                model=name,
                seed="",
                valid=valid,
                llf=float(res.loglikelihood),
                iterations="",
                warn_count=len(caught),
                warnings=" | ".join(
                    f"{w.category.__name__}:{w.message}" for w in caught
                ),
                error="",
                runtime_seconds=time.perf_counter() - tic,
            )
        )
        if not valid:
            raise RuntimeError(f"Invalid GARCH fit {case} {name}")
        h = np.asarray(res.conditional_volatility) ** 2
        assert np.isfinite(h).all() and (h > 0).all()
        return dict(
            result=res,
            params=p,
            last_h=float(h[-1]),
            last_y=float(y[-1]),
            alpha_plus_beta=float(p["alpha[1]"] + p["beta[1]"]),
        )
    except Exception as exc:
        if (
            not attempts
            or attempts[-1]["case"] != case
            or attempts[-1]["model"] != name
        ):
            attempts.append(
                dict(
                    case=case,
                    model=name,
                    seed="",
                    valid=False,
                    llf=np.nan,
                    iterations="",
                    warn_count=0,
                    warnings="",
                    error=repr(exc),
                    runtime_seconds=time.perf_counter() - tic,
                )
            )
        raise


def fit_case(est, case, include_benchmarks=True):
    scales, srows = scaling(est, case)
    attempts = []
    fits = {}
    for name in SPECS:
        fits[name] = fit_markov(est, name, scales, case, attempts)
        save(pd.DataFrame(attempts), "11a_fit_attempts_in_progress.csv")
    if include_benchmarks:
        for name in ("B1", "B1-t"):
            fits[name] = fit_garch(est, name, case, attempts)
    rows = []
    params = []
    occ = []
    for name, f in fits.items():
        res = f["result"]
        if name in SPECS:
            rows.append(
                dict(
                    case=case,
                    model=name,
                    n=len(est),
                    start=est.date.min(),
                    end=est.date.max(),
                    llf=res.llf,
                    k=len(f["params"]),
                    aic=res.aic,
                    bic=res.bic,
                    successful_starts=f["successful_starts"],
                    ll_spread=f["ll_spread"],
                    min_transition=float(f["P"].min()),
                    low_sd=float(np.sqrt(f["var"][0])),
                    high_sd=float(np.sqrt(f["var"][1])),
                    high_filtered_occupancy=float(f["filtered"][:, 1].mean()),
                )
            )
            se = np.asarray(res.bse)
            for par, val, err in zip(f["names"], f["params"], se):
                params.append(
                    dict(
                        case=case,
                        model=name,
                        parameter=par,
                        estimate=val,
                        std_error=err if np.isfinite(err) else np.nan,
                    )
                )
            for s in (0, 1):
                occ.append(
                    dict(
                        case=case,
                        model=name,
                        state=s,
                        original_state=int(f["order"][s]),
                        mean_pct=f["mu"][s],
                        sd_pct=np.sqrt(f["var"][s]),
                        filtered_occupancy=f["filtered"][:, s].mean(),
                        average_stay=f["P"][:, s, s].mean(),
                    )
                )
        else:
            rows.append(
                dict(
                    case=case,
                    model=name,
                    n=len(est),
                    start=est.date.min(),
                    end=est.date.max(),
                    llf=res.loglikelihood,
                    k=len(res.params),
                    aic=res.aic,
                    bic=res.bic,
                    successful_starts=1,
                    ll_spread=0,
                    min_transition=np.nan,
                    low_sd=np.nan,
                    high_sd=np.nan,
                    high_filtered_occupancy=np.nan,
                    alpha_plus_beta=f["alpha_plus_beta"],
                )
            )
            for par, val, err in zip(
                res.params.index, res.params.to_numpy(), res.std_err.to_numpy()
            ):
                params.append(
                    dict(
                        case=case,
                        model=name,
                        parameter=par,
                        estimate=val,
                        std_error=err,
                    )
                )
    return (
        fits,
        scales,
        srows,
        attempts,
        pd.DataFrame(rows),
        pd.DataFrame(params),
        pd.DataFrame(occ),
    )


def scenario(fit, est, scales, name, predictor):
    spec = SPECS[name]
    levels = {k: np.quantile(est[f"{k}_lag"], [0.1, 0.5, 0.9]) for k in spec}

    def probability(p, idx, cell):
        x = np.array(
            [
                [1.0]
                + [
                    (levels[k][idx if k == predictor else 1] - scales[k][0])
                    / scales[k][1]
                    for k in spec
                ]
            ]
        )
        return float(transition_path(p, fit["names"], x, fit["order"])[0][cell])

    cov = np.asarray(fit["result"].cov_params(), float)
    rows = []
    for label, cell in (("low_to_high", (0, 1)), ("high_to_high", (1, 1))):
        a = probability(fit["params"], 0, cell)
        b = probability(fit["params"], 2, cell)
        delta = b - a
        grad = np.zeros(len(fit["params"]))
        for j, p in enumerate(fit["params"]):
            step = 1e-5 * max(1, abs(p))
            plus = fit["params"].copy()
            minus = plus.copy()
            plus[j] += step
            minus[j] -= step
            grad[j] = (
                (probability(plus, 2, cell) - probability(plus, 0, cell))
                - (probability(minus, 2, cell) - probability(minus, 0, cell))
            ) / (2 * step)
        vv = float(grad @ cov @ grad) if np.isfinite(cov).all() else np.nan
        se = np.sqrt(vv) if np.isfinite(vv) and vv >= 0 else np.nan
        rows.append(
            dict(
                model=name,
                predictor=predictor,
                transition=label,
                p10_raw=levels[predictor][0],
                p90_raw=levels[predictor][2],
                probability_p10=a,
                probability_p90=b,
                contrast_pp=100 * delta,
                delta_se_pp=100 * se,
                ci95_low_pp=100 * (delta - 1.96 * se),
                ci95_high_pp=100 * (delta + 1.96 * se),
                uncertainty="delta normal approximation; model conditional"
                if np.isfinite(se)
                else "unavailable covariance",
            )
        )
    return rows


def forecast(est, ev, fits, scales, case):
    assert est.date.max() < ev.date.min()
    cols = {name: design(ev, SPECS[name], scales) for name in SPECS}
    Ps = {
        name: transition_path(
            fits[name]["params"], fits[name]["names"], cols[name], fits[name]["order"]
        )
        for name in SPECS
    }
    states = {name: fits[name]["last_filt"].copy() for name in SPECS}
    hs = {name: fits[name]["last_h"] for name in ("B1", "B1-t")}
    previous_y = float(est.return_pct.iloc[-1])
    rows = []
    for t, row in enumerate(ev.itertuples(index=False)):
        y = float(row.return_pct)
        previous_date = est.date.iloc[-1] if t == 0 else ev.date.iloc[t - 1]
        assert (
            previous_date < row.date
            and row.vix_source_date <= row.date - pd.Timedelta(days=2)
        )
        assert row.ovx_source_date <= row.date - pd.Timedelta(days=2)
        assert row.gpr_source_date <= row.date - pd.Timedelta(days=7)
        for name in list(SPECS) + ["B1", "B1-t"]:
            if name in SPECS:
                f = fits[name]
                q = states[name] @ Ps[name][t]
                assert q.min() >= 0 and np.isclose(q.sum(), 1, atol=1e-10)
                mu = float(q @ f["mu"])
                second = float(q @ (f["var"] + f["mu"] ** 2))
                variance = second - mu**2
                logd = float(
                    logsumexp(np.log(q) + norm.logpdf(y, f["mu"], np.sqrt(f["var"])))
                )
                pl, ph = q
            else:
                p = fits[name]["params"]
                h = float(
                    p["omega"]
                    + p["alpha[1]"] * (previous_y - p["mu"]) ** 2
                    + p["beta[1]"] * hs[name]
                )
                mu = float(p["mu"])
                variance = h
                second = h + mu**2
                if name == "B1":
                    logd = float(norm.logpdf(y, mu, np.sqrt(h)))
                else:
                    nu = float(p["nu"])
                    z = (y - mu) / np.sqrt(h) * np.sqrt(nu / (nu - 2))
                    logd = float(
                        student_t.logpdf(z, nu)
                        + 0.5 * np.log(nu / (nu - 2))
                        - 0.5 * np.log(h)
                    )
                pl = ph = np.nan
            assert (
                np.isfinite([mu, variance, second, logd]).all()
                and variance > 0
                and second > 0
            )
            rows.append(
                dict(
                    case=case,
                    oil=row.oil,
                    period=row.split,
                    date=row.date,
                    information_through=previous_date,
                    model=name,
                    observed_return_pct=y,
                    predicted_mean_pct=mu,
                    predicted_variance_pct2=variance,
                    predicted_second_moment_pct2=second,
                    predicted_low_probability=pl,
                    predicted_high_probability=ph,
                    qlike=np.log(second) + y * y / second,
                    squared_error=(second - y * y) ** 2,
                    absolute_error=abs(second - y * y),
                    negative_log_score=-logd,
                )
            )
        # The target is assimilated only after all t forecasts were saved.
        for name in SPECS:
            f = fits[name]
            q = states[name] @ Ps[name][t]
            lw = np.log(q) + norm.logpdf(y, f["mu"], np.sqrt(f["var"]))
            states[name] = np.exp(lw - logsumexp(lw))
        for name in ("B1", "B1-t"):
            hs[name] = next(
                x["predicted_variance_pct2"] for x in rows[-6:] if x["model"] == name
            )
        previous_y = y
    output = pd.DataFrame(rows)
    assert output.groupby("date").model.nunique().eq(6).all()
    assert (output.information_through < output.date).all()
    return output


def paired(forecasts, period, oil):
    f = forecasts.loc[forecasts.period.eq(period)]
    wide = f.pivot(index="date", columns="model", values="qlike")
    assert wide.notna().all().all() and wide.shape[1] == 6
    pairs = (
        ("M6_new", "M4_new"),
        ("M7_new", "M6_new"),
        ("M7_new", "M5_new"),
        ("M6_new", "B1"),
        ("M6_new", "B1-t"),
        ("M7_new", "B1"),
        ("M7_new", "B1-t"),
    )
    n = len(wide)
    rows = []
    for block in BLOCK_LENGTHS:
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [
                    SEED,
                    11 if oil == "brent" else 12,
                    1 if period == "validation" else 2,
                    block,
                ]
            )
        )
        start = rng.integers(0, n, size=(BOOT_BLOCKS, math.ceil(n / block)))
        idx = ((start[:, :, None] + np.arange(block)) % n).reshape(BOOT_BLOCKS, -1)[
            :, :n
        ]
        for a, b in pairs:
            d = (wide[a] - wide[b]).to_numpy(float)
            obs = d.mean()
            boot = d[idx].mean(axis=1)
            qlo, qhi = np.quantile(boot, [0.025, 0.975])
            lo, hi = 2 * obs - qhi, 2 * obs - qlo
            null = (d - obs)[idx].mean(axis=1)
            p = (1 + min((null >= obs).sum(), (null <= obs).sum()) * 2) / (
                BOOT_BLOCKS + 1
            )
            rows.append(
                dict(
                    oil=oil,
                    period=period,
                    left=a,
                    right=b,
                    n=n,
                    block_length=block,
                    replications=BOOT_BLOCKS,
                    mean_qlike_left_minus_right=obs,
                    basic_ci95_low=lo,
                    basic_ci95_high=hi,
                    equal_tail_p=min(1, p),
                )
            )
    return pd.DataFrame(rows)


def main_one(oil):
    d = load_sample(oil)
    train = d.loc[d.split.eq("train")]
    val = d.loc[d.split.eq("validation")]
    test = d.loc[d.split.eq("test")]
    assert len(train) > 1500 and len(val) > 900 and len(test) > 1500
    allfit = []
    allparam = []
    allocc = []
    allscale = []
    allattempt = []
    allforecast = []
    allscenario = []
    for label, est, ev in (
        (f"{oil}_validation", train, val),
        (f"{oil}_later", d.loc[d.date.lt("2020-01-01")], test),
    ):
        fits, scales, srows, att, fit, params, occ = fit_case(est, label)
        allfit.append(fit)
        allparam.append(params)
        allocc.append(occ)
        allscale.extend(srows)
        allattempt.extend(att)
        f = forecast(est, ev, fits, scales, label)
        allforecast.append(f)
        if label.endswith("validation"):
            for name in SPECS:
                for predictor in SPECS[name]:
                    allscenario += [
                        dict(case=label, **r)
                        for r in scenario(fits[name], est, scales, name, predictor)
                    ]
        print(label, "fits and forecasts complete", flush=True)
    save(pd.concat(allfit), f"11a_{oil}_model_fit.csv")
    save(pd.concat(allparam), f"11a_{oil}_parameters.csv")
    save(pd.concat(allocc), f"11a_{oil}_regimes.csv")
    save(pd.DataFrame(allscale), f"11a_{oil}_scaling.csv")
    save(pd.DataFrame(allattempt), f"11a_{oil}_fit_attempts.csv")
    save(pd.DataFrame(allscenario), f"11a_{oil}_transition_scenarios.csv")
    fc = pd.concat(allforecast, ignore_index=True)
    save(fc, f"11a_{oil}_forecasts.csv")
    perf = fc.groupby(["period", "model"], as_index=False).agg(
        n=("date", "size"),
        qlike=("qlike", "mean"),
        mse=("squared_error", "mean"),
        mae=("absolute_error", "mean"),
        log_score=("negative_log_score", "mean"),
    )
    save(perf, f"11a_{oil}_performance.csv")
    pairs = pd.concat(
        [paired(fc, "validation", oil), paired(fc, "test", oil)], ignore_index=True
    )
    save(pairs, f"11a_{oil}_paired_qlike.csv")
    yearly = (
        fc.loc[fc.period.eq("test")]
        .groupby([fc.date.dt.year, "model"], as_index=False)
        .agg(
            n=("date", "size"),
            qlike=("qlike", "mean"),
            log_score=("negative_log_score", "mean"),
        )
    )
    yearly = yearly.rename(columns={"date": "year"})
    save(yearly, f"11a_{oil}_yearly_performance.csv")
    correlations = train[["vix_lag", "ovx_lag", "gpr_lag"]].corr()
    correlations.to_csv(OUT / f"11a_{oil}_predictor_correlations.csv")
    X = np.column_stack(
        [np.ones(len(train))]
        + [
            (train[f"{k}_lag"] - scales[k][0]) / scales[k][1]
            for k in ("vix", "ovx", "gpr")
        ]
    )
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    save(
        pd.DataFrame(
            [
                dict(predictor=k, vif=variance_inflation_factor(X, j + 1))
                for j, k in enumerate(("vix", "ovx", "gpr"))
            ]
        ),
        f"11a_{oil}_vif.csv",
    )
    nested = []
    combined_fit = pd.concat(allfit, ignore_index=True)
    for case in combined_fit.case.unique():
        current = combined_fit.loc[combined_fit.case.eq(case)].set_index("model")
        for restricted, full, hyp in (
            ("M4_new", "M6_new", "H6"),
            ("M6_new", "M7_new", "H7"),
            ("M5_new", "M7_new", "OVX beyond VIX and GPR"),
        ):
            lr = 2 * (current.loc[full, "llf"] - current.loc[restricted, "llf"])
            nested.append(
                dict(
                    oil=oil,
                    case=case,
                    hypothesis=hyp,
                    restricted=restricted,
                    full=full,
                    n=int(current.loc[full, "n"]),
                    parameters_restricted=int(current.loc[restricted, "k"]),
                    parameters_full=int(current.loc[full, "k"]),
                    lr=lr,
                    nominal_chi2_p=scipy.stats.chi2.sf(max(lr, 0), 2),
                    inference_status="nominal reference only; parametric bootstrap required",
                )
            )
    save(pd.DataFrame(nested), f"11a_{oil}_nested_lr.csv")
    test_fc = fc.loc[fc.period.eq("test")].copy()
    test_fc["event"] = np.where(
        test_fc.date.dt.year.eq(2020),
        "2020",
        np.where(test_fc.date.dt.year.eq(2022), "2022", "other_years"),
    )
    event = test_fc.groupby(["event", "model"], as_index=False).agg(
        n=("date", "size"),
        sum_qlike=("qlike", "sum"),
        mean_qlike=("qlike", "mean"),
        sum_squared_error=("squared_error", "sum"),
    )
    save(event, f"11a_{oil}_event_performance.csv")
    wide = test_fc.pivot(index="date", columns="model", values="qlike")
    erows = []
    for a, b in (
        ("M7_new", "M6_new"),
        ("M7_new", "M4_new"),
        ("M7_new", "B1"),
        ("M7_new", "B1-t"),
    ):
        diff = wide[a] - wide[b]
        for event_name, mask in (
            ("2020", diff.index.year == 2020),
            ("2022", diff.index.year == 2022),
            ("other_years", (diff.index.year != 2020) & (diff.index.year != 2022)),
        ):
            erows.append(
                dict(
                    oil=oil,
                    left=a,
                    right=b,
                    event=event_name,
                    n=int(mask.sum()),
                    subset_mean=float(diff[mask].mean()),
                    contribution_to_full_mean=float(diff[mask].sum() / len(diff)),
                )
            )
    save(pd.DataFrame(erows), f"11a_{oil}_event_loss_contributions.csv")
    extreme = (
        test_fc.drop_duplicates("date").set_index("date").observed_return_pct.abs()
    )
    threshold = extreme.quantile(0.99)
    top = extreme.ge(threshold)
    save(
        pd.DataFrame(
            [
                dict(
                    oil=oil,
                    model=name,
                    top_1pct_threshold_abs_return_pct=threshold,
                    top_count=int(top.sum()),
                    full_qlike_sum=float(wide[name].sum()),
                    top_qlike_sum=float(wide.loc[top, name].sum()),
                    top_share_of_qlike_sum=float(
                        wide.loc[top, name].sum() / wide[name].sum()
                    ),
                )
                for name in wide
            ]
        ),
        f"11a_{oil}_extreme_contributions.csv",
    )
    return perf, pairs


def main():
    for oil in ("brent", "wti"):
        main_one(oil)


def postprocess_existing():
    """Derive nested and event tables from immutable Stage 11A saved fit/forecast outputs."""
    for oil in ("brent", "wti"):
        fit = pd.read_csv(OUT / f"11a_{oil}_model_fit.csv")
        fc = pd.read_csv(OUT / f"11a_{oil}_forecasts.csv", parse_dates=["date"])
        save(
            pd.concat(
                [paired(fc, "validation", oil), paired(fc, "test", oil)],
                ignore_index=True,
            ),
            f"11a_{oil}_paired_qlike.csv",
        )
        nested = []
        for case in fit.case.unique():
            current = fit.loc[fit.case.eq(case)].set_index("model")
            for restricted, full, hyp in (
                ("M4_new", "M6_new", "H6"),
                ("M6_new", "M7_new", "H7"),
                ("M5_new", "M7_new", "OVX beyond VIX and GPR"),
            ):
                lr = 2 * (current.loc[full, "llf"] - current.loc[restricted, "llf"])
                nested.append(
                    dict(
                        oil=oil,
                        case=case,
                        hypothesis=hyp,
                        restricted=restricted,
                        full=full,
                        n=int(current.loc[full, "n"]),
                        parameters_restricted=int(current.loc[restricted, "k"]),
                        parameters_full=int(current.loc[full, "k"]),
                        lr=lr,
                        nominal_chi2_p=scipy.stats.chi2.sf(max(lr, 0), 2),
                        inference_status="nominal reference only; parametric bootstrap required",
                    )
                )
        save(pd.DataFrame(nested), f"11a_{oil}_nested_lr.csv")
        test_fc = fc.loc[fc.period.eq("test")].copy()
        test_fc["event"] = np.where(
            test_fc.date.dt.year.eq(2020),
            "2020",
            np.where(test_fc.date.dt.year.eq(2022), "2022", "other_years"),
        )
        event = test_fc.groupby(["event", "model"], as_index=False).agg(
            n=("date", "size"),
            sum_qlike=("qlike", "sum"),
            mean_qlike=("qlike", "mean"),
            sum_squared_error=("squared_error", "sum"),
        )
        save(event, f"11a_{oil}_event_performance.csv")
        ex2020 = (
            test_fc.loc[test_fc.date.dt.year.ne(2020)]
            .groupby("model", as_index=False)
            .agg(
                n=("date", "size"),
                qlike=("qlike", "mean"),
                mse=("squared_error", "mean"),
                log_score=("negative_log_score", "mean"),
            )
        )
        save(ex2020, f"11a_{oil}_excluding_2020_performance.csv")
        wide = test_fc.pivot(index="date", columns="model", values="qlike")
        erows = []
        for a, b in (
            ("M7_new", "M6_new"),
            ("M7_new", "M4_new"),
            ("M7_new", "B1"),
            ("M7_new", "B1-t"),
        ):
            diff = wide[a] - wide[b]
            for event_name, mask in (
                ("2020", diff.index.year == 2020),
                ("2022", diff.index.year == 2022),
                ("other_years", (diff.index.year != 2020) & (diff.index.year != 2022)),
            ):
                erows.append(
                    dict(
                        oil=oil,
                        left=a,
                        right=b,
                        event=event_name,
                        n=int(mask.sum()),
                        subset_mean=float(diff[mask].mean()),
                        contribution_to_full_mean=float(diff[mask].sum() / len(diff)),
                    )
                )
        save(pd.DataFrame(erows), f"11a_{oil}_event_loss_contributions.csv")
        extreme = (
            test_fc.drop_duplicates("date").set_index("date").observed_return_pct.abs()
        )
        threshold = extreme.quantile(0.99)
        top = extreme.ge(threshold)
        save(
            pd.DataFrame(
                [
                    dict(
                        oil=oil,
                        model=name,
                        top_1pct_threshold_abs_return_pct=threshold,
                        top_count=int(top.sum()),
                        full_qlike_sum=float(wide[name].sum()),
                        top_qlike_sum=float(wide.loc[top, name].sum()),
                        top_share_of_qlike_sum=float(
                            wide.loc[top, name].sum() / wide[name].sum()
                        ),
                    )
                    for name in wide
                ]
            ),
            f"11a_{oil}_extreme_contributions.csv",
        )


def robustness():
    """Bounded three-case validation sensitivity, determined before reading results."""
    vix = pd.read_csv(ROOT / "data/raw/VIXCLS.csv", parse_dates=["observation_date"])
    vix.VIXCLS = pd.to_numeric(vix.VIXCLS, errors="coerce")
    ovx = get_ovx()
    raw = pd.read_excel(ROOT / "data/raw/data_gpr_daily_recent.xls", engine="xlrd")
    gpr = pd.Series(
        pd.to_numeric(raw.GPRD, errors="coerce").to_numpy(),
        index=pd.to_datetime(raw.DAY.astype(str), format="%Y%m%d"),
    )
    base = load_sample("brent")
    cases = {"log1p_ovx": base.copy(), "train_2010_start": base.copy()}
    cases["log1p_ovx"]["ovx_lag"] = np.log1p(cases["log1p_ovx"].ovx_lag)
    broad = pd.read_csv(
        OUT / "11a_brent_return_predictor_ledger.csv",
        parse_dates=["date", "previous_observed_date"],
    )
    for key, frame in (("vix", vix), ("ovx", ovx)):
        broad = _asof_market(broad, frame, key, min_lag=5, max_age=10)
    broad["gpr_source_date"] = broad.date - pd.Timedelta(days=14)
    broad["gpr_lag"] = broad.gpr_source_date.map(gpr)
    cases["conservative_lags"] = broad.loc[
        broad[["vix_lag", "ovx_lag", "gpr_lag"]].notna().all(axis=1)
        & broad.date.ge("2007-05-10")
    ].copy()
    # Exact-date control isolates the combined lag change from its one-row training loss.
    conservative_dates = set(cases["conservative_lags"].date)
    cases["primary_on_conservative_dates"] = base.loc[
        base.date.isin(conservative_dates)
    ].copy()
    # All new cases end at the original 2019 validation boundary; the 2020+ series is not used for specification choice.
    fits_rows = []
    parameters = []
    attempts = []
    performance_rows = []
    pair_rows = []
    scenario_rows = []
    scale_rows = []
    for case, d in cases.items():
        est = d.loc[
            d.split.eq("train")
            & (d.date.ge("2010-01-01") if case == "train_2010_start" else True)
        ].copy()
        ev = d.loc[d.split.eq("validation")].copy()
        label = f"brent_{case}_validation"
        fits, scales, srows, att, fit, params, occ = fit_case(est, label)
        fc = forecast(est, ev, fits, scales, label)
        save(fc, f"11a_{case}_validation_forecasts.csv")
        perf = fc.groupby("model", as_index=False).agg(
            n=("date", "size"),
            qlike=("qlike", "mean"),
            log_score=("negative_log_score", "mean"),
            mse=("squared_error", "mean"),
        )
        perf["case"] = case
        fits_rows.append(fit)
        parameters.append(params)
        attempts.extend(att)
        performance_rows.append(perf)
        block = paired(fc, "validation", "brent").loc[lambda x: x.block_length.eq(10)]
        block["case"] = case
        pair_rows.append(block)
        scale_rows.extend(srows)
        for name in SPECS:
            for key in SPECS[name]:
                scenario_rows += [
                    dict(case=case, **r)
                    for r in scenario(fits[name], est, scales, name, key)
                ]
        print(label, "complete", flush=True)
    save(pd.concat(fits_rows), "11a_robustness_model_fit.csv")
    save(pd.concat(parameters), "11a_robustness_parameters.csv")
    save(pd.DataFrame(attempts), "11a_robustness_fit_attempts.csv")
    save(pd.concat(performance_rows), "11a_robustness_validation_performance.csv")
    save(pd.concat(pair_rows), "11a_robustness_paired_qlike.csv")
    save(pd.DataFrame(scenario_rows), "11a_robustness_transition_scenarios.csv")
    save(pd.DataFrame(scale_rows), "11a_robustness_scaling.csv")


def report():
    def md(frame):
        cols = list(frame.columns)
        lines = [
            "| " + " | ".join(cols) + " |",
            "| " + " | ".join("---" for _ in cols) + " |",
        ]
        for row in frame.itertuples(index=False, name=None):
            lines.append(
                "| "
                + " | ".join(
                    f"{x:.4f}"
                    if isinstance(x, (float, np.floating)) and np.isfinite(x)
                    else str(x)
                    for x in row
                )
                + " |"
            )
        return "\n".join(lines)

    lines = [
        "# Stage 11A preliminary results\n",
        "This is a historical retrospective OVX extension, not a verified real-time GPR forecast. The original thesis and Stages 01–10 remain untouched.\n",
    ]
    for oil in ("brent", "wti"):
        path = OUT / f"11a_{oil}_performance.csv"
        if not path.exists():
            continue
        perf = pd.read_csv(path)
        fits = pd.read_csv(OUT / f"11a_{oil}_model_fit.csv")
        pairs = pd.read_csv(OUT / f"11a_{oil}_paired_qlike.csv")
        lines += [
            f"## {oil.title()}\n",
            "### Fit\n",
            md(fits),
            "\n### Forecast performance\n",
            md(perf),
            "\n### Paired primary comparisons (block 10)\n",
            md(pairs.loc[pairs.block_length.eq(10)]),
            "\n",
        ]
    (REPORT / "11a_stage_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["prepare", "main", "postprocess", "robustness", "report"]
    )
    args = parser.parse_args()
    {
        "prepare": prepare,
        "main": main,
        "postprocess": postprocess_existing,
        "robustness": robustness,
        "report": report,
    }[args.mode]()
