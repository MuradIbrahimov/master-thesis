"""Source-price audit and evaluation-only sensitivity of archived forecasts."""

from itertools import combinations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage15"
TABLES = ROOT / "results/tables"
PROCESSED = ROOT / "data/processed"
MARKETS = {
    "Brent": ("DCOILBRENTEU", "01_brent_complete_case.csv", "05", "test"),
    "WTI": ("DCOILWTICO", "01_wti_robustness.csv", "06_wti", "wti_test"),
}
PERIODS = {
    "2000–2015": ("2000-01-01", "2015-12-31"),
    "2016–2019": ("2016-01-01", "2019-12-31"),
    "2020–2026": ("2020-01-01", "2026-12-31"),
}
MASKS = {
    "original": None,
    "exclude_apr20_22": ("2020-04-20", "2020-04-22"),
    "exclude_mar_may": ("2020-03-01", "2020-05-31"),
    "exclude_2020": ("2020-01-01", "2020-12-31"),
}
LOSSES = {
    "qlike": "qlike",
    "mse": "squared_error",
    "mae": "absolute_error",
    "log_score": "negative_log_score",
}


def save(name, frame):
    frame.to_csv(
        OUT / (name + ".csv"), index=False, float_format="%.12g", date_format="%Y-%m-%d"
    )


def panel(market):
    df = pd.read_csv(
        PROCESSED / MARKETS[market][1],
        parse_dates=["date", "previous_observed_date", "vix_lag_source_date"],
    )
    assert df.date.is_unique and df.date.is_monotonic_increasing
    assert (df.vix_lag_source_date < df.date).all()
    return df


def returns_from_prices(current, previous):
    valid = (current > 0) & (previous > 0)
    result = pd.Series(np.nan, index=current.index)
    result.loc[valid] = 100 * np.log(current.loc[valid] / previous.loc[valid])
    return result


def dependence(y):
    """Tests are on the observed-return index, with a fixed diagnostic lag of 10."""
    lb = lambda z: acorr_ljungbox(z, lags=[10], return_df=True).lb_pvalue.iloc[0]
    adf = adfuller(y, regression="c", autolag="AIC", result_object=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        kp = kpss(y, regression="c", nlags="auto")
    bound = ("lower" if kp[1] == 0.1 else "upper") if caught else "none"
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="acorr_lm currently returns", category=FutureWarning
        )
        arch_p = het_arch(y, nlags=10)[1]
    return dict(
        adf_stat=adf[0],
        adf_p=adf[1],
        adf_lags=adf[2],
        kpss_stat=kp[0],
        kpss_p=kp[1],
        kpss_p_bound=bound,
        kpss_lags=kp[2],
        return_lb10_p=lb(y),
        absolute_lb10_p=lb(np.abs(y)),
        squared_lb10_p=lb(y**2),
        arch_lm10_p=arch_p,
    )


def data_audit():
    summaries, extremes, ledgers, missing_runs, moment_masks = [], [], [], [], []
    for market, (series, _, _, _) in MARKETS.items():
        raw = pd.read_csv(
            ROOT / f"data/raw/{series}.csv", parse_dates=["observation_date"]
        )
        raw = raw.rename(columns={"observation_date": "date", series: "price"})
        assert (
            raw.date.is_unique
            and raw.date.is_monotonic_increasing
            and raw.date.dt.dayofweek.lt(5).all()
        )
        raw = (
            raw.assign(source_row_present=True)
            .set_index("date")
            .asfreq("B")
            .rename_axis("date")
        )
        raw["source_row_present"] = raw.source_row_present.eq(True)
        dates = raw.index.to_series()
        raw["previous_source_weekday_price"] = raw.price.shift()
        raw["strict_return_pct"] = returns_from_prices(
            raw.price, raw.previous_source_weekday_price
        )
        observed = raw.price.dropna()  # The negative quote remains an observed quote.
        raw["previous_observed_price"] = observed.shift()
        raw["previous_observed_date"] = observed.index.to_series().shift()
        raw["quote_gap_calendar_days"] = (dates - raw.previous_observed_date).dt.days
        raw["quote_to_quote_return_pct"] = returns_from_prices(
            raw.price, raw.previous_observed_price
        )
        raw["price_status"] = np.select(
            [~raw.source_row_present, raw.price.isna(), raw.price.le(0)],
            ["missing_weekday_row", "blank_price", "nonpositive"],
            "positive",
        )
        raw = raw.loc["2000-01-01":].copy()
        baseline = panel(market).set_index("date")
        name = market.lower()
        archived_returns = baseline[f"{name}_return_pct"]
        raw["baseline_model_return_pct"] = archived_returns
        raw["model_split"] = baseline.split
        assert baseline.index.difference(raw.index).empty
        assert np.allclose(
            raw.loc[baseline.index, "quote_to_quote_return_pct"],
            archived_returns,
            rtol=0,
            atol=6e-8,
        )
        assert np.allclose(
            raw.loc[baseline.index, "price"], baseline[f"{name}_price_usd_per_bbl"]
        )
        assert raw.loc[baseline.index, "previous_observed_date"].equals(
            baseline.previous_observed_date
        )
        if market == "WTI":
            crisis = raw.loc["2020-04-17":"2020-04-23"]
            assert crisis.price.to_list() == [18.31, -36.98, 8.91, 13.64, 15.06]
            assert crisis.quote_to_quote_return_pct.isna().to_list() == [
                False,
                True,
                True,
                False,
                False,
            ]
        ledgers.append(raw.reset_index().assign(benchmark=market))
        for period, (start, end) in PERIODS.items():
            d = raw.loc[start:end]
            missing = d.price.isna()
            for _, run in d[missing].groupby((~missing).cumsum()[missing]):
                missing_runs.append(
                    dict(
                        benchmark=market,
                        period=period,
                        start=run.index.min(),
                        end=run.index.max(),
                        missing_weekdays=len(run),
                    )
                )
            for convention in ("quote_to_quote", "strict", "baseline_model"):
                col = convention + "_return_pct"
                full = d[col]
                y = full.dropna()
                # Strict ACF uses the source-weekday index so blank weekdays are never joined.
                acf_basis = full if convention == "strict" else y
                low, high = y.idxmin(), y.idxmax()
                summary = dict(
                    benchmark=market,
                    period=period,
                    convention=convention,
                    first_date=d.index.min(),
                    final_date=d.index.max(),
                    weekdays=len(d),
                    missing_source_rows=int((~d.source_row_present).sum()),
                    blank_prices=int((d.source_row_present & missing).sum()),
                    nonpositive_prices=int(d.price.le(0).sum()),
                    price_quotes=int(d.price.notna().sum()),
                    undefined_nonpositive_quote_returns=int(
                        (
                            d.price.le(0)
                            | (d.price.notna() & d.previous_observed_price.le(0))
                        ).sum()
                    ),
                    valid_quote_returns=int(d.quote_to_quote_return_pct.count()),
                    model_rows=int(d.baseline_model_return_pct.count()),
                    n=len(y),
                    gaps_gt3=int(d.loc[y.index, "quote_gap_calendar_days"].gt(3).sum()),
                    max_gap_days=int(d.loc[y.index, "quote_gap_calendar_days"].max()),
                    mean_pct=y.mean(),
                    sd_pct=y.std(),
                    skew=stats.skew(y, bias=False),
                    excess_kurtosis=stats.kurtosis(y, bias=False),
                    min_return=y.min(),
                    min_date=low,
                    max_return=y.max(),
                    max_date=high,
                    abs_gt10=int(y.abs().gt(10).sum()),
                    abs_gt20=int(y.abs().gt(20).sum()),
                    abs_acf1=acf_basis.abs().autocorr(),
                    squared_acf1=acf_basis.pow(2).autocorr(),
                    squared_acf5=acf_basis.pow(2).autocorr(lag=5),
                    squared_acf10=acf_basis.pow(2).autocorr(lag=10),
                )
                if convention != "strict":
                    summary.update(dependence(y.to_numpy()))
                summaries.append(summary)
                if period == "2020–2026":
                    for scenario, keep in masks(y.index).items():
                        sub = y.loc[keep]
                        moment_masks.append(
                            dict(
                                benchmark=market,
                                convention=convention,
                                scenario=scenario,
                                n=len(sub),
                                sd_pct=sub.std(),
                                skew=stats.skew(sub, bias=False),
                                excess_kurtosis=stats.kurtosis(sub, bias=False),
                            )
                        )
                for dt in y.abs().nlargest(10).index:
                    extremes.append(
                        dict(
                            benchmark=market,
                            period=period,
                            convention=convention,
                            date=dt,
                            return_pct=y[dt],
                            price=d.at[dt, "price"],
                            previous_price=d.at[dt, "previous_observed_price"],
                            previous_date=d.at[dt, "previous_observed_date"],
                            gap_days=d.at[dt, "quote_gap_calendar_days"],
                        )
                    )
    source = pd.concat(ledgers, ignore_index=True)
    save("data_audit", pd.DataFrame(summaries))
    save("extreme_returns", pd.DataFrame(extremes))
    save("source_return_ledger", source)
    save("missing_weekday_runs", pd.DataFrame(missing_runs))
    save("return_moment_sensitivity", pd.DataFrame(moment_masks))
    save(
        "april_source_check",
        source.loc[source.date.between("2020-04-16", "2020-04-24")],
    )
    return source


def add_losses(path):
    target = path.observed_return_pct**2
    second = path.predicted_second_moment_pct2
    assert np.isfinite(second).all() and second.gt(0).all()
    return path.assign(
        qlike=np.log(second) + target / second,
        squared_error=(second - target) ** 2,
        absolute_error=(second - target).abs(),
    )


def original_paths(market, stage="original"):
    _, _, stem, period = MARKETS[market]
    if stage == "original":
        path_file = TABLES / f"{stem}_forecasts.csv"
        summary_file = TABLES / (
            "05_performance.csv"
            if market == "Brent"
            else "06_wti_forecast_performance.csv"
        )
        info_field = "forecast_information_through"
    else:
        prefix = ROOT / "results/stage11a_ovx" / f"11a_{market.lower()}"
        path_file, summary_file = [
            prefix.with_name(prefix.name + suffix)
            for suffix in ("_forecasts.csv", "_performance.csv")
        ]
        info_field, period = "information_through", "test"
    path = (
        pd.read_csv(path_file, parse_dates=["date", info_field])
        .query("period == @period")
        .copy()
    )
    assert (path[info_field] < path.date).all()
    assert np.isfinite(path[list(LOSSES.values())]).all().all()
    rebuilt = add_losses(path)
    for metric in ("qlike", "squared_error", "absolute_error"):
        assert np.allclose(path[metric], rebuilt[metric], rtol=1e-7, atol=1e-7)
    if "log_predictive_density" in path:
        assert np.allclose(path.negative_log_score, -path.log_predictive_density)
    ref = pd.read_csv(summary_file).query("period == @period").set_index("model")
    assert set(path.model) == set(ref.index)
    for label, actual in path.groupby("model"):
        assert len(actual) == ref.at[label, "n"]
        for metric, column in LOSSES.items():
            assert np.isclose(
                ref.at[label, metric], actual[column].mean(), rtol=3e-10, atol=1e-9
            )
    return path


def masks(dates):
    return {
        key: np.ones(len(dates), bool)
        if limits is None
        else ~((dates >= limits[0]) & (dates <= limits[1]))
        for key, limits in MASKS.items()
    }


def block_means(values, keep, seed, block=10, draws=4000):
    """Resample contiguous archived positions, masking after drawing each block."""
    selected = np.flatnonzero(keep)
    assert len(selected) >= block
    rng = np.random.default_rng(seed)
    n = len(keep)
    starts = rng.integers(0, n - block + 1, (draws, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    hit = keep[idx]
    if not hit.any(axis=1).all():
        raise ValueError("A block draw has no retained observations")
    weights = np.array(
        [np.bincount(row[valid], minlength=n) for row, valid in zip(idx, hit)]
    )
    return (weights / weights.sum(axis=1, keepdims=True)) @ values


def sensitivity_table(path, market, panel_name, scope="within_market", pairs=False):
    wide = path.pivot(index="date", columns="model", values=list(LOSSES.values()))
    assert wide.notna().all().all()
    by_date = path.groupby("date").observed_return_pct.nunique()
    assert by_date.eq(1).all()
    rows, comparisons, event_dates = [], [], []
    base = wide.mean()
    for idx, (scenario, keep) in enumerate(masks(wide.index).items()):
        part = wide.loc[keep]
        excluded = wide.loc[~keep]
        ranks = {
            m: part[c].mean().rank(method="min").astype(int) for m, c in LOSSES.items()
        }
        key = dict(
            benchmark=market, panel=panel_name, date_scope=scope, scenario=scenario
        )
        vectors = []
        labels = []
        for name in wide.columns.levels[1]:
            row = dict(
                **key,
                model=name,
                n=len(part),
                excluded_n=len(excluded),
                start=part.index[0],
                end=part.index[-1],
            )
            for metric, column in LOSSES.items():
                current = part[column][name].mean()
                row.update(
                    {
                        metric: current,
                        metric + "_rank": ranks[metric][name],
                        metric + "_change_from_original": current - base[column, name],
                        metric + "_excluded_sum_share": excluded[column][name].sum()
                        / wide[column][name].sum(),
                    }
                )
            rows.append(row)
        if pairs:
            for left, right in combinations(wide.columns.levels[1], 2):
                for metric in ("qlike", "log_score"):
                    column = LOSSES[metric]
                    vectors.append(
                        (wide[column][left] - wide[column][right]).to_numpy()
                    )
                    labels.append((left, right, metric))
            changes = np.array(vectors).T
            boot = block_means(changes, keep, seed=15000 + idx)
            means = changes[keep].mean(axis=0)
            lower, upper = 2 * means - np.quantile(boot, [0.975, 0.025], axis=0)
            for i, (left, right, metric) in enumerate(labels):
                comparisons.append(
                    dict(
                        **key,
                        left=left,
                        right=right,
                        metric=metric,
                        n=len(part),
                        left_minus_right=means[i],
                        basic95_low=lower[i],
                        basic95_high=upper[i],
                        block=10,
                        draws=len(boot),
                    )
                )
        event_dates.extend(dict(**key, date=dt) for dt in excluded.index)
    return rows, comparisons, event_dates


def forecast_sensitivity(source):
    rows, comparisons, event_dates = [], [], []
    for stage in ("original", "stage11a_ovx"):
        paths = {market: original_paths(market, stage) for market in MARKETS}
        common = pd.Index(paths["Brent"].date.unique()).intersection(
            paths["WTI"].date.unique()
        )
        for market, path in paths.items():
            observed = source.loc[source.benchmark.eq(market)].set_index("date")
            assert np.allclose(
                path.observed_return_pct,
                observed.loc[path.date, "quote_to_quote_return_pct"],
                rtol=0,
                atol=6e-8,
            )
            for scope in ("within_market", "both_markets"):
                p = (
                    path
                    if scope == "within_market"
                    else path.loc[path.date.isin(common)]
                )
                res, comp, dates = sensitivity_table(
                    p,
                    market,
                    stage,
                    scope,
                    pairs=(scope == "within_market" and stage == "original"),
                )
                rows.extend(res)
                comparisons.extend(comp)
                event_dates.extend(dates)
    save("forecast_sensitivity", pd.DataFrame(rows))
    save("forecast_sensitivity_pairs", pd.DataFrame(comparisons))
    save("excluded_evaluation_dates", pd.DataFrame(event_dates))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    forecast_sensitivity(data_audit())
