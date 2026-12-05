"""Stage 18 descriptive correlations, regime comparisons, and uncertainty."""

from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "45a240c712fd97332d9500971764efff1d310eff"
DATA = ROOT / "data/stage17/processed"
OUT = ROOT / "results/stage18"
LOCAL = ROOT / "data/stage18"
END = pd.Timestamp("2026-10-26")
PERIODS = {
    "full": ("2000-01-01", str(END.date())),
    "training": ("2000-01-01", "2015-12-31"),
    "validation": ("2016-01-01", "2019-12-31"),
    "later": ("2020-01-01", str(END.date())),
    "financial_crisis": ("2008-01-01", "2009-12-31"),
    "covid": ("2020-01-01", "2020-12-31"),
    "energy_crisis": ("2022-01-01", "2022-12-31"),
}
MARKETS = ("Brent", "WTI", "Henry Hub", "Heating oil", "XLE", "SPY")
FOUR = ("Brent", "WTI", "Henry Hub", "XLE")
METHODS = ("pearson", "spearman")
TRANSFORMS = ("signed", "absolute", "squared")
WINDOWS = (60, 126, 252)
N_BOOT = 2000
SEED = 180026


def write(frame, name, local=False):
    target = (LOCAL if local else OUT) / f"{name}.csv"
    index = isinstance(frame.index, pd.DatetimeIndex)
    temp = target.with_suffix(".tmp")
    frame.to_csv(
        temp,
        index=index,
        date_format="%Y-%m-%d",
        float_format="%.12g",
        lineterminator="\n",
    )
    temp.replace(target)


def daily(path):
    frame = (
        pd.read_csv(path, low_memory=False, parse_dates=["date"])
        .set_index("date")
        .sort_index()
    )
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate dates in {path}")
    return frame


def market_inputs():
    products = daily(DATA / "futures_products.csv")
    equity = daily(DATA / "energy_investment.csv")
    names = dict(
        zip(
            MARKETS,
            (
                "brent",
                "wti",
                "henry_hub",
                "heating_oil_spot",
                "xle_adjusted_close",
                "spy_nav_total",
            ),
        )
    )
    returns, start = (
        pd.DataFrame(index=products.index),
        pd.DataFrame(index=products.index),
    )
    levels = pd.DataFrame(index=products.index)
    for name, column in {
        **names,
        "XLE NAV": "xle_nav_total",
        "Diesel": "diesel_spot",
    }.items():
        source = equity if name in {"XLE", "SPY", "XLE NAV"} else products
        returns[name] = source[f"{column}_return_pct"]
        levels[name] = source[f"{column}_level"]
        start[name] = pd.to_datetime(source[f"{column}_previous_date"])
    native = pd.read_csv(
        DATA / "observations.csv",
        low_memory=False,
        parse_dates=[
            "observation_date",
            "reference_period_end",
            "original_release_date",
            "available_date",
        ],
    )
    return returns, start, levels, products, native


def period_slice(frame, period):
    return frame.loc[slice(*PERIODS[period])]


def same_intervals(start, columns):
    dates = start[list(columns)]
    return dates.notna().all(axis=1) & dates.eq(dates.iloc[:, 0], axis=0).all(axis=1)


def match(returns, start, columns):
    return returns.loc[same_intervals(start, columns), list(columns)].dropna()


def transform(frame, kind):
    if kind == "absolute":
        return frame.abs()
    if kind == "squared":
        return frame.pow(2)
    return frame


def stats(pair, **label):
    pair = pair.dropna()
    n = len(pair)
    if n < 3 or (pair.nunique() < 2).any():
        rho = [np.nan, np.nan]
    else:
        x = pair.to_numpy(float)
        rho = [
            float(np.corrcoef(x.T)[0, 1]),
            float(np.corrcoef(rankdata(x, axis=0).T)[0, 1]),
        ]
    return [
        dict(
            **label,
            method=method,
            n=n,
            start=pair.index.min(),
            end=pair.index.max(),
            correlation=value,
        )
        for method, value in zip(METHODS, rho)
    ]


def matrix_rows(frame, universe, start, common, period, panel, kinds=TRANSFORMS):
    rows = []
    for kind in kinds:
        returns = transform(period_slice(frame, period), kind)
        for left, right in combinations_with_replacement(universe, 2):
            pair = returns.loc[:, [left, right]]
            for alignment in (
                "native_same_end",
                "pair_exact_interval",
                "all_exact_interval",
            ):
                if alignment == "pair_exact_interval":
                    dates = same_intervals(
                        start,
                        [name for name in (left, right) if name in start]
                        or [start.columns[0]],
                    )
                    if left not in start and right not in start:
                        dates = pd.Series(True, index=frame.index)
                    pair_used = pair.loc[dates.reindex(pair.index)]
                elif alignment == "all_exact_interval":
                    pair_used = pair.loc[pair.index.intersection(common)]
                else:
                    pair_used = pair
                rows.extend(
                    stats(
                        pair_used,
                        panel=panel,
                        period=period,
                        alignment=alignment,
                        transform=kind,
                        left=left,
                        right=right,
                    )
                )
    result = pd.DataFrame(rows)
    reverse = result.loc[result.left.ne(result.right)].rename(
        columns={"left": "right", "right": "left"}
    )
    return pd.concat([result, reverse], ignore_index=True)


def risk_inputs(returns, start, native):
    names = {
        "gpr_original": "GPR",
        "vix": "VIX",
        "ovx": "OVX",
        "gpr_ai": "AI GPR",
        "gpr_oil": "Oil GPR",
        "gpr_keyword_matched": "Keyword GPR",
    }
    quotes = native.loc[native.variable.isin(names)].pivot(
        index="observation_date", columns="variable", values="value"
    )
    quotes = quotes.rename(columns=names).reindex(returns.index)
    labels = {"Brent": "Brent |r|", "WTI": "WTI |r|", "XLE": "XLE |r|"}
    risk = returns[list(labels)].abs().rename(columns=labels).join(quotes)
    dates = start[list(labels)].rename(columns=labels)
    return risk, dates


def original_samples():
    rows = []
    for label, name in (
        ("Brent maximum", "01_brent_max"),
        ("Brent common GPR/VIX", "01_brent_complete_case"),
        ("WTI study sample", "01_wti_robustness"),
    ):
        values = daily(ROOT / f"data/processed/{name}.csv")
        for period in PERIODS:
            frame = period_slice(values, period)
            rows.append(
                dict(
                    sample=label,
                    period=period,
                    n=len(frame),
                    start=frame.index.min(),
                    end=frame.index.max(),
                )
            )
    return pd.DataFrame(rows)


def rolling_analysis(returns, start, risk):
    pairs = [("Brent", "WTI"), ("Brent", "XLE"), ("WTI", "XLE")]
    pairs += [
        (oil, other)
        for oil in ("Brent", "WTI")
        for other in ("Henry Hub", "Heating oil", "VIX", "OVX")
    ]
    rows, summaries = [], []
    for left, right in pairs:
        if right in {"VIX", "OVX"}:
            values = pd.concat([returns[left].abs(), risk[right]], axis=1).dropna()
            meaning = "absolute oil return vs index level"
        else:
            values = match(returns, start, [left, right])
            meaning = "signed matched returns"
        for window in WINDOWS:
            roll = values[left].rolling(window).corr(values[right]).dropna()
            start_date = values.index.to_series().shift(window - 1).reindex(roll.index)
            rows.append(
                pd.DataFrame(
                    dict(
                        date=roll.index,
                        window_start=start_date.to_numpy(),
                        left=left,
                        right=right,
                        window=window,
                        correlation=roll.to_numpy(),
                        meaning=meaning,
                    )
                )
            )
            q = roll.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
            summaries.append(
                dict(
                    left=left,
                    right=right,
                    window=window,
                    n=len(roll),
                    first_end=roll.index.min(),
                    last_end=roll.index.max(),
                    **{f"q{int(level * 100):02d}": value for level, value in q.items()},
                )
            )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(summaries)


def xle_analysis(returns, start):
    rows = []
    for benchmark in ("XLE", "XLE NAV"):
        # Always match three prices when comparing Brent with WTI. For NAV
        # sensitivity, also require the original adjusted close endpoints.
        assets = ["Brent", "WTI", "XLE"] + ([benchmark] if benchmark != "XLE" else [])
        common = match(returns, start, assets)
        alignments = {"oil_and_equity_common": common}
        if benchmark == "XLE":
            common_nav = match(returns, start, ["Brent", "WTI", "XLE", "XLE NAV"])
            alignments["adjusted_and_NAV_common"] = common_nav
        else:
            alignments = {"adjusted_and_NAV_common": common}
        for period in PERIODS:
            for oil in ("Brent", "WTI"):
                samples = dict(alignments)
                samples["pair_exact_interval"] = match(returns, start, [oil, benchmark])
                if benchmark != "XLE":
                    samples.pop("pair_exact_interval")
                for alignment, frame in samples.items():
                    sample = period_slice(frame, period)
                    for kind in TRANSFORMS:
                        pair = transform(sample[[oil, benchmark]], kind)
                        for lag in (0, 1, 2, 5, 10):
                            directions = (
                                ("contemporaneous",)
                                if lag == 0
                                else ("oil_leads", "equity_leads")
                            )
                            for direction in directions:
                                shifted = pair.copy()
                                if lag:
                                    leader = (
                                        oil if direction == "oil_leads" else benchmark
                                    )
                                    shifted[leader] = pair[leader].shift(lag)
                                    source_end = sample.index.to_series().shift(lag)
                                    shifted = shifted.loc[
                                        source_end.le(start.loc[sample.index, oil])
                                    ]
                                rows.extend(
                                    stats(
                                        shifted,
                                        period=period,
                                        oil=oil,
                                        equity=benchmark,
                                        alignment=alignment,
                                        transform=kind,
                                        lag_matched_observations=lag,
                                        direction=direction,
                                    )
                                )
    return pd.DataFrame(rows)


def m1_path(market, original):
    tables = ROOT / "results/tables"
    brent = market == "Brent"
    params = pd.read_csv(
        tables / ("05_fitted_parameters.csv" if brent else "06_all_coefficients.csv")
    )
    archived = pd.read_csv(
        tables / ("05_forecasts.csv" if brent else "06_wti_forecasts.csv"),
        parse_dates=["date"],
    )
    archived = archived.loc[archived.model.eq("M1")].set_index("date")
    pieces = []
    for late in (False, True):
        group = (
            ("test" if late else "validation")
            if brent
            else ("wti_test" if late else "wti_training")
        )
        key = "period" if brent else "case"
        p = (
            params.loc[params[key].eq(group) & params.model.eq("M1")]
            .set_index("parameter")
            .estimate
        )
        means = p.reindex(["const[0]", "const[1]"]).to_numpy()
        variances = p.reindex(["sigma2[0]", "sigma2[1]"]).to_numpy()
        if p.empty and late and not brent:
            later = archived.loc["2020":]
            weight = later.predicted_high_probability.to_numpy()
            mixture = np.column_stack([1 - weight, weight])
            # Stage 6 exports the WTI later path, but only training parameters.
            # Recover emissions from the archived mixture moment identities.
            means = np.linalg.lstsq(mixture, later.predicted_mean_pct, rcond=None)[0]
            moment = np.linalg.lstsq(
                mixture, later.predicted_second_moment_pct2, rcond=None
            )[0]
            variances = moment - means**2
            if not np.allclose(
                mixture @ moment, later.predicted_second_moment_pct2, atol=1e-8
            ):
                raise ValueError("WTI later M1 mixture moment reconstruction failed")
            low_to_high, high_to_low = np.nan, np.nan
        else:
            low_to_high, high_to_low = 1 - p["p[0->0]"], p["p[1->0]"]
        if variances[0] > variances[1]:
            means, variances = means[::-1], variances[::-1]
            low_to_high, high_to_low = high_to_low, low_to_high
        if late:
            prediction = archived.loc["2020":].predicted_high_probability
            frame = original.reindex(prediction.index)
            q = prediction.to_numpy()
        else:
            frame = original.loc[:"2019"]
            y = frame[f"{market.lower()}_return_pct"].to_numpy()
            log_ratio = -0.5 * (
                np.log(variances[1] / variances[0])
                + (y - means[1]) ** 2 / variances[1]
                - (y - means[0]) ** 2 / variances[0]
            )
            q = np.empty(len(y))
            q[0] = low_to_high / (low_to_high + high_to_low)
            for i, density in enumerate(log_ratio[:-1], 1):
                prior = q[i - 1]
                updated = expit(np.log(prior / (1 - prior)) + density)
                q[i] = low_to_high + (1 - low_to_high - high_to_low) * updated
            anchor = pd.Series(q, index=frame.index).loc["2016":]
            observed = archived.reindex(anchor.index).predicted_high_probability
            if not np.allclose(anchor, observed, atol=1e-8):
                raise ValueError(f"{market} fixed M1 archive replay failed")
        y = frame[f"{market.lower()}_return_pct"].to_numpy()
        log_ratio = -0.5 * (
            np.log(variances[1] / variances[0])
            + (y - means[1]) ** 2 / variances[1]
            - (y - means[0]) ** 2 / variances[0]
        )
        filt = expit(np.log(q / (1 - q)) + log_ratio)
        if np.isnan(high_to_low):
            transition = np.column_stack([1 - filt[:-1], filt[:-1]])
            low_to_high, persistence = np.linalg.lstsq(transition, q[1:], rcond=None)[0]
            if not np.allclose(
                transition @ [low_to_high, persistence], q[1:], atol=1e-8
            ):
                raise ValueError("WTI later M1 probability path reconstruction failed")
            high_to_low = 1 - persistence
        second = (1 - q) * (variances[0] + means[0] ** 2) + q * (
            variances[1] + means[1] ** 2
        )
        pieces.append(
            pd.DataFrame(
                dict(
                    date=frame.index,
                    benchmark=market,
                    model="M1",
                    observed_return_pct=y,
                    predicted_high=q,
                    filtered_high=filt,
                    second_moment=second,
                    high_to_high=1 - high_to_low,
                    fit="2000–2019" if late else "2000–2015",
                    source="Stage 5/6 fixed parameter replay",
                )
            )
        )
    return pd.concat(pieces, ignore_index=True)


def regimes():
    brent = daily(ROOT / "data/processed/01_brent_complete_case.csv")
    wti = daily(ROOT / "data/processed/01_wti_robustness.csv")
    second = "predicted_second_moment_pct2"
    source = pd.read_csv(
        ROOT / "results/stage15/conditional_predictive_paths.csv", parse_dates=["date"]
    )
    m5 = source.loc[
        source.spec.eq("M5") & ~source.fit_window.str.startswith("multistart")
    ].copy()
    m5["model"] = m5.family.map({"Gaussian": "M5", "Student-t": "M5-t"})
    m5["fit"] = np.where(m5.period.eq("exploratory_test"), "2000–2019", "2000–2015")
    m5 = m5.rename(
        columns={
            "predicted_high_probability": "predicted_high",
            "filtered_high_probability": "filtered_high",
            second: "second_moment",
        }
    )
    m5["source"] = "Stage 15 archived parameters and historical extension"
    params = pd.read_csv(ROOT / "results/stage15/conditional_parameters.csv")
    scale = pd.read_csv(ROOT / "results/stage15/conditional_scaling.csv")
    predictors = {"gpr": "gpr_lag1_calendar_day", "vix": "vix_lag1_observation"}
    for (market, family, fit_window), group in m5.groupby(
        ["benchmark", "family", "fit_window"]
    ):
        labels = dict(benchmark=market, family=family, fit_window=fit_window, spec="M5")

        def subset(frame):
            return frame.loc[
                np.logical_and.reduce(
                    [frame[key].eq(value) for key, value in labels.items()]
                )
            ]

        p = subset(params).set_index("parameter").estimate
        s = subset(scale).set_index("predictor")
        inputs = (brent if market == "Brent" else wti).reindex(group.date)
        linear = np.full(len(group), p["high_to_high_intercept"])
        for field, column in predictors.items():
            linear += p[f"high_to_high_{field}"] * (
                (inputs[column].to_numpy() - s.at[field, "fit_mean"])
                / s.at[field, "fit_sd"]
            )
        m5.loc[group.index, "high_to_high"] = expit(linear)
    stage16 = pd.read_csv(
        ROOT / "results/stage16/forecast_paths.csv", parse_dates=["date"]
    )
    mg = stage16.loc[
        stage16.window.eq("primary") & stage16.model.isin(["MG0-T", "MG4-T", "MG5-T"])
    ].copy()
    mg = mg.rename(columns={"market": "benchmark", second: "second_moment"})
    mg["fit"] = "2000–2015"
    mg["source"] = "Stage 16 primary fit"
    m1 = pd.concat([m1_path("Brent", brent), m1_path("WTI", wti)], ignore_index=True)
    paths = pd.concat([m1, m5[m1.columns], mg[m1.columns]], ignore_index=True)
    paths["period"] = np.select(
        [paths.date.lt("2016-01-01"), paths.date.lt("2020-01-01")],
        ["training", "validation"],
        default="later",
    )
    if paths.duplicated(["benchmark", "model", "date"]).any():
        raise ValueError("Duplicate regime path dates")
    return paths.sort_values(["benchmark", "model", "date"])


def weighted_corr(values, weights):
    weights = np.asarray(weights, float)
    weights = weights / weights.sum()
    centered = values - weights @ values
    second = (centered * weights[:, None]).T @ centered
    return second[0, 1] / np.sqrt(second[0, 0] * second[1, 1])


def regime_groups(paths, returns, start):
    rows, occupancy = [], []
    for (benchmark, model), group in paths.groupby(["benchmark", "model"]):
        probabilities = group.set_index("date").filtered_high
        for period in ("full", "training", "validation", "later"):
            daily_path = period_slice(group.set_index("date"), period)
            if daily_path.empty:
                continue
            for cut in (0.5, 0.8):
                prob = daily_path.filtered_high
                occupancy.append(
                    dict(
                        benchmark=benchmark,
                        model=model,
                        period=period,
                        threshold=cut,
                        n=len(prob),
                        low=int(prob.le(1 - cut).sum())
                        if cut > 0.5
                        else int(prob.lt(0.5).sum()),
                        high=int(prob.ge(cut).sum()),
                        mean_probability=prob.mean(),
                        high_to_high=daily_path.high_to_high.mean(),
                    )
                )
                occupancy[-1]["unclassified"] = (
                    len(prob) - occupancy[-1]["low"] - occupancy[-1]["high"]
                )
                for left, right in (
                    ("Brent", "WTI"),
                    ("Brent", "XLE"),
                    ("WTI", "XLE"),
                    ("Brent", "Henry Hub"),
                    ("WTI", "Heating oil"),
                ):
                    required = list(dict.fromkeys([left, right, benchmark]))
                    sample = (
                        period_slice(match(returns, start, required), period)[
                            [left, right]
                        ]
                        .join(probabilities)
                        .dropna()
                    )
                    p = sample.filtered_high
                    high = p.ge(cut)
                    low = p.lt(0.5) if cut == 0.5 else p.le(1 - cut)
                    for kind in TRANSFORMS:
                        pair = transform(sample[[left, right]], kind)
                        label = dict(
                            benchmark=benchmark,
                            model=model,
                            period=period,
                            threshold=cut,
                            left=left,
                            right=right,
                            transform=kind,
                            matched_n=len(pair),
                            excluded=int((~(low | high)).sum()),
                        )
                        low_rows = stats(pair.loc[low], **label, state="low")
                        high_rows = stats(pair.loc[high], **label, state="high")
                        rows.extend(low_rows + high_rows)
                        for a, b in zip(low_rows, high_rows):
                            rows.append(
                                dict(
                                    **label,
                                    state="high minus low",
                                    method=a["method"],
                                    n=a["n"] + b["n"],
                                    correlation=b["correlation"] - a["correlation"],
                                )
                            )
                        if cut == 0.5 and len(pair) >= 3:
                            for state, weight in (
                                ("weighted low", 1 - p),
                                ("weighted high", p),
                            ):
                                rows.append(
                                    dict(
                                        **label,
                                        state=state,
                                        method="weighted pearson",
                                        n=len(pair),
                                        effective_n=weight.sum() ** 2
                                        / weight.pow(2).sum(),
                                        correlation=weighted_corr(
                                            pair.to_numpy(), weight
                                        ),
                                    )
                                )
    return pd.DataFrame(rows), pd.DataFrame(occupancy)


def lagged_risk(returns, start, native):
    aligned = daily(DATA / "ml_predictors.csv")
    pairs, audits = [], []
    keys = {
        "gpr_original": ("GPR", "value"),
        "gpr_ai": ("AI GPR", "value"),
        "gpr_oil": ("Oil GPR", "value"),
        "gpr_keyword_matched": ("Keyword GPR", "value"),
        "vix": ("VIX", "value"),
        "ovx": ("OVX", "value"),
        "usd_broad": ("Broad dollar change", "change"),
        "usd_broad_legacy": ("Legacy dollar change", "change"),
        "wti_futures": ("WTI term spread", "term_spread_c2_minus_c1"),
    }
    for oil in ("Brent", "WTI"):
        previous = start[oil].rename("return_start")
        dates = pd.DataFrame(
            {
                "date": returns.index,
                "target": returns[oil].abs().to_numpy(),
                "return_start": previous.to_numpy(),
            }
        ).dropna()
        for key, (name, field) in keys.items():
            cols = [f"{key}_{field}", f"{key}_available_date", f"{key}_source_date"]
            if not set(cols).issubset(aligned):
                continue
            inputs = aligned[cols].rename(
                columns=dict(zip(cols, ["predictor", "available_date", "source_date"]))
            )
            pair = dates.join(inputs, on="return_start").dropna().set_index("date")
            if key == "wti_futures":
                pair = pair.loc[:"2024-04-05"]
            pair["available_date"] = pd.to_datetime(pair.available_date)
            pair["source_date"] = pd.to_datetime(pair.source_date)
            admissible = pair.available_date.le(
                pair.return_start
            ) & pair.source_date.lt(pair.return_start)
            if not admissible.all():
                raise ValueError(f"Information timing violation for {key}")
            audits.append(pair.assign(oil=oil, factor=name).reset_index())
            for period in PERIODS:
                pairs.extend(
                    stats(
                        period_slice(pair, period)[["predictor", "target"]],
                        period=period,
                        oil=oil,
                        factor=name,
                        design="available by return-start date",
                    )
                )
            if key != "wti_futures":
                reference = native.loc[native.variable.eq(key)].set_index(
                    "observation_date"
                )[field]
                same = (
                    returns[oil]
                    .abs()
                    .rename("target")
                    .to_frame()
                    .join(reference.rename("predictor"))
                )
                for period in PERIODS:
                    pairs.extend(
                        stats(
                            period_slice(same, period)[["predictor", "target"]],
                            period=period,
                            oil=oil,
                            factor=name,
                            design="same date descriptive",
                        )
                    )
    return pd.DataFrame(pairs), pd.concat(audits, ignore_index=True)


def period_volatility(returns, oil, freq):
    prices = returns[oil].dropna()
    group = prices.groupby(prices.index.to_period(freq))
    vol = np.sqrt(group.apply(lambda series: np.mean(series**2)))
    vol = vol.where(group.size().ge(3 if freq == "W-FRI" else 12))
    return vol.loc[vol.index.end_time.normalize() <= END]


def production(returns, native, paths):
    variables = {
        "us_crude": ("M", ["mom_pct", "yoy_pct"]),
        "world_crude": ("M", ["mom_pct", "yoy_pct"]),
        "opec_fixed_crude": ("M", ["mom_pct", "yoy_pct"]),
        "us_crude_stocks": ("W-FRI", ["change"]),
        "us_crude_stocks_first_print": ("W-FRI", ["change"]),
        "us_distillate_stocks": ("W-FRI", ["change"]),
        "us_refinery_utilization": ("W-FRI", ["change"]),
    }
    stage17 = daily(DATA / "ml_predictors.csv")
    archives = paths.loc[paths.model.eq("M5-t")]
    rows, ledger, main_pairs = [], [], {}
    for oil in ("Brent", "WTI"):
        for name, (freq, fields) in variables.items():
            vol = period_volatility(returns, oil, freq)
            pr = (
                archives.loc[archives.benchmark.eq(oil)].set_index("date").filtered_high
            )
            pr = pr.groupby(pr.index.to_period(freq)).mean()
            source = native.loc[native.variable.eq(name)].copy()
            source.index = source.observation_date.dt.to_period(freq)
            for field in fields:
                current = pd.DataFrame(
                    dict(predictor=source[field], oil_rms=vol, mean_filtered_high=pr)
                )
                current.index = current.index.end_time.normalize().rename("date")
                for target in ("oil_rms", "mean_filtered_high"):
                    for period in PERIODS:
                        rows.extend(
                            stats(
                                period_slice(current, period)[["predictor", target]],
                                period=period,
                                oil=oil,
                                variable=name,
                                field=field,
                                outcome=target,
                                frequency=freq,
                                design="same reference period",
                            )
                        )
                main_pairs[(oil, name, field, "reference period")] = current[
                    ["predictor", "oil_rms"]
                ].dropna()
                # First daily appearance of each distinct reference value. Evaluate
                # only the next complete native period and give that period one vote.
                columns = [
                    f"{name}_{field}",
                    f"{name}_source_date",
                    f"{name}_available_date",
                ]
                release = stage17[columns].dropna().reset_index()
                release.columns = [
                    "first_seen",
                    "predictor",
                    "source_date",
                    "available_date",
                ]
                release = release.drop_duplicates("source_date").assign(
                    source_date=lambda x: pd.to_datetime(x.source_date),
                    available_date=lambda x: pd.to_datetime(x.available_date),
                )
                release["target_period"] = release.first_seen.dt.to_period(freq) + 1
                release = release.drop_duplicates("target_period", keep="last")
                release["outcome"] = release.target_period.map(vol)
                release["target_start"] = release.target_period.dt.start_time
                release = release.dropna(subset=["outcome"])
                if not (
                    release.available_date.le(release.first_seen)
                    & release.first_seen.lt(release.target_start)
                ).all():
                    raise ValueError(
                        f"Invalid native-period predictor as-of join: {name}"
                    )
                release.index = release.target_period.dt.end_time.dt.normalize().rename(
                    "date"
                )
                if name in {"us_crude_stocks", "us_crude_stocks_first_print"} or (
                    name == "us_crude" and field == "yoy_pct"
                ):
                    main_pairs[(oil, name, field, "release aligned")] = release[
                        ["predictor", "outcome"]
                    ]
                ledger.append(
                    release.assign(
                        oil=oil, variable=name, field=field, frequency=freq
                    ).reset_index()
                )
                for period in PERIODS:
                    rows.extend(
                        stats(
                            period_slice(release, period)[["predictor", "outcome"]],
                            period=period,
                            oil=oil,
                            variable=name,
                            field=field,
                            outcome="oil_rms",
                            frequency=freq,
                            design="availability aligned next complete period",
                        )
                    )
    return pd.DataFrame(rows), pd.concat(ledger, ignore_index=True), main_pairs


def futures_analysis(returns, start, products, aligned):
    wti = daily(DATA / "wti_contracts.csv")
    rbob = daily(DATA / "rbob_contracts.csv")
    wti["second_return"] = 100 * np.log(
        wti.second.where(wti.second.gt(0))
        / wti.second.shift().where(wti.second.shift().gt(0))
    )
    wti["second_return"] = wti.second_return.where(~wti.roll)
    wti["front_same_contract"] = wti.within_front_log_pct
    intervals = pd.to_datetime(wti.previous_date).eq(start.WTI.reindex(wti.index))
    pair = wti.loc[intervals, ["chained_log_pct"]].join(returns.WTI)
    both = wti[["front_same_contract", "second_return"]]
    rows = []
    refining = [col for col in products.columns if col.endswith("_minus_wti_usd_bbl")]
    for period in PERIODS:
        settings = [
            (pair, "WTI spot", "WTI nearby linked return", "same interval", "signed"),
            (
                both,
                "WTI nearby",
                "WTI second",
                "within unchanged rank and contract",
                "signed",
            ),
        ]
        for oil in ("Brent", "WTI"):
            for product in ("Heating oil", "Diesel"):
                settings.append(
                    (
                        match(returns, start, [oil, product]),
                        oil,
                        product,
                        "same interval",
                        "signed",
                    )
                )
            exact = pd.to_datetime(rbob.previous_date).eq(
                start[oil].reindex(rbob.index)
            )
            settings.append(
                (
                    rbob.loc[exact, ["chained_log_pct"]].join(returns[oil]),
                    oil,
                    "RBOB linked return",
                    "same interval",
                    "signed",
                )
            )
            spread = wti[["term_spread_c2_minus_c1"]].join(returns[oil].abs())
            settings.append(
                (
                    spread,
                    oil,
                    "WTI term spread",
                    "same date, absolute oil return",
                    "level vs absolute",
                )
            )
            time_cols = [
                "wti_futures_term_spread_c2_minus_c1",
                "wti_futures_available_date",
                "wti_futures_source_date",
            ]
            at_origin = aligned[time_cols].copy()
            at_origin.index.name = "return_start"
            origin = (
                pd.DataFrame({"return_start": start[oil], "target": returns[oil].abs()})
                .join(at_origin, on="return_start")
                .dropna()
                .loc[:"2024-04-05"]
            )
            if not (
                pd.to_datetime(origin[time_cols[1]]).le(origin.return_start)
                & pd.to_datetime(origin[time_cols[2]]).lt(origin.return_start)
            ).all():
                raise ValueError("Forward-looking futures term spread")
            settings.append(
                (
                    origin[[time_cols[0], "target"]],
                    oil,
                    "WTI term spread",
                    "available by return start",
                    "level vs absolute",
                )
            )
            for spread_name in refining:
                native = products[spread_name].dropna()
                change = native.diff()
                gap_match = (
                    native.index.to_series()
                    .shift()
                    .eq(start[oil].reindex(native.index))
                )
                settings.append(
                    (
                        change[gap_match].to_frame().join(returns[oil].abs()),
                        oil,
                        spread_name,
                        "matched change in USD/barrel",
                        "change vs absolute",
                    )
                )
        for frame, left, right, design, kind in settings:
            rows.extend(
                stats(
                    period_slice(frame, period),
                    period=period,
                    left=left,
                    right=right,
                    design=design,
                    transform=kind,
                )
            )
        segment = period_slice(wti.join(returns.WTI), period)
        for label, group in segment.groupby("curve"):
            rows.extend(
                stats(
                    group[["chained_log_pct", "WTI"]].loc[
                        intervals.reindex(group.index)
                    ],
                    period=period,
                    left="WTI spot",
                    right="WTI nearby linked return",
                    design=label,
                    transform="signed",
                )
            )
    return pd.DataFrame(rows)


def batch_corr(x, y, mask=None):
    if mask is None:
        x = x - x.mean(axis=1, keepdims=True)
        y = y - y.mean(axis=1, keepdims=True)
    else:
        n = mask.sum(axis=1, keepdims=True)
        x = (x - (x * mask).sum(axis=1, keepdims=True) / n) * mask
        y = (y - (y * mask).sum(axis=1, keepdims=True) / n) * mask
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x * y).sum(axis=1) / np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))


def contrast(values, design, threshold=0.5):
    x, y = values[:, :, 0], values[:, :, 1]
    if design == "correlation":
        return batch_corr(x, y)
    if design == "WTI minus Brent":
        z = values[:, :, 2]
        return batch_corr(y, z) - batch_corr(x, z)
    prob = values[:, :, 2]
    low = prob < 0.5 if threshold == 0.5 else prob <= 1 - threshold
    with np.errstate(divide="ignore", invalid="ignore"):
        return batch_corr(x, y, prob >= threshold) - batch_corr(x, y, low)


def draw_indices(n, length, size, rng):
    offsets = np.arange(length)
    blocks = rng.integers(0, n - length + 1, size=(size, int(np.ceil(n / length))))
    return (blocks[:, :, None] + offsets).reshape(size, -1)[:, :n]


def bootstrap(returns, start, paths, native_pairs):
    samples = []
    common = match(returns, start, ["Brent", "WTI", "XLE"])
    for kind in TRANSFORMS:
        frame = transform(common, kind)
        for period in ("full", "training", "validation", "later"):
            subset = period_slice(frame, period)
            for oil in ("Brent", "WTI"):
                samples.append(
                    (
                        f"{oil}/XLE {kind} {period}",
                        subset[[oil, "XLE"]].to_numpy(),
                        "correlation",
                        (5, 10, 20),
                        0.5,
                    )
                )
            samples.append(
                (
                    f"XLE {kind} {period}",
                    subset.to_numpy(),
                    "WTI minus Brent",
                    (5, 10, 20),
                    0.5,
                )
            )
    for model in ("M5-t", "MG5-T"):
        for oil in ("Brent", "WTI"):
            p = (
                paths.loc[paths.benchmark.eq(oil) & paths.model.eq(model)]
                .set_index("date")
                .filtered_high
            )
            pair = match(returns, start, [oil, "XLE"]).join(p).dropna()
            for threshold in (0.5, 0.8):
                samples.append(
                    (
                        f"{oil}/XLE {model} signed",
                        pair.to_numpy(),
                        "high minus low",
                        (5, 10, 20),
                        threshold,
                    )
                )
    for (oil, variable, field, timing), pair in native_pairs.items():
        block = {
            "world_crude": (3, 6),
            "us_crude": (3, 6),
            "us_crude_stocks": (4, 8),
            "us_crude_stocks_first_print": (4, 8),
            "us_distillate_stocks": (4, 8),
            "us_refinery_utilization": (4, 8),
        }.get(variable)
        if block and len(pair) >= 30:
            samples.append(
                (
                    f"{oil} {variable} {field} {timing}",
                    pair.to_numpy(),
                    "correlation",
                    block,
                    0.5,
                )
            )
    rows = []
    for sample_idx, (label, values, design, blocks, threshold) in enumerate(samples):
        for length in blocks:
            seed = SEED + 100 * sample_idx + length
            rng = np.random.default_rng(seed)
            draws = []
            for remaining in range(0, N_BOOT, 100):
                indices = draw_indices(
                    len(values), length, min(N_BOOT - remaining, 100), rng
                )
                draws.extend(contrast(values[indices], design, threshold))
            finite = np.asarray(draws)[np.isfinite(draws)]
            low, high = np.quantile(finite, [0.025, 0.975])
            rows.append(
                dict(
                    comparison=label,
                    design=design,
                    threshold=threshold,
                    method="moving-block percentile Pearson",
                    n=len(values),
                    block=length,
                    estimate=contrast(values[None, :, :], design, threshold)[0],
                    low_95=low,
                    high_95=high,
                    draws=N_BOOT,
                    valid_draws=len(finite),
                    seed=seed,
                )
            )
    for i, oil in enumerate(("Brent", "WTI")):
        for j, kind in enumerate(("signed", "absolute")):
            pair = transform(common[[oil, "XLE"]], kind)
            for k, period in enumerate(("validation", "later")):
                before = period_slice(pair, "training").to_numpy()
                after = period_slice(pair, period).to_numpy()
                observed = (
                    contrast(after[None, :, :], "correlation")[0]
                    - contrast(before[None, :, :], "correlation")[0]
                )
                for length in (5, 10, 20):
                    seed = SEED + 10000 + 1000 * i + 300 * j + 100 * k + length
                    rng = np.random.default_rng(seed)
                    draws = []
                    for _ in range(N_BOOT // 100):
                        left = draw_indices(len(before), length, 100, rng)
                        right = draw_indices(len(after), length, 100, rng)
                        draws.extend(
                            contrast(after[right], "correlation")
                            - contrast(before[left], "correlation")
                        )
                    low, high = np.quantile(draws, [0.025, 0.975])
                    rows.append(
                        dict(
                            comparison=f"{oil}/XLE {kind} {period} minus training",
                            design="independent period blocks",
                            threshold=np.nan,
                            method="moving-block percentile Pearson",
                            n=len(after),
                            reference_n=len(before),
                            block=length,
                            estimate=observed,
                            low_95=low,
                            high_95=high,
                            draws=N_BOOT,
                            valid_draws=len(draws),
                            seed=seed,
                        )
                    )
    return pd.DataFrame(rows)


def split_diagnostics(returns, risk, aligned, paths):
    rows = []
    for period in ("training", "validation", "later"):
        for market in MARKETS:
            sample = period_slice(returns[[market]], period)[market].dropna()
            q = sample.quantile([0.01, 0.05, 0.5, 0.95, 0.99])
            rows.append(
                dict(
                    period=period,
                    variable=market,
                    measure="return %",
                    n=len(sample),
                    mean=sample.mean(),
                    std=sample.std(),
                    abs_mean=sample.abs().mean(),
                    minimum=sample.min(),
                    maximum=sample.max(),
                    **{f"q{int(level * 100):02d}": value for level, value in q.items()},
                )
            )
        for name in (
            "gpr_original_value",
            "vix_value",
            "ovx_value",
            "usd_broad_change",
            "us_crude_mom_pct",
            "us_crude_stocks_change",
            "us_refinery_utilization_change",
        ):
            available = period_slice(aligned, period)[name].dropna()
            # Daily distribution reflects the predictor actually present on each forecast origin.
            rows.append(
                dict(
                    period=period,
                    variable=name,
                    measure="availability-aligned predictor daily percentile",
                    n=len(available),
                    mean=available.mean(),
                    std=available.std(),
                    minimum=available.min(),
                    maximum=available.max(),
                    **{
                        f"q{int(level * 100):02d}": value
                        for level, value in available.quantile(
                            [0.01, 0.05, 0.5, 0.95, 0.99]
                        ).items()
                    },
                )
            )
    q = paths.assign(
        qlike=lambda x: (
            np.log(x.second_moment) + x.observed_return_pct.pow(2) / x.second_moment
        ),
        mean_absolute_return=lambda x: x.observed_return_pct.abs(),
    )
    group = q.groupby(["benchmark", "model", "period", "fit"], as_index=False).agg(
        n=("date", "size"),
        mean_qlike=("qlike", "mean"),
        mean_probability=("filtered_high", "mean"),
        mean_abs_return=("mean_absolute_return", "mean"),
        mean_high_persistence=("high_to_high", "mean"),
    )
    # Within benchmark-period, summarize all six models on identical dates where all are available.
    counts = q.groupby(["benchmark", "period", "date"]).model.transform("nunique")
    matched = (
        q.loc[counts.eq(6)]
        .groupby(["benchmark", "model", "period", "fit"], as_index=False)
        .agg(matched_six_n=("date", "size"), matched_six_qlike=("qlike", "mean"))
    )
    return pd.DataFrame(rows), group.merge(matched, how="left")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    returns, start, levels, products, native = market_inputs()
    six = match(returns, start, MARKETS)
    four = match(returns, start, FOUR)
    risk, risk_start = risk_inputs(returns, start, native)
    risk_names = ("Brent |r|", "WTI |r|", "XLE |r|", "GPR", "VIX", "OVX")
    risk_common = (
        risk.loc[same_intervals(risk_start, risk_start.columns), list(risk_names)]
        .dropna()
        .index
    )
    frames = []
    for period in PERIODS:
        frames.append(matrix_rows(returns, MARKETS, start, six.index, period, "market"))
        frames.append(
            matrix_rows(
                risk, risk_names, risk_start, risk_common, period, "risk", ["signed"]
            )
        )
    correlations = pd.concat(frames, ignore_index=True)
    write(correlations.loc[correlations.period.eq("full")], "correlation_full")
    write(correlations.loc[correlations.period.ne("full")], "correlation_by_period")
    write(
        correlations.drop(columns=["correlation"]).drop_duplicates(
            subset=["panel", "period", "alignment", "left", "right"]
        ),
        "correlation_sample_counts",
    )
    coverage = original_samples()
    additional = []
    for name, frame in (
        ("Stage 17 four exact intervals", four),
        ("Stage 17 six exact intervals", six),
        ("Stage 17 six same end only", returns[list(MARKETS)].dropna()),
    ):
        for period in PERIODS:
            sample = period_slice(frame, period)
            additional.append(
                dict(
                    sample=name,
                    period=period,
                    n=len(sample),
                    start=sample.index.min(),
                    end=sample.index.max(),
                )
            )
    write(
        pd.concat([coverage, pd.DataFrame(additional)], ignore_index=True),
        "sample_coverage",
    )
    rolling, distributions = rolling_analysis(returns, start, risk)
    write(rolling, "rolling_correlations")
    write(distributions, "rolling_summary")
    write(xle_analysis(returns, start), "xle_analysis")
    paths = regimes()
    write(paths, "regime_paths", local=True)
    by_regime, occupancy = regime_groups(paths, returns, start)
    write(by_regime, "correlation_by_regime")
    write(occupancy, "regime_occupancy")
    risk_lag, ledger = lagged_risk(returns, start, native)
    write(risk_lag, "lagged_risk_correlations")
    write(ledger, "risk_availability_audit", local=True)
    production_links, publication, native_pairs = production(returns, native, paths)
    write(production_links, "production_relationships")
    write(publication, "production_availability_audit", local=True)
    aligned = daily(DATA / "ml_predictors.csv")
    write(futures_analysis(returns, start, products, aligned), "futures_relationships")
    diagnostics, forecasts = split_diagnostics(returns, risk, aligned, paths)
    write(diagnostics, "split_distributions", local=True)
    write(forecasts, "forecast_comparison")
    write(bootstrap(returns, start, paths, native_pairs), "statistical_uncertainty")
    print(
        f"Matched market returns: {len(six)} six-market and {len(four)} four-market",
        flush=True,
    )


if __name__ == "__main__":
    main()
