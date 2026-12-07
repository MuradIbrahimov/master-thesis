"""Use native Stage 17 calendars and generate missing chronological oil forecasts."""

import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from integrity import LOCAL, P, ROOT, save, sha256

sys.path[:0] = [str(ROOT / "code/stage20"), str(ROOT / "code/stage17")]
from fit import BY_CASE, Layout, arrays, fit_point, sample
from prepare_panels import price_features, split, targets_for
from summarize import predict

ASSETS = {
    "XLE": "xle_adjusted_close",
    "XLE NAV": "xle_nav_total",
    "WTI futures": "wti_front",
    "Heating oil": "heating_oil_spot",
    "ULSD": "diesel_spot",
}
SEED = 211026


@lru_cache(maxsize=1)
def observations():
    return pd.read_csv(
        P / "observations.csv",
        low_memory=False,
        parse_dates=["observation_date", "available_date"],
    )


def source(name):
    frame = observations()
    return (
        frame.loc[frame.variable.eq(name) & frame.value.notna()]
        .set_index("observation_date")
        .sort_index()
    )


def native(asset):
    if asset == "WTI futures":
        contract = pd.read_csv(
            P / "wti_contracts.csv", parse_dates=["date", "previous_date"]
        ).set_index("date")
        series = contract[["front", "previous_date", "chained_log_pct"]].rename(
            columns={"front": "level", "chained_log_pct": "return_pct"}
        )
    else:
        series = price_features(source(ASSETS[asset]).value)
    series.index = series.index.rename("date")
    series["available"] = source(ASSETS[asset]).available_date.reindex(series.index)
    return series


def next_targets(series):
    base = series[["return_pct"]].assign(squared_return_pct2=series.return_pct**2)
    return (
        targets_for({"brent": base, "wti": base})
        .loc[lambda t: t.market.eq("brent")]
        .drop(columns="market")
    )


def fold_oil(oil, first_year, last_year=2015):
    """Fit on years preceding the fold, then filter only forward on the eligible calendar."""
    data = sample(oil, BY_CASE["ovx"])
    data = data.loc[data.date.dt.year.le(last_year)].reset_index(drop=True)
    layout = Layout("MG", ("vix", "ovx"), True)
    train = data.loc[data.date.dt.year.lt(first_year)]
    y, x, breaks, scaler = arrays(train, layout.terms)
    assert len(y) >= 300
    result = fit_point(
        layout, y, x, breaks, [SEED, first_year, 0 if oil == "Brent" else 1], grid=5
    )
    best = result["best"]
    if not best:
        raise ValueError(f"No valid expanding fit for {oil} {first_year}")
    path, *_ = predict(layout, data, np.asarray(best["theta"]), scaler)
    heldout = path.loc[path.date.dt.year.eq(first_year)].copy()
    return heldout.assign(
        parameter_fit_end=train.date.max(),
        source_model="S21 expanding MG-VO-T",
        fit_ll=best["ll"],
        fit_n=len(train),
        fit_attempts=len(result["attempts"]),
    )


def oil_features():
    location = ROOT / "data/stage20/forecasts.csv"
    dfs = []
    columns = [
        "market",
        "sample",
        "kind",
        "family",
        "tag",
        "split",
        "date",
        "origin",
        "state_prior",
        "second_moment",
        "parameter_fit_end",
        "model",
        "output_type",
    ]
    for chunk in pd.read_csv(
        location,
        usecols=columns,
        chunksize=120000,
        parse_dates=["date", "origin", "parameter_fit_end"],
    ):
        dfs.append(
            chunk.loc[
                chunk["sample"].eq("ovx")
                & chunk.kind.eq("MG")
                & chunk.family.eq("T")
                & chunk.tag.eq("VO")
                & chunk.output_type.eq("sequential")
            ]
        )
    frozen = pd.concat(dfs, ignore_index=True)
    output = []
    for oil in ("Brent", "WTI"):
        folds = [fold_oil(oil, y) for y in range(2010, 2016)]
        heldout = pd.concat(folds, ignore_index=True)
        history = frozen.loc[frozen.market.eq(oil)].assign(source_model="S20-MG-VO-T")
        fields = [
            "date",
            "origin",
            "state_prior",
            "second_moment",
            "parameter_fit_end",
            "source_model",
        ]
        rows = pd.concat(
            [heldout[fields], history[fields]], ignore_index=True
        ).sort_values("origin")
        rows["market"] = oil
        rows["available"] = rows.origin.map(source(oil.lower()).available_date)
        assert (
            rows.available.notna().all()
            and rows.parameter_fit_end.le(rows.origin).all()
        )
        output.append(rows)
        print(
            oil,
            len(heldout),
            "expanding observations; frozen sequential",
            len(history),
            flush=True,
        )
    return pd.concat(output, ignore_index=True)


def align(origins, time, values, fields, max_age=10, strict=True):
    data = values[fields + [time]].dropna(subset=[time]).sort_values(time).copy()
    data[time] = data[time].astype(origins.dtype)
    return pd.merge_asof(
        pd.DataFrame({"start": origins}),
        data,
        left_on="start",
        right_on=time,
        allow_exact_matches=not strict,
        tolerance=pd.Timedelta(days=max_age),
    )


def connectedness():
    dates = pd.read_csv(
        ROOT / "data/stage20/connectedness_windows.csv",
        low_memory=False,
        parse_dates=["date", "available", "window_start"],
    )
    matrix = dates.loc[dates.variant.eq("six") & dates.stable].copy()
    matrix["received"] = matrix["from_XLE"]
    from analyze import MARKETS, market_inputs, match
    from spillovers import estimate

    y, earlier, *_ = market_inputs()
    common = match(y, earlier, MARKETS).drop(columns="XLE")
    reduced, *_ = estimate(common, 252, "absolute")
    # Reuse the full-system (weakly later) release date on the identical interval calendar.
    reduced["available"] = reduced.date.map(matrix.set_index("date").available)
    matrix["external"] = matrix.date.map(
        reduced.loc[reduced.stable].set_index("date").tci
    )
    return matrix[["available", "date", "tci", "received", "external"]]


def views(asset, oil, spill):
    base = native(asset)
    eligible = base.loc[base.return_pct.notna() & base.previous_date.notna()].copy()
    eligible["y"] = eligible.return_pct
    eligible["origin"] = pd.to_datetime(eligible.previous_date)
    eligible["split"] = pd.Series(split(eligible.index), index=eligible.index).replace(
        {"train": "training", "later_evaluation": "later"}
    )
    eligible = eligible.reset_index()
    # All own-market features end at the quote that begins the forecast return.
    v2 = base.return_pct**2
    for window in (1, 5, 20, 60):
        eligible[f"own{window}"] = eligible.origin.map(v2.rolling(window).mean())
    eligible["ewma"] = eligible.origin.map(
        v2.ewm(alpha=0.06, adjust=False, min_periods=20, ignore_na=False).mean()
    )
    predictor = pd.read_csv(
        P / "ml_predictors.csv",
        usecols=[
            "date",
            "vix_value",
            "vix_available_date",
            "ovx_value",
            "ovx_available_date",
            "wti_futures_term_spread_c2_minus_c1",
            "wti_futures_available_date",
        ],
        parse_dates=[
            "date",
            "vix_available_date",
            "ovx_available_date",
            "wti_futures_available_date",
        ],
    )
    for key in ("vix", "ovx"):
        native_risk = (
            source(key)
            .reset_index()
            .rename(
                columns={
                    "observation_date": f"{key}_reference",
                    "available_date": f"{key}_available",
                }
            )
        )
        aligned = align(
            eligible.origin,
            f"{key}_available",
            native_risk,
            [f"{key}_reference", "value"],
            7,
        )
        eligible[key] = aligned.value
        eligible[f"{key}_available"] = aligned[f"{key}_available"]
    if asset == "WTI futures":
        spread = predictor.loc[
            predictor.wti_futures_term_spread_c2_minus_c1.notna()
        ].drop_duplicates("wti_futures_available_date")
        aligned = align(
            eligible.origin,
            "wti_futures_available_date",
            spread,
            ["wti_futures_term_spread_c2_minus_c1"],
            7,
        )
        eligible["spread"] = aligned.wti_futures_term_spread_c2_minus_c1
    for market in ("Brent", "WTI"):
        pool = oil.loc[oil.market.eq(market)].sort_values(["available", "origin"])
        z = align(
            eligible.origin,
            "available",
            pool,
            ["origin", "date", "state_prior", "second_moment", "parameter_fit_end"],
            10,
        )
        eligible = eligible.assign(
            **{
                market + "_" + c: z[c]
                for c in (
                    "origin",
                    "date",
                    "state_prior",
                    "second_moment",
                    "parameter_fit_end",
                    "available",
                )
            }
        )
    if asset.startswith("XLE"):
        s = align(
            eligible.origin,
            "available",
            spill,
            ["date", "tci", "received", "external"],
            10,
        )
        for col in ("tci", "received", "external"):
            eligible[col] = s[col].where((eligible.origin - s.date).dt.days.le(10))
        eligible["spillover_available"] = s.available
    targets = next_targets(base).set_index("date")
    for h in (1, 5, 20):
        eligible[f"target_{h}"] = eligible.origin.map(targets[f"mean_sq_next_{h}"])
        eligible[f"end_{h}"] = eligible.origin.map(
            pd.to_datetime(targets[f"target_end_{h}"])
        )
    eligible["native_row"] = eligible.date.map(
        pd.Series(np.arange(len(base)), index=base.index)
    )
    return eligible


def main():
    assembled = oil_features()
    save(assembled, "chronological_oil_features", True)
    manifests = [
        "data/stage17/processed/observations.csv",
        "data/stage17/processed/wti_contracts.csv",
        "data/stage17/processed/ml_predictors.csv",
        "data/stage20/forecasts.csv",
        "data/stage20/connectedness_windows.csv",
        "code/stage17/prepare_panels.py",
        "code/stage19/fit_models.py",
        "code/stage20/fit.py",
        "code/stage21/features.py",
        "code/stage21/applications.py",
        "code/stage19/summarize.py",
        "code/stage15/audit_forecasts.py",
    ]
    (LOCAL / "application_inputs.json").write_text(
        json.dumps({name: sha256(ROOT / name) for name in manifests}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
