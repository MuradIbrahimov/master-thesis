"""Native-interval event selections and calendar-time inference."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import norm

from inputs23 import ROOT, save
from design22 import align, native_quotes, oil_features, panel, periods, source

EIA = "EIA crude inventories"
OPEC = "OPEC Degasperi shock"
GDP = "US GDP advance"
ASSETS = ("Brent", "WTI", "XLE")
HORIZONS = (1, 5, 10, 20)
OFFSET = 0.01
P = ROOT / "data/stage17/processed"


@lru_cache(maxsize=1)
def events():
    frame = pd.read_csv(
        P / "economic_announcements.csv",
        parse_dates=["event_date", "reference_date"],
    ).sort_values("event_date")
    assert frame.groupby("event").size().to_dict() == {
        EIA: 771,
        FOMC: 46,
        OPEC: 114,
        GDP: 96,
        "US CPI release calendar": 341,
        "US employment release calendar": 329,
    }
    assert frame[["release_time_local", "consensus", "surprise"]].isna().all().all()
    raw_eia = frame.loc[frame.event.eq(EIA)]
    assert raw_eia.actual.notna().sum() == 459
    normalized = source("us_crude_stocks_first_print").reset_index()
    normalized["original_release_date"] = pd.to_datetime(
        normalized.original_release_date
    )
    numeric = raw_eia.loc[raw_eia.actual.notna()]
    duplicate = numeric.duplicated("reference_date", keep="first")
    assert numeric.loc[duplicate, "event_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2019-07-03"
    ]
    match = numeric.loc[~duplicate].merge(
        normalized,
        left_on=["event_date", "reference_date"],
        right_on=["original_release_date", "observation_date"],
        validate="one_to_one",
    )
    assert len(match) == len(normalized) == 458
    np.testing.assert_allclose(match.actual, match.value)
    np.testing.assert_allclose(match.published_change, match.change, equal_nan=True)
    frame = frame.drop(numeric.loc[duplicate].index).copy()
    frame["inventory"] = (
        frame.event_date.map(
            normalized.set_index("original_release_date").change
        ).where(frame.event.eq(EIA))
        / 1000
    )
    frame["source_available"] = frame.event_date + pd.Timedelta(days=1)
    availability = frame.event_date.map(
        normalized.set_index("original_release_date").available_date
    )
    known = frame.event.eq(EIA) & availability.notna()
    frame.loc[known, "source_available"] = availability[known]
    frame["period"] = periods(frame.event_date)
    assert not frame.duplicated(["event", "event_date"]).any()
    published = pd.read_csv(
        ROOT / "data/stage13/published_daily_events.csv", parse_dates=["event_date"]
    )
    published = published.set_index("event_date")
    selected = frame.loc[frame.event.eq(OPEC)].set_index("event_date")
    for key in ("supply_instrument", "information_instrument"):
        np.testing.assert_allclose(selected[key], published.loc[selected.index, key])
    return frame.reset_index(drop=True)


FOMC = "FOMC statement"


@lru_cache(maxsize=1)
def former_states():
    cols = (
        "date",
        "origin",
        "market",
        "model",
        "kind",
        "sample",
        "output_type",
        "state_prior",
        "state_filtered",
        "parameter_fit_end",
    )
    pieces = []
    for frame in pd.read_csv(
        ROOT / "data/stage20/forecasts.csv",
        usecols=cols,
        chunksize=100_000,
        low_memory=False,
    ):
        pieces.append(
            frame.loc[
                frame.model.isin(
                    ("S20-MS-C-T", "S20-MG-C-T", "S20-MS-VO-T", "S20-MG-VO-T")
                )
                & frame["sample"].eq("ovx")
                & frame.output_type.eq("sequential")
            ]
        )
    paths = pd.concat(pieces, ignore_index=True)
    for col in ("date", "origin", "parameter_fit_end"):
        paths[col] = pd.to_datetime(paths[col])
    paths["available"] = paths.date + pd.Timedelta(days=1)
    assert paths.parameter_fit_end.le(paths.origin).all()
    assert (
        paths.state_prior.between(0, 1).all()
        and paths.state_filtered.between(0, 1).all()
    )
    return paths


def preceding(frame, asset):
    market = "WTI" if asset == "XLE" else asset
    pool = oil_features()
    paths = pool.loc[pool.market.eq(market)].copy()
    paths["available"] = paths.available.where(
        paths.available.gt(paths.date), paths.date + pd.Timedelta(days=1)
    )
    primary = align(
        frame.event_date,
        "available",
        paths,
        ["origin", "date", "parameter_fit_end", "state_prior"],
        10,
    )
    observed = primary.available.notna()
    assert (
        primary.loc[observed, "available"].lt(frame.loc[observed, "event_date"]).all()
    )
    assert primary.loc[observed, "date"].lt(frame.loc[observed, "event_date"]).all()
    assert (
        primary.loc[observed, "parameter_fit_end"]
        .le(primary.loc[observed, "origin"])
        .all()
    )
    result = {"prior": primary.state_prior, "prior_available": primary.available}
    states = former_states()
    for model, group in states.loc[states.market.eq(market)].groupby("model"):
        path = align(
            frame.event_date,
            "available",
            group,
            ["state_prior", "state_filtered", "date", "parameter_fit_end"],
            10,
        )
        keep = path.available.notna()
        assert path.loc[keep, "date"].lt(frame.loc[keep, "event_date"]).all()
        result[model + " predicted"] = path.state_prior
        result[model + " filtered"] = path.state_filtered
    return pd.DataFrame(result)


def eligibility(frame, dates):
    return dates.searchsorted(frame.event_date, side="right")


def event_view(asset):
    event = events().copy()
    native = native_quotes(asset)
    market = panel(asset)
    eligible = market.loc[market.y.notna()].set_index("origin", drop=False)
    assert eligible.index.is_unique and eligible.index.is_monotonic_increasing
    pick = eligibility(event, eligible.index)
    after = eligible.reindex(eligible.index.append(pd.DatetimeIndex([pd.NaT]))[pick])
    after = after.reset_index(drop=True)
    event = event.assign(
        asset=asset,
        first_origin=after.origin,
        first_end=after.date,
        first_return=after.y,
        lag_vix=align(
            event.event_date,
            "available_date",
            source("vix").reset_index(),
            ["value"],
            7,
        ).value,
        lag_ovx=align(
            event.event_date,
            "available_date",
            source("ovx").reset_index(),
            ["value"],
            7,
        ).value,
    )
    event["first_abs"] = event.first_return.abs()
    event["pre_end"] = pd.Series(
        native.index[native.index.searchsorted(event.event_date) - 1]
    )
    event["pre_return"] = event.pre_end.map(native.return_pct)
    event["same_day_return"] = event.event_date.map(native.return_pct)
    targets = pd.read_csv(P / "ml_targets.csv", parse_dates=["date", "target_end_10"])
    oil10 = targets.loc[targets.market.eq(asset.lower())].set_index("date")
    for h in HORIZONS:
        event[f"pre_{h}"] = event.pre_end.map((native.return_pct**2).rolling(h).mean())
        if h == 10:
            event[f"post_{h}"] = event.first_origin.map(oil10.mean_sq_next_10)
            event[f"end_{h}"] = (
                event.first_origin.map(oil10.target_end_10) if len(oil10) else pd.NaT
            )
        else:
            event[f"post_{h}"] = after[f"target_{h}"]
            event[f"end_{h}"] = after[f"end_{h}"]
    event["inventory_abs"] = event.inventory.abs()
    event["build"] = np.where(
        event.inventory.notna(), event.inventory.gt(0).astype(float), np.nan
    )
    event["other_same_day"] = event.groupby("event_date").event.transform("size").sub(1)
    event["day_of_week"] = event.event_date.dt.dayofweek
    event["time_period"] = event.event_date.dt.year.floordiv(5)
    valid = event.first_end.notna()
    assert event.loc[valid, "first_origin"].gt(event.loc[valid, "event_date"]).all()
    assert (
        event.loc[valid, "first_origin"].ge(event.loc[valid, "source_available"]).all()
    )
    assert event.loc[valid, "pre_end"].lt(event.loc[valid, "event_date"]).all()
    assert (
        event.loc[valid, "first_end"]
        .map(native.previous_date)
        .eq(event.loc[valid, "first_origin"])
        .all()
    )
    e = event.loc[event.event.eq(EIA), ["first_origin", "first_end", "end_5"]].dropna()
    assert e.first_origin.is_unique
    return event.join(preceding(event, asset))


def fit(frame, terms, h, relative=False, effects=(), lag=None):
    """OLS with Bartlett covariance on a daily grid, including days with no event."""
    lag = lag or max(35, h * 2)
    cols = ["event_date", f"post_{h}", f"pre_{h}", *terms, *effects]
    data = frame[cols].dropna().sort_values("event_date")
    y = np.log(data[f"post_{h}"].to_numpy() + OFFSET)
    pre = np.log(data[f"pre_{h}"].to_numpy() + OFFSET)
    if relative:
        y -= pre
    design = data[list(terms)].copy()
    if not relative:
        design["log_pre_volatility"] = pre
    if effects:
        factors = pd.get_dummies(
            data[list(effects)].astype(str), drop_first=True, dtype=float
        )
        design = pd.concat([design, factors], axis=1)
    if len(data) < max(30, 5 * (design.shape[1] + 1)):
        return []
    design.insert(0, "intercept", 1.0)
    x = design.to_numpy(dtype=float)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return []
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    scores = pd.DataFrame(x * (y - x @ beta)[:, None], index=data.event_date)
    dates = pd.date_range(scores.index.min(), scores.index.max())
    score = scores.groupby(level=0).sum().reindex(dates, fill_value=0).to_numpy()
    bread = np.linalg.inv(x.T @ x)
    meat = score.T @ score
    for gap in range(1, lag + 1):
        cross = score[gap:].T @ score[:-gap]
        meat += (1 - gap / (lag + 1)) * (cross + cross.T)
    cov = bread @ meat @ bread * len(y) / (len(y) - len(beta))
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    return [
        dict(
            term=name,
            n=len(data),
            first=data.event_date.min(),
            last=data.event_date.max(),
            coefficient=b,
            se=s,
            lo=b - 1.959964 * s,
            hi=b + 1.959964 * s,
            p=2 * norm.sf(abs(b / s)) if s > 0 else np.nan,
            hac_calendar_days=lag,
        )
        for name, b, s in zip(design.columns, beta, se)
        if name in terms or name in {"intercept", "log_pre_volatility"}
    ]


def event_summaries(frame):
    counts, means, regimes, results, crises = [], [], [], [], []
    raw = pd.read_csv(P / "economic_announcements.csv").groupby("event").size()
    for (asset, family), group in frame.groupby(["asset", "event"]):
        for period, p in group.groupby("period"):
            daily = p.first_return.notna()
            counts.append(
                dict(
                    asset=asset,
                    event=family,
                    period=period,
                    raw_total=raw[family],
                    recorded=len(p),
                    first_date=p.event_date.min(),
                    last_date=p.event_date.max(),
                    signed_print=int(p.inventory.notna().sum()),
                    numeric=int(p.actual.notna().sum()),
                    same_date=int(p.other_same_day.gt(0).sum()),
                    h1=int(daily.sum()),
                    h5=int(p.post_5.notna().sum()),
                    h10=int(p.post_10.notna().sum()),
                    h20=int(p.post_20.notna().sum()),
                    regime=int(p.prior.notna().sum()),
                    overlapping_h5=int(p.first_origin.le(p.end_5.shift()).sum()),
                )
            )
        for h in HORIZONS:
            pair = group.dropna(subset=[f"pre_{h}", f"post_{h}"])
            if not len(pair):
                continue
            means.append(
                dict(
                    asset=asset,
                    event=family,
                    horizon=h,
                    n=len(pair),
                    pre=pair[f"pre_{h}"].mean(),
                    post=pair[f"post_{h}"].mean(),
                    signed=pair.first_return.mean(),
                    absolute=pair.first_abs.mean(),
                    same_day_n=int(pair.same_day_return.notna().sum()),
                    same_day_mean=pair.same_day_return.mean(),
                    same_day_abs=pair.same_day_return.abs().mean(),
                    same_day_squared=(pair.same_day_return**2).mean(),
                )
            )
            if h in (1, 5):
                results.extend(
                    dict(
                        asset=asset,
                        event=family,
                        horizon=h,
                        case="occurrence paired",
                        **r,
                    )
                    for r in fit(pair, (), h, relative=True)
                )
        criteria = {
            "2008-2009": group.event_date.dt.year.isin([2008, 2009]),
            "2020": group.event_date.dt.year.eq(2020),
            "2022": group.event_date.dt.year.eq(2022),
            "other years": ~group.event_date.dt.year.isin([2008, 2009, 2020, 2022]),
            "excluding 2020": group.event_date.dt.year.ne(2020),
        }
        for label, chosen in criteria.items():
            pair = group.loc[chosen].dropna(subset=["pre_5", "post_5"])
            estimate = fit(pair, (), 5, relative=True)
            row = estimate[0] if estimate else {}
            crises.append(
                dict(
                    asset=asset,
                    event=family,
                    period=label,
                    n=len(pair),
                    pre=pair.pre_5.mean(),
                    post=pair.post_5.mean(),
                    log_ratio=row.get("coefficient"),
                    lo=row.get("lo"),
                    hi=row.get("hi"),
                )
            )
        if family in (EIA, OPEC):
            candidates = ["prior", *[c for c in group if c.startswith("S20-")]]
            for state in candidates:
                for threshold in (0.5, 0.8):
                    good = group.dropna(subset=[state, "pre_5", "post_5"])
                    for high, obs in good.groupby(good[state].ge(threshold)):
                        regimes.append(
                            dict(
                                asset=asset,
                                event=family,
                                state=state,
                                threshold=threshold,
                                high=bool(high),
                                n=len(obs),
                                pre=obs.pre_5.mean(),
                                post=obs.post_5.mean(),
                                average_probability=obs[state].mean(),
                            )
                        )
        for case, sub, terms, effects in specifications(group, family):
            results.extend(
                dict(asset=asset, event=family, horizon=5, case=case, **row)
                for row in fit(sub, terms, 5, effects=effects)
            )
    save(pd.DataFrame(counts), "event_coverage")
    save(pd.DataFrame(means), "event_windows")
    save(pd.DataFrame(regimes), "preceding_regimes")
    save(pd.DataFrame(results), "event_regressions")
    save(pd.DataFrame(crises), "event_crisis_sensitivity")


def specifications(group, family):
    if family == EIA:
        data = group.assign(inventory_x_prior=group.inventory * (group.prior - 0.5))
        controls = ("other_same_day",)
        factors = ("day_of_week", "time_period")
        for label, part in (
            ("inventory adjusted", data),
            ("inventory excluding 2020", data.loc[data.event_date.dt.year.ne(2020)]),
        ):
            yield label, part, ("inventory", "inventory_abs", *controls), factors
        yield (
            "inventory build vs withdrawal",
            data.loc[data.inventory.ne(0)],
            ("build", *controls),
            factors,
        )
        yield (
            "inventory regime and financial",
            data,
            (
                "inventory",
                "inventory_abs",
                "prior",
                "inventory_x_prior",
                "lag_vix",
                "lag_ovx",
                *controls,
            ),
            factors,
        )
        yield (
            "occurrence regime and financial",
            data,
            ("prior", "lag_vix", "lag_ovx", *controls),
            factors,
        )
        yield (
            "inventory excluding overlapping families",
            data.loc[data.other_same_day.eq(0)],
            ("inventory", "inventory_abs"),
            factors,
        )
    elif family == OPEC:
        shocks = ("supply_instrument", "information_instrument")
        data = group.assign(
            supply_x_prior=group.supply_instrument * (group.prior - 0.5)
        )
        matched = data.dropna(subset=["lag_vix", "lag_ovx", "prior"])
        yield "OPEC same sample, prior regime", matched, (*shocks, "prior"), ()
        yield (
            "OPEC plus VIX and OVX",
            matched,
            (*shocks, "prior", "lag_vix", "lag_ovx"),
            (),
        )
        high = matched.prior.ge(0.5)
        if len(matched) >= 60 and min(high.sum(), (~high).sum()) >= 10:
            yield (
                "OPEC supply-regime interaction",
                matched,
                (*shocks, "prior", "supply_x_prior", "lag_vix", "lag_ovx"),
                (),
            )
    elif family == GDP:
        yield (
            "advance GDP growth",
            group,
            ("actual", "other_same_day"),
            ("time_period",),
        )


def inventory_groups(frame):
    rows = []
    data = frame.query("event == @EIA").dropna(subset=["inventory", "pre_5", "post_5"])
    for label, subset in (
        ("all", data),
        ("excluding 2020", data.loc[data.event_date.dt.year.ne(2020)]),
        ("2020", data.loc[data.event_date.dt.year.eq(2020)]),
        ("2022", data.loc[data.event_date.dt.year.eq(2022)]),
    ):
        for (asset, sign), g in subset.groupby(["asset", np.sign(subset.inventory)]):
            rows.append(
                dict(
                    asset=asset,
                    period=label,
                    sign=int(sign),
                    n=len(g),
                    mean_change=g.inventory.mean(),
                    pre=g.pre_5.mean(),
                    post=g.post_5.mean(),
                    pearson_signed=g.inventory.corr(g.post_5) if len(g) > 2 else np.nan,
                )
            )
        for asset, g in subset.groupby("asset"):
            rows.append(
                dict(
                    asset=asset,
                    period=label,
                    sign="all",
                    n=len(g),
                    mean_change=g.inventory.mean(),
                    pre=g.pre_5.mean(),
                    post=g.post_5.mean(),
                    pearson_signed=g.inventory.corr(g.post_5),
                )
            )
    save(pd.DataFrame(rows), "inventory_groups")


def main():
    frame = pd.concat([event_view(asset) for asset in ASSETS], ignore_index=True)
    event_summaries(frame)
    inventory_groups(frame)
    return frame


if __name__ == "__main__":
    main()
