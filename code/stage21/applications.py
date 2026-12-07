"""Fit the focused volatility applications on verified native histories."""

import hashlib
import sys

import numpy as np
import pandas as pd

from features import ASSETS, SEED, connectedness, native, views
from integrity import LOCAL, ROOT, save
from fit import Layout, arrays, embed, fit_point
from summarize import covariance, diag, loss_bootstrap, predict, summarize_scores

sys.path.insert(0, str(ROOT / "code/stage15"))
from audit_forecasts import add_losses

from scipy.special import expit

OWN = ("own1", "own5", "own20")
BASE = (*OWN, "vix", "ovx")
RISK = ("vix", "ovx")


def reproducible(*keys):
    return int.from_bytes(
        hashlib.sha256(repr((SEED, *keys)).encode()).digest()[:4], "little"
    )


def regress(train, frame, terms, horizon):
    x = np.log1p(train[list(terms)].to_numpy().clip(min=0))
    center, sd = x.mean(axis=0), x.std(axis=0)
    if (sd <= 1e-10).any():
        raise ValueError(f"Constant HAR feature in {terms}")
    design = np.c_[np.ones(len(train)), (x - center) / sd]
    target = np.log(np.maximum(train[f"target_{horizon}"], 1e-8))
    coeff = np.linalg.lstsq(design, target, rcond=None)[0]
    residual = np.exp(target - design @ coeff).mean()
    all_x = (np.log1p(frame[list(terms)].to_numpy().clip(min=0)) - center) / sd
    return np.exp(np.c_[np.ones(len(frame)), all_x] @ coeff) * residual


def models_for(asset, case):
    markets = ("WTI",) if asset == "WTI futures" else ("Brent", "WTI")
    if case == "spill":
        return {
            "X1": BASE,
            **{key: (*BASE, key) for key in ("tci", "received", "external")},
        }
    if case == "spread":
        return {
            "X3-W": (*BASE, "WTI_second_moment", "WTI_state_prior"),
            "X3-W+spread": (
                *BASE,
                "WTI_second_moment",
                "WTI_state_prior",
                "spread_signed",
            ),
        }
    models = {"X0": OWN, "X1": BASE}
    for market in markets:
        initial = market[0]
        models[f"X2-{initial}"] = (*BASE, f"{market}_second_moment")
        models[f"X3-{initial}"] = (*models[f"X2-{initial}"], f"{market}_state_prior")
    return models


def cases_for(asset):
    if asset == "XLE":
        return ("oil", "spill")
    if asset == "WTI futures":
        return ("oil", "spread")
    return ("oil",)


def sample(frame, models, horizon):
    predictors = set(term for terms in models.values() for term in terms)
    keep = (
        frame[[*sorted(predictors), "own60", "ewma", f"target_{horizon}"]]
        .notna()
        .all(axis=1)
    )
    data = frame.loc[keep].reset_index(drop=True).copy()
    data["segment"] = (
        data.native_row.diff().ne(1) | data.origin.ne(data.date.shift())
    ).cumsum()
    return data


def model_grid(asset):
    result = [("GARCH", "GARCH-t", ()), ("MS", "MS-C", ()), ("MG", "MG-C", ())]
    if asset == "XLE":
        for kind in ("MS", "MG"):
            result += [(kind, kind + "-VO", RISK)]
            for oil in ("Brent", "WTI"):
                result.append(
                    (kind, f"{kind}-VO{oil[0]}", (*RISK, f"{oil}_state_prior"))
                )
    return result


def distribution_models(asset, frame, train):
    rows, contrasts = [], []
    stored = {}
    paths = {}
    for kind, name, terms in model_grid(asset):
        layout = Layout(kind, terms, True)
        y, x, cuts, scale = arrays(train, terms)
        warm = [
            (tag, embed(old, a, layout))
            for tag, (a, old) in stored.items()
            if a.kind == kind and set(a.terms) < set(terms)
        ]
        result = fit_point(layout, y, x, cuts, reproducible(asset, name), warm, 5)
        best = result["best"]
        if not best:
            raise ValueError(f"No valid fit for {asset} {name}")
        theta = np.asarray(best["theta"])
        stored[name] = layout, theta
        path, _, reference, df = predict(layout, frame, theta, scale)
        dist = path.loc[path.split.eq("training")]
        checks = diag(dist, reference) if kind in {"MS", "MG"} else {}
        cov, eigen, condition = covariance(layout, y, x, cuts, theta, best["boundary"])
        weak = bool(
            checks
            and (
                min(checks["hard_low"], checks["hard_high"]) < 0.02 * len(train)
                or checks["hard_switches"] < 8
                or reference[1] / reference[0] < 1.1
            )
        )
        if weak:
            cov = None
        rows.append(
            dict(
                asset=asset,
                model=name,
                n_train=len(train),
                ll=best["ll"],
                aic=2 * len(theta) - 2 * best["ll"],
                bic=np.log(len(train)) * len(theta) - 2 * best["ll"],
                df=df,
                boundary=best["boundary"],
                gradient=best["projected_gradient"],
                covariance_usable=cov is not None,
                weak_states=weak,
                min_hessian_eigenvalue=eigen,
                condition=condition,
                valid_starts=sum(r["valid"] for r in result["attempts"]),
                **{k: v for k, v in checks.items() if k != "n"},
            )
        )
        for j, key in enumerate(terms, 1):
            if not key.endswith("_state_prior"):
                continue
            scene = np.tile(np.median(x, axis=0), (2, 1))
            scene[:, j] = np.quantile(x[:, j], [0.1, 0.9])
            ps = expit(scene @ theta[: 2 * layout.k].reshape(2, layout.k).T)
            for i, origin in enumerate(("entry", "persistence")):
                effect = 100 * np.diff(ps[:, i])[0]
                if cov is not None:
                    gradient = np.zeros(len(theta))
                    gradient[i * layout.k : (i + 1) * layout.k] = (
                        100
                        * np.diff((ps[:, i] * (1 - ps[:, i]))[:, None] * scene, axis=0)[
                            0
                        ]
                    )
                    radius = 1.96 * np.sqrt(max(0, gradient @ cov @ gradient))
                else:
                    radius = np.nan
                contrasts.append(
                    dict(
                        asset=asset,
                        model=name,
                        feature=key,
                        origin=origin,
                        p10=np.quantile(train[key], 0.1),
                        p90=np.quantile(train[key], 0.9),
                        change_pp=effect,
                        ci_low=np.maximum(-100, effect - radius),
                        ci_high=np.minimum(100, effect + radius),
                        weak_states=weak,
                        boundary=best["boundary"],
                    )
                )
        paths[name] = path
    return paths, rows, contrasts


def scored(data, horizon, forecast, fit_end, density=None):
    observed = data[f"target_{horizon}"].to_numpy()
    base = data[["date", "origin", "split", "segment", "native_row", "y"]].copy()
    base["target_end"] = data[f"end_{horizon}"]
    base["actual"] = observed
    base["second_moment"] = forecast
    path = add_losses(
        base.assign(
            observed_return_pct=np.sqrt(observed), predicted_second_moment_pct2=forecast
        )
    )
    path["nls"] = density.nls if density is not None else np.nan
    path["pit"] = density.pit if density is not None else np.nan
    path["state_prior"] = density.state_prior if density is not None else np.nan
    path["state_filtered"] = density.state_filtered if density is not None else np.nan
    path["parameter_fit_end"] = fit_end
    return path.drop(columns=["observed_return_pct", "predicted_second_moment_pct2"])


def paired(p, q, meta):
    keys = ["date", "origin", "target_end", "segment", "actual"]
    assert p[keys].equals(q[keys])
    diff = q.qlike - p.qlike
    year = p.date.dt.year
    periods = {
        "validation": p.split.eq("validation"),
        "later": p.split.eq("later"),
        "2008–09": year.between(2008, 2009),
        "2020": year.eq(2020),
        "2022": year.eq(2022),
        "later non-crisis": p.split.eq("later") & ~year.isin([2020, 2022]),
        "later excluding 2020": p.split.eq("later") & year.ne(2020),
    }
    for period, mask in periods.items():
        v = p.loc[mask]
        if v.empty:
            continue
        d = diff.loc[mask].to_numpy()
        segments = (
            (v.native_row.diff().ne(1) | v.segment.ne(v.segment.shift()))
            .cumsum()
            .to_numpy()
        )
        for length in (5, 10, 20, 60) if period in {"validation", "later"} else (20,):
            lo, hi = (
                loss_bootstrap(
                    d, segments, length, reproducible(*meta.values(), period, length)
                )
                if len(d) >= 40
                else (np.nan, np.nan)
            )
            yield dict(
                **meta,
                period=period,
                n=len(d),
                block=length,
                qlike_delta=d.mean(),
                lo=lo,
                hi=hi,
                first=v.date.min(),
                last=v.date.max(),
                nls_delta=(q.loc[mask, "nls"] - v.nls).mean(),
            )


def pair_names(asset, case, paths):
    if case == "spill":
        yield from [("X1", x) for x in ("tci", "received", "external")]
        return
    if case == "spread":
        yield "X3-W", "X3-W+spread"
        return
    yield "X0", "X1"
    for oil in ("B", "W"):
        if f"X2-{oil}" in paths:
            yield "X1", f"X2-{oil}"
            yield f"X2-{oil}", f"X3-{oil}"
            if "GARCH-t" in paths:
                yield "GARCH-t", f"X3-{oil}"
    if "X3-B" in paths:
        yield "X3-B", "X3-W"
    if asset == "XLE" and "MS-VO" in paths:
        for kind in ("MS", "MG"):
            yield kind + "-C", kind + "-VO"
            for oil in ("B", "W"):
                yield kind + "-VO", kind + "-VO" + oil


def asset_scores(asset, frame):
    results = []
    all_paths, details, effects, intervals, counts = [], [], [], [], []
    for case in cases_for(asset):
        models = models_for(asset, case)
        for horizon in (
            (1, 5, 20) if asset.startswith("XLE") and case == "oil" else (1,)
        ):
            cohort = sample(frame, models, horizon)
            train = cohort.loc[cohort.split.eq("training")]
            if len(train) < 150:
                raise ValueError(
                    f"Inadequate prespecified training sample: {asset} {case} {horizon}: {len(train)}"
                )
            fit_end = train[f"end_{horizon}"].max()
            paths = {
                label: scored(
                    cohort, horizon, regress(train, cohort, terms, horizon), fit_end
                )
                for label, terms in models.items()
            }
            if case == "oil":
                for label, series in (
                    (
                        "constant",
                        np.repeat(train[f"target_{horizon}"].mean(), len(cohort)),
                    ),
                    ("trailing20", cohort.own20),
                    ("EWMA", cohort.ewma),
                ):
                    paths[label] = scored(
                        cohort, horizon, np.maximum(series, 1e-8), fit_end
                    )
                if horizon == 1:
                    fitted, diagrows, new = distribution_models(asset, cohort, train)
                    for label, path in fitted.items():
                        paths[label] = scored(
                            cohort, horizon, path.second_moment, fit_end, path
                        )
                    details.extend(diagrows)
                    effects.extend(new)
            common = dict(asset=asset, case=case, horizon=horizon)
            for split, t in cohort.groupby("split"):
                counts.append(
                    dict(
                        **common,
                        split=split,
                        n=len(t),
                        first=t.date.min(),
                        last=t.date.max(),
                        first_origin=t.origin.min(),
                        last_target=t[f"end_{horizon}"].max(),
                        segments=t.segment.nunique(),
                    )
                )
            for label, path in paths.items():
                for split, p in path.groupby("split"):
                    no_density = p.pit.isna().all()
                    scores = summarize_scores(p.assign(pit=0.5) if no_density else p)
                    if no_density:
                        scores = {
                            k: v for k, v in scores.items() if not k.startswith("pit_")
                        }
                    results.append(dict(**common, model=label, split=split, **scores))
                all_paths.append(
                    path.assign(
                        **common,
                        model=label,
                        output_type=np.where(
                            path.split.eq("training"), "fitted", "sequential"
                        ),
                    )
                )
            for a, b in pair_names(asset, case, paths):
                intervals.extend(
                    paired(paths[a], paths[b], dict(**common, base=a, extended=b))
                )
            print(asset, case, horizon, len(cohort), len(paths), "models", flush=True)
    return results, all_paths, details, effects, intervals, counts


def tracking():
    rows = []
    for name, left, right in (
        ("XLE adjusted price vs XLE NAV", "XLE", "XLE NAV"),
        ("XOP NAV vs XLE NAV", "XOP NAV", "XLE NAV"),
        ("XLE NAV vs SPY NAV", "XLE NAV", "SPY NAV"),
    ):
        from features import price_features, source

        def nav(asset):
            identifiers = {"XOP NAV": "xop_nav_total", "SPY NAV": "spy_nav_total"}
            frame = (
                native(asset)
                if asset in ASSETS
                else price_features(source(identifiers[asset]).value)
            )
            return frame[["previous_date", "return_pct"]]

        x, y = nav(left), nav(right)
        pair = x.join(y, how="inner", lsuffix="_left", rsuffix="_right").dropna()
        pair = pair.loc[pair.previous_date_left.eq(pair.previous_date_right)]
        active = np.expm1(pair.return_pct_left / 100) - np.expm1(
            pair.return_pct_right / 100
        )
        partitions = {
            "all": active,
            "validation": active.loc["2016":"2019"],
            "later": active.loc["2020":],
        }
        for split, group in partitions.items():
            rows.append(
                dict(
                    comparison=name,
                    split=split,
                    n=len(group),
                    first=group.index.min(),
                    last=group.index.max(),
                    daily_mean_active_pct=100 * group.mean(),
                    annualized_tracking_error_pct=100
                    * np.sqrt(252)
                    * group.std(ddof=1),
                    benchmark_interpretation="same instrument"
                    if left == "XLE"
                    else "relative performance, separate benchmarks",
                )
            )
    return pd.DataFrame(rows)


def allocation(paths):
    block = paths.loc[
        paths.asset.eq("XLE") & paths.case.eq("oil") & paths.horizon.eq(1)
    ]
    forecasts = block.pivot(index="date", columns="model", values="second_moment")
    y = block.loc[block.model.eq("GARCH-t")].set_index("date").y
    split = block.loc[block.model.eq("GARCH-t")].set_index("date").split
    # One-observation delay plus a native-origin check. A previous retained
    # forecast is available before the next return's execution close.
    by_day = block.loc[block.model.eq("GARCH-t")].set_index("date")
    contiguous = by_day.origin.eq(by_day.index.to_series().shift())
    weights = pd.DataFrame(index=y.index)
    weights["Buy and hold"] = 1.0
    weights["50% XLE"] = 0.5
    target = 0.10
    for model, label in (
        ("GARCH-t", "Own GARCH"),
        ("X2-B", "Oil volatility"),
        ("X3-B", "Oil regime"),
    ):
        weights[label] = (
            (target / (np.sqrt(252 * forecasts[model].shift()) / 100))
            .clip(0, 1)
            .where(contiguous)
        )
    rows = []
    valid = weights.notna().all(axis=1)
    for period in ("validation", "later"):
        select = valid & split.eq(period)
        current = weights.loc[select]
        gross = np.expm1(y.loc[select] / 100)
        for rule in weights:
            exposure = current[rule]
            prior = exposure.shift()
            drift = (prior * (1 + gross.shift()) / (1 + prior * gross.shift())).fillna(
                0
            )
            changes = (exposure - drift).abs()
            for cost in (0, 5, 10, 25):
                returns = (1 - changes * cost / 10000) * (1 + exposure * gross) - 1
                wealth = (1 + returns).cumprod()
                peak = wealth.cummax().clip(lower=1)
                rows.append(
                    dict(
                        period=period,
                        rule=rule,
                        n=len(returns),
                        cost_bps=cost,
                        matched_available=int(split.eq(period).sum()),
                        annualized_return_pct=100
                        * (wealth.iloc[-1] ** (252 / len(returns)) - 1),
                        annualized_volatility_pct=100
                        * np.sqrt(252)
                        * returns.std(ddof=1),
                        max_drawdown_pct=100 * (wealth / peak - 1).min(),
                        tracking_error_pct=100
                        * np.sqrt(252)
                        * (returns - gross).std(ddof=1),
                        annualized_turnover_pct=100 * 252 * changes.mean(),
                        mean_exposure=exposure.mean(),
                    )
                )
    return pd.DataFrame(rows)


def main():
    oil = pd.read_csv(
        LOCAL / "chronological_oil_features.csv",
        parse_dates=["date", "origin", "available", "parameter_fit_end"],
    )
    spill = connectedness()
    jobs = []
    for asset in ASSETS:
        view = views(asset, oil, spill)
        if asset == "WTI futures":
            # Signed spread encoded on the positive log1p domain, with zero at original spread zero.
            view["spread_signed"] = np.exp(np.arcsinh(view.spread / 2))
        jobs.append(asset_scores(asset, view))
    for name, tables in zip(
        (
            "application_scores",
            "application_paths",
            "application_fits",
            "application_transition_effects",
            "application_paired",
            "application_coverage",
        ),
        zip(*jobs),
    ):
        joined = [row for table in tables for row in table]
        save(
            pd.concat(joined, ignore_index=True)
            if name == "application_paths"
            else pd.DataFrame(joined),
            name,
            name == "application_paths",
        )
    path = pd.read_csv(
        LOCAL / "application_paths.csv",
        parse_dates=["date", "origin", "parameter_fit_end"],
    )
    save(tracking(), "tracking_error")
    save(allocation(path), "illustrative_allocation")


if __name__ == "__main__":
    main()
