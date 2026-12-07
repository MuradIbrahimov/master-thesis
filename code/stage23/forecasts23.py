"""Matched Stage 22 forecasts with eligible releases or independently replayed news."""

import ast
import json
from functools import lru_cache

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from inputs23 import OUT, ROOT, save
from design22 import Layout, align, context, news, panel, seed, specs
from benchmarks import exact_horizon
from fit_models import haas
from events23 import ASSETS, EIA, events
from experiment import data_path
from learn import CONFIGS, run
from score22 import metrics, p_centered
from summarize import loss_bootstrap, predict

ALT = ("gpr_ai", "gpr_oil", "gpr_keyword_matched")
RISK = ("vix", "ovx", "gpr", *ALT)
NEWS_CASES = ("news", "threat", "news-connectedness")
NAMES = ("Ridge", "XGBoost")
DRAWS = 4000


@lru_cache(maxsize=1)
def news_source():
    assert (OUT / "gdelt_replay.csv").is_file(), "Run the offline GDELT replay first"
    d = pd.read_csv(
        ROOT / "data/stage11b1/corrected_news_features.csv", parse_dates=["news_day"]
    )
    utc = pd.to_datetime(d.news_available_assumed_utc, utc=True)
    d["news_available"] = utc.dt.tz_convert("America/New_York").dt.tz_localize(
        None
    ).dt.normalize() + pd.Timedelta(days=1)
    np.testing.assert_array_equal(d.news_available, d.news_day + pd.Timedelta(days=2))
    d["conflict"] = d.conflict_rate_1d
    d["threat"] = d.threat_rate_7d
    d.loc[~d.complete_eight_window_day, ["conflict", "threat"]] = np.nan
    return d


def release_features(origins, releases):
    dated = releases.rename(columns={"source_available": "release_available"})
    z = align(
        origins,
        "release_available",
        dated,
        ["event_date", "inventory"],
        6,
        strict=False,
    )
    # A pulse records the first native origin reached by a release already known.
    indices = origins.searchsorted(dated.release_available)
    pulse = origins.index.isin(indices[indices < len(origins)])
    z["release_pulse"] = np.where(
        z.release_available.notna(), pulse.astype(float), np.nan
    )
    z["inventory_abs"] = z.inventory.abs()
    return z.drop(columns="start").rename(columns={"inventory": "release_change"})


def news_features(origins, dated):
    # The latest row can itself be incomplete. Never bypass it to carry an older rate.
    z = align(origins, "news_available", dated, ["news_day", "conflict", "threat"], 2)
    return z.drop(columns="start")


@lru_cache(maxsize=None)
def extension(asset, use_news=True):
    frame = panel(asset).copy()
    releases = events().loc[lambda t: t.event.eq(EIA)]
    frame = frame.join(release_features(frame.origin, releases))
    assert (
        frame.loc[frame.release_available.notna(), "release_available"]
        .le(frame.loc[frame.release_available.notna(), "origin"])
        .all()
    )
    if use_news:
        frame = frame.join(news_features(frame.origin, news_source()))
        observed = frame.news_available.notna()
        assert (
            frame.loc[observed, "news_available"]
            .lt(frame.loc[observed, "origin"])
            .all()
        )
        for key in ALT:
            values = news(frame.origin, key)
            frame[key] = values.value
            frame[key + "_available"] = values.available
            keep = values.value.notna()
            assert values.loc[keep, "available"].le(frame.loc[keep, "origin"]).all()
    return frame


def feature_groups(asset, case):
    s = specs(asset)
    groups = {name: s[name] for name in ("F0", "F1", "F5")}
    if case == "release":
        groups["F5 plus release pulse"] = (*s["F5"], "release_pulse")
    elif case == "inventory":
        groups["F5 plus first print"] = (*s["F5"], "release_change", "inventory_abs")
    else:
        restricted = (*s["F5"], *ALT)
        if case == "news-connectedness":
            restricted += ("tci", "received", "cross_vol")
        groups["F5 plus GPR variants"] = restricted
        label = "threat" if case == "threat" else "conflict"
        groups[f"F5 plus GPR variants and {label}"] = (*restricted, label)
    return groups


@lru_cache(maxsize=None)
def benchmark(asset, h):
    job = data_path(asset, "extended", h)
    paths = pd.read_csv(
        job / "paths.csv",
        parse_dates=["date", "origin", "target_end", "fit_cutoff"],
        usecols=[
            "date",
            "origin",
            "target_end",
            "fit_cutoff",
            "actual",
            "model",
            "prediction",
            "initialization",
        ],
    )
    fits = pd.read_csv(job / "econometric.csv").set_index("model")
    full = context(panel(asset), asset, "extended")
    output = []
    for model, kind, terms in (
        ("GARCH-T", "GARCH", ()),
        ("MS-GARCH-VO-T", "MG", ("vix", "ovx")),
    ):
        archived = paths.query("model == @model and initialization == 'primary'")
        model_fit = fits.loc[model]
        layout = Layout(kind, terms, True)
        theta = np.array(json.loads(model_fit.coefficients))
        scaler = ast.literal_eval(model_fit.scaling)
        forecast, *_ = predict(layout, full, theta, scaler)
        mu, _, omega, alpha, beta = haas.unpack(layout.expanded(theta), layout.k)
        value = exact_horizon(
            mu,
            omega,
            alpha,
            beta,
            forecast.state_prior.to_numpy(),
            forecast[["variance_low", "variance_high"]].to_numpy(),
            forecast[["low_to_high", "high_to_high"]].to_numpy(),
            h,
        )
        result = (
            full[["date", "origin", f"end_{h}", f"target_{h}"]]
            .rename(columns={f"end_{h}": "target_end", f"target_{h}": "actual"})
            .assign(model=model, prediction=value, fit_cutoff=archived.fit_cutoff.max())
        )
        np.testing.assert_allclose(
            archived.prediction,
            result.set_index("date").loc[archived.date, "prediction"],
            rtol=2e-8,
            atol=1e-8,
        )
        output.append(result)
    return pd.concat(output, ignore_index=True)


def case_sample(asset, h, case):
    frame = extension(asset, case in NEWS_CASES)
    groups = feature_groups(asset, case)
    fields = sorted({term for columns in groups.values() for term in columns})
    matched = frame.dropna(subset=[*fields, f"target_{h}", f"end_{h}"])
    if case == "inventory":
        matched = matched.loc[matched.release_pulse.eq(1)]
    reference = benchmark(asset, h)
    joined = matched.merge(
        reference.query("model == 'GARCH-T'")[
            ["date", "origin", "target_end", "actual", "fit_cutoff"]
        ],
        on=["date", "origin"],
        validate="one_to_one",
    )
    assert joined.target_end.eq(joined[f"end_{h}"]).all()
    np.testing.assert_allclose(joined.actual, joined[f"target_{h}"], rtol=1e-10)
    return joined, reference, groups


def period_masks(frame):
    year = frame.date.dt.year
    return {
        "training": frame.split.eq("training"),
        "validation": frame.split.eq("validation"),
        "later": frame.split.eq("later"),
        "2020": year.eq(2020),
        "2022": year.eq(2022),
        "later excluding 2020": frame.split.eq("later") & year.ne(2020),
    }


def pairs(frame, preds, meta, left, right, masks):
    case = meta["case"]
    for period, mask in masks.items():
        if period == "training" or mask.sum() < 12:
            continue
        p = frame.loc[mask]
        a, b = preds[left][mask], preds[right][mask]
        y = p.actual.to_numpy()
        d = np.log(b / a) + y * (1 / b - 1 / a)
        if case == "inventory":
            seg = p.date.diff().dt.days.gt(35).cumsum().to_numpy()
            block = 5
        else:
            seg = p.native_row.diff().gt(8).cumsum().to_numpy()
            block = 20
        random = seed("stage23", *meta.values(), left, right, period, block)
        interval = loss_bootstrap(d, seg, block, random, DRAWS)
        yield dict(
            **meta,
            base=left,
            extended=right,
            period=period,
            n=len(p),
            delta=d.mean(),
            lo=interval[0],
            hi=interval[1],
            block=block,
            draws=DRAWS,
            seed=random,
            p=p_centered(d, seg, block, random, DRAWS),
        )


def one(asset, h, case, perturb=False):
    frame, reference, groups = case_sample(asset, h, case)
    train = (
        frame.split.eq("training") & frame.target_end.lt(pd.Timestamp("2016-01-01"))
    ).to_numpy()
    evaluate = np.ones(len(frame), dtype=bool)
    masks = period_masks(frame)
    if train.sum() < 40 or masks["validation"].sum() < 20:
        raise ValueError(
            f"Insufficient training or validation coverage for {asset} H{h} {case}"
        )
    src = data_path(asset, "extended", h) / "run.json"
    setting = json.loads(src.read_bytes())["selected"]["XGBoost"]
    config = CONFIGS["XGBoost"][setting["candidate"]]
    models = {}
    diagnostics, scored, contrasts = [], [], []
    meta = dict(asset=asset, horizon=h, case=case)
    for model, rows in reference.groupby("model"):
        included = rows.set_index("date").loc[frame.date]
        assert included.origin.to_list() == frame.origin.to_list()
        assert included.target_end.to_list() == frame.target_end.to_list()
        assert included.fit_cutoff.max() < pd.Timestamp("2016-01-01")
        models[(model, "benchmark")] = included.prediction.to_numpy()
    floor = pd.Timestamp("2022-01-01")
    early = frame.target_end.lt(floor).to_numpy()
    for model in NAMES:
        for name, terms in groups.items():
            value, _, diag, _ = run(
                model,
                config if model == "XGBoost" else {},
                frame,
                terms,
                train,
                evaluate,
                h,
            )
            if perturb and name == list(groups)[-1]:
                changed = frame.copy()
                changed.loc[changed.origin.ge(floor), list(terms)] += 500
                changed.loc[~early, f"target_{h}"] *= 100
                altered, *_ = run(
                    model,
                    config if model == "XGBoost" else {},
                    changed,
                    terms,
                    train,
                    evaluate,
                    h,
                )
                np.testing.assert_array_equal(value[early], altered[early])
            diagnostics.append(
                dict(
                    **meta,
                    model=model,
                    group=name,
                    n_train=int(train.sum()),
                    fit_cutoff=frame.loc[train, "target_end"].max(),
                    candidate=setting["candidate"] if model == "XGBoost" else np.nan,
                    steps=diag["steps"],
                    parameters=diag["size"],
                    columns=" | ".join(terms),
                )
            )
            models[model, name] = value
    for (model, group), pred in models.items():
        for period, mask in masks.items():
            if mask.any():
                observation = frame.loc[mask, ["actual"]].assign(
                    prediction=pred[mask], nls=np.nan
                )
                scored.append(
                    dict(
                        **meta,
                        model=model,
                        group=group,
                        period=period,
                        first=frame.loc[mask, "date"].min(),
                        last=frame.loc[mask, "date"].max(),
                        **metrics(observation),
                    )
                )
    for model in NAMES:
        predictions = {
            group: value for (k, group), value in models.items() if k == model
        }
        predictions["GARCH-T"] = models["GARCH-T", "benchmark"]
        labels = list(groups)
        plan = list(zip(labels[:-1], labels[1:]))
        plan.append(("GARCH-T", labels[-1]))
        for left, right in plan:
            contrasts.extend(
                pairs(frame, predictions, dict(**meta, model=model), left, right, masks)
            )
    keys = ["date", "origin", "target_end", "native_row", "split", "actual"]
    paths = pd.concat(
        [
            frame[keys].assign(**meta, model=k, group=g, prediction=v)
            for (k, g), v in models.items()
        ],
        ignore_index=True,
    )
    if case in NEWS_CASES:
        news_rows = []
        label = "threat" if case == "threat" else "conflict"
        for period, mask in masks.items():
            sub = frame.loc[mask]
            for quantile, rows in sub.groupby(
                sub[label].ge(frame.loc[train, label].median())
            ):
                news_rows.append(
                    dict(
                        **meta,
                        period=period,
                        above_training_median=quantile,
                        n=len(rows),
                        feature=label,
                        mean_rate=rows[label].mean(),
                        mean_target=rows.actual.mean(),
                    )
                )
        return diagnostics, scored, contrasts, paths, news_rows
    return diagnostics, scored, contrasts, paths, []


def primary():
    event = pd.read_csv(OUT / "event_regressions.csv")
    f = pd.read_csv(OUT / "paired_forecasts.csv")
    oils = ["Brent", "WTI"]
    a = event.query(
        "case == 'inventory adjusted' and horizon == 5 and term == 'inventory'"
    )
    a = a.loc[a.asset.isin(oils)].assign(test="signed first print regression")
    b = f.query("horizon == 5 and model == 'Ridge' and period == 'validation'")
    b = b.loc[b.asset.isin(oils)]
    b = (
        b.loc[
            (b.case.eq("inventory") & b.extended.eq("F5 plus first print"))
            | (b.case.eq("news") & b.extended.eq("F5 plus GPR variants and conflict"))
        ]
        .loc[lambda t: t.base.ne("GARCH-T")]
        .copy()
    )
    rows = pd.concat(
        [
            a.rename(columns={"coefficient": "estimate"})[
                ["asset", "test", "n", "estimate", "lo", "hi", "p"]
            ],
            b.rename(columns={"delta": "estimate", "case": "test"})[
                ["asset", "test", "n", "estimate", "lo", "hi", "p"]
            ],
        ],
        ignore_index=True,
    )
    assert len(rows) == 6 and rows.p.notna().all()
    rows["holm_p"] = multipletests(rows.p, method="holm")[1]
    save(rows, "principal_tests")


def main():
    cases = ("release", "inventory", "news", "threat", "news-connectedness")
    logs, scores, paired, deliveries, news_rows = [], [], [], [], []
    for case in cases:
        for asset in ASSETS:
            for h in (5,) if case in ("threat", "news-connectedness") else (1, 5):
                data = one(asset, h, case, perturb=asset == "Brent" and h == 5)
                for target, rows in zip(
                    (logs, scores, paired, deliveries, news_rows), data
                ):
                    target.extend(rows if isinstance(rows, list) else [rows])
                print(f"{asset} H{h} {case} verified", flush=True)
    for values, name in (
        (scores, "forecast_scores"),
        (paired, "paired_forecasts"),
        (logs, "forecast_fits"),
    ):
        save(pd.DataFrame(values), name)
    save(pd.concat(deliveries, ignore_index=True), "forecast_paths", local=True)
    if news_rows:
        save(pd.DataFrame(news_rows), "news_volatility")
        primary()


if __name__ == "__main__":
    main()
