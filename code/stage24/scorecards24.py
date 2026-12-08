"""Consolidate matched forecast rankings and diagnose the Brent news-fit extrapolation."""

import sys

import numpy as np
import pandas as pd

from baseline24 import OUT, ROOT

sys.path.insert(0, str(ROOT / "code/stage23"))
from forecasts23 import case_sample
from design22 import FLOOR, seed
from experiment import data_path
from learn import design, run
from score22 import metrics, segment_ids
from summarize import loss_bootstrap

STAGE22 = ROOT / "results/stage22"
CONVENTIONAL = ("Historical", "EWMA", "HAR", "GARCH-G", "GARCH-T")
NONLINEAR = ("XGBoost", "XGBoost-log", "RNN", "LSTM")
SWITCHING = ("MS-T", "MS-GARCH-T", "MS-GARCH-VO-T")
COMPLEXITY = ("Ridge", *NONLINEAR)


def save(frame, name):
    frame.to_csv(
        OUT / f"{name}.csv",
        index=False,
        lineterminator="\n",
        float_format="%.12g",
        date_format="%Y-%m-%d",
    )


def loss(frame, selection, comparison, block, label):
    key = ["date", "origin", "target_end", "actual", "native_row", "segment"]
    left, right = [
        frame.loc[frame.model.eq(r.model) & frame.group.eq(r.group)].sort_values("date")
        for r in (comparison, selection)
    ]
    pd.testing.assert_frame_equal(
        left[key].reset_index(drop=True), right[key].reset_index(drop=True)
    )
    a, b = [v.prediction.to_numpy() for v in (left, right)]
    y = left.actual.to_numpy()
    d = np.log(b / a) + y * (1 / b - 1 / a)
    random = seed("stage24", *label, block)
    ci = loss_bootstrap(d, segment_ids(left), block, random, 4000)
    return dict(
        delta=d.mean(), lo=ci[0], hi=ci[1], block=block, draws=4000, seed=random
    )


def scorecards():
    values = pd.read_csv(STAGE22 / "forecast_comparison.csv")
    fits = pd.read_csv(STAGE22 / "econometric_fits.csv")
    models = pd.read_csv(STAGE22 / "model_diagnostics.csv")
    qualities = []
    profiles = values.query("profile == 'extended' and asset in ['Brent','WTI','XLE']")
    for (asset, horizon), all_periods in profiles.groupby(["asset", "horizon"]):
        source = data_path(asset, "extended", horizon) / "paths.csv"
        archived = pd.read_csv(
            source,
            low_memory=False,
            parse_dates=["date", "origin", "target_end", "fit_cutoff"],
        )
        archived = archived.loc[archived.initialization.eq("primary")]
        assert archived.fit_cutoff.max() <= pd.Timestamp("2015-12-31")
        ranking = {}
        for period in ("validation", "later"):
            pool = all_periods.loc[all_periods.split.eq(period)].sort_values("qlike")
            # All categories are read off the same held-out observations.
            assert pool.n.nunique() == 1
            by_family = dict(
                overall=pool.iloc[0],
                conventional=pool.loc[pool.model.isin(CONVENTIONAL)].iloc[0],
                learning=pool.loc[pool.model.isin(COMPLEXITY)].iloc[0],
                nonlinear=pool.loc[pool.model.isin(NONLINEAR)].iloc[0],
                switching=pool.loc[pool.model.isin(SWITCHING)].iloc[0],
            )
            if period == "validation":
                ranking.update(by_family)
            by_family["validation-selected overall"] = ranking["overall"]
            cut = archived.loc[archived.split.eq(period)]
            benchmark = ranking["conventional"]
            for category, selection in by_family.items():
                model, group = selection[["model", "group"]]
                sub = cut.loc[cut.model.eq(model) & cut.group.eq(group)]
                published = pool.loc[pool.model.eq(model) & pool.group.eq(group)].iloc[
                    0
                ]
                metrics_check = metrics(sub)
                fields = ["n", "qlike", "mse", "rmse", "mae"]
                np.testing.assert_allclose(
                    [metrics_check[k] for k in fields],
                    published[fields].to_numpy(float),
                    rtol=2e-9,
                )
                d = loss(
                    cut,
                    selection,
                    benchmark,
                    60 if horizon == 20 else 20,
                    (asset, horizon, period, category),
                )
                fitted = fits.loc[
                    fits.asset.eq(asset)
                    & fits.profile.eq("extended")
                    & fits.horizon.eq(horizon)
                    & fits.model.eq(model)
                ]
                ml = models.loc[
                    models.asset.eq(asset)
                    & models.profile.eq("extended")
                    & models.horizon.eq(horizon)
                    & models.model.eq(model)
                    & models.group.eq(group)
                ]
                complexity = (
                    float(fitted.parameters.iloc[0])
                    if len(fitted)
                    else float(ml.model_size.median())
                    if len(ml)
                    else np.nan
                )
                if model in ("HAR", "HAR-X3-W", "HAR-X3-B", "Historical", "EWMA"):
                    complexity = {
                        "HAR": 4,
                        "HAR-X3-W": 8,
                        "HAR-X3-B": 8,
                        "Historical": 0,
                        "EWMA": 0,
                    }[model]
                diagnostic = (
                    fitted.fit_boundary.fillna("").iloc[0] if len(fitted) else ""
                )
                row = published.drop(
                    labels=["asset", "profile", "horizon", "model", "group", "split"]
                ).to_dict()
                qualities.append(
                    dict(
                        asset=asset,
                        horizon=horizon,
                        period=period,
                        category=category,
                        model=model,
                        group=group,
                        first=sub.date.min(),
                        last=sub.date.max(),
                        fit_cutoff=sub.fit_cutoff.max(),
                        benchmark=benchmark.model,
                        benchmark_group=benchmark.group,
                        model_size=complexity,
                        boundary=diagnostic,
                        **row,
                        **d,
                    )
                )
    frame = pd.DataFrame(qualities)
    assert len(frame) == 108
    save(frame, "matched_rankings")
    return frame


def explain_brent():
    asset, h, case = "Brent", 5, "news"
    frame, _, groups = case_sample(asset, h, case)
    train = (
        frame.split.eq("training") & frame.target_end.lt(pd.Timestamp("2016-01-01"))
    ).to_numpy()
    stored = pd.read_csv(
        ROOT / "data/stage23/forecast_paths.csv",
        low_memory=False,
        parse_dates=["date", "origin", "target_end"],
    )
    stored = stored.query(
        "asset == 'Brent' and horizon == 5 and case == 'news' and model == 'Ridge'"
    )
    cohort, contributions = [], []
    for group in (
        "F1",
        "F5",
        "F5 plus GPR variants",
        "F5 plus GPR variants and conflict",
    ):
        terms = groups[group]
        positive, beta, meta, _ = run(
            "Ridge", {}, frame, terms, train, np.ones(len(frame), dtype=bool), h
        )
        previous = stored.loc[stored.group.eq(group)].reset_index(drop=True)
        for key in ("date", "origin", "target_end", "split"):
            np.testing.assert_array_equal(frame[key], previous[key])
        np.testing.assert_allclose(frame.actual, previous.actual, rtol=2e-10)
        np.testing.assert_allclose(positive, previous.prediction, rtol=5e-9, atol=1e-10)
        x, _, _ = design(frame, terms, train)
        additive = x * beta[1:]
        eta = beta[0] + additive.sum(axis=1)
        np.testing.assert_allclose(
            positive, np.maximum(FLOOR, np.exp(eta) * meta["scale"]), rtol=2e-10
        )
        actual = frame.actual.to_numpy()
        later = frame.split.eq("later").to_numpy()
        april = frame.date.between("2020-04-01", "2020-04-30").to_numpy()
        scores = np.log(positive) + actual / positive
        i = np.where(later)[0][scores[later].argmax()]
        cohort.append(
            dict(
                group=group,
                n_train=int(train.sum()),
                train_first=frame.loc[train, "date"].min(),
                train_last=frame.loc[train, "target_end"].max(),
                n_later=int(later.sum()),
                min_prediction=positive[later].min(),
                max_prediction=positive[later].max(),
                eta_min=eta[later].min(),
                eta_max=eta[later].max(),
                qlike=scores[later].mean(),
                april_share=scores[april].sum() / scores[later].sum(),
                worst_date=frame.date.iat[i],
                worst_actual=actual[i],
                worst_prediction=positive[i],
                worst_qlike=scores[i],
                at_floor=int((positive == FLOOR).sum()),
                nonfinite=int((~np.isfinite(positive)).sum()),
                intercept=beta[0],
                target_scale=meta["scale"],
                max_replay_error=np.abs(positive - previous.prediction).max(),
            )
        )
        for j, term in enumerate(terms):
            contributions.append(
                dict(
                    group=group,
                    feature=term,
                    coefficient=beta[j + 1],
                    worst_date=frame.date.iat[i],
                    standardized_at_worst=x[i, j],
                    min_training_z=x[train, j].min(),
                    max_training_z=x[train, j].max(),
                    log_scale_contribution=additive[i, j],
                    worst_log_forecast=eta[i],
                )
            )
    save(pd.DataFrame(cohort), "brent_ridge_extrapolation")
    save(pd.DataFrame(contributions), "brent_ridge_terms")
    return cohort


if __name__ == "__main__":
    scorecards()
    explain_brent()
