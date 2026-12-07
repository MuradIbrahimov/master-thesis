"""Limited Student-t transition extension with archived inventory comparisons."""

import numpy as np
import pandas as pd

from inputs23 import ROOT, save
from design22 import Layout, arrays, fit_point, seed, segment
from fit_models import embed
from forecasts23 import extension, pairs, period_masks
from summarize import covariance, diag, effects, predict, summarize_scores
from design import FIELDS

OILS = ("Brent", "WTI")
BASE = ("vix", "ovx")


def specs(asset, name, extra):
    frame = extension(asset, use_news=extra == "conflict")
    cols = (*BASE, extra)
    frame = frame.dropna(subset=list(cols)).reset_index(drop=True).copy()
    frame["segment"] = segment(frame)
    train = frame.loc[frame.date.dt.year.le(2015)]
    assert train.split.eq("training").all()
    support = dict(
        asset=asset,
        case=name,
        training=len(train),
        first=train.date.min(),
        last=train.date.max(),
        years=int(train.date.dt.year.nunique()),
    )
    if len(train) < 300 or support["years"] < 2:
        return (
            support | {"status": "inadequate prespecified training coverage"},
            [],
            [],
            [],
            [],
        )
    diagnostics, transitions = [], []
    models = {}
    base = None
    for terms in (BASE, cols):
        model = "VIX + OVX" if terms == BASE else f"VIX + OVX + {extra}"
        layout = Layout("MS", terms, True)
        y, x, cuts, scale = arrays(train, terms)
        warm = [("nested base", embed(base[1], base[0], layout))] if base else []
        fit = fit_point(
            layout, y, x, cuts, seed("stage23-transition", asset, model), warm, grid=5
        )
        best = fit["best"]
        assert best is not None, (asset, model)
        theta = np.asarray(best["theta"])
        if base is None:
            base = layout, theta
        path, ll, ref, nu = predict(layout, frame, theta, scale)
        tr = path.loc[path.split.eq("training")]
        vc, eigen, condition = covariance(layout, y, x, cuts, theta, best["boundary"])
        stats = diag(tr, ref)
        if min(stats["hard_high"], stats["hard_low"]) < 20:
            vc = None
        diagnostics.append(
            dict(
                **support,
                model=model,
                train_ll=best["ll"],
                parameters=len(theta),
                aic=2 * len(theta) - 2 * best["ll"],
                nu=nu,
                boundary=best["boundary"],
                projected_gradient=best["projected_gradient"],
                hessian_min_eigenvalue=eigen,
                hessian_condition=condition,
                covariance_usable=vc is not None,
                fit_end=train.date.max(),
                valid_starts=sum(r["valid"] for r in fit["attempts"]),
                **stats,
            )
        )
        meta = dict(
            market=asset, sample=name, kind="MS", family="T", tag=extra, model=model
        )
        transitions.extend(effects(layout, train, x, theta, vc, meta, {}))
        models[model] = path
    names = list(models)
    scores = [
        dict(
            asset=asset,
            case=name,
            model=model,
            period=period,
            **summarize_scores(path.loc[mask]),
        )
        for model, path in models.items()
        for period, mask in period_masks(path).items()
        if mask.any()
    ]
    frame["actual"] = frame.y**2
    contrasts = list(
        pairs(
            frame,
            {k: v.second_moment.to_numpy() for k, v in models.items()},
            dict(asset=asset, horizon=1, case=name, model="Student-t MS"),
            *names,
            period_masks(frame),
        )
    )
    for row in contrasts:
        row["metric"] = "QLIKE"
    return (
        support | {"status": "estimated"},
        diagnostics,
        transitions,
        scores,
        contrasts,
    )


def archived_inventory():
    filters = "sample in ['first_print_ovx', 'first_print'] and family == 'T'"
    base = ROOT / "results/stage19"
    fits = pd.read_csv(base / "training_model_comparison.csv").query(filters)
    fits = fits.query(
        "tag in ['VO', 'VOF', 'V', 'VF'] and (sample == 'first_print_ovx' or kind == 'MG')"
    )
    table = pd.read_csv(base / "transition_contrasts.csv").query(filters)
    table = table.merge(
        fits[["market", "sample", "model"]], on=["market", "sample", "model"]
    )
    scores = pd.read_csv(base / "forecast_comparison.csv").merge(
        fits[["market", "sample", "model"]], on=["market", "sample", "model"]
    )
    pairs = pd.read_csv(base / "paired_loss_intervals.csv").query(
        "sample in ['first_print', 'first_print_ovx'] and block == 20 and metric == 'qlike'"
    )
    pairs = pairs.loc[
        (pairs.restricted.eq("MS-VO-T") & pairs.extended.eq("MS-VOF-T"))
        | (pairs.restricted.eq("MG-V-T") & pairs.extended.eq("MG-VF-T"))
    ]
    assert len(pairs) == 8
    assert len(fits) and len(table) and len(scores)
    return len(pairs)


def main():
    FIELDS["release_pulse"] = ("EIA WPSR", "release pulse", "D", 6, "0 or 1")
    FIELDS["conflict"] = (
        "GDELT",
        "complete-day conflict rate",
        "D",
        2,
        "events per 1000",
    )
    support, fit_rows, contrasts, scores, paired = [], [], [], [], []
    for oil in OILS:
        for name, term in (
            ("EIA occurrence", "release_pulse"),
            ("GDELT conflict", "conflict"),
        ):
            data = specs(oil, name, term)
            support.append(data[0])
            if data[1]:
                for rows, value in zip((fit_rows, contrasts, scores, paired), data[1:]):
                    rows.extend(value)
            print(oil, name, data[0], flush=True)
    for name, data in (
        ("transition_support", support),
        ("transition_fits", fit_rows),
        ("transition_contrasts", contrasts),
        ("transition_forecasts", scores),
        ("transition_paired", paired),
    ):
        save(pd.DataFrame(data), name)
    archived_inventory()


if __name__ == "__main__":
    main()
