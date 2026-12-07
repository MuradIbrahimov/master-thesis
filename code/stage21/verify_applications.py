"""Replay the application timing, targets, forecast scores and risk calculations."""

import json

import numpy as np
import pandas as pd

from applications import models_for, reproducible, regress, sample
from features import ASSETS, connectedness, fold_oil, native, views
from integrity import LOCAL, OUT, ROOT, baseline, save, sha256


def main():
    checks = []
    approved = json.loads((LOCAL / "application_inputs.json").read_bytes())
    for path, digest in approved.items():
        assert sha256(ROOT / path) == digest, path
    before, _ = baseline()
    checks.append(
        (
            "Approved sources and prior-stage SHA-256 preservation",
            f"{len(approved)} application dependencies; {before:,} prior files",
        )
    )
    oil = pd.read_csv(
        LOCAL / "chronological_oil_features.csv",
        parse_dates=["date", "origin", "parameter_fit_end", "available"],
    )
    assert oil.origin.lt(oil.date).all() and oil.parameter_fit_end.le(oil.origin).all()
    chrono = oil.source_model.str.contains("expanding")
    assert (
        oil.loc[chrono, "parameter_fit_end"]
        .dt.year.lt(oil.loc[chrono, "date"].dt.year)
        .all()
    )
    assert oil.loc[~chrono, "date"].dt.year.ge(2016).all()
    replay = fold_oil("Brent", 2013).merge(
        oil.loc[oil.market.eq("Brent")], on=["date", "origin"], validate="one_to_one"
    )
    np.testing.assert_allclose(replay.state_prior_x, replay.state_prior_y, atol=1e-10)
    np.testing.assert_allclose(
        replay.second_moment_x, replay.second_moment_y, atol=1e-8
    )
    checks.append(
        (
            "Held-out annual oil features and final frozen evaluation paths",
            f"{int(chrono.sum()):,} expanding rows; {int((~chrono).sum()):,} sequential Stage 20 rows; 2013 fold replayed",
        )
    )
    paths = pd.read_csv(
        LOCAL / "application_paths.csv",
        low_memory=False,
        parse_dates=["date", "origin", "target_end", "parameter_fit_end"],
    )
    forecasts = pd.read_csv(OUT / "application_scores.csv", low_memory=False).set_index(
        ["asset", "case", "horizon", "model", "split"]
    )
    assert not paths.duplicated(["asset", "case", "horizon", "model", "date"]).any()
    assert paths.date.gt(paths.origin).all() and paths.target_end.ge(paths.date).all()
    assert (
        paths.loc[paths.output_type.eq("sequential"), "parameter_fit_end"]
        .le(paths.loc[paths.output_type.eq("sequential"), "origin"])
        .all()
    )
    assert paths.loc[paths.horizon.eq(1), "target_end"].equals(
        paths.loc[paths.horizon.eq(1), "date"]
    )
    values = paths.actual.to_numpy()
    predicted = paths.second_moment.to_numpy()
    np.testing.assert_allclose(
        paths.qlike, np.log(predicted) + values / predicted, atol=1e-7, rtol=1e-10
    )
    np.testing.assert_allclose(
        paths.squared_error, (values - predicted) ** 2, atol=1e-7, rtol=1e-10
    )
    np.testing.assert_allclose(
        paths.absolute_error, np.abs(values - predicted), atol=1e-7, rtol=1e-10
    )
    match = ["date", "origin", "target_end", "segment", "actual"]
    for _, cohort in paths.groupby(["asset", "case", "horizon"]):
        groups = [
            part[match].reset_index(drop=True) for _, part in cohort.groupby("model")
        ]
        for candidate in groups[1:]:
            pd.testing.assert_frame_equal(candidate, groups[0])
    for key, group in paths.groupby(["asset", "case", "horizon", "model", "split"]):
        stored = forecasts.loc[key]
        assert stored.n == len(group)
        np.testing.assert_allclose(
            [stored.qlike, stored.mse, stored.rmse, stored.mae],
            [
                group.qlike.mean(),
                group.squared_error.mean(),
                np.sqrt(group.squared_error.mean()),
                group.absolute_error.mean(),
            ],
        )
    spill = connectedness()
    aligned_count = 0
    for asset in ASSETS:
        original = native(asset)
        observed = views(asset, oil, spill)
        for key in ("Brent", "WTI"):
            p = observed.loc[observed[f"{key}_available"].notna()]
            assert p[f"{key}_available"].lt(p.origin).all()
            assert p[f"{key}_parameter_fit_end"].le(p[f"{key}_origin"]).all()
            assert p[f"{key}_origin"].lt(p.origin).all()
            aligned_count += len(p)
        for key in ("vix", "ovx"):
            p = observed.loc[observed[f"{key}_available"].notna()]
            assert p[f"{key}_available"].lt(p.origin).all()
        unique = paths.loc[paths.asset.eq(asset)].drop_duplicates(["date", "horizon"])
        indices = original.index.get_indexer(unique.origin)
        assert (indices >= 0).all()
        for h in unique.horizon.unique():
            good = unique.horizon.eq(h)
            targets = np.stack(
                [
                    original.return_pct.to_numpy()[indices[good] + d] ** 2
                    for d in range(1, h + 1)
                ],
                axis=1,
            )
            np.testing.assert_allclose(
                targets.mean(axis=1), unique.loc[good, "actual"], rtol=1e-10, atol=1e-9
            )
            np.testing.assert_array_equal(
                original.index[indices[good] + h].to_numpy(),
                unique.loc[good, "target_end"].to_numpy(),
            )
        assert (
            observed.set_index("date").loc[unique.date, "origin"].to_list()
            == unique.origin.to_list()
        )
        if asset == "XLE":
            models = models_for(asset, "oil")
            panel = sample(observed, models, 20)
            cut = pd.Timestamp("2022-01-01")
            train = panel.loc[panel.split.eq("training")]
            sample_before = panel.date.lt(cut)
            terms = models["X3-B"]
            original_forecast = regress(train, panel, terms, 20)
            perturbed = panel.copy()
            perturbed.loc[~sample_before, [*terms, "target_20"]] += 100
            updated = regress(
                perturbed.loc[perturbed.split.eq("training")], perturbed, terms, 20
            )
            np.testing.assert_array_equal(
                original_forecast[sample_before], updated[sample_before]
            )
    checks.extend(
        [
            (
                "Native origins, lagged oil sources and forward targets",
                f"{aligned_count:,} aligned oil feature rows; matched native dates and all target horizons",
            ),
            (
                "Training-only multistep forecasts under future data changes",
                "Perturbation after January 2022 leaves all earlier XLE 20-observation forecasts identical",
            ),
            (
                "Forecast metrics and chronological estimation cutoffs",
                f"{len(paths):,} dated fitted or sequential rows",
            ),
        ]
    )
    row = (
        pd.read_csv(OUT / "application_paired.csv")
        .query(
            "asset == 'XLE' and case == 'oil' and horizon == 1 and base == 'X2-B' and extended == 'X3-B' and period == 'validation' and block == 20"
        )
        .iloc[0]
    )
    paired = paths.query(
        "asset == 'XLE' and case == 'oil' and horizon == 1 and split == 'validation'"
    )
    restricted = paired.query("model == 'X2-B'").reset_index(drop=True)
    extended = paired.query("model == 'X3-B'").reset_index(drop=True)
    match = ["date", "origin", "target_end", "actual"]
    pd.testing.assert_frame_equal(restricted[match], extended[match])
    d = extended.qlike - restricted.qlike
    seg = (
        restricted.native_row.diff().ne(1)
        | restricted.segment.ne(restricted.segment.shift())
    ).cumsum()
    rng = np.random.default_rng(
        reproducible("XLE", "oil", 1, "X2-B", "X3-B", "validation", 20)
    )
    totals = np.zeros(4000)
    for _, values in d.groupby(seg):
        values = values.to_numpy()
        b = min(len(values), 20)
        f, rem = divmod(len(values), b)
        starts = rng.integers(0, len(values) - b + 1, size=(4000, f + bool(rem)))
        totals += values[starts[:, :f, None] + np.arange(b)].sum(axis=(1, 2))
        if rem:
            totals += values[starts[:, -1, None] + np.arange(rem)].sum(axis=1)
    np.testing.assert_allclose(
        [row.qlike_delta, row.lo, row.hi],
        [d.mean(), *np.quantile(totals / len(d), [0.025, 0.975])],
        atol=3e-10,
    )
    checks.append(
        (
            "Matched comparison and paired block uncertainty",
            "Independent index sampling reproduces 4,000-draw XLE regime interval",
        )
    )
    tab = pd.read_csv(OUT / "tracking_error.csv")
    x = native("XLE")
    n = native("XLE NAV")
    common = (
        x[["previous_date", "return_pct"]]
        .join(
            n[["previous_date", "return_pct"]],
            how="inner",
            lsuffix="_p",
            rsuffix="_nav",
        )
        .dropna()
    )
    sample_match = common.loc[common.previous_date_p.eq(common.previous_date_nav)]
    numbers = 100 * (
        np.exp(sample_match.return_pct_p / 100)
        - np.exp(sample_match.return_pct_nav / 100)
    )
    independent = np.sqrt(
        252 * sum((numbers - numbers.mean()) ** 2) / (len(numbers) - 1)
    )
    np.testing.assert_allclose(tab.iloc[0].annualized_tracking_error_pct, independent)
    assert tab.iloc[0].n == len(numbers)
    alloc = pd.read_csv(OUT / "illustrative_allocation.csv")
    variables = alloc.select_dtypes("number")
    assert (
        np.isfinite(variables).all().all() and alloc.mean_exposure.between(0, 1).all()
    )
    assert (
        alloc.query("rule == 'Buy and hold' and cost_bps == 0")
        .tracking_error_pct.abs()
        .lt(1e-10)
        .all()
    )
    b = alloc.query("rule == '50% XLE' and cost_bps == 0").set_index("period")
    bh = alloc.query("rule == 'Buy and hold' and cost_bps == 0").set_index("period")
    np.testing.assert_allclose(
        b.annualized_volatility_pct, bh.annualized_volatility_pct / 2
    )
    assert (
        alloc.sort_values("cost_bps")
        .groupby(["period", "rule"])
        .annualized_return_pct.apply(lambda x: x.diff().dropna().le(0).all())
        .all()
    )
    checks.append(
        (
            "Investment simple-return tracking error and allocation arithmetic",
            "Exact-interval tracking replay; cash exposure, risk scaling and monotonic cost sensitivity",
        )
    )
    gallery = pd.read_csv(OUT / "figure_index.csv")
    assert len(gallery) == 12 and gallery.groupby("figure").size().eq(2).all()
    for row in gallery.itertuples():
        assert sha256(ROOT / row.file) == row.sha256 and (OUT / row.source).is_file()
    chart = (
        pd.read_csv(OUT / "xle_oil_features_figure.csv")
        .query(
            "horizon == 1 and base == 'X2-B' and extended == 'X3-B' and period == 'validation'"
        )
        .iloc[0]
    )
    np.testing.assert_allclose(
        [d.mean(), *np.quantile(totals / len(d), [0.025, 0.975])],
        [chart.qlike_delta, chart.lo, chart.hi],
        atol=3e-10,
    )
    checks.append(
        (
            "PNG and SVG exports and numerical figure sources",
            "Six pairs hashed; headline XLE chart replayed against the underlying matched path",
        )
    )
    save(
        pd.DataFrame(
            [dict(check=key, detail=value, status="pass") for key, value in checks]
        ),
        "application_verification",
    )
    print(f"{len(checks)}/{len(checks)} application checks passed", flush=True)


if __name__ == "__main__":
    main()
