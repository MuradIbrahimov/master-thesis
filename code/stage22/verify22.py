"""Verify Stage 22 source integrity, chronological inputs, fitted paths and inference."""

import json

from learn import CONFIGS, MODELS, Recurrent, design, run, select
from benchmarks import exact_horizon
from design22 import (
    ASSETS,
    FLOOR,
    HORIZONS,
    LOCAL,
    MARKETS,
    OUT,
    ROOT,
    SEEDS,
    context,
    folds,
    native_quotes,
    panel,
    preservation,
    read,
    save,
    sha256,
    source_hashes,
    specs,
)
from experiment import data_path, experiment_id, masks

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from statsmodels.stats.multitest import multipletests


def verify_moments():
    mu = np.array([0.25, -0.30])
    omega = np.array([0.08, 0.14])
    alpha = np.array([0.07, 0.15])
    beta = np.array([0.82, 0.81])
    init = np.array([0.65, 2.4])
    transitions = np.array([0.12, 0.84])
    p = 0.42
    expected = exact_horizon(
        mu, omega, alpha, beta, np.array([p]), init[None, :], transitions[None, :], 20
    )[0]
    streams = np.random.default_rng(2022)
    sample_n = 400000
    h = np.broadcast_to(init, (sample_n, 2)).copy()
    state = (streams.uniform(size=sample_n) < p).astype(int)
    total = np.zeros(sample_n)
    for i in range(20):
        scale = np.sqrt(h[np.arange(sample_n), state])
        shock = streams.standard_t(9, sample_n) * np.sqrt(7 / 9)
        y = mu[state] + scale * shock
        total += h[np.arange(sample_n), state] + mu[state] ** 2
        h = omega + alpha * (y[:, None] - mu) ** 2 + beta * h
        state = (streams.uniform(size=sample_n) < transitions[state]).astype(int)
    estimate = total.mean() / 20
    se = total.std(ddof=1) / (20 * np.sqrt(sample_n))
    assert abs(expected - estimate) < 5 * se
    # A degenerate state process recovers the standard analytical GARCH expectation.
    h = init[0]
    reference = []
    for i in range(20):
        reference.append(h + mu[0] ** 2)
        h = omega[0] + (alpha[0] + beta[0]) * h
    value = exact_horizon(
        mu, omega, alpha, beta, np.array([0.0]), init[None, :], np.zeros((1, 2)), 20
    )
    np.testing.assert_allclose(value, np.mean(reference), atol=1e-14)
    return f"400,000 Student-t paths; exact {expected:.8f}, simulated {estimate:.8f}, MC SE {se:.3g}"


def verify_panels():
    total = 0
    for asset in ASSETS:
        frame = panel(asset)
        prices = native_quotes(asset)
        origin = prices.index.get_indexer(frame.origin)
        ordinary = origin >= 0
        for h in HORIZONS:
            mask = frame[f"target_{h}"].notna().to_numpy() & ordinary
            offsets = origin[mask, None] + np.arange(1, h + 1)[None, :]
            assert offsets.max() < len(prices)
            targets = prices.return_pct.to_numpy()[offsets] ** 2
            np.testing.assert_allclose(
                frame.loc[mask, f"target_{h}"],
                targets.mean(axis=1),
                atol=2e-8,
                rtol=1e-10,
            )
            np.testing.assert_array_equal(
                prices.index[offsets[:, -1]], frame.loc[mask, f"end_{h}"]
            )
            total += int(mask.sum())
        assert (
            frame[["date", "origin"]].notna().all().all()
            and frame.date.gt(frame.origin).all()
        )
        for factor in ("vix", "ovx", "gpr", "production", "inventory"):
            chosen = frame.loc[frame[factor].notna()]
            dates = chosen[f"{factor}_available"]
            assert dates.notna().all() and dates.le(chosen.origin).all()
        for field in ("spread", "cross_vol", "tci"):
            date = {
                "spread": "spread_available",
                "cross_vol": "cross_available",
                "tci": "spillover_available"
                if asset.startswith("XLE")
                else "conn_available",
            }[field]
            eligible = frame.loc[frame[field].notna()]
            assert eligible[date].lt(eligible.origin).all()
        assert frame.loc[frame.spread.notna(), "origin"].le("2024-04-05").all()
        for oil in ("Brent", "WTI"):
            if f"{oil}_state_prior" in frame:
                data = frame.loc[frame[f"{oil}_state_prior"].notna()]
                assert data[f"{oil}_parameter_fit_end"].le(data[f"{oil}_origin"]).all()
                assert data[f"{oil}_available"].lt(data.origin).all()
                assert data[f"{oil}_state_prior"].between(0, 1).all()
        g = frame.loc[frame.garch_feature.notna()]
        assert (
            g.garch_feature_cutoff.le(g.origin).all()
            and g.garch_feature_available.eq(g.origin).all()
        )
        assert (
            g.loc[g.split.eq("training"), "garch_feature_cutoff"]
            .dt.year.lt(g.loc[g.split.eq("training"), "date"].dt.year)
            .all()
        )
    return f"{total:,} independently recovered targets on native price histories; model and release cutoffs checked for all features"


def verify_all_runs():
    comparison = read("forecast_comparison").set_index(
        ["asset", "profile", "horizon", "model", "group", "split"]
    )
    total = 0
    for directory in sorted((LOCAL / "jobs").glob("*")):
        path = directory / "paths.csv"
        if not path.exists():
            continue
        stored = pd.read_csv(
            path,
            low_memory=False,
            parse_dates=["date", "origin", "target_end", "fit_cutoff"],
            float_precision="round_trip",
        )
        asset, profile, h = stored.iloc[0][["asset", "profile", "horizon"]]
        frame = context(panel(asset), asset, profile)
        train, eligible = masks(frame, h, year=2012 if profile == "recent" else 2000)
        expected = experiment_id(frame, asset, profile, int(h), train, eligible)
        actual = json.loads((directory / "run.json").read_bytes())["fingerprint"]
        assert actual == expected, directory.name
        assert stored.prediction.gt(0).all() and stored.date.gt(stored.origin).all()
        assert np.isfinite(stored.prediction).all()
        assert (
            stored.loc[stored.split.ne("training"), "fit_cutoff"]
            .le(stored.loc[stored.split.ne("training"), "origin"])
            .all()
        )
        for year, fit, hold in folds(frame, h):
            use = fit & train
            future = hold & train
            if not (use.any() and future.any()):
                continue
            assert frame.loc[use, f"end_{h}"].max() < pd.Timestamp(f"{year}-01-01")
            assert frame.loc[future, "origin"].min() >= pd.Timestamp(f"{year}-01-01")
            assert frame.loc[future, f"end_{h}"].max() <= pd.Timestamp(f"{year}-12-31")
        # Compare all target/native keys and forecast summary arithmetic independently.
        original = frame.loc[eligible]
        for (model, group, initialization), rows in stored.groupby(
            ["model", "group", "initialization"]
        ):
            for name in ("origin", "date", "native_row", "segment", "split"):
                np.testing.assert_array_equal(
                    rows[name].to_numpy(), original[name].to_numpy()
                )
            np.testing.assert_array_equal(
                rows.target_end.to_numpy(), original[f"end_{h}"].to_numpy()
            )
            np.testing.assert_allclose(rows.actual, original[f"target_{h}"], atol=1e-9)
            if initialization != "primary":
                continue
            for period, data in rows.groupby("split"):
                reference = comparison.loc[(asset, profile, h, model, group, period)]
                y, m = data.actual, data.prediction
                assert reference.n == len(data)
                np.testing.assert_allclose(
                    [reference.qlike, reference.mse, reference.mae],
                    [
                        (np.log(m) + y / m).mean(),
                        ((y - m) ** 2).mean(),
                        abs(y - m).mean(),
                    ],
                )
                if h in (5, 20):
                    zero = int(y.eq(0).sum())
                    assert reference.mape_undefined == zero
                    if zero:
                        assert pd.isna(reference.mape)
                    else:
                        np.testing.assert_allclose(
                            reference.mape, 100 * (abs(y - m) / y).mean()
                        )
                    small = (y > 0) & (y <= reference.small_target_cutoff)
                    assert reference.small_positive_targets == small.sum()
        total += len(stored)
    return f"{total:,} stored predictions matched independently; all fit cutoffs, positive moments, metrics and MAPE denominators checked"


def verify_reproducibility():
    asset, profile, h = "XLE", "extended", 5
    workspace = data_path(asset, profile, h)
    frame = context(panel(asset), asset, profile)
    train, eligible = masks(frame, h)
    selected = json.loads((workspace / "run.json").read_bytes())["selected"]
    paths = pd.read_csv(
        workspace / "paths.csv",
        low_memory=False,
        parse_dates=["origin"],
        dtype={"initialization": str},
    )
    filters = specs(asset)["F5"]
    cut = pd.Timestamp("2022-02-01")
    group = frame.loc[eligible].origin.lt(cut).to_numpy()
    original, _, _ = design(frame, filters, train)
    changed = frame.copy()
    changed.loc[changed.origin.ge(cut), list(filters)] += 500
    changed.loc[changed.origin.ge(cut), "target_5"] += 100
    perturbed, _, _ = design(changed, filters, train)
    n_checked = 0
    for model in MODELS:
        settings = CONFIGS[model][selected[model]["candidate"]]
        steps = selected[model]["steps"]
        length = settings.get("length", 1)
        assert frame.loc[eligible, "run_length"].ge(length).all()
        a = select(original, eligible, length)
        b = select(perturbed, eligible, length)
        np.testing.assert_array_equal(a[group], b[group])
        pred, _, meta, _ = run(
            model, settings, frame, filters, train, eligible, h, SEEDS[0], epochs=steps
        )
        label = f"{model}_F5_{SEEDS[0]}"
        prefix = LOCAL / "models" / workspace.name / label
        stored = json.loads(prefix.with_suffix(".json").read_bytes())
        assert stored["center"] == meta["center"] and stored["std"] == meta["std"]
        if model == "XGBoost":
            state = xgb.Booster(params={"nthread": 1})
            state.load_model(prefix.with_suffix(".ubj"))
            replay = (
                np.exp(
                    state.predict(xgb.DMatrix(b, nthread=1), output_margin=True).astype(
                        float
                    )
                )
                * meta["scale"]
            )
            saved = paths.query(
                "model == @model and group == 'F5' and initialization == 'primary'"
            ).prediction
        else:
            net = Recurrent(model, len(filters), settings)
            net.load_state_dict(
                torch.load(prefix.with_suffix(".pt"), weights_only=True)
            )
            net.eval()
            with torch.no_grad():
                replay = (
                    net(torch.tensor(b, dtype=torch.float32)).numpy().astype(float)
                    * meta["scale"]
                )
            match = (
                paths.model.eq(model)
                & paths.group.eq("F5")
                & paths.initialization.eq(str(SEEDS[0]))
            )
            saved = paths.loc[match, "prediction"]
        np.testing.assert_allclose(pred, saved, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            pred[group], np.maximum(replay[group], FLOOR), rtol=1e-10, atol=1e-12
        )
        n_checked += int(group.sum())
    return f"Three fresh XLE H5 ML fits reproduced to stored precision; {n_checked:,} earlier forecasts invariant to perturbed future features and targets"


def verify_bootstrap():
    plans = read("principal_tests")
    assert len(plans) == 54
    np.testing.assert_allclose(
        plans.holm_p, multipletests(plans.p_centered, method="holm")[1], rtol=1e-10
    )
    item = plans.query(
        "asset == 'XLE' and horizon == 5 and comparison == 'regime' and model == 'LSTM'"
    ).iloc[0]
    x = pd.read_csv(data_path("XLE", "extended", 5) / "paths.csv", low_memory=False)
    r = x.query(
        "model == 'LSTM' and group == 'F4' and initialization == 'primary' and split == 'validation'"
    ).reset_index(drop=True)
    s = x.query(
        "model == 'LSTM' and group == 'F5' and initialization == 'primary' and split == 'validation'"
    ).reset_index(drop=True)
    delta = np.log(s.prediction / r.prediction) + r.actual * (
        1 / s.prediction - 1 / r.prediction
    )
    seg = (r.native_row.diff().ne(1) | r.segment.ne(r.segment.shift())).cumsum()
    rng = np.random.default_rng(int(item.seed))
    raw = np.zeros(4000)
    for _, group in delta.groupby(seg):
        d = group.to_numpy()
        length = min(int(item.block), len(d))
        full, tail = divmod(len(d), length)
        start = rng.integers(0, len(d) - length + 1, size=(4000, full + bool(tail)))
        raw += d[start[:, :full, None] + np.arange(length)].sum(axis=(1, 2))
        if tail:
            raw += d[start[:, -1, None] + np.arange(tail)].sum(axis=1)
    draws = raw / len(delta)
    p = (1 + np.count_nonzero(np.abs(draws - delta.mean()) >= abs(delta.mean()))) / 4001
    np.testing.assert_allclose(
        [item.qlike_delta, item.lo, item.hi, item.p_centered],
        [delta.mean(), *np.quantile(draws, [0.025, 0.975]), p],
        atol=1e-10,
    )
    return "Explicit 4,000-draw XLE H5 bootstrap reproduced; all 54 Holm p-values independently checked"


def verify_figures():
    charts = read("figure_index")
    assert charts.groupby("figure").size().eq(2).all() and len(charts) >= 12
    for row in charts.itertuples():
        assert sha256(ROOT / row.file) == row.sha256 and (OUT / row.source).is_file()
    chart = read("regime_figure")
    full = read("paired_loss_intervals")
    reference = full.loc[
        full.comparison.eq("regime")
        & full.block.eq(60)
        & full.profile.eq("extended")
        & full.asset.isin(MARKETS)
        & full.model.isin(MODELS)
    ]
    joined = chart.merge(
        reference,
        on=["asset", "horizon", "model", "period"],
        suffixes=("_figure", "_reference"),
        validate="one_to_one",
    )
    assert len(joined) == len(chart) == len(reference)
    np.testing.assert_allclose(joined.qlike_delta_figure, joined.qlike_delta_reference)
    return f"{len(charts)} figure hashes and regime-chart source values independently verified"


def main():
    n = preservation()
    provenance = read("input_provenance").set_index("path").sha256
    assert dict(provenance) == source_hashes()
    assert len(read("prior_audit_followup")) == 10
    tuned = read("tuning_results")
    primary = tuned.loc[tuned.profile.isin(["history", "extended"])]
    assert primary.fold.max() == 2015 and primary.status.eq("valid").all()
    assert (
        read("seed_stability")
        .groupby(["asset", "profile", "horizon", "model", "group", "split"])
        .seed.nunique()
        .eq(5)
        .all()
    )
    checks = [
        (
            "Inputs and prior-stage byte preservation",
            f"{n:,} baseline files; {len(provenance)} input checksums; ten previous audit items retained",
        ),
        (
            "Expanding tune folds and seed replication",
            f"{len(primary):,} candidate-fold attempts before 2016; five seeds per final recurrent fit",
        ),
        ("Origin availability, canonical targets and native dates", verify_panels()),
        ("Exact fixed-origin econometric horizon expectation", verify_moments()),
        ("Sample matching, frozen cutoffs, metrics and MAPE", verify_all_runs()),
        ("Model reproduction and perturbation independence", verify_reproducibility()),
        ("Paired inference and multiplicity", verify_bootstrap()),
        ("PNG/SVG figures and source values", verify_figures()),
    ]
    save(
        pd.DataFrame(
            [dict(check=key, detail=value, status="pass") for key, value in checks]
        ),
        "verification",
    )
    for key, value in checks:
        print(f"{key}: {value}", flush=True)


if __name__ == "__main__":
    main()
