"""Publish matched scores, effect comparisons and dependent-loss uncertainty."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from benchmarks import scores
from design22 import HORIZONS, LOCAL, MARKETS, save, seed
from learn import MODELS
from summarize import loss_bootstrap

DRAWS = 4000
BLOCKS = (5, 10, 20, 60)
COHORT = ["asset", "profile", "horizon"]
MODELS_KEY = ["model", "group"]


def load_runs(name):
    files = sorted((LOCAL / "jobs").glob(f"*/{name}.csv"))
    return pd.concat(
        [pd.read_csv(p, low_memory=False) for p in files], ignore_index=True
    )


def segment_ids(frame):
    return (
        (frame.segment.ne(frame.segment.shift()) | frame.native_row.diff().ne(1))
        .cumsum()
        .to_numpy()
    )


def p_centered(delta, segments, block, random, draws=DRAWS):
    """Same segment-wise moving-block design as Stage 19, with a centered tail test."""
    rng = np.random.default_rng(random)
    sum_draws = np.zeros(draws)
    for label in pd.unique(segments):
        diff = delta[segments == label]
        length = len(diff)
        used = min(length, block)
        full, tail = divmod(length, used)
        starts = rng.integers(0, length - used + 1, size=(draws, full + bool(tail)))
        cumsum = np.r_[0, np.cumsum(diff)]
        offsets = starts[:, :full]
        sum_draws += (cumsum[offsets + used] - cumsum[offsets]).sum(axis=1)
        if tail:
            offsets = starts[:, -1]
            sum_draws += cumsum[offsets + tail] - cumsum[offsets]
    means = sum_draws / len(delta)
    observed = delta.mean()
    return (1 + np.count_nonzero(np.abs(means - observed) >= abs(observed))) / (
        1 + draws
    )


def metrics(frame, tiny=None):
    y = frame.actual.to_numpy(float)
    pred = frame.prediction.to_numpy(float)
    loss = scores(y, pred)
    out = dict(
        n=len(frame),
        qlike=loss.qlike.mean(),
        mse=loss.squared_error.mean(),
        rmse=np.sqrt(loss.squared_error.mean()),
        mae=loss.absolute_error.mean(),
        negative_log_score=frame.nls.mean(),
        zero_targets=int((y == 0).sum()),
    )
    if tiny is not None:
        above = y > tiny
        out["small_target_cutoff"] = tiny
        out["small_positive_targets"] = int(((y > 0) & ~above).sum())
        out["mape_undefined"] = int((y == 0).sum())
        out["mape"] = 100 * np.mean(np.abs(y - pred) / y) if (y > 0).all() else np.nan
        out["mape_above_training_p01"] = (
            100 * np.mean(np.abs(y[above] - pred[above]) / y[above])
            if above.any()
            else np.nan
        )
        out["wape"] = 100 * np.abs(y - pred).sum() / y.sum() if y.sum() > 0 else np.nan
        out["mape_sensitivity_n"] = int(above.sum())
    return out


def compare_plan(profile, pairs):
    def item(a, b, category):
        if a in pairs and b in pairs:
            yield a, b, category

    for model in (*MODELS, "Ridge"):
        if profile in ("extended", "history"):
            group = "F1" if profile == "extended" else "F0"
            for base in ("GARCH-T", "MS-T", "MS-GARCH-T", "MS-GARCH-VO-T", "HAR"):
                category = (
                    "garch"
                    if base == "GARCH-T" and model in MODELS and profile == "extended"
                    else "benchmark"
                )
                yield from item((base, "benchmark"), (model, group), category)
            for a, b, n in (
                ("F0", "F1", "financial"),
                ("F1", "F4", "econometric_features"),
                ("F4", "F5", "regime"),
                ("F4-Brent", "F5-Brent", "brent_regime"),
                ("F5-Brent", "F5", "wti_vs_brent"),
            ):
                yield from item((model, a), (model, b), n)
            yield from item(
                ("MS-GARCH-T", "benchmark"), (model, "F5"), "augmented_benchmark"
            )
        if profile == "combined":
            for related in ("F6-prod", "F6-tci"):
                yield from item((model, "F5"), (model, related), "combined")
        if profile.startswith(("F2", "F3")):
            yield from item(
                (model, "F1"),
                (model, profile),
                "economics" if profile.startswith("F2") else "connectedness",
            )
        if profile == "recent":
            yield from item((model, "F4"), (model, "F5"), "recent")
    if profile in ("extended", "history"):
        group = "F1" if profile == "extended" else "F0"
        yield from item(("RNN", group), ("LSTM", group), "lstm_vs_rnn")
        yield from item(("XGBoost", "F1"), ("XGBoost-log", "F1"), "log_target")
        yield from item(
            ("HAR-X3-B", "benchmark"), ("HAR-X3-W", "benchmark"), "wti_vs_brent_har"
        )


def comparison_rows(left, right, meta):
    keys = ["date", "origin", "target_end", "segment", "actual"]
    pd.testing.assert_frame_equal(left[keys], right[keys])
    delta = right.qlike.to_numpy() - left.qlike.to_numpy()
    year = left.date.dt.year
    subsets = {
        "validation": left.split.eq("validation"),
        "later": left.split.eq("later"),
        "2020": year.eq(2020),
        "2022": year.eq(2022),
        "later excluding 2020": left.split.eq("later") & year.ne(2020),
        "later non-crisis": left.split.eq("later") & ~year.isin([2020, 2022]),
        "2008–09 fitted": left.split.eq("training") & year.between(2008, 2009),
    }
    for part, selection in subsets.items():
        if not selection.any():
            continue
        d = delta[selection]
        lengths = BLOCKS if part in ("validation", "later") else (20, 60)
        if meta["profile"] == "F3" and part in ("validation", "later"):
            lengths += (126, 252)
        segments = segment_ids(left.loc[selection])
        sizes = np.unique(segments, return_counts=True)[1]
        for n in lengths:
            count = int(sizes[sizes >= n].sum())
            valid = len(d) >= max(n * 2, 40) and count >= n * 2
            random = seed(*meta.values(), part, n)
            interval = (
                loss_bootstrap(d, segments, n, random) if valid else (np.nan, np.nan)
            )
            principal = (
                part == "validation"
                and meta["asset"] in MARKETS
                and meta["profile"] == "extended"
                and meta["comparison"] in ("garch", "regime")
                and meta["model"] in MODELS
                and n == max(20, meta["horizon"] * 3)
            )
            p = p_centered(d, segments, n, random) if principal and valid else np.nan
            yield dict(
                **meta,
                period=part,
                block=n,
                n=len(d),
                qlike_delta=d.mean(),
                lo=interval[0],
                hi=interval[1],
                draws=DRAWS if valid else 0,
                effective_blocks=count / n,
                seed=random,
                principal=principal,
                p_centered=p,
                mse_delta=(right.squared_error - left.squared_error)
                .loc[selection]
                .mean(),
                mae_delta=(right.absolute_error - left.absolute_error)
                .loc[selection]
                .mean(),
            )


def summarize():
    parts = []
    all_scores = []
    interval_rows = []
    sensitivity = []
    monthly = []
    for loc in sorted((LOCAL / "jobs").glob("*/paths.csv")):
        original = pd.read_csv(
            loc, low_memory=False, parse_dates=["date", "origin", "target_end"]
        )
        asset, profile, h = original.iloc[0][COHORT]
        common = dict(asset=asset, profile=profile, horizon=int(h))
        main = original.loc[original.initialization.eq("primary")].copy()
        # Reference percentile counts repeated labels, by identifying unique forecast origins.
        u = main.loc[main.split.eq("training")].drop_duplicates("origin").actual
        tiny = float(u[u > 0].quantile(0.01)) if h in (5, 20) else None
        for (model, group, split), score in main.groupby([*MODELS_KEY, "split"]):
            all_scores.append(
                dict(
                    **common,
                    model=model,
                    group=group,
                    split=split,
                    **metrics(score, tiny),
                )
            )
        varied = original.loc[
            ~original.initialization.eq("primary") & original.split.ne("training")
        ]
        for (model, group, split, init), score in varied.groupby(
            [*MODELS_KEY, "split", "initialization"]
        ):
            sensitivity.append(
                dict(
                    **common,
                    model=model,
                    group=group,
                    split=split,
                    seed=int(init),
                    **metrics(score),
                )
            )
        computed = scores(main.actual.to_numpy(), main.prediction.to_numpy())
        for name, val in computed.items():
            if name in ("qlike", "squared_error", "absolute_error"):
                main[name] = val.to_numpy()
        candidates = {
            (model, group): p.reset_index(drop=True)
            for (model, group), p in main.groupby(MODELS_KEY)
        }
        for (base, base_group), (model, group), category in compare_plan(
            profile, candidates
        ):
            meta = dict(
                **common,
                base=base,
                base_group=base_group,
                model=model,
                group=group,
                comparison=category,
            )
            interval_rows.extend(
                comparison_rows(
                    candidates[base, base_group], candidates[model, group], meta
                )
            )
        if profile == "extended" and h in HORIZONS and asset in MARKETS:
            key = main.loc[
                (
                    main.model.eq("GARCH-T")
                    | (main.model.eq("XGBoost") & main.group.eq("F5"))
                )
                & main.split.ne("training")
            ].copy()
            key["month"] = key.date.dt.to_period("M").astype(str)
            monthly.append(
                key.groupby(
                    ["asset", "horizon", "model", "group", "month", "split"],
                    as_index=False,
                )[["actual", "prediction"]].mean()
            )
            # High-volatility membership uses the previously available probability from the registered panel.
            from design22 import panel

            source = panel(asset).set_index("date")
            oil = "WTI" if asset == "XLE" else asset
            appendix = main.loc[main.split.ne("training")].copy()
            appendix["high_origin_regime"] = appendix.date.map(
                source[f"{oil}_state_prior"]
            ).ge(0.5)
            for group, p in appendix.groupby(
                [*MODELS_KEY, "split", "high_origin_regime"]
            ):
                parts.append(
                    dict(
                        **common,
                        model=group[0],
                        group=group[1],
                        split=group[2],
                        high_origin_regime=group[3],
                        **metrics(p),
                    )
                )
    scores_table = pd.DataFrame(all_scores)
    intervals = pd.DataFrame(interval_rows)
    core = intervals.loc[intervals.principal].copy()
    assert len(core) == 54 and core.p_centered.notna().all()
    core["holm_p"] = multipletests(core.p_centered, method="holm")[1]
    core["direction"] = np.where(core.qlike_delta.lt(0), "lower loss", "higher loss")
    save(scores_table, "forecast_comparison")
    save(
        intervals.loc[intervals.period.isin(["validation", "later"])],
        "paired_loss_intervals",
    )
    save(
        intervals.loc[~intervals.period.isin(["validation", "later"])],
        "crisis_sensitivity",
    )
    save(core, "principal_tests")
    save(pd.DataFrame(parts), "origin_regime_scores")
    save(pd.DataFrame(sensitivity), "seed_stability")
    save(pd.concat(monthly, ignore_index=True), "monthly_figure")
    for local, public in (
        ("coverage", "sample_coverage"),
        ("folds", "chronological_folds"),
        ("tuning", "tuning_results"),
        ("curves", "learning_curves"),
        ("final", "model_diagnostics"),
        ("importance", "xgboost_importance"),
        ("econometric", "econometric_fits"),
    ):
        save(load_runs(local), public)
    print(
        f"{len(scores_table):,} score rows; {len(core)} primary tests; "
        f"{int(core.holm_p.lt(0.05).sum())} Holm-adjusted p < .05.",
        flush=True,
    )


if __name__ == "__main__":
    summarize()
