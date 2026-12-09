"""Reconcile stored Stage 22 forecasts and score an explicitly matched comparison."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

MARKETS = ("Brent", "WTI", "XLE")
BLOCKS = (5, 10, 20, 60)
BENCHMARK = ("GARCH-T", "benchmark")
MODELS = {
    ("Constant", "benchmark"), ("Historical", "benchmark"), ("EWMA", "benchmark"),
    ("HAR", "benchmark"), ("HAR-X3-W", "benchmark"), ("HAR-X3-B", "benchmark"),
    ("GARCH-G", "benchmark"), BENCHMARK, ("MS-T", "benchmark"),
    ("MS-GARCH-T", "benchmark"), ("MS-GARCH-VO-T", "benchmark"),
    *((model, "F1") for model in ("Ridge", "XGBoost", "RNN", "LSTM")),
}
KEYS = ["date", "origin", "target_end", "native_row", "segment", "actual"]
DATES = ["date", "origin", "target_end", "fit_cutoff"]
DRAWS = 4000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(frame, output, name):
    frame.to_csv(output / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g",
                 date_format="%Y-%m-%d")


def native_targets(paths, quotes, horizon):
    first = quotes.index.get_indexer(paths.date)
    last = quotes.index.get_indexer(paths.target_end)
    prior = quotes.index.get_indexer(paths.origin)
    assert (first >= 0).all() and (last >= 0).all() and (prior >= 0).all()
    assert (last == first + horizon - 1).all()
    assert (prior == first - 1).all()
    r = quotes.return_pct.to_numpy()
    actual = np.square(r[first[:, None] + np.arange(horizon)]).mean(axis=1)
    np.testing.assert_allclose(actual, paths.actual, atol=1e-8, rtol=2e-8)
    return r[first]


def run(repo, output, additions=None):
    sys.path.insert(0, str(repo / "code/stage22"))
    from benchmarks import scores
    from design22 import native_quotes, panel, context, seed
    from experiment import masks
    from score22 import metrics, p_centered, segment_ids
    from summarize import loss_bootstrap

    output.mkdir(parents=True, exist_ok=True)
    stage = repo / "results/stage22"
    published_path = stage / "forecast_comparison.csv"
    published = pd.read_csv(published_path).set_index(["asset", "profile", "horizon", "model", "group", "split"])
    fits = pd.read_csv(stage / "econometric_fits.csv")
    learners = pd.read_csv(stage / "model_diagnostics.csv")
    provenance = {published_path.relative_to(repo).as_posix(): digest(published_path)}
    for row in pd.read_csv(repo / "results/stage17/processed_checksums.csv").itertuples():
        path = repo / "data/stage17/processed" / row.dataset
        assert digest(path) == row.sha256, row.dataset
        provenance[path.relative_to(repo).as_posix()] = row.sha256
    numbers, intervals, series, cohorts = [], [], [], []
    checked, max_error = 0, 0.0
    fresh_fits = 0
    archived = sorted((repo / "data/stage22/jobs").glob("*/paths.csv"))
    for path in archived:
        frame = pd.read_csv(path, parse_dates=DATES, low_memory=False)
        frame = frame.loc[frame.initialization.eq("primary")]
        asset, profile, h = frame.iloc[0][["asset", "profile", "horizon"]]
        h = int(h)
        cohort = dict(asset=asset, profile=profile, horizon=h)
        identity = asset, profile, h
        provenance[path.relative_to(repo).as_posix()] = digest(path)
        sample = frame.drop_duplicates("origin").sort_values("date")
        observed_return = native_targets(sample, native_quotes(asset), h)
        training = sample.split.eq("training")
        assert sample.loc[training, "target_end"].max() <= pd.Timestamp("2015-12-31")
        assert sample.loc[sample.split.eq("validation"), "target_end"].max() <= pd.Timestamp("2019-12-31")
        assert sample.target_end.max() <= pd.Timestamp("2026-10-26")
        fitted = frame.loc[frame.split.eq("training")]
        assert fitted.output_type.eq("fitted").all()
        assert frame.loc[frame.split.ne("training"), "fit_cutoff"].le(pd.Timestamp("2015-12-31")).all()
        # Reconstruct the common in-memory training mask without rebuilding source data.
        original = context(panel(asset), asset, profile)
        train_mask, selected = masks(original, h, year=2012 if profile == "recent" else 2000)
        np.testing.assert_array_equal(original.loc[selected, "origin"], sample.origin)
        np.testing.assert_array_equal(original.loc[train_mask, "origin"], sample.loc[training, "origin"])
        for field in [c for c in original if c.endswith("_available")]:
            dated = original.loc[selected, [field, "origin"]].dropna()
            assert dated[field].le(dated.origin).all(), (identity, field)
        for table, field in ((fits, "training_n"), (learners, "n_train")):
            row = table.loc[table.asset.eq(asset) & table.profile.eq(profile) & table.horizon.eq(h)]
            assert row[field].eq(training.sum()).all(), (identity, field)
        tiny = sample.loc[training & sample.actual.gt(0), "actual"].quantile(0.01)
        constant = float(np.mean(observed_return[training] ** 2))
        new_models = set()
        if additions and profile == "extended" and asset in MARKETS:
            cohorts_dir = additions / path.parent.name
            for record in sorted(cohorts_dir.glob("*.json")):
                details = json.loads(record.read_bytes())
                assert details["source_sha256"] == digest(path) and details["n_train"] == training.sum()
                if details["status"] != "valid":
                    continue
                forecast = record.with_suffix(".csv")
                assert digest(forecast) == details["output_sha256"]
                provenance[f"switching/{path.parent.name}/{forecast.name}"] = details["output_sha256"]
                fresh = pd.read_csv(forecast, parse_dates=DATES)
                np.testing.assert_allclose(fresh.actual, sample.actual, rtol=2e-8, atol=1e-8)
                fresh["actual"] = sample.actual.to_numpy()
                assert fresh.model.nunique() == 1 and fresh.model.iat[0] == details["model"]
                new_models.add((details["model"], "benchmark"))
                frame = pd.concat([frame, fresh], ignore_index=True)
                fresh_fits += 1
        if profile in ("extended", "history"):
            frame = pd.concat([frame, sample.assign(model="Constant", group="benchmark",
                                                    prediction=constant, nls=np.nan)], ignore_index=True)
        cohorts.append(dict(**cohort, training_n=int(training.sum()), training_start=sample.loc[training, "date"].min(),
                            training_end=sample.loc[training, "target_end"].max(),
                            validation_n=int(sample.split.eq("validation").sum()),
                            later_n=int(sample.split.eq("later").sum()), origins_n=len(sample),
                            first_origin=sample.origin.min(), last_target=sample.target_end.max(),
                            primary_models=frame[["model", "group"]].drop_duplicates().shape[0],
                            source_path=path.relative_to(repo).as_posix()))
        paired = {}
        for (split, model, group), part in frame.groupby(["split", "model", "group"]):
            part = part.sort_values("date").reset_index(drop=True)
            comparable = sample.loc[sample.split.eq(split), KEYS].reset_index(drop=True)
            pd.testing.assert_frame_equal(part[KEYS], comparable)
            official = metrics(part, tiny if h in (5, 20) else None)
            y, f = part.actual.to_numpy(), part.prediction.to_numpy()
            err = f - y
            independent = np.array([(np.log(f) + y / f).mean(), (err**2).mean(),
                                    np.sqrt((err**2).mean()), np.abs(err).mean()])
            keys = ["qlike", "mse", "rmse", "mae"]
            np.testing.assert_allclose(independent, [official[k] for k in keys], atol=1e-8, rtol=2e-9)
            if model != "Constant" and (model, group) not in new_models:
                previous = published.loc[(*identity, model, group, split)]
                np.testing.assert_allclose([official[k] for k in official], previous[list(official)].to_numpy(float),
                                           atol=1e-8, rtol=2e-9, equal_nan=True)
                max_error = max(max_error, float(np.max(np.abs(independent - previous[keys].to_numpy(float)))))
                checked += 1
            numbers.append(dict(**cohort, model=model, group=group, split=split,
                                first_origin=part.origin.min(), last_target=part.target_end.max(),
                                training_n=int(training.sum()), forecast_type=part.output_type.iat[0],
                                mape_defined=bool((y > 0).all()), small_positive_targets=int(((y > 0) & (y <= tiny)).sum()),
                                training_p01=tiny,
                                mape=100 * np.mean(np.abs(err) / y) if (y > 0).all() else np.nan,
                                wape=100 * np.abs(err).sum() / y.sum() if y.sum() > 0 else np.nan,
                                **{k: v for k, v in official.items()
                                   if k not in {"small_positive_targets", "mape", "wape"}}))
            paired[split, model, group] = part
        if profile == "extended" and asset in MARKETS:
            for split in ("validation", "later"):
                base = paired[split, *BENCHMARK]
                base_loss = scores(base.actual, base.prediction).qlike.to_numpy()
                segments = segment_ids(base)
                sizes = np.unique(segments, return_counts=True)[1]
                for model, group in sorted((MODELS | new_models) - {BENCHMARK}):
                    if (split, model, group) not in paired:
                        continue
                    part = paired[split, model, group]
                    loss = scores(part.actual, part.prediction).qlike.to_numpy()
                    delta = loss - base_loss
                    for block in BLOCKS:
                        # The shared seed yields identical segment start indices for every model in this cohort.
                        common_seed = seed("stage26", asset, h, split, block)
                        effective = int(sizes[sizes >= block].sum()) / block
                        valid = len(delta) >= max(40, 2 * block) and effective >= 2
                        lo, hi = loss_bootstrap(delta, segments, block, common_seed, DRAWS) if valid else (np.nan, np.nan)
                        primary = block == max(20, 3 * h)
                        p = p_centered(delta, segments, block, common_seed, DRAWS) if valid and primary else np.nan
                        intervals.append(dict(**cohort, model=model, group=group, split=split, qlike_delta=delta.mean(),
                                              n=len(delta), block=block, draws=DRAWS if valid else 0,
                                              effective_blocks=effective, seed=common_seed, lo=lo, hi=hi,
                                              primary=primary, p_centered=p))
                    if h == 5:
                        slim = part[["date", "actual", "prediction"]].copy()
                        series.append(slim.assign(**cohort, model=model, group=group, split=split,
                                                  qlike=loss, qlike_delta=delta,
                                                  benchmark_prediction=base.prediction.to_numpy(), error=part.prediction - part.actual))
        print(f"{asset} {profile} H{h} {len(sample)} aligned origins", flush=True)
    table = pd.DataFrame(numbers)
    confidence = pd.DataFrame(intervals)
    confidence["holm_p"] = np.nan
    for split in ("validation", "later"):
        mask = confidence.split.eq(split) & confidence.p_centered.notna()
        confidence.loc[mask, "holm_p"] = multipletests(confidence.loc[mask, "p_centered"], method="holm")[1]
    assert checked == len(published)
    save(table, output, "harmonized_scores")
    save(confidence, output, "harmonized_paired_losses")
    save(pd.DataFrame(cohorts), output, "harmonized_samples")
    save(pd.concat(series, ignore_index=True), output, "h5_graph_paths")
    (output / "forecast_verification.json").write_text(json.dumps(
        dict(score_rows_checked=checked, path_cohorts=len(archived), maximum_absolute_score_difference=max_error,
             fresh_switching_fits=fresh_fits, sources=provenance), indent=2) + "\n", encoding="utf-8")
    print(f"Verified {checked} archived score rows, max absolute QLIKE/MSE/RMSE/MAE change {max_error:.3g}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--additions", type=Path)
    args = cli.parse_args()
    run(args.repo.resolve(), args.out.resolve(), args.additions.resolve() if args.additions else None)
