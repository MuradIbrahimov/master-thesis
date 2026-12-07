"""Independently verify Stage 23 aggregates, timings, forecasts and preservation."""

import hashlib
import json

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from inputs23 import BASELINE, LOCAL, OUT, ROOT, git, preservation, save, sha256
from design22 import native_quotes
from events23 import ASSETS, EIA, events, event_view
from forecasts23 import news_features, news_source, period_masks, release_features
from integrity import AUTHORIZED
from transitions23 import archived_inventory


def provenance():
    before = json.loads((LOCAL / "prework.json").read_bytes())["files"]
    stage17 = pd.read_csv(ROOT / "results/stage17/processed_checksums.csv")
    registered = {
        "data/stage17/processed/" + r.dataset: r.sha256 for r in stage17.itertuples()
    }
    stage22 = pd.read_csv(ROOT / "results/stage22/input_provenance.csv")
    registered.update(dict(zip(stage22.path, stage22.sha256)))
    for row in git("lfs", "ls-files", "--long").splitlines():
        digest, _, file = row.split(" ", 2)
        if file.startswith(
            ("data/stage11b/sampled_archive/", "data/stage11b1/complement_archive/")
        ):
            registered[file] = digest
    needed = set(registered)
    needed.update(
        file
        for file in before
        if file.startswith(
            ("data/stage11b/sampled_archive/", "data/stage11b1/complement_archive/")
        )
        or file
        in {
            "data/stage11b/daily_news_features.csv",
            "data/stage11b1/corrected_news_features.csv",
            "results/11b/model_predictions.csv",
            "results/11b1/model_predictions.csv",
            "data/stage13/published_daily_events.csv",
            "data/stage20/forecasts.csv",
            "data/stage22/chronological_garch.csv",
            "results/stage19/paired_loss_intervals.csv",
            "results/stage19/training_model_comparison.csv",
            "results/stage19/transition_contrasts.csv",
            "results/stage19/forecast_comparison.csv",
            "data/processed/01_brent_max.csv",
            "data/processed/01_wti_price_return_audit.csv",
        }
        or file.endswith(("brent_stress_targets.csv", "wti_stress_targets.csv"))
        or any(
            file.startswith(f"data/stage22/jobs/{asset}_extended_{h}/")
            and file.endswith(("run.json", "econometric.csv", "paths.csv"))
            for asset in ASSETS
            for h in (1, 5)
        )
    )
    rows = []
    for path in sorted(needed - {"results/stage21/audit_ledger.csv"}):
        digest = sha256(ROOT / path)
        assert before[path] == digest, path
        if path in registered:
            assert digest == registered[path], path
        rows.append(
            dict(
                path=path,
                sha256=digest,
                git_baseline=BASELINE,
                reference="Prior registered SHA-256"
                if path in registered
                else "Baseline receipt",
            )
        )
    old_ledger = registered["results/stage21/audit_ledger.csv"]
    assert before["results/stage21/audit_ledger.csv"] == old_ledger
    rows.append(
        dict(
            path="results/stage21/audit_ledger.csv",
            sha256=old_ledger,
            git_baseline=BASELINE,
            reference="Stage 22 input SHA-256 before Stage 23 ledger update",
        )
    )
    controlled = pd.read_csv(ROOT / "docs/baseline-artifacts.csv").query(
        "storage == 'controlled-input'"
    )
    for row in controlled.itertuples():
        assert sha256(AUTHORIZED / row.path) == row.sha256, row.path
        rows.append(
            dict(
                path=row.path,
                sha256=row.sha256,
                git_baseline=BASELINE,
                reference="Authorized evidence manifest",
            )
        )
    save(pd.DataFrame(rows), "input_provenance")
    return len(rows)


def verify_events():
    recorded = pd.read_csv(OUT / "event_coverage.csv")
    n = 0
    for asset in ASSETS:
        frame = event_view(asset)
        quotes = native_quotes(asset)
        calendar = quotes.index
        assert frame.loc[frame.event.ne(EIA), "inventory"].isna().all()
        assert len(frame.query("event == @EIA")) == 770
        eia = frame.query("event == @EIA and actual.notna()", engine="python")
        assert len(eia) == 458 and eia.reference_date.is_unique
        assert eia.event_date.ne(pd.Timestamp("2019-07-03")).all()
        close_pos = calendar.searchsorted(frame.event_date)
        np.testing.assert_array_equal(frame.pre_end, calendar[close_pos - 1])
        valid = frame.first_origin.notna()
        post = frame.loc[valid]
        begin = calendar.get_indexer(post.first_origin)
        np.testing.assert_array_equal(calendar[begin + 1], post.first_end)
        values = quotes.return_pct.to_numpy()
        np.testing.assert_allclose(values[begin + 1], post.first_return)
        assert post.first_origin.gt(post.event_date).all()
        assert post.first_origin.ge(post.source_available).all()
        for h in (1, 5, 10, 20):
            used = post[f"post_{h}"].notna().to_numpy()
            seq = begin[used, None] + np.arange(1, h + 1)
            np.testing.assert_allclose(
                (values[seq] ** 2).mean(axis=1), post.loc[used, f"post_{h}"], atol=1e-8
            )
            np.testing.assert_array_equal(
                calendar[seq[:, -1]], post.loc[used, f"end_{h}"]
            )
        for (event, period), part in frame.groupby(["event", "period"]):
            line = recorded.query(
                "asset == @asset and event == @event and period == @period"
            ).iloc[0]
            assert line.recorded == len(part) and line.h5 == part.post_5.notna().sum()
            overlap = (part.first_origin <= part.end_5.shift()).sum()
            assert line.overlapping_h5 == overlap
        eligible = frame.prior_available.notna()
        assert (
            frame.loc[eligible, "prior_available"]
            .lt(frame.loc[eligible, "event_date"])
            .all()
        )
        n += len(frame)
    return n


def data_perturbations():
    d = news_source()
    cutoff = pd.Timestamp("2022-01-01")
    origins = pd.Series(native_quotes("Brent").index)
    later = origins.ge(cutoff)
    perturbed = d.copy()
    perturbed.loc[d.news_available.ge(cutoff), ["conflict", "threat"]] = 9999
    a, b = [news_features(origins, source) for source in (d, perturbed)]
    pd.testing.assert_frame_equal(a.loc[~later], b.loc[~later])
    not_observed = a.news_day.map(d.set_index("news_day").complete_eight_window_day).eq(
        False
    )
    assert a.loc[not_observed, ["conflict", "threat"]].isna().all().all()
    assert (
        a.loc[a.news_available.notna(), "news_available"]
        .lt(origins[a.news_available.notna()])
        .all()
    )
    r = events().query("event == @EIA")
    shifted = r.copy()
    shifted.loc[r.source_available.ge(cutoff), "inventory"] = 9999
    frame, updated = [release_features(origins, values) for values in (r, shifted)]
    pd.testing.assert_frame_equal(frame.loc[~later], updated.loc[~later])
    observed = frame.release_available.notna()
    assert frame.loc[observed, "release_available"].le(origins.loc[observed]).all()
    return int((~later).sum())


def verify_forecasts():
    paths = pd.read_csv(
        LOCAL / "forecast_paths.csv", parse_dates=["date", "origin", "target_end"]
    )
    scores = pd.read_csv(OUT / "forecast_scores.csv").set_index(
        ["asset", "horizon", "case", "model", "group", "period"]
    )
    fits = pd.read_csv(OUT / "forecast_fits.csv", parse_dates=["fit_cutoff"])
    assert fits.fit_cutoff.max() < pd.Timestamp("2016-01-01")
    assert paths.prediction.gt(0).all()
    keys = ["asset", "horizon", "case"]
    for (asset, h, case), f in paths.groupby(keys):
        native = native_quotes(asset)
        base = f.drop_duplicates(["date"]).reset_index(drop=True)
        assert len(f) % len(base) == 0
        start = native.index.get_indexer(base.origin)
        end = native.index[start + h]
        np.testing.assert_array_equal(end, base.target_end)
        np.testing.assert_allclose(
            (
                native.return_pct.to_numpy()[start[:, None] + np.arange(1, h + 1)] ** 2
            ).mean(axis=1),
            base.actual,
            atol=1e-8,
        )
        for (model, group), fit in f.groupby(["model", "group"]):
            matched = ["date", "origin", "target_end", "actual", "native_row", "split"]
            pd.testing.assert_frame_equal(
                fit[matched].reset_index(drop=True), base[matched]
            )
            for period, mask in period_masks(fit).items():
                if not mask.any():
                    continue
                actual, pred = fit.loc[mask, ["actual", "prediction"]].to_numpy().T
                sq = ((actual - pred) ** 2).mean()
                verified = [
                    len(pred),
                    (np.log(pred) + actual / pred).mean(),
                    sq,
                    np.sqrt(sq),
                    np.abs(actual - pred).mean(),
                ]
                stored = scores.loc[(asset, h, case, model, group, period)]
                np.testing.assert_allclose(
                    stored[["n", "qlike", "mse", "rmse", "mae"]].to_numpy(float),
                    verified,
                    rtol=2e-9,
                    atol=1e-9,
                )
    return paths


def verify_bootstrap(paths):
    d = pd.read_csv(OUT / "paired_forecasts.csv")
    row = d.query(
        "asset == 'Brent' and horizon == 5 and case == 'inventory' and model == 'Ridge' "
        "and base == 'F5' and extended == 'F5 plus first print' and period == 'validation'"
    ).iloc[0]
    b = paths.query(
        "asset == 'Brent' and horizon == 5 and case == 'inventory' "
        "and model == 'Ridge' and split == 'validation'"
    )
    q = b.pivot(index="date", columns="group", values="prediction")
    y = b.drop_duplicates("date").set_index("date").loc[q.index, "actual"]
    a, z = q[row.base], q[row.extended]
    delta = (np.log(z) + y / z) - (np.log(a) + y / a)
    segments = q.index.to_series().diff().dt.days.gt(35).cumsum()
    random = np.random.default_rng(int(row.seed))
    totals = np.zeros(4000)
    for _, values in delta.groupby(segments):
        values = values.to_numpy()
        block = min(len(values), int(row.block))
        full, last = divmod(len(values), block)
        indices = random.integers(
            0, len(values) - block + 1, size=(4000, full + bool(last))
        )
        totals += values[indices[:, :full, None] + np.arange(block)].sum(axis=(1, 2))
        if last:
            totals += values[indices[:, -1, None] + np.arange(last)].sum(axis=1)
    draws = totals / len(delta)
    check_p = (
        1 + np.count_nonzero(np.abs(draws - delta.mean()) >= abs(delta.mean()))
    ) / 4001
    np.testing.assert_allclose(
        [row.delta, row.lo, row.hi, row.p],
        [delta.mean(), *np.quantile(draws, (0.025, 0.975)), check_p],
        atol=1e-10,
    )
    h = pd.read_csv(OUT / "principal_tests.csv")
    assert len(h) == 6 and d.draws.eq(4000).all()
    np.testing.assert_allclose(h.holm_p, multipletests(h.p, method="holm")[1])


def verify_transitions():
    fits = pd.read_csv(OUT / "transition_fits.csv", parse_dates=["fit_end"])
    assert len(fits) == 4 and fits.fit_end.max() <= pd.Timestamp("2015-12-31")
    scores = pd.read_csv(OUT / "transition_forecasts.csv").set_index(
        ["asset", "case", "period", "model"]
    )
    assert len(scores) == 24 and not scores.index.has_duplicates
    np.testing.assert_allclose(scores.rmse, np.sqrt(scores.mse), rtol=2e-10)
    paired = pd.read_csv(OUT / "transition_paired.csv")
    for row in paired.itertuples():
        base = scores.loc[row.asset, row.case, row.period, row.base]
        new = scores.loc[row.asset, row.case, row.period, row.extended]
        assert base.n == new.n == row.n
        np.testing.assert_allclose(new.qlike - base.qlike, row.delta, atol=1e-10)
    return len(paired), archived_inventory()


def verify_figures():
    from figures23 import inventory, forecast

    rows = pd.read_csv(OUT / "figure_index.csv")
    assert len(rows) == 14 and rows.groupby("figure").size().eq(2).all()
    for r in rows.itertuples():
        path = ROOT / r.file
        digest = (
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if path.suffix == ".svg"
            else sha256(path)
        )
        assert digest == r.sha256 and (OUT / r.source).is_file()
    fig, source = inventory()
    d = pd.read_csv(OUT / source).query(
        "asset == 'Brent' and period == 'all' and sign == '-1'"
    )
    np.testing.assert_allclose(
        np.asarray(fig.axes[0].lines[0].get_ydata(), dtype=float),
        d[["pre", "post"]].iloc[0].to_numpy(float),
    )
    fig, source = forecast()
    d = pd.read_csv(OUT / source).query(
        "horizon == 5 and case == 'inventory' and model == 'Ridge' "
        "and period == 'validation' and extended == 'F5 plus first print' and base == 'F5'"
    )
    np.testing.assert_allclose(
        np.asarray(fig.axes[0].lines[0].get_xdata(), dtype=float),
        d.set_index("asset").loc[list(ASSETS), "delta"],
    )
    return len(rows)


def main():
    paired, archived = verify_transitions()
    checks = [
        (
            "Sources and previous research files",
            f"{provenance()} approved input checksums; {preservation():,} baseline files",
        ),
        (
            "Stage 21 and 22 replay",
            "Both existing eight-check verifiers executed against their original baseline",
        ),
        (
            "Event counts, duplication, native intervals, first prints and preceding regimes",
            f"{verify_events():,} aligned asset-event records",
        ),
        (
            "Availability and future-data perturbation",
            f"{data_perturbations():,} earlier origins unchanged by future raw release and news perturbations; forecast fit perturbations in forecast runner",
        ),
        (
            "GDELT rolling features and archived stress forecasts",
            "Original and corrected archive rebuilt and principal quarterly forecasts refit",
        ),
        (
            "Transition scores and archived inventory evidence",
            f"{paired} new transition score contrasts and {archived} Stage 19 pairs checked",
        ),
    ]
    assert pd.read_csv(OUT / "prior_verification_replay.csv").checks.tolist() == [8, 8]
    gdelt = pd.read_csv(OUT / "gdelt_replay.csv")
    assert gdelt.groupby("stage").n.sum().to_dict() == {"11b": 19962, "11b1": 12948}
    assert gdelt.max_probability_error.max() < 2e-5
    paths = verify_forecasts()
    verify_bootstrap(paths)
    checks.extend(
        [
            (
                "Forecast target reconstruction and all metric tables",
                f"{len(paths):,} matched forecast rows, native outcomes and frozen cutoffs",
            ),
            (
                "Paired uncertainty and multiplicity",
                "Independent 4,000-draw event-frequency QLIKE interval and six Holm p-values",
            ),
            (
                "PNG and SVG exports and numerical sources",
                f"{verify_figures()} figure files with independently checked source values",
            ),
        ]
    )
    save(
        pd.DataFrame(
            [dict(check=key, detail=detail, status="pass") for key, detail in checks]
        ),
        "verification",
    )
    for key, detail in checks:
        print(f"{key}: {detail}", flush=True)


if __name__ == "__main__":
    main()
