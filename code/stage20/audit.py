"""Verify rolling inputs, timing, estimators, forecasts and the published evidence."""

import argparse
import hashlib
import importlib.util
import json

from fit import BOTH, Layout, arrays, fetch, fingerprint, items, model_id, sample
from prepare import BASELINE, FRESH, LOCAL, OILS, OUT, ROOT, git, market_inputs, save, save_json, variants
from connectedness import gfevd
from design import histories
from scorecards import EVALUATED, random_seed
from inference import draw
from refit import recovery_draw
from summarize import predict
from training_window import build as build_post_crisis

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

STAGE19_AUDIT = importlib.util.spec_from_file_location("stage19_audit", ROOT / "code/stage19/verify.py")
stage19 = importlib.util.module_from_spec(STAGE19_AUDIT)
STAGE19_AUDIT.loader.exec_module(stage19)


def read(name, local=False, **kwargs):
    return pd.read_csv((LOCAL if local else OUT) / f"{name}.csv", low_memory=False, **kwargs)


def rolling_audit():
    returns, starts, _, _, native = market_inputs()
    variables = dict(zip(
        returns.columns[:6],
        ["brent", "wti", "henry_hub", "heating_oil_spot", "xle_adjusted_close", "spy_nav_total"],
    ))
    availability = {asset: native.loc[native.variable.eq(field)].set_index("observation_date").available_date
                    for asset, field in variables.items()}
    windows = read("connectedness_windows", True, parse_dates=["date", "window_start", "available", "window_start_origin"])
    counts = 0
    with np.load(LOCAL / "six_fevd.npz") as archive:
        matrix = archive["theta"]
        matrix_dates = pd.Index(archive["dates"])
        assets = list(archive["markets"])
    six = windows.loc[windows.variant.eq("six") & windows.stable].set_index("date").loc[matrix_dates]
    norm_error = float(np.abs(matrix.sum(axis=-1) - 1).max())
    scaled = 100 * matrix / len(assets)
    diagonal = np.diagonal(scaled, axis1=1, axis2=2)
    received = scaled.sum(axis=2) - diagonal
    sent = scaled.sum(axis=1) - diagonal
    evidence = []
    diffs = [np.abs(received.sum(axis=1) - six.tci).max()]
    for i, asset in enumerate(assets):
        diffs.extend(np.abs(six[f"{k}_{asset}"] - value).max() for k, value in
                     (("from", received[:, i]), ("to", sent[:, i]), ("net", sent[:, i]-received[:, i])))
        if asset in OILS:
            energy = [j for j, a in enumerate(assets) if a in {*OILS, "Henry Hub", "Heating oil"} and a != asset]
            diffs.extend([
                np.abs(scaled[:, i, assets.index("XLE")] - six[f"xle_{asset}"]).max(),
                np.abs(scaled[:, i, energy].sum(axis=1) - six[f"commodities_{asset}"]).max(),
            ])
    for name, (frame, width, proxy) in variants(returns, starts).items():
        group = windows.loc[windows.variant.eq(name)].reset_index(drop=True)
        pd.testing.assert_index_equal(pd.DatetimeIndex(group.date, name="date"), frame.index[width-1:])
        if list(group.window_start) != list(frame.index[:len(group)]):
            raise AssertionError(f"Incorrect rolling window endpoints for {name}")
        quote_origin = starts.loc[frame.index, list(frame)]
        if not (quote_origin.nunique(axis=1).eq(1).all()
                and list(quote_origin.iloc[:len(group), 0]) == list(group.window_start_origin)):
            raise AssertionError(f"Nonidentical native source intervals for {name}")
        all_dates = [
            availability[asset].reindex(quote_dates).to_numpy()
            for asset in frame for quote_dates in (frame.index, quote_origin[asset])
        ]
        latest = np.max(np.array(all_dates, dtype="datetime64[D]"), axis=0)
        expected = np.max(np.lib.stride_tricks.sliding_window_view(latest, width), axis=1)
        np.testing.assert_array_equal(group.available.to_numpy(dtype="datetime64[D]"), expected)
        stable = group.loc[group.stable]
        assert stable.spectral_radius.lt(1).all() and stable.min_cov_eigenvalue.gt(0).all()
        assert stable.max_row_error.lt(1e-10).all() and stable.condition.lt(1e10).all()
        counted = stable.index.to_numpy()
        for index in counted[np.linspace(0, len(counted)-1, 21, dtype=int)]:
            raw = frame.iloc[index:index+width].to_numpy(float)
            arr = np.abs(raw) if proxy == "absolute" else raw**2
            # Independent, unstandardized OLS and response sum. Positive
            # rescaling of each series leaves the generalized shares invariant.
            design = np.c_[np.ones(len(arr)-1), arr[:-1]]
            coef = np.linalg.pinv(design) @ arr[1:]
            sigma = np.cov((arr[1:] - design @ coef).T)
            transition = coef[1:].T
            response = np.stack([np.linalg.matrix_power(transition, h) @ sigma for h in range(10)])
            shares = (response**2).sum(axis=0) / np.diag(sigma)[None, :]
            shares /= shares.sum(axis=1, keepdims=True)
            n = len(frame.columns)
            tci = 100*(1-np.eye(n))*shares/n
            np.testing.assert_allclose(tci.sum(), group.loc[index, "tci"], atol=1e-8, rtol=0)
            if name == "six":
                np.testing.assert_allclose(shares, matrix[matrix_dates.get_loc(group.loc[index, "date"])], atol=1e-10)
            counts += 1
        if name.startswith("without_"):
            target = name.split("_")[1].title() if name.endswith("brent") else "WTI"
            target_index = assets.index(target)
            subset = [j for j in range(len(assets)) if j != target_index]
            pruned = matrix[:, subset][:, :, subset]
            pruned /= pruned.sum(axis=2, keepdims=True)
            tci_pruned = 100*(1 - np.trace(pruned, axis1=1, axis2=2)/len(subset))
            gap = np.abs(tci_pruned-stable.tci.to_numpy())
            assert gap.max() > 0.1
            evidence.append(dict(market=target, fixture="refit versus pruned and row-renormalized FEVD",
                                 n=len(gap), mean_abs_tci_difference=gap.mean(), max_abs_tci_difference=gap.max()))
    assert norm_error < 1e-10 and max(diffs) < 1e-8
    assert np.abs((sent-received).sum(axis=1)).max() < 1e-10
    # Grid-level perturbation: change only future oil observations and prove
    # that the historical rolling slice feeding a pre-shock forecast is fixed.
    common = variants(returns, starts)["six"][0]
    input_days = common.index
    for oil in OILS:
        shock = 3200
        original = np.ascontiguousarray(common.abs().to_numpy())
        modified = original.copy()
        modified[shock:, assets.index(oil)] += 8
        past = gfevd(original[shock-252:shock])[0]
        earlier = gfevd(modified[shock-252:shock])[0]
        changed = gfevd(modified[shock-251:shock+1])[0]
        current = gfevd(original[shock-251:shock+1])[0]
        np.testing.assert_array_equal(original[shock-252:shock], modified[shock-252:shock])
        np.testing.assert_allclose(past, earlier, atol=1e-13, rtol=0)
        assert np.max(np.abs(changed-current)) > 1e-5
        keep = [i for i, asset in enumerate(assets) if asset != oil]
        a = gfevd(original[shock-251:shock+1, keep])[0]
        b = gfevd(modified[shock-251:shock+1, keep])[0]
        np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)
        gap = abs(100*(np.trace(changed)-np.trace(current))/len(assets))
        evidence.append(dict(market=oil, fixture="target-only future perturbation at first affected window",
                             n=1, mean_abs_tci_difference=gap, max_abs_tci_difference=gap, window_end=input_days[shock]))
    save(pd.DataFrame(evidence), "feedback_diagnostics")
    return windows, [
        ("Rolling VAR and independent generalized FEVD", True, f"{len(windows):,} window ledgers and {counts} independent OLS/GFEVD checks"),
        ("FEVD orientation, normalization and directional net arithmetic", True, f"maximum arithmetic error {max(diffs):.3g}"),
        ("Stage 18 replay and five-market re-estimation", read("window_reproduction").replay_max_error.dropna().max() < 1e-8,
         "All archived variants replayed and both five-market VARs independently recovered on matched windows"),
        ("Publication timing across all markets", True, "Both quote endpoints checked for every return in every VAR window"),
        ("Target-return feedback and future-perturbation fixture", True, "Past matrices identical, later full-system matrices change, five-market matrices invariant to target-only shocks"),
    ]


def timing_audit(windows):
    panel = read("connectedness_predictors", True, parse_dates=["date", "origin", "own_end"])
    futures = histories()
    tested = 0
    variants = {"s": "six", "lag": "six", "four": "four", "four_matched": "four_matched",
                "short126": "short126", "long500": "long500", "squared": "squared"}
    for oil, p in panel.groupby("market"):
        base = futures[oil].set_index("date").loc[p.date]
        np.testing.assert_allclose(p.y, base.y, atol=1e-13)
        np.testing.assert_array_equal(p.origin.to_numpy(), base.origin.to_numpy())
        assert p.origin.lt(p.date).all() and p.own_end.dropna().lt(p.loc[p.own_end.notna(), "origin"]).all()
        for tag in ("vix", "ovx", "gpr", "production"):
            mask = p[tag].notna()
            assert pd.to_datetime(p.loc[mask, f"{tag}_avail"]).le(p.loc[mask, "origin"]).all()
        for tag, variant in {**variants, "external": f"without_{oil.lower()}"}.items():
            good = windows.loc[windows.variant.eq(variant) & windows.stable].sort_values(["available", "date"])
            ends = good.date.to_numpy(dtype="datetime64[D]")
            dates = good.available.to_numpy(dtype="datetime64[D]") + np.timedelta64(int(tag == "lag"), "D")
            origin = p.origin.to_numpy(dtype="datetime64[D]")
            loc = dates.searchsorted(origin, side="left") - 1
            age = (origin - ends[loc]).astype(int)
            eligible = (loc >= 0) & (age <= FRESH)
            np.testing.assert_array_equal(eligible, p[tag].notna().to_numpy())
            mask = p[tag].notna()
            np.testing.assert_allclose(p.loc[mask, tag], good.tci.to_numpy()[loc[eligible]], atol=2e-12)
            for key, eq in (("date", ends), ("available", good.available.to_numpy(dtype="datetime64[D]")),
                            ("eligible_on", dates), ("window_start", good.window_start.to_numpy(dtype="datetime64[D]")),
                            ("window_start_origin", good.window_start_origin.to_numpy(dtype="datetime64[D]"))):
                np.testing.assert_array_equal(pd.to_datetime(p.loc[mask, f"{tag}_{key}"]).to_numpy(dtype="datetime64[D]"),
                                              eq[loc[eligible]])
            assert (age[eligible] >= 1).all()
            assert (ends[loc[eligible]] < origin[eligible]).all()
            tested += len(p)
    return [("Native forecast origins, training references, latest availability and freshness", True,
             f"{tested:,} predictor-origin cells independently rejoined; oil return histories independently recovered")]


def independent_path(y, x, layout, theta):
    p = np.clip(expit(x @ theta[: 2*layout.k].reshape(2, layout.k).T), 1e-12, 1-1e-12)
    mu, log_variance, persistence, arch_share = layout.expanded(theta)[2*layout.k:2*layout.k+8].reshape(2, 4).T
    reference = np.exp(log_variance)
    h = reference.copy()
    nu = 2 + np.exp(theta[-1])
    total = 0.0
    out = []
    posterior = 0.0
    for i, ret in enumerate(y):
        a, b = p[i]
        if i:
            h = (1-persistence)*reference + persistence*(arch_share*(y[i-1]-mu)**2 + (1-arch_share)*h)
            prior = (1-posterior)*a + posterior*b
        else:
            prior = a/(a+(1-b))
        density = t.pdf(ret, df=nu, loc=mu, scale=np.sqrt(h*(nu-2)/nu))
        joint = np.array([1-prior, prior])*density
        marginal = joint.sum()
        posterior = joint[1]/marginal
        total += np.log(marginal)
        out.append([prior, posterior, *h])
    return total, np.asarray(out)


def fits_audit():
    cases = {case.name: case for case in EVALUATED}
    specs = [row for row in items() if row["sample"] in cases] + build_post_crisis()
    forecasts = read("forecast_comparison").set_index(["market", "sample", "model", "split"])
    indexed = read("training_model_comparison").set_index(["market", "sample", "model"])
    max_error = 0.0
    total = 0
    replayed = {}
    for item in specs:
        assert item["status"] == "valid"
        oil, name, model = (item[key] for key in ("market", "sample", "model"))
        frame = sample(oil, cases[name])
        expected_segment = np.cumsum(np.r_[True, (np.diff(frame.native_row) != 1) |
                          (frame.origin.iloc[1:].to_numpy() != frame.date.iloc[:-1].to_numpy())])
        np.testing.assert_array_equal(frame.segment, expected_segment)
        train = frame.loc[frame.split.eq("training")]
        fit = fetch(item)
        layout = Layout(item["kind"], tuple(item["terms"]), item["family"] == "T")
        y, x, cuts, scale = arrays(train, layout.terms)
        key = fingerprint(layout, train, y, x, cuts, scale)
        if name == "start2010":
            key = hashlib.sha256(key.encode() + (ROOT / "code/stage20/training_window.py").read_bytes()).hexdigest()
        assert key == item["cache"] == fit["fingerprint"] and scale == fit["scaling"]
        theta = np.asarray(fit["best"]["theta"])
        ll, _, _ = layout.likelihood(y, x, theta, cuts)
        summary = indexed.loc[(oil, name, model)]
        np.testing.assert_allclose([ll, 2*len(theta)-2*ll, np.log(len(y))*len(theta)-2*ll],
                                   [summary.ll, summary.aic, summary.bic], atol=1e-8)
        assert ll <= 0 and summary.projected_gradient <= 8e-5
        path, _, reference, df = predict(layout, frame, theta, fit["scaling"])
        assert reference[0] <= reference[1] and np.isfinite(path.qlike).all()
        moments = (1-path.state_prior)*(path.variance_low + layout.expanded(theta)[2*layout.k]**2)
        moments += path.state_prior*(path.variance_high + layout.expanded(theta)[2*layout.k+4]**2)
        np.testing.assert_allclose(path.second_moment, moments, atol=1e-11)
        assert (path[["state_prior", "state_filtered", "high_to_high", "low_to_high", "pit"]].ge(0)
                & path[["state_prior", "state_filtered", "high_to_high", "low_to_high", "pit"]].le(1)).all().all()
        for split, group in path.groupby("split"):
            assert int(forecasts.loc[(oil, name, model, split), "n"]) == len(group)
            log_loss = np.mean(np.log(moments.loc[group.index]) + group.y**2 / moments.loc[group.index])
            max_error = max(max_error, abs(log_loss - forecasts.loc[(oil, name, model, split), "qlike"]))
        if name == "ovx" and item["family"] == "T" and item["tag"] in {"VO", "VOS"}:
            replayed[(oil, item["kind"], item["tag"])] = path
            yy, zz, cc, _ = arrays(frame, layout.terms, scale)
            for a, b in zip(cc[:-1], cc[1:]):
                b = min(a+6, b)
                independent, raw = independent_path(yy[a:b], zz[a:b], layout, theta)
                np.testing.assert_allclose(raw, path.iloc[a:b][["state_prior", "state_filtered", "variance_low", "variance_high"]],
                                           atol=1e-8, rtol=1e-8)
                np.testing.assert_allclose(independent, -path.nls.iloc[a:b].sum(), atol=1e-9)
            target = cuts[-1]//2
            perturbed = frame.copy()
            perturbed.loc[perturbed.index >= target, "y"] += 9
            new, *_ = predict(layout, perturbed, theta, scale)
            columns = ["state_prior", "second_moment", "conditional_variance"]
            np.testing.assert_array_equal(path.loc[:target, columns], new.loc[:target, columns])
            np.testing.assert_array_equal(path.loc[:target-1, "state_filtered"], new.loc[:target-1, "state_filtered"])
        total += len(path)
    nested = read("nested_tests")
    error = nested.restricted_embedding_error.abs().max()
    assert error < 1e-8 and nested.lr.min() >= -0.002
    assert max_error < 1e-9
    return replayed, [
        ("Training-only scaling, convergence, cache fingerprints and matched sample resets", True,
         f"{len(specs)} independently replayed cells and {total:,} fitted or sequential rows"),
        ("Likelihood, nested zero-slope recovery, forecast moments and scores", True,
         f"{len(nested)} comparisons; maximum nesting error {error:.3g}; maximum score discrepancy {max_error:.3g}"),
        ("Independent Hamilton filtering and variance recursions on observed fixtures", True,
         "Both oil markets and both Student-t model families checked at every observed primary segment start"),
        ("Earlier predicted probabilities and moments under changed future returns", True,
         "Forecasts through the perturbed return's origin and filtered probabilities through the preceding date are identical"),
    ]


def forecast_files(paths):
    use = ["date", "origin", "sample", "market", "model", "kind", "tag", "family", "split", "y",
           "output_type", "parameter_fit_end", "state_prior", "state_filtered", "second_moment", "qlike"]
    retained = []
    count = 0
    for data in pd.read_csv(LOCAL / "forecasts.csv", chunksize=120000, usecols=use, parse_dates=["date", "origin", "parameter_fit_end"]):
        count += len(data)
        assert data.date.gt(data.origin).all()
        sequential = data.output_type.eq("sequential")
        assert sequential.eq(data.split.ne("training")).all()
        assert data.loc[sequential, "origin"].ge(data.loc[sequential, "parameter_fit_end"]).all()
        np.testing.assert_allclose(data.qlike, np.log(data.second_moment) + data.y**2/data.second_moment, atol=1e-9)
        retained.append(data.loc[data["sample"].eq("ovx") & data.family.eq("T") & data.tag.isin(["VO", "VOS"])])
    selected = pd.concat(retained, ignore_index=True)
    for key, group in selected.groupby(["market", "kind", "tag"]):
        correct = paths[key]
        np.testing.assert_array_equal(group.date.to_numpy(), correct.date.to_numpy())
        np.testing.assert_array_equal(group.origin.to_numpy(), correct.origin.to_numpy())
        cols = ["state_prior", "state_filtered", "second_moment", "qlike"]
        np.testing.assert_allclose(group[cols], correct[cols], atol=1e-11, rtol=1e-11)
    assert count == int(read("forecast_comparison").n.sum())
    return [("Reusable files, fitted versus sequential flags and stored forecasts", True,
             f"{count:,} saved rows checked; all primary paths matched by origin and value")]


def comparisons_audit(paths):
    table = read("paired_loss_intervals")
    for oil in OILS:
        for kind in BOTH:
            first, second = (paths[oil, kind, tag].query("split == 'validation'").reset_index(drop=True) for tag in ("VO", "VOS"))
            pd.testing.assert_frame_equal(first[["date", "origin", "segment", "y"]], second[["date", "origin", "segment", "y"]])
            difference = second.qlike-first.qlike
            cut = (first.segment.ne(first.segment.shift()) | first.origin.ne(first.date.shift())).cumsum()
            ref, ext = (model_id(kind, tag, "T") for tag in ("VO", "VOS"))
            row = table.query("market == @oil and sample == 'ovx' and restricted_model == @ref and extended_model == @ext and split == 'validation' and metric == 'QLIKE' and block_length == 20").iloc[0]
            rng = np.random.default_rng(random_seed(oil, "ovx", ref, ext, "validation", "QLIKE", 20))
            total = np.zeros(4000)
            for _, group in difference.groupby(cut):
                block = min(len(group), 20)
                full, tail = divmod(len(group), block)
                starts = rng.integers(0, len(group)-block+1, (4000, full+bool(tail)))
                d = group.to_numpy()
                total += d[starts[:, :full, None]+np.arange(block)].sum(axis=(1, 2))
                if tail:
                    total += d[starts[:, -1, None]+np.arange(tail)].sum(axis=1)
            interval = np.quantile(total/len(difference), [0.025, 0.975])
            np.testing.assert_allclose([row.ci_low, row.ci_high], interval, atol=1e-11)
            np.testing.assert_allclose(row.difference, difference.mean(), atol=1e-11)
    agreement = read("state_agreement")
    np.testing.assert_allclose(agreement.aligned, np.maximum(agreement.direct, 1-agreement.direct), atol=1e-14)
    assert agreement.direct.lt(0.5).eq(agreement.optimal_alignment.eq("swap second")).all()
    contrast = read("transition_contrasts").pivot(index=["market", "sample", "model", "factor"], columns="contrast", values="change_pp")
    np.testing.assert_allclose(contrast.entry, -contrast.stay_low)
    np.testing.assert_allclose(contrast.persistence, -contrast.exit)
    main = read("primary_conditional_tests")
    draws = read("bootstrap_draws")
    recovery = read("bootstrap_recovery_draws")
    for row in main.itertuples():
        records = recovery if row.kind == "MG" else draws
        all_rows = records.loc[records.market.eq(row.market) & records.kind.eq(row.kind) & records.test.eq("total") & records.included_final]
        selected = all_rows.loc[all_rows.valid]
        assert len(all_rows) == row.attempted and len(selected) == row.valid
        assert len(all_rows)-len(selected) == row.failed
        if np.isfinite(row.p_conditional):
            k = selected.lr.ge(row.observed_lr - 1e-10).sum()
            assert k == row.exceedances and row.valid >= 49
            np.testing.assert_allclose(row.p_conditional, (1+k)/(1+len(selected)))
    np.testing.assert_allclose(
        main.holm_conditional_upper.fillna(1),
        multipletests(main.p_conditional.fillna(1), method="holm")[1],
    )
    for row, fn in ((draws.query("market == 'Brent' and kind == 'MS' and test == 'total' and valid").iloc[0], draw),
                    (recovery.query("market == 'Brent' and valid").iloc[0], recovery_draw)):
        replay = fn(((row.market, row.kind, row.test), int(row.draw)))
        assert replay["valid"]
        np.testing.assert_allclose(replay["lr"], row.lr, atol=1e-7)
    effect = read("bootstrap_effects")
    assert effect.loc[effect.valid.lt(49), ["ci_low", "ci_high"]].isna().all().all()
    recovery_effects = read("effect_recovery")
    effect_draws = read("effect_recovery_draws")
    reported = read("transition_contrasts").query(
        "sample == 'ovx' and family == 'T' and kind == 'MG' and tag == 'VOS' and factor == 's'"
    ).set_index(["market", "contrast"])
    for row in recovery_effects.itertuples():
        eligible = effect_draws.loc[effect_draws.market.eq(row.market) & effect_draws.included]
        valid = eligible.loc[eligible.valid]
        assert len(eligible) == row.attempts and len(valid) == row.valid
        assert row.total_attempted == row.cap and len(eligible) - len(valid) == row.failed
        if row.valid >= 49:
            np.testing.assert_allclose([row.ci_low, row.ci_high], valid[row.contrast].quantile([0.025, 0.975]), atol=1e-10)
            final = reported.loc[(row.market, row.contrast)]
            np.testing.assert_allclose([final.ci_low, final.ci_high], [row.ci_low, row.ci_high])
        else:
            assert pd.isna(row.ci_low) and pd.isna(row.ci_high)
    return [
        ("Matched forecast losses and independent moving-block resampling", True, "Explicit-index 4,000-draw replay of all four primary validation intervals"),
        ("Transition complements and explicit agreement alignment", True, f"{len(contrast)} contrast sets and {len(agreement)} aligned classifications"),
        ("Conditional simulation refits, Monte Carlo denominators and Holm", True,
         f"{len(draws)+len(recovery):,} LR records plus {len(effect_draws)} effect refits; two LR draws replayed"),
    ]


def publishing_audit():
    index = read("figure_index")
    for row in index.itertuples():
        assert hashlib.sha256((ROOT / row.file).read_bytes()).hexdigest() == row.sha256
        assert (OUT / row.source).is_file()
    assert len(index) == 16 and index.groupby("figure").size().eq(2).all()
    chart = read("monthly_connectedness_figure")
    panel = read("connectedness_predictors", True, parse_dates=["date"])
    for oil in OILS:
        for month in ("2018-02-28", "2020-04-30", "2022-03-31"):
            month_sub = pd.Timestamp(month).to_period("M")
            raw = panel.loc[panel.market.eq(oil) & panel.date.dt.to_period("M").eq(month_sub)]
            value = chart.loc[chart.market.eq(oil) & chart.month.eq(month)].iloc[0]
            np.testing.assert_allclose([value.s, value.received, value.external, value.rms],
                                       [raw.s.mean(), raw.received.mean(), raw.external.mean(), np.sqrt(np.mean(raw.y**2))])
    receipt = json.loads((LOCAL / "prework.json").read_bytes())
    assert receipt["commit"] == BASELINE
    for relative, expected in receipt["files"].items():
        with (ROOT / relative).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, relative
    edits = git("diff", "--name-only", BASELINE).splitlines()
    assert all(p.startswith(("code/stage20/", "results/stage20/")) or p in {".gitignore", "REPRODUCIBILITY.md"} for p in edits)
    for stage, count in ((18, 21), (19, 18)):
        audit = pd.read_csv(ROOT / f"results/stage{stage}/verification.csv")
        assert len(audit) == count and audit.status.eq("pass").all()
    return [
        ("Numerical figure sources and PNG/SVG hashes", True, "Eight figure pairs and independent monthly RMS, total, received and external source checks"),
        ("Byte-for-byte prior-stage preservation", True, f"{len(receipt['files']):,} prior files match baseline receipt"),
        ("Stage 18 and 19 prerequisite verification", True, "Both complete verifiers replayed before estimation"),
    ]


def initialize_replay_receipt():
    """Capture only prior files after checking them against the recorded Git tree."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    receipt = LOCAL / "prework.json"
    if receipt.exists():
        return
    edits = git("diff", "--name-only", BASELINE).splitlines()
    allowed = {".gitignore", "REPRODUCIBILITY.md"}
    for name in edits:
        if name not in allowed and not name.startswith(("code/stage20/", "results/stage20/")):
            raise ValueError(f"Prior-stage tracked file differs from the baseline: {name}")
    files = set(git("ls-tree", "-r", "--name-only", BASELINE).splitlines()) - allowed
    for folder in ("data/stage12", "data/stage17", "data/stage18", "data/stage19"):
        files.update(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).rglob("*") if p.is_file())
    hashes = {}
    for name in sorted(files):
        with (ROOT / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    save_json(receipt, dict(commit=BASELINE, replay_checkout=git("rev-parse", "HEAD"), files=hashes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initialize-replay-receipt", action="store_true")
    if parser.parse_args().initialize_replay_receipt:
        initialize_replay_receipt()
        return
    output = list(stage19.fixture())
    windows, checks = rolling_audit()
    output.extend(checks)
    output.extend(timing_audit(windows))
    paths, checks = fits_audit()
    output.extend(checks)
    output.extend(forecast_files(paths))
    output.extend(comparisons_audit(paths))
    output.extend(publishing_audit())
    report = pd.DataFrame(output, columns=["check", "passed", "detail"])
    report["status"] = np.where(report.passed, "pass", "fail")
    save(report.drop(columns="passed"), "verification")
    print(report.to_string(index=False), flush=True)
    if not report.passed.all():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
