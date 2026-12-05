"""Independently audit Stage 18 calculations and preservation of earlier results."""

import hashlib
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from statsmodels.tsa.api import VAR

from analyze import (
    BASELINE,
    DATA,
    FOUR,
    LOCAL,
    MARKETS,
    OUT,
    PERIODS,
    ROOT,
    market_inputs,
    write,
)

CHECKS = []


def check(name, passed, detail):
    CHECKS.append(dict(check=name, status="pass" if passed else "fail", detail=detail))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(name, dates=(), local=False):
    return pd.read_csv(
        (LOCAL if local else OUT) / f"{name}.csv",
        low_memory=False,
        parse_dates=list(dates),
    )


def preserve():
    receipt = LOCAL / "prework.json"
    changed = []
    skipped = {".gitignore", "REPRODUCIBILITY.md"}
    if receipt.exists():
        bundle = json.loads(receipt.read_bytes())
        items = {
            name: digest
            for name, digest in bundle["files"].items()
            if name not in skipped
        }
        changed = [
            name
            for name, digest in items.items()
            if not (ROOT / name).is_file() or sha(ROOT / name) != digest
        ]
        check(
            "All existing Stage 1–17 workspace bytes",
            bundle["commit"] == BASELINE and not changed,
            f"{len(items)} pre-existing paths checked against {BASELINE}; changed: {changed}",
        )
    else:
        delta = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                BASELINE,
                "--",
                "code",
                "data",
                "results",
                "thesis",
                "notebooks",
                "archives",
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
        changed = [
            path
            for path in delta
            if not path.startswith(("code/stage18/", "results/stage18/"))
        ]
        check(
            "Earlier tracked results and models",
            not changed,
            f"Differences from recorded baseline: {changed}",
        )
    audits = pd.read_csv(ROOT / "results/stage17/verification.csv")
    check(
        "Stage 17 verification replay",
        len(audits) == 59
        and audits.status.eq("pass").all()
        and audits.check.eq("Rebuild is byte-identical").any(),
        f"{len(audits)} Stage 17 checks and cached rebuild",
    )


def interval_inputs(returns, start, names):
    # Independent interval join on the pair of endpoints, rather than filtering a daily panel.
    aligned = []
    for asset in dict.fromkeys(names):
        rows = pd.DataFrame(
            {"start": start[asset], "end": returns.index, asset: returns[asset]}
        ).dropna()
        aligned.append(rows.set_index(["start", "end"])[asset])
    result = (
        pd.concat(aligned, axis=1, join="inner")
        .reset_index()
        .set_index("end")
        .sort_index()
    )
    return result.rename_axis("date")


def independent_correlations(returns, starts, native):
    full, subsets = read("correlation_full"), read("correlation_by_period")
    table = pd.concat([full, subsets], ignore_index=True)
    identity = ["panel", "period", "alignment", "transform", "method"]
    issues = 0
    for _, group in table.groupby(identity):
        m = group.pivot(index="left", columns="right", values="correlation")
        n = group.pivot(index="left", columns="right", values="n")
        issues += int(
            not np.allclose(m, m.T, equal_nan=True)
            or not np.array_equal(n, n.T)
            or not np.allclose(np.diag(m), 1)
        )
    check(
        "Matrix symmetry, counts and nonconstant diagonals",
        issues == 0,
        f"{table.groupby(identity).ngroups} matrices, {issues} mismatches",
    )
    four, six = (
        interval_inputs(returns, starts, universe) for universe in (FOUR, MARKETS)
    )
    coverage = read("sample_coverage")
    correct = bool(
        len(four) == 4712 and len(six) == 4649 and six.index.isin(four.index).all()
    )
    for name in ("Stage 17 six exact intervals", "Stage 17 four exact intervals"):
        frame = six if "six" in name else four
        for period, (a, b) in PERIODS.items():
            n = len(frame.loc[a:b])
            correct &= (
                coverage.loc[
                    coverage["sample"].eq(name) & coverage.period.eq(period), "n"
                ].iloc[0]
                == n
            )
    check(
        "Independent interval endpoint join",
        correct,
        f"{len(four):,} four-market and {len(six):,} six-market rows",
    )
    compared = 0
    mismatch = 0
    for values in table.loc[
        table.panel.eq("market") & table.left.ne(table.right)
    ].itertuples(index=False):
        if values.left > values.right:
            continue
        if values.alignment == "all_exact_interval":
            frame = six
        elif values.alignment == "pair_exact_interval":
            frame = interval_inputs(returns, starts, [values.left, values.right])
        else:
            frame = returns
        a, b = PERIODS[values.period]
        pair = frame.loc[a:b, [values.left, values.right]].dropna().to_numpy()
        if values.transform == "absolute":
            pair = np.abs(pair)
        elif values.transform == "squared":
            pair = pair**2
        if values.method == "pearson":
            r = pearsonr(pair[:, 0], pair[:, 1]).statistic
        else:
            r = spearmanr(pair[:, 0], pair[:, 1]).statistic
        compared += 1
        mismatch += int(len(pair) != values.n or abs(r - values.correlation) > 1e-10)
    check(
        "Independent Pearson, Spearman and pair counts",
        mismatch == 0,
        f"{compared} unique market cells across periods, scales and samples",
    )
    risk = native.loc[native.variable.isin(["vix", "ovx", "gpr_original"])].pivot(
        index="observation_date", columns="variable", values="value"
    )
    design = (
        interval_inputs(returns, starts, ["Brent", "WTI", "XLE"])[
            ["Brent", "WTI", "XLE"]
        ]
        .abs()
        .join(risk)
        .dropna()
    )
    lookup = {
        "Brent |r|": "Brent",
        "WTI |r|": "WTI",
        "XLE |r|": "XLE",
        "GPR": "gpr_original",
        "VIX": "vix",
        "OVX": "ovx",
    }
    result = full.loc[full.panel.eq("risk") & full.alignment.eq("all_exact_interval")]
    equal = True
    for row in result.itertuples(index=False):
        func = pearsonr if row.method == "pearson" else spearmanr
        value = func(design[lookup[row.left]], design[lookup[row.right]]).statistic
        equal &= len(design) == row.n and abs(value - row.correlation) < 1e-10
    check(
        "Risk matrix values on six common dates",
        equal,
        f"{len(result)} independently recomputed cells on {len(design):,} dates",
    )
    return six


def rolling(returns, starts, native):
    values = read("rolling_correlations", ("date", "window_start"))
    risk = native.loc[native.variable.isin(["vix", "ovx"])].pivot(
        index="observation_date", columns="variable", values="value"
    )
    errors, n = 0, 0
    for (left, right, window), group in values.groupby(["left", "right", "window"]):
        if right in {"VIX", "OVX"}:
            pair = (
                returns[left]
                .abs()
                .to_frame()
                .join(risk[right.lower()].rename(right))
                .dropna()
            )
        else:
            pair = interval_inputs(returns, starts, [left, right])
        for row in group.iloc[[0, len(group) // 2, len(group) - 1]].itertuples(
            index=False
        ):
            cut = pair.loc[: row.date].tail(window)
            value = pearsonr(cut[left], cut[right]).statistic
            errors += int(
                len(cut) != window
                or cut.index[0] != row.window_start
                or abs(value - row.correlation) > 1e-9
            )
            n += 1
    check(
        "Rolling trailing windows",
        errors == 0,
        f"{n} endpoints checked with SciPy and backdated windows",
    )


def probability_and_timing(returns, starts, native):
    paths = read("regime_paths", ("date",), local=True)
    occupancy = read("regime_occupancy")
    valid = (
        paths.filtered_high.between(0, 1).all()
        and paths.predicted_high.between(0, 1).all()
    )
    stage16 = paths.model.str.startswith("MG")
    valid &= (
        not paths.loc[stage16].period.eq("later").any()
        and not paths.duplicated(["date", "model", "benchmark"]).any()
    )
    replay = paths.loc[paths.model.eq("M1")].set_index("date")
    maxima = []
    for oil in ("Brent", "WTI"):
        source = (
            ROOT
            / "results/tables"
            / ("05_forecasts.csv" if oil == "Brent" else "06_wti_forecasts.csv")
        )
        archived = (
            pd.read_csv(source, parse_dates=["date"])
            .query("model == 'M1'")
            .set_index("date")
        )
        recovered = replay.loc[replay.benchmark.eq(oil)].reindex(archived.index)
        maxima.append(
            np.max(
                np.abs(recovered.predicted_high - archived.predicted_high_probability)
            )
        )
        maxima.append(
            np.max(
                np.abs(recovered.second_moment - archived.predicted_second_moment_pct2)
            )
        )
    check(
        "Posterior probability coverage and M1 archive replay",
        valid and max(maxima) < 1e-7,
        f"{len(paths):,} posterior rows, max M1 archived prior/moment discrepancy {max(maxima):.3g}",
    )
    rows = read("correlation_by_regime")
    errors = 0
    for row in occupancy.itertuples(index=False):
        p = paths.loc[
            paths.benchmark.eq(row.benchmark) & paths.model.eq(row.model)
        ].set_index("date")
        p = p.loc[slice(*PERIODS[row.period])].filtered_high
        low = p.lt(0.5) if row.threshold == 0.5 else p.le(1 - row.threshold)
        high = p.ge(row.threshold)
        errors += int(
            len(p) != row.n
            or low.sum() != row.low
            or high.sum() != row.high
            or (len(p) - low.sum() - high.sum()) != row.unclassified
        )
    for row in rows.loc[
        rows.state.isin(["low", "high"])
        & rows.method.eq("pearson")
        & rows["transform"].eq("signed")
        & rows.period.eq("full")
    ].itertuples(index=False):
        interval = interval_inputs(
            returns, starts, [row.left, row.right, row.benchmark]
        )
        p = (
            paths.loc[paths.benchmark.eq(row.benchmark) & paths.model.eq(row.model)]
            .set_index("date")
            .filtered_high
        )
        p = p.reindex(interval.index)
        threshold = (
            p.ge(row.threshold)
            if row.state == "high"
            else (p.lt(0.5) if row.threshold == 0.5 else p.le(1 - row.threshold))
        )
        pair = interval.loc[threshold, [row.left, row.right]]
        value = (
            pearsonr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic
            if len(pair) >= 3
            else np.nan
        )
        errors += int(
            len(pair) != row.n
            or not np.isclose(value, row.correlation, atol=1e-10, equal_nan=True)
        )
    check(
        "Regime bins, matched returns and exclusions",
        errors == 0,
        f"{len(occupancy)} occupancy cells and signed full-sample conditional correlations",
    )
    led = read(
        "risk_availability_audit",
        ("date", "return_start", "available_date", "source_date"),
        local=True,
    )
    valid = (
        led.available_date.le(led.return_start)
        & led.source_date.lt(led.return_start)
        & led.return_start.lt(led.date)
    )
    allowed = led.loc[led.factor.eq("WTI term spread"), "date"].max()
    check(
        "Predictors available by the original return start",
        valid.all() and allowed <= pd.Timestamp("2024-04-05"),
        f"{len(led):,} dated predictor-return pairs, futures stop {allowed.date()}",
    )
    prod = read(
        "production_availability_audit",
        ("date", "first_seen", "source_date", "available_date", "target_start"),
        local=True,
    )
    valid = (
        prod.available_date.le(prod.first_seen)
        & prod.first_seen.lt(prod.target_start)
        & prod.target_start.lt(prod.date)
    )
    duplicate = prod.duplicated(["oil", "variable", "field", "date"]).sum()
    check(
        "Native-frequency predictors before next full period",
        valid.all() and duplicate == 0,
        f"{len(prod):,} release-aligned period pairs, {duplicate} duplicate outcomes per specification",
    )
    ts = pd.read_csv(DATA / "etf_action_audit.csv", parse_dates=["date"])
    x = ts.loc[ts.ticker.eq("xle")].set_index("date")
    day = pd.Timestamp("2025-12-05")
    split_gross = 2 * x.at[day, "nav"] / x.nav.shift().at[day]
    adjusted = returns.loc[day, "XLE"]
    check(
        "XLE split, distribution and series separation",
        abs(split_gross - x.at[day, "nav_gross_return"]) < 1e-9
        and abs(adjusted) < 5
        and x.cash_per_share.gt(0).sum() > 50
        and "XLE NAV" in returns,
        "Verified the two-for-one split from raw issuer NAV and checked positive dividends and adjusted closes",
    )
    annual = pd.read_csv(DATA / "annual_crude_extraction_2000_2020.csv")
    annual_fig = read("annual_extraction_figure")
    error = 0
    for label, series in (
        ("World", "world_crude"),
        ("US", "us_crude"),
        ("Fixed OPEC basket", "opec_fixed_crude"),
    ):
        source = native.loc[
            native.variable.eq(series)
            & native.observation_date.dt.year.between(2000, 2020)
        ]
        estimate = source.groupby(source.observation_date.dt.year).apply(
            lambda frame: np.dot(frame.value, frame.reference_period_end.dt.day) / 1000,
            include_groups=False,
        )
        listed = annual.loc[annual.series.eq(series)].set_index("year")
        chart = annual_fig.set_index("year")[label]
        error += int(
            not np.allclose(estimate, listed.million_barrels, atol=1e-7)
            or not np.allclose(estimate / 1000, chart, atol=1e-8)
        )
    check(
        "Production volumes and chart units",
        error == 0,
        "63 annual totals independently recomputed from EIA monthly rates and calendar days",
    )
    return paths


def futures_and_bootstrap(returns, starts):
    wti = pd.read_csv(
        DATA / "wti_contracts.csv", parse_dates=["date", "previous_date"]
    ).set_index("date")
    pair = (
        returns.WTI.to_frame().join(wti[["chained_log_pct", "previous_date"]]).dropna()
    )
    pair = pair.loc[pair.previous_date.eq(starts.WTI)]
    anchor = (
        read("futures_relationships")
        .query(
            "period == 'full' and method == 'pearson' and left == 'WTI spot' and design == 'same interval'"
        )
        .iloc[0]
    )
    prior = np.where(wti.roll, wti.second.shift(), wti.front.shift())
    valid = (prior > 0) & wti.front.to_numpy().__gt__(0)
    # The first delivered row can link to the archived 1999 warm-up quote.
    known = valid & wti.chained_log_pct.notna().to_numpy()
    a = wti.loc["2020-04-20":"2020-04-22"]
    exact = np.allclose(
        np.log(wti.front.to_numpy()[known] / prior[known]) * 100,
        wti.chained_log_pct.to_numpy()[known],
        atol=1e-8,
    )
    check(
        "Futures linked returns, negative prices and matched spot correlation",
        exact
        and a.front.iloc[0] == -37.63
        and a.chained_log_pct.iloc[:2].isna().all()
        and pd.Timestamp("2024-04-05") == wti.index.max()
        and len(pair) == anchor.n
        and abs(pearsonr(pair.WTI, pair.chained_log_pct).statistic - anchor.correlation)
        < 1e-10,
        f"{len(pair)} exact WTI spot and futures return intervals",
    )
    inference = read("statistical_uncertainty")
    anchor = inference.query("comparison == 'XLE signed full' and block == 10").iloc[0]
    values = interval_inputs(returns, starts, ["Brent", "WTI", "XLE"])[
        ["Brent", "WTI", "XLE"]
    ].to_numpy()
    n = len(values)
    rng = np.random.default_rng(int(anchor.seed))
    draws = np.empty(int(anchor.draws))
    for draw in range(len(draws)):
        starts = rng.integers(0, n - 9, size=(n + 9) // 10)
        index = np.concatenate([np.arange(first, first + 10) for first in starts])[:n]
        r = np.corrcoef(values[index], rowvar=False)
        draws[draw] = r[1, 2] - r[0, 2]
    endpoint = np.percentile(draws, [2.5, 97.5])
    m = np.corrcoef(values, rowvar=False)
    check(
        "Reproducible moving-block interval",
        np.allclose(endpoint, [anchor.low_95, anchor.high_95], atol=1e-10)
        and abs(anchor.estimate - (m[1, 2] - m[0, 2])) < 1e-10
        and inference.draws.eq(2000).all()
        and inference.valid_draws.ge(1900).all(),
        f"{len(inference)} intervals; independently replayed 2,000 draws for the paired XLE contrast",
    )


def spillover_checks(six):
    times = read("spillover_timeseries", ("date", "window_start"))
    matrices = read("spillover_matrices")
    column = [
        "period",
        "regime_model",
        "threshold",
        "state",
        "universe",
        "proxy",
        "window",
    ]
    directional = read("spillover_directional")
    err = 0
    for keys, bucket in matrices.groupby(column, dropna=False):
        m = bucket.pivot(index="receiver", columns="shock", values="contribution_pct")
        m = m.reindex(columns=m.index)
        receive = (m.sum(axis=1) - np.diag(m)) / len(m)
        send = (m.sum(axis=0) - np.diag(m)) / len(m)
        mask = np.ones(len(directional), dtype=bool)
        for col, key in zip(column, keys):
            mask &= (
                directional[col].isna() if pd.isna(key) else directional[col].eq(key)
            )
        reference = directional.loc[mask].set_index("market").reindex(m.index)
        err += int(
            not np.allclose(m.sum(axis=1), 100, atol=1e-8)
            or not np.allclose(receive, reference.received, atol=1e-8)
            or not np.allclose(send, reference.transmitted, atol=1e-8)
            or not np.allclose(send - receive, reference.net, atol=1e-8)
            or not np.allclose(receive.sum(), reference.total_spillover_pct, atol=1e-8)
        )
    check(
        "Spillover normalization and orientation",
        err == 0,
        f"{matrices.groupby(column, dropna=False).ngroups} mean FEVD matrices with row receiver and column shock",
    )
    active = times.loc[times.stable]
    main = times.loc[
        times.universe.eq("six") & times.window.eq(252) & times.proxy.eq("absolute")
    ]
    check(
        "VAR fit diagnostics and sample adequacy",
        main.stable.all()
        and len(main) == len(six) - 251
        and active.spectral_radius.lt(1).all()
        and active.max_row_error.lt(1e-9).all()
        and main.residual_df.ge(240).all(),
        f"{len(main)} primary six-market windows; {len(times) - len(active)} rejected sensitivity windows in diagnostics",
    )
    largest = 0
    for row in main.iloc[[0, len(main) // 2, len(main) - 1]].itertuples(index=False):
        window = six.loc[row.window_start : row.date, list(MARKETS)].abs()
        fit = VAR(window.to_numpy()).fit(1)
        cov = np.asarray(fit.sigma_u)
        impulse = fit.ma_rep(maxn=9)
        numerator = np.empty((len(MARKETS), len(MARKETS)))
        for i, j in np.ndindex(numerator.shape):
            variance_forecast = sum((p @ cov @ p.T)[i, i] for p in impulse)
            contribution = sum((p @ cov)[i, j] ** 2 / cov[j, j] for p in impulse)
            numerator[i, j] = contribution / variance_forecast
        theta = numerator / numerator.sum(axis=1, keepdims=True)
        total = 100 * (theta.sum() - np.trace(theta)) / len(theta)
        largest = max(largest, abs(total - row.tci))
        for i, asset in enumerate(MARKETS):
            actual = main.loc[main.date.eq(row.date)].iloc[0]
            largest = max(
                largest,
                abs(
                    (theta[i].sum() - theta[i, i]) * 100 / len(theta)
                    - actual[f"from_{asset}"]
                ),
            )
            largest = max(
                largest,
                abs(
                    (theta[:, i].sum() - theta[i, i]) * 100 / len(theta)
                    - actual[f"to_{asset}"]
                ),
            )
    check(
        "Independent VAR and generalized FEVD replay",
        largest < 1e-7,
        f"Three six-market windows recalculated with unscaled statsmodels VAR; max difference {largest:.3g} pp",
    )
    archive = read("stage12_reproduction").iloc[0]
    check(
        "Stage 12 connectedness reproduced",
        archive.n_windows == 4884
        and archive.failed == 0
        and archive.max_archive_difference < 1e-7,
        f"Confirmed {int(archive.n_windows):,} archived windows and direction statistics",
    )


def figures_check(returns):
    index = read("figure_index")
    verified = 0
    for row in index.itertuples(index=False):
        path = ROOT / row.file
        if (
            not path.is_file()
            or sha(path) != row.sha256
            or not all((ROOT / s).is_file() for s in row.sources.split(" | "))
        ):
            continue
        if path.suffix == ".png":
            with Image.open(path) as image:
                okay = min(image.size) >= 900 and image.info.get("dpi", (0, 0))[0] > 290
                image.verify()
        else:
            tree = ElementTree.parse(path)
            tags = [e.tag.split("}")[-1] for e in tree.iter()]
            okay = tree.getroot().tag.endswith("svg") and (
                "path" in tags or "image" in tags
            )
        verified += int(okay)
    complete = (
        index.groupby("figure")
        .file.apply(lambda s: {Path(f).suffix for f in s} == {".svg", ".png"})
        .all()
    )
    check(
        "Figure files, vector and raster exports, and source links",
        verified == len(index) and complete and len(index) >= 24,
        f"{verified} verified figure files with registered sources and hashes",
    )
    shown = read("xle_volatility_figure", ("date",)).set_index("date")
    rows = returns.XLE.dropna().loc["2020-03"]
    check(
        "Independent figure volatility and production values",
        abs(np.sqrt(np.dot(rows, rows) / len(rows)) - shown.loc["2020-03-31", "XLE"])
        < 1e-9,
        "XLE March 2020 monthly RMS recomputed from native returns; production volume and units checked separately",
    )


def main():
    preserve()
    returns, starts, _, _, native = market_inputs()
    six = independent_correlations(returns, starts, native)
    rolling(returns, starts, native)
    probability_and_timing(returns, starts, native)
    futures_and_bootstrap(returns, starts)
    spillover_checks(six)
    figures_check(returns)
    result = pd.DataFrame(CHECKS)
    write(result, "verification")
    print(f"{result.status.eq('pass').sum()}/{len(result)} verification checks passed")
    failures = result.loc[result.status.eq("fail")]
    if not failures.empty:
        print(failures.to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
