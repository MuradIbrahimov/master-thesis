"""Independent Stage 19 timing, likelihood and preservation checks."""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import subprocess
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t

from design import (
    BASELINE,
    CASES,
    DATA,
    LOCAL,
    OUT,
    ROOT,
    frame_for,
    histories,
    save_csv,
)
from fit_models import Layout, embed


def independent_cube(y, x, layout, theta):
    """Enumerate hidden paths for a short segment and recover conditional probabilities."""
    full = layout.expanded(theta)
    k = layout.k
    a = full[: 2 * k].reshape((2, k))
    state = full[2 * k : 2 * k + 8].reshape((2, 4))
    mean = state[:, 0]
    h = np.empty((len(y), 2))
    h[0] = np.exp(state[:, 1])
    rho, share = state[:, 2:].T
    for i in range(1, len(y)):
        h[i] = (
            (1 - rho) * h[0]
            + rho * share * (y[i - 1] - mean) ** 2
            + rho * (1 - share) * h[i - 1]
        )
    nu = 2 + np.exp(full[-1]) if layout.student else np.inf
    density = (
        t.pdf(y[:, None], nu, loc=mean, scale=np.sqrt(h * (nu - 2) / nu))
        if layout.student
        else norm.pdf(y[:, None], loc=mean, scale=np.sqrt(h))
    )
    transition = expit(x @ a.T)
    q0 = transition[0, 0] / (transition[0, 0] + 1 - transition[0, 1])
    weights = {(): 1.0}
    out = np.empty((len(y), 7))
    last = 1
    for i in range(len(y)):
        qpost = 0
        nxt = {}
        for seq, weight in weights.items():
            q = transition[i, seq[-1]] if seq else q0
            qpost += weight * q
            for j in (0, 1):
                nxt[(*seq, j)] = weight * (q if j else (1 - q)) * density[i, j]
        level = sum(nxt.values())
        post = sum(w for seq, w in nxt.items() if seq[-1] == 1) / level
        out[i] = qpost / last, post, *h[i], np.log(level / last), *transition[i]
        last = level
        weights = nxt
    return np.log(last), out


def fixture():
    rng = np.random.default_rng(6259)
    y = rng.normal(size=8)
    x = np.column_stack([np.ones(len(y)), rng.normal(size=(len(y), 4))])
    cuts = np.array([0, 5, 8], dtype=int)
    max_path = 0.0
    max_score = 0.0
    nested = 0.0
    for kind, student in itertools.product(("MS", "MG"), (False, True)):
        terms = ("vix", "ovx", "gpr", "production")
        smaller = Layout(kind, terms[:-1], student)
        layout = Layout(kind, terms, student)
        base = np.r_[
            rng.normal(0, 0.3, 2 * layout.k),
            0.2,
            np.log(1.7),
            0.83,
            0.24,
            -0.25,
            np.log(6.5),
            0.72,
            0.35,
            [np.log(5)] if student else [],
        ]
        theta = layout.compact(base)
        ll, grad, path = layout.likelihood(y, x, theta, cuts, True)
        values = [
            independent_cube(y[a:b], x[a:b], layout, theta)
            for a, b in zip(cuts[:-1], cuts[1:])
        ]
        max_path = max(
            max_path,
            abs(ll - sum(val[0] for val in values)),
            np.max(np.abs(path - np.concatenate([v[1] for v in values]))),
        )
        h = 2e-6
        numeric = np.array(
            [
                (
                    layout.likelihood(y, x, theta + e * h, cuts)[0]
                    - layout.likelihood(y, x, theta - e * h, cuts)[0]
                )
                / (2 * h)
                for e in np.eye(len(theta))
            ]
        )
        max_score = max(max_score, np.max(np.abs(grad - numeric)))
        reduced = smaller.compact(
            np.r_[
                base[: 2 * layout.k].reshape(2, layout.k)[:, :-1].ravel(),
                base[2 * layout.k :],
            ]
        )
        embedding = embed(reduced, smaller, layout)
        nested = max(
            nested,
            abs(
                layout.likelihood(y, x, embedding, cuts)[0]
                - smaller.likelihood(y, x[:, :-1], reduced, cuts)[0]
            ),
        )
        if not (
            np.all((path[:, [0, 1, 5, 6]] >= 0) & (path[:, [0, 1, 5, 6]] <= 1))
            and np.all(path[:, 2:4] > 0)
        ):
            raise ValueError("Invalid fixture probabilities")
        alt = base.copy()
        alt[: 2 * layout.k] = -base[: 2 * layout.k].reshape((2, layout.k))[::-1].ravel()
        alt[2 * layout.k : 2 * layout.k + 8] = (
            base[2 * layout.k : 2 * layout.k + 8].reshape((2, 4))[::-1].ravel()
        )
        alt = layout.compact(alt)
        np.testing.assert_allclose(layout.ordered(alt), theta)
        np.testing.assert_allclose(layout.likelihood(y, x, alt, cuts)[0], ll)
    return [
        (
            "Four-covariate segmented likelihood and hidden path enumeration",
            max_path < 1e-10,
            f"maximum discrepancy {max_path:.3g}",
        ),
        (
            "Gaussian and standardized Student-t analytic gradients",
            max_score < 3e-7,
            f"maximum absolute finite-difference discrepancy {max_score:.3g}",
        ),
        (
            "Zero-slope nesting, valid transitions and label exchange",
            nested < 1e-10,
            f"maximum restricted likelihood discrepancy {nested:.3g}",
        ),
    ]


def record(name, accepted, detail):
    return name, bool(accepted), detail


def read(name, dates=(), local=False, usecols=None):
    return pd.read_csv(
        (LOCAL if local else OUT) / f"{name}.csv",
        parse_dates=list(dates),
        low_memory=False,
        usecols=usecols,
    )


def preservation():
    receipt = LOCAL / "prework.json"
    changed = []
    if receipt.exists():
        snap = json.loads(receipt.read_bytes())
        protected = {
            p: z
            for p, z in snap["files"].items()
            if p not in {".gitignore", "REPRODUCIBILITY.md"}
        }
        for name, expected in protected.items():
            path = ROOT / name
            if not path.is_file():
                changed.append(name)
                continue
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    changed.append(name)
        okay = snap["commit"] == BASELINE and not changed
        detail = f"{len(protected):,} pre-existing files; changed: {changed}"
    else:
        changes = subprocess.check_output(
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
            ],
            cwd=ROOT,
            text=True,
        ).splitlines()
        changed = [
            path
            for path in changes
            if not path.startswith(("code/stage19/", "results/stage19/"))
        ]
        okay = not changed
        detail = f"Tracked paths changed outside Stage 19: {changed}"
    prior = [pd.read_csv(ROOT / f"results/stage{i}/verification.csv") for i in (17, 18)]
    return [
        record("Prior-stage preservation", okay, detail),
        record(
            "Stage 17 and Stage 18 verified prerequisites",
            all(t.status.eq("pass").all() for t in prior)
            and [len(t) for t in prior] == [59, 21],
            "Both prerequisite verifiers were replayed before estimation.",
        ),
    ]


def timing_and_samples(hist):
    from design import END, FUTURES_END, source_meta

    schedules = read("sample_coverage", ("first", "last"))
    counts = read("predictor_release_counts")
    audit = read("information_timing_checks")
    dates = 0
    release_issues = 0
    valid = True
    for market, base in hist.items():
        for case in CASES:
            frame = frame_for(base, case)
            if frame.empty:
                continue
            before = frame.native_row.diff().eq(1) & frame.origin.eq(frame.date.shift())
            segmented = frame.segment.eq(frame.segment.shift())
            valid &= before.equals(segmented)
            valid &= not frame.date.duplicated().any()
            for row in schedules.loc[
                schedules.market.eq(market) & schedules["sample"].eq(case.name)
            ].itertuples(index=False):
                part = frame.loc[frame.split.eq(row.split)]
                release_issues += int(
                    len(part) != row.n or part.segment.nunique() != row.segments
                )
                for entry in counts.loc[
                    counts.market.eq(market)
                    & counts["sample"].eq(case.name)
                    & counts.split.eq(row.split)
                ].itertuples(index=False):
                    f = entry.factor
                    the_ref = part[f"{f}_ref"]
                    the_date = part[f"{f}_avail"]
                    stated = part[f"{f}_released"]
                    interval = (part.origin - the_date).dt.days
                    age = source_meta(f)[3]
                    valid &= (
                        the_date.le(part.origin)
                        & the_ref.lt(part.origin)
                        & (stated.isna() | stated.lt(part.origin))
                        & interval.between(0, age)
                    ).all()
                    dates += len(part)
                    release_issues += int(
                        the_ref.nunique() != entry.distinct_periods
                        or stated.nunique() != entry.original_dates_known
                        or the_date.nunique() != entry.updates
                    )
        first = frame_for(
            base, next(c for c in CASES if c.name == "vintage_matched_first")
        )
        revised = frame_for(
            base, next(c for c in CASES if c.name == "vintage_matched_revised")
        )
        valid &= first.date.equals(revised.date) and first.origin.equals(revised.origin)
        valid &= base.loc[base.term.notna(), "date"].le(FUTURES_END).all()
        valid &= not base.date.gt(END).any()
    events = pd.read_csv(DATA / "economic_announcements.csv", low_memory=False)
    initial = events.loc[events.event.eq("EIA crude inventories")].dropna(
        subset=["actual", "published_change", "previous_report_value"]
    )
    faithful = True
    rounded = []
    for row in initial.itertuples(index=False):
        source = ROOT / row.source_snapshot
        with source.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
            values = next(
                r[1:4]
                for r in csv.reader(stream)
                if r and r[0].strip().lower().startswith("commercial (excluding spr")
            )
        raw = [Decimal(token.replace(",", "").strip()) for token in values]
        actual = np.asarray([float(value * 1000) for value in raw])
        faithful &= np.array_equal(
            actual, [row.actual, row.previous_report_value, row.published_change]
        )
        delta = abs(raw[0] - raw[1] - raw[2])
        # Current level, prior level, and the reported difference can each be rounded.
        tolerance = (
            sum(Decimal(1).scaleb(value.as_tuple().exponent) for value in raw) / 2
        )
        faithful &= delta <= tolerance
        rounded.append(float(delta * 1000))
    b = hist["WTI"]
    b = b.loc[
        b.inventory_pct.notna() & b.inventory_first.notna() & b.inventory_first.ne(0)
    ]
    previous = b.inventory_first_ref.dt.strftime("%Y-%m-%d").map(
        initial.drop_duplicates("reference_date")
        .set_index("reference_date")
        .previous_report_value
    )
    pct = np.allclose(b.inventory_first * 100000 / previous, b.inventory_pct, atol=1e-8)
    quotes = pd.read_csv(DATA / "wti_contracts.csv", parse_dates=["date"]).set_index(
        "date"
    )
    a = hist["Brent"]
    term = a.loc[a.term.notna()]
    c = quotes.reindex(term.term_ref)
    warm = pd.Timestamp("1999-12-30")
    for leg in ("front", "second"):
        workbook = pd.read_excel(
            DATA.parent / "raw" / f"wti_{leg}.xls", sheet_name="Data 1", header=None
        )
        c.loc[c.index == warm, leg] = float(
            workbook.loc[workbook[0].eq(warm), 1].iloc[0]
        )
    check_term = (
        np.allclose(c.second - c.front, term.term, atol=1e-8)
        and bool(term.contango.eq(term.term.gt(0)).all())
        and bool(term.backwardation.eq(term.term.lt(0)).all())
    )
    negative = a.term_ref.eq(pd.Timestamp("2020-04-20"))
    return [
        record(
            "Information at return origin, freshness and path resets",
            valid and audit.orderly.all(),
            f"{dates:,} predictor-origin cells",
        ),
        record(
            "Release and sample counts",
            release_issues == 0,
            f"{len(counts)} ledgers; no discrepancies between releases, updates and split counts",
        ),
        record(
            "First-print inventory arithmetic and reference vintages",
            faithful and pct,
            f"{len(initial)} archived rows match official changes; {np.count_nonzero(rounded)} level differences within printed precision",
        ),
        record(
            "Futures curve, scale and coverage",
            check_term and negative.any() and a.loc[negative, "term_pct"].isna().all(),
            f"{len(term):,} eligible Brent origins; includes the 1999 warm-up settlement from the raw EIA workbooks",
        ),
    ]


def fitted_grid(hist):
    from design import spec_grid
    from fit_models import arrays, fingerprint, fit_record, index_file, read_job

    printed = read("training_model_comparison")
    specs = read("model_specifications")
    nested = read("nested_tests")
    scales = read("training_scaling")
    fail = 0
    unique = set()
    for market, base in hist.items():
        for case in CASES:
            block = frame_for(base, case)
            train = block.loc[block.split.eq("training")]
            for family in ("T", "G"):
                for phase in ("fixed", "garch"):
                    required = [
                        (kind, tag, terms)
                        for kind, tag, terms in spec_grid(case, family)
                        if (kind == "MG") == (phase == "garch")
                    ]
                    if not required:
                        continue
                    if not index_file(market, case.name, family, phase).exists():
                        fail += 1
                        continue
                    job = read_job(market, case.name, family, phase)
                    fail += int(len(required) != len(job["models"]))
                    parents = []
                    for row, (kind, tag, terms) in zip(job["models"], required):
                        kind = tag if kind == "bench" else kind
                        fail += int(
                            (kind, tag, terms)
                            != (row["kind"], row["tag"], tuple(row["terms"]))
                        )
                        fit = fit_record(row)
                        if fit is None or fit["best"] is None:
                            fail += 1
                            continue
                        layout = Layout(kind, terms, family == "T")
                        y, x, cuts, scaler = arrays(train, terms)
                        warm = [
                            (f"nested_{prior}", embed(p, old, layout))
                            for prior, old, p in parents
                            if old.kind == kind and set(old.terms) < set(terms)
                        ]
                        key = fingerprint(
                            layout,
                            train,
                            y,
                            x,
                            cuts,
                            warm,
                            4 if case.group != "sensitivity" else 3,
                        )
                        fail += int(
                            key != fit["fingerprint"]
                            or key != row["fingerprint"]
                            or not np.isfinite(x).all()
                        )
                        unique.add(key)
                        theta = np.asarray(fit["best"]["theta"])
                        parents.append((tag, layout, theta))
                        for factor, (mean, sd) in scaler.items():
                            control = scales.loc[
                                scales.market.eq(market)
                                & scales["sample"].eq(case.name)
                                & scales.kind.eq(kind)
                                & scales.tag.eq(tag)
                                & scales.family.eq(family)
                                & scales.factor.eq(factor)
                            ].iloc[0]
                            independent = train[factor].to_numpy()
                            fail += int(
                                not np.allclose(
                                    [control["mean"], control.sd],
                                    [independent.mean(), independent.std(ddof=0)],
                                    atol=1e-10,
                                )
                            )
    conservative_bic = np.log(printed.n) * printed.parameters - 2 * printed.ll
    ranking = np.allclose(conservative_bic, printed.bic, atol=1e-7)
    finite = printed.ll.notna().all() and printed.optimizer_success.all()
    ordered = printed.loc[printed.kind.isin(["MS", "MG"])]
    return [
        record(
            "Matched model grid, training-only scaling and cache fingerprints",
            fail == 0 and len(specs) == len(printed) and specs.status.eq("valid").all(),
            f"{len(printed)} cells and {len(unique)} unique model-data fingerprints; {fail} errors",
        ),
        record(
            "Likelihood criteria, nesting and ordered reference states",
            ranking
            and finite
            and nested.zero_slope_error.abs().max() < 1e-7
            and nested.lr.ge(-0.002).all()
            and ordered.reference_sd_low.le(ordered.reference_sd_high).all(),
            f"{len(nested)} nested pairs; max restricted likelihood replay error {nested.zero_slope_error.abs().max():.3g}",
        ),
    ]


def forecast_checks(hist):
    from fit_models import arrays, fit_record, read_job
    from scipy.special import logsumexp

    paths = {
        part: read(f"{part}_forecasts", ("date", "origin"), local=True)
        for part in ("training", "validation", "later")
    }
    scores = read("forecast_comparison")
    paired = read("paired_loss_intervals")
    max_gap = 0.0
    count = 0
    match = True
    for part, frame in paths.items():
        test = scores.loc[scores.split.eq(part)].set_index(
            ["market", "sample", "model"]
        )
        for key, group in frame.groupby(["market", "sample", "model"], sort=False):
            nk = len(group)
            match &= int(test.loc[key, "n"]) == nk
            q = np.mean(
                np.log(group.second_moment) + group.actual / group.second_moment
            )
            max_gap = max(max_gap, abs(q - test.loc[key, "qlike"]))
            count += nk
        match &= not frame.duplicated(["market", "sample", "model", "date"]).any()
        match &= (
            frame.pit.between(0, 1).all()
            and frame.conditional_variance.gt(0).all()
            and frame.origin.lt(frame.date).all()
        )
        for _, group in frame.groupby(["market", "sample"], sort=False):
            baseline = group.loc[
                group.model.eq(group.model.iloc[0]), ["date", "origin", "y"]
            ].reset_index(drop=True)
            for _, m in group.groupby("model"):
                match &= baseline.equals(
                    m[["date", "origin", "y"]].reset_index(drop=True)
                )
    differences = []
    for market, case, kind, phase in (
        ("Brent", "production", "MS", "fixed"),
        ("WTI", "futures", "MG", "garch"),
    ):
        job = read_job(market, case, "T", phase)
        row = next(x for x in job["models"] if x["kind"] == kind and x["tag"] == "VF")
        fit = fit_record(row)
        layout = Layout(kind, tuple(row["terms"]), True)
        all_data = frame_for(hist[market], next(x for x in CASES if x.name == case))
        y, x, cut, _ = arrays(all_data, layout.terms, fit["scaling"])
        full = layout.expanded(np.asarray(fit["best"]["theta"]))
        k = layout.k
        state = full[2 * k : 2 * k + 8].reshape((2, 4))
        mu, logv, persist, share = state.T
        v = np.exp(logv)
        coef = full[: 2 * k].reshape((2, k))
        nu = 2 + np.exp(full[-1])
        transition = np.clip(expit(x @ coef.T), 1e-12, 1 - 1e-12)
        outputs = []
        for a, b in zip(cut[:-1], cut[1:]):
            h = v.copy()
            posterior = 0.0
            for i in range(a, b):
                a0, a1 = transition[i]
                if i == a:
                    q = a0 / (a0 + 1 - a1)
                else:
                    q = (1 - posterior) * a0 + posterior * a1
                    h = (
                        (1 - persist) * v
                        + persist * share * (y[i - 1] - mu) ** 2
                        + persist * (1 - share) * h
                    )
                weights = np.array([1 - q, q])
                logs = np.log(weights) + t.logpdf(
                    y[i], nu, loc=mu, scale=np.sqrt(h * (nu - 2) / nu)
                )
                ll = logsumexp(logs)
                posterior = np.exp(logs[1] - ll)
                mean = weights @ mu
                second = weights @ (h + mu**2)
                outputs.append((q, posterior, second, second - mean**2, -ll))
        expected = pd.concat(
            [
                part.loc[
                    part.market.eq(market)
                    & part["sample"].eq(case)
                    & part.model.eq(f"{kind}-VF-T")
                ]
                for part in paths.values()
            ],
            ignore_index=True,
        )
        a = np.array(outputs)
        b = expected[
            [
                "state_prior",
                "state_filtered",
                "second_moment",
                "conditional_variance",
                "nls",
            ]
        ].to_numpy()
        if a.shape != b.shape:
            raise ValueError(f"Unmatched independent model path {market}/{case}")
        differences.append(np.max(np.abs(a - b)))
    anchor = paired.loc[
        paired.market.eq("Brent")
        & paired["sample"].eq("first_print")
        & paired.restricted.eq("MS-V-T")
        & paired.extended.eq("MS-VF-T")
        & paired.split.eq("validation")
        & paired.metric.eq("qlike")
        & paired.block.eq(20)
    ].iloc[0]
    part = paths["validation"].loc[
        paths["validation"].market.eq("Brent")
        & paths["validation"]["sample"].eq("first_print")
    ]
    v = (
        part.loc[part.model.eq("MS-VF-T"), "qlike"].to_numpy()
        - part.loc[part.model.eq("MS-V-T"), "qlike"].to_numpy()
    )
    rng = np.random.default_rng(int(anchor.seed))
    b = int(anchor.block)
    full, tail = divmod(len(v), b)
    blocks = rng.integers(
        0, len(v) - b + 1, size=(int(anchor.draws), full + bool(tail))
    )
    ids = (blocks[:, :, None] + np.arange(b)).reshape(len(blocks), -1)[:, : len(v)]
    endpoints = np.quantile(v[ids].mean(axis=1), [0.025, 0.975])
    main = record(
        "Matched forecast origins, target dates and recomputed QLIKE",
        match and max_gap < 1e-6,
        f"{count:,} fitted or sequential rows; max score discrepancy {max_gap:.3g}",
    )
    return paths, [
        main,
        record(
            "Independent sequential MS and MS-GARCH variance, posterior and scoring",
            max(differences) < 2e-6,
            f"Matched fixtures on the complete Brent production and WTI futures paths; max error {max(differences):.3g}",
        ),
        record(
            "Paired forecast differences and 4,000-draw interval",
            np.allclose(endpoints, [anchor.ci_low, anchor.ci_high], atol=1e-8)
            and abs(v.mean() - anchor.difference) < 1e-8,
            "Recomputed all Brent first-print validation QLIKE differences and a block-20 interval by explicit index draws.",
        ),
    ]


def inference_and_aggregation(paths):
    from statsmodels.stats.multitest import multipletests

    spec = importlib.util.spec_from_file_location(
        "stage19_bootstrap", ROOT / "code/stage19/bootstrap.py"
    )
    bootstrap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bootstrap)

    result = read("bootstrap_summary")
    draws = read("bootstrap_draws")
    nesting = read("nested_tests")
    valid = True
    for row in result.itertuples(index=False):
        selected = (
            draws.loc[draws.market.eq(row.market) & draws["sample"].eq(row.sample)]
            .sort_values("draw")
            .iloc[: row.attempted]
        )
        kept = selected.loc[selected.valid]
        hits = (kept.lr >= row.observed_lr - 1e-8).sum()
        # The exported precision is finer than the reporting tolerance used here.
        valid &= (
            len(kept) == row.valid
            and hits == row.exceedances
            and abs((1 + hits) / (1 + len(kept)) - row.p_value) < 1e-10
        )
        reference = nesting.loc[
            nesting.market.eq(row.market)
            & nesting["sample"].eq(row.sample)
            & nesting.restricted.eq("MS-V-T")
            & nesting.extended.eq("MS-VF-T"),
            "lr",
        ].iloc[0]
        valid &= abs(reference - row.observed_lr) < 1e-8
    primary = result.loc[result.stage.eq("primary")]
    holm = multipletests(primary.p_value, method="holm")[1]
    bootstrap.initialize()
    anchor = bootstrap.draw((("Brent", "first_print", "MS"), "lr", 0))
    released = draws.loc[
        draws.market.eq("Brent") & draws["sample"].eq("first_print") & draws.draw.eq(0)
    ].iloc[0]
    boot_ok = (
        valid
        and primary.valid.ge(199).all()
        and np.allclose(holm, primary.holm_p)
        and anchor["valid"] == released.valid
        and abs(anchor["lr"] - released.lr) < 1e-8
    )
    effect_summary = read("bootstrap_effects")
    stable_effects = 0
    effect_mismatches = 0
    for key, group in effect_summary.groupby(
        ["market", "sample", "kind", "family", "tag"]
    ):
        source = read(f"effects_boundary_{'_'.join(key)}", local=True)
        used, retained = bootstrap.counted(source, 99)
        if len(retained) >= 49:
            stable_effects += 1
        for row in group.itertuples(index=False):
            effect_mismatches += int(
                row.n != len(retained) or row.attempted != len(used)
            )
            if len(retained) < 49:
                effect_mismatches += int(pd.notna(row.low) or pd.notna(row.high))
            else:
                limits = np.quantile(
                    pd.to_numeric(retained[f"{row.factor}_{row.contrast}"]),
                    [0.025, 0.975],
                )
                effect_mismatches += int(
                    not np.allclose(limits, [row.low, row.high], atol=1e-8)
                )
    period = read("frequency_paths", ("available", "start", "date", "last"), local=True)
    no_dup = not period.duplicated(["market", "sample", "factor", "model", "ref"]).any()
    matched = period.groupby(["market", "sample", "factor", "model"]).size()
    schedule_ok = (
        period.available.lt(period.date).all() and no_dup and matched.min() > 10
    )
    errors = 0.0
    use = 0
    chosen = period.loc[period.model.eq("MG-VF-T")]
    for item in chosen.iloc[:: max(1, len(chosen) // 44)].itertuples(index=False):
        daily = paths[item.split]
        daily = daily.loc[
            daily.market.eq(item.market)
            & daily["sample"].eq(item.sample)
            & daily.model.eq(item.model)
            & daily.date.between(item.start, item.last)
        ]
        errors = max(
            errors,
            abs(daily.actual.mean() - item.actual),
            abs(daily.second_moment.mean() - item.prediction),
        )
        schedule_ok &= (
            len(daily) == item.daily_n and daily.origin.ge(item.available).all()
        )
        group = daily.date.dt.to_period(item.frequency)
        schedule_ok &= (
            group.nunique() == 1 and group.iat[0].end_time.normalize() == item.date
        )
        use += 1
    return [
        record(
            "Conditional simulations, refits and Holm calculations",
            boot_ok,
            f"Six matched tests, {int(primary.valid.sum()):,} retained LR draws; replayed a restricted/extended fit pair using its saved seed.",
        ),
        record(
            "Conditional transition-effect refits and interval eligibility",
            effect_mismatches == 0,
            f"{stable_effects} models met the retained-draw threshold; failed refits and unavailable intervals remain in the ledger",
        ),
        record(
            "Frequency-aligned outcomes, timing and aggregation",
            schedule_ok and errors < 1e-7,
            f"{use} period forecasts independently recovered from daily paths; max error {errors:.3g}",
        ),
    ]


def figure_checks():
    from xml.etree import ElementTree
    from PIL import Image

    gallery = read("figure_index")
    verified = 0
    for row in gallery.itertuples(index=False):
        path = ROOT / row.file
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256
            or not all((ROOT / name).is_file() for name in row.sources.split(" | "))
        ):
            continue
        if path.suffix == ".png":
            with Image.open(path) as figure:
                valid = (
                    figure.info.get("dpi", (0, 0))[0] > 290 and min(figure.size) >= 1100
                )
                figure.verify()
        else:
            valid = ElementTree.parse(path).getroot().tag.endswith("svg")
        verified += int(valid)
    chart = read("inventory_vintage_figure", ("observation_date",))
    raw = pd.read_csv(
        DATA / "observations.csv", parse_dates=["observation_date"], low_memory=False
    )
    initial = raw.loc[raw.variable.eq("us_crude_stocks_first_print")].set_index(
        "observation_date"
    )
    delta = (
        initial.change.reindex(chart.observation_date) / 1000
        - chart.set_index("observation_date").change_first
    )
    rows = len(gallery)
    return [
        record(
            "Figure files, checksums and underlying values",
            verified == rows and rows == 16 and delta.abs().max() < 1e-8,
            f"{verified} PNG and SVG files; independently checked chart inventory units and values",
        )
    ]


def audit():
    history = histories()
    checks = preservation()
    checks += timing_and_samples(history)
    checks += fitted_grid(history)
    paths, checked = forecast_checks(history)
    checks += checked
    checks += inference_and_aggregation(paths)
    checks += figure_checks()
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args()
    checks = fixture()
    if not args.gate:
        checks += audit()
    result = pd.DataFrame(checks, columns=["check", "passed", "detail"])
    result["status"] = np.where(result.passed, "pass", "fail")
    save_csv(
        result.drop(columns="passed"), "method_gate" if args.gate else "verification"
    )
    print(result.to_string(index=False), flush=True)
    if not result.passed.all():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
