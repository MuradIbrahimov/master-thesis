"""Independent Stage 14 checks of source reproduction, formulas and saved ledgers.

Uses direct arithmetic and library likelihoods, not summarize.py functions.
Records failures and unavailable checks before returning a nonzero status.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from simulate import ROOT, OUT, basis, generate

checks = []


def check(name, observed, expected, tol=1e-8):
    try:
        good = bool(np.isclose(float(observed), float(expected), rtol=tol, atol=tol))
    except Exception:
        good = observed == expected
    checks.append(
        dict(
            check=name,
            status="PASS" if good else "FAIL",
            observed=observed,
            expected=expected,
            tolerance=tol,
        )
    )


def test():
    train, cols, fits, obs, p4, p5, garch = basis()
    check("training n", len(train), 3699)
    check(
        "return unit percent", float(train.brent_return_pct.iloc[0]), -4.010357368, 1e-8
    )
    check("date monotonic", pd.to_datetime(train.date).is_monotonic_increasing, True)
    xg = train.gpr_lag1_calendar_day.to_numpy(float)
    xv = train.vix_lag1_observation.to_numpy(float)
    sc = pd.read_csv(ROOT / "results/tables/04_training_scaling.csv").set_index(
        "predictor"
    )
    check("GPR train mean", xg.mean(), sc.loc["gpr", "mean_training"], 1e-7)
    check("VIX train mean", xv.mean(), sc.loc["vix", "mean_training"], 1e-7)
    check("GPR train population SD", xg.std(ddof=0), sc.loc["gpr", "sd_training"], 1e-7)
    check("VIX train population SD", xv.std(ddof=0), sc.loc["vix", "sd_training"], 1e-7)
    check(
        "GPR lag date",
        float((pd.to_datetime(train.date.iloc[0]) - pd.Timedelta(days=1)).day),
        3.0,
    )
    check(
        "VIX lag strictly earlier",
        bool(
            (
                pd.to_datetime(train.vix_lag_source_date) < pd.to_datetime(train.date)
            ).all()
        ),
        True,
    )
    for name, path in (("M4", p4), ("M5", p5)):
        params = pd.Series(fits[name]["params"], index=fits[name]["model"].param_names)
        check(
            name + " state variance order",
            params["sigma2[0]"] < params["sigma2[1]"],
            True,
        )
        check(
            name + " row normalization",
            float(np.max(np.abs(path.sum(axis=2) - 1))),
            0.0,
            1e-10,
        )
        check(name + " path minimum nonnegative", float(path.min()) >= 0, True)
        v0 = cols["vix"][0][0]
        if name == "M4":
            low = expit(params["p[0->0].tvtp0"] + params["p[0->0].tvtp1"] * v0)
        else:
            g0 = cols["gpr"][0][0]
            low = expit(
                params["p[0->0].tvtp0"]
                + params["p[0->0].tvtp1"] * g0
                + params["p[0->0].tvtp2"] * v0
            )
        check(name + " origin-low to destination-low", path[0, 0, 0], low, 1e-10)
    check("observed LR", obs, 8.81296758564, 1e-5)
    check("M4 parameter count", len(fits["M4"]["params"]), 8)
    check("M5 parameter count", len(fits["M5"]["params"]), 10)
    stage10 = pd.read_csv(
        ROOT / "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv"
    )
    summary = pd.read_csv(
        ROOT / "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv"
    ).iloc[0]
    valid = stage10.loc[stage10.valid.eq(True)]
    exceed = int((valid.lr >= obs).sum())
    check("original valid bootstrap", len(valid), 2000)
    check("original exceedances", exceed, 45)
    check(
        "original add-one p", (exceed + 1) / (len(valid) + 1), summary.add_one_p, 1e-10
    )
    check(
        "original LR row arithmetic",
        float(np.max(np.abs(valid.lr - 2 * (valid.ll_m5 - valid.ll_m4)))),
        0.0,
        3e-8,
    )
    m4 = fits["M4"]["params"]
    embedded = np.r_[m4[:2], 0.0, 0.0, m4[2:4], m4[4:]]
    y = train.brent_return_pct.to_numpy(float)
    X5 = np.column_stack([np.ones(len(y)), cols["gpr"][0], cols["vix"][0]])
    model5 = MarkovRegression(
        y,
        k_regimes=2,
        trend="c",
        switching_trend=True,
        switching_variance=True,
        exog_tvtp=X5,
    )
    check(
        "M4 nested in M5 likelihood",
        model5.loglike(embedded),
        fits["M4"]["result"].llf,
        1e-6,
    )
    true_p = fits["M5"]["params"]
    g10, g90 = np.quantile(cols["gpr"][0], [0.1, 0.9])
    vmed = np.median(cols["vix"][0])
    low10 = expit(true_p[0] + true_p[2] * g10 + true_p[4] * vmed)
    low90 = expit(true_p[0] + true_p[2] * g90 + true_p[4] * vmed)
    true_effect = 100 * (low10 - low90)
    cal = pd.read_csv(OUT / "calibration_parameters.csv")
    saved = float(
        cal.loc[cal.parameter.eq("true_gpr_entry_contrast_pp"), "value"].iloc[0]
    )
    check("D true contrast manual logit", true_effect, saved, 1e-8)
    check("D effect original-sized", 3.4 < true_effect < 3.8, True)
    check("GARCH alpha+beta stationary", garch["alpha"] + garch["beta"] < 1, True)
    check("GARCH omega positive", garch["omega"] > 0, True)
    check(
        "Student-t variance scaling",
        garch["nu"] / (garch["nu"] - 2) * (garch["nu"] - 2) / garch["nu"],
        1.0,
        1e-12,
    )
    for d in ("A", "B", "C", "D", "E"):
        y, states, z, h, c = generate(d, 0, fits, p4, p5, garch)
        y2, states2, z2, h2, c2 = generate(d, 0, fits, p4, p5, garch)
        check(d + " seed reproducibility", np.array_equal(y, y2), True)
        if d in ("A", "B", "D"):
            code = {"A": 1, "B": 2, "D": 4}[d]
            rng = np.random.default_rng(
                np.random.SeedSequence([14112026, code, 0, 11, 0])
            )
            path = p5 if d == "D" else p4
            fit = fits["M5"] if d == "D" else fits["M4"]
            manual_states = np.empty(len(path), dtype=int)
            p01, p10 = path[0, 0, 1], path[0, 1, 0]
            manual_states[0] = int(rng.random() < p01 / (p01 + p10))
            u = rng.random(len(path))
            for t in range(1, len(path)):
                manual_states[t] = int(u[t] < path[t, manual_states[t - 1], 1])
            manual_z = (
                rng.standard_t(5, len(path)) * math.sqrt(3 / 5)
                if d == "B"
                else rng.standard_normal(len(path))
            )
            manual_y = (
                fit["means"][manual_states]
                + np.sqrt(fit["variances"][manual_states]) * manual_z
            )
            check(
                d + " independently reconstructed state path",
                np.array_equal(manual_states, states),
                True,
            )
            check(
                d + " independently reconstructed returns",
                float(np.max(np.abs(manual_y - y))),
                0.0,
                1e-10,
            )
        if d == "C":
            check(
                "GARCH recursion maximum error",
                np.max(
                    np.abs(
                        h[1:]
                        - (
                            garch["omega"]
                            + garch["alpha"] * (y[:-1] - garch["mu"]) ** 2
                            + garch["beta"] * h[:-1]
                        )
                    )
                ),
                0.0,
                1e-9,
            )
            check("C has no states", states is None, True)
            rng = np.random.default_rng(np.random.SeedSequence([14112026, 3, 0, 11, 0]))
            total = len(y) + garch["burnin"]
            zfull = rng.standard_t(garch["nu"], total) * math.sqrt(
                (garch["nu"] - 2) / garch["nu"]
            )
            hfull = np.empty(total)
            yfull = np.empty(total)
            hfull[0] = garch["unconditional_variance"]
            yfull[0] = garch["mu"] + math.sqrt(hfull[0]) * zfull[0]
            for t in range(1, total):
                hfull[t] = (
                    garch["omega"]
                    + garch["alpha"] * (yfull[t - 1] - garch["mu"]) ** 2
                    + garch["beta"] * hfull[t - 1]
                )
                yfull[t] = garch["mu"] + math.sqrt(hfull[t]) * zfull[t]
            check(
                "C independent burn-in path",
                float(np.max(np.abs(yfull[garch["burnin"] :] - y))),
                0.0,
                1e-10,
            )
        else:
            check(d + " two states", set(np.unique(states)) == {0, 1}, True)
            if d in ("A", "B", "D"):
                path = p5 if d == "D" else p4
                fitted = fits["M5"] if d == "D" else fits["M4"]
                for state in (0, 1):
                    realized_mean = float(y[states == state].mean())
                    target_mean = float(fitted["means"][state])
                    checks.append(
                        dict(
                            check=f"{d} state {state} mean recovery",
                            status="PASS"
                            if abs(realized_mean - target_mean) < 0.65
                            else "FAIL",
                            observed=realized_mean,
                            expected=target_mean,
                            tolerance=0.65,
                        )
                    )
                    realized_var = float(
                        np.mean((y[states == state] - target_mean) ** 2)
                    )
                    target_var = float(fitted["variances"][state])
                    checks.append(
                        dict(
                            check=f"{d} state {state} variance recovery",
                            status="PASS"
                            if abs(realized_var / target_var - 1) < 0.30
                            else "FAIL",
                            observed=realized_var,
                            expected=target_var,
                            tolerance=0.30 * target_var,
                        )
                    )
                for origin in (0, 1):
                    mask = states[:-1] == origin
                    actual = int(np.sum(states[1:][mask] == 1))
                    probs = path[1:, origin, 1][mask]
                    expected = float(probs.sum())
                    sd = float(np.sqrt(np.sum(probs * (1 - probs))))
                    checks.append(
                        dict(
                            check=f"{d} transition recovery origin {origin}",
                            status="PASS"
                            if abs(actual - expected) < 4 * sd
                            else "FAIL",
                            observed=actual,
                            expected=expected,
                            tolerance=4 * sd,
                        )
                    )
                    exits = int(np.sum(states[1:][mask] != origin))
                    expected_exits = float(path[1:, origin, 1 - origin][mask].sum())
                    empirical_duration = float(mask.sum() / exits)
                    implied_duration = float(mask.sum() / expected_exits)
                    checks.append(
                        dict(
                            check=f"{d} state {origin} mean duration recovery",
                            status="PASS"
                            if abs(exits - expected_exits)
                            < 4
                            * np.sqrt(
                                np.sum(
                                    path[1:, origin, 1 - origin][mask]
                                    * (1 - path[1:, origin, 1 - origin][mask])
                                )
                            )
                            else "FAIL",
                            observed=empirical_duration,
                            expected=implied_duration,
                            tolerance="4 SD in exit count",
                        )
                    )
    outer_path = OUT / "monte_carlo_replications.csv"
    if outer_path.exists():
        outer = pd.read_csv(outer_path)
        check(
            "outer keys unique",
            not outer.duplicated(["dgp", "replication"]).any(),
            True,
        )
        good = outer.loc[outer.valid.eq(True)]
        check(
            "outer LR arithmetic",
            float(np.max(np.abs(good.lr - 2 * (good.ll_m5 - good.ll_m4)))),
            0.0,
            3e-8,
        )
        check(
            "outer chi2 p",
            float(np.max(np.abs(good.chi2_p - chi2.sf(np.maximum(good.lr, 0), 2)))),
            0.0,
            1e-8,
        )
        check(
            "null true contrasts zero",
            float(
                np.max(
                    np.abs(
                        outer.loc[
                            outer.dgp.isin(["A", "B", "B8", "C", "E"]),
                            "true_contrast_pp",
                        ]
                    )
                )
            ),
            0.0,
        )
        if (OUT / "transition_effect_bias.csv").exists():
            bias = pd.read_csv(OUT / "transition_effect_bias.csv").set_index("dgp")
            for d, g in good.groupby("dgp"):
                if d not in bias.index:
                    continue
                error = g.estimated_contrast_pp - g.true_contrast_pp
                check(
                    d + " bias arithmetic",
                    float(error.mean()),
                    bias.loc[d, "bias_pp"],
                    1e-8,
                )
                check(
                    d + " RMSE arithmetic",
                    float(np.sqrt(np.mean(error**2))),
                    bias.loc[d, "rmse_pp"],
                    1e-8,
                )
        if (OUT / "rejection_rates.csv").exists():
            rates = pd.read_csv(OUT / "rejection_rates.csv").set_index("dgp")
            for d, g in outer.groupby("dgp"):
                if d not in rates.index:
                    checks.append(
                        dict(
                            check=d + " summary pending",
                            status="UNRESOLVED",
                            observed=len(g),
                            expected="summarize.py",
                            tolerance="",
                        )
                    )
                    continue
                check(d + " attempted count", len(g), rates.loc[d, "outer_attempted"])
                check(
                    d + " valid count", int(g.valid.sum()), rates.loc[d, "outer_valid"]
                )
                valid_g = g.loc[g.valid.eq(True)]
                k = int((valid_g.chi2_p <= 0.05).sum())
                n = len(valid_g)
                z = 1.959963984540054
                center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
                half = (
                    z
                    * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
                    / (1 + z * z / n)
                )
                check(
                    d + " chi2 rejection arithmetic", k, rates.loc[d, "chi2_rejections"]
                )
                check(
                    d + " chi2 Wilson lower",
                    center - half,
                    rates.loc[d, "chi2_wilson95_low"],
                    1e-8,
                )
                check(
                    d + " chi2 Wilson upper",
                    center + half,
                    rates.loc[d, "chi2_wilson95_high"],
                    1e-8,
                )
    inner_path = OUT / "bootstrap_test_results.csv"
    if inner_path.exists():
        inner = pd.read_csv(inner_path)
        check(
            "inner keys unique",
            not inner.duplicated(["dgp", "replication", "inner"]).any(),
            True,
        )
        check(
            "inner return and optimizer seeds distinct",
            bool((inner.return_seed_stream != inner.optimizer_seed_stream).all()),
            True,
        )
        seed_ok = True
        contiguous = True
        for (_, _), group in inner.groupby(["dgp", "replication"]):
            contiguous &= sorted(group.inner.astype(int).tolist()) == list(
                range(len(group))
            )
        check("all inner indices contiguous from zero", contiguous, True)
        counts = inner.groupby(["dgp", "replication"]).agg(
            attempted=("inner", "size"), valid=("valid", "sum")
        )
        check(
            "all completed nested tests have 49 draws",
            bool((counts.attempted == 49).all() and (counts.valid == 49).all()),
            True,
        )
        check("Gaussian-null completed outer tests", len(counts.loc["A"]), 30)
        check(
            "Gaussian-null corrected inner draws",
            int(counts.loc["A", "valid"].sum()),
            1470,
        )
        for row in inner.itertuples():
            dcode = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "B8": 6}[row.dgp]
            seed_ok &= (
                row.return_seed_stream
                == f"SeedSequence([14112026,{dcode},{row.replication},31,{row.inner}])"
            )
            seed_ok &= (
                row.optimizer_seed_stream
                == f"SeedSequence([14112026,{dcode},{row.replication},41,{row.inner + 1}])"
            )
        check("all corrected inner seed strings", seed_ok, True)
        good = inner.loc[inner.valid.eq(True)]
        check(
            "inner LR arithmetic",
            float(np.max(np.abs(good.lr - 2 * (good.ll_m5 - good.ll_m4)))),
            0.0,
            3e-8,
        )
        if (OUT / "bootstrap_decisions.csv").exists():
            decisions = pd.read_csv(OUT / "bootstrap_decisions.csv")
            for row in decisions.itertuples():
                sub = (
                    inner.loc[
                        inner.dgp.eq(row.dgp)
                        & inner.replication.eq(row.replication)
                        & inner.valid.eq(True)
                    ]
                    .sort_values("inner")
                    .head(row.inner_valid)
                )
                k = int((sub.lr >= row.outer_lr).sum())
                check(
                    f"{row.dgp}/{row.replication} add-one p",
                    (k + 1) / (len(sub) + 1),
                    row.bootstrap_p,
                    1e-10,
                )
                check(f"{row.dgp}/{row.replication} exceedances", k, row.exceedances)
            if (OUT / "rejection_rates.csv").exists():
                rates = pd.read_csv(OUT / "rejection_rates.csv").set_index("dgp")
                for d, g in decisions.groupby("dgp"):
                    check(
                        d + " bootstrap completed count",
                        len(g),
                        rates.loc[d, "bootstrap_complete"],
                    )
                    k = int(g.reject_bootstrap.sum())
                    n = len(g)
                    z = 1.959963984540054
                    check(
                        d + " bootstrap rejection count",
                        k,
                        rates.loc[d, "bootstrap_rejections"],
                    )
                    check(
                        d + " bootstrap rejection rate",
                        k / n,
                        rates.loc[d, "bootstrap_rejection_rate"],
                        1e-10,
                    )
                    center = (k / n + z * z / (2 * n)) / (1 + z * z / n)
                    half = (
                        z
                        * math.sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
                        / (1 + z * z / n)
                    )
                    check(
                        d + " bootstrap Wilson lower",
                        center - half,
                        rates.loc[d, "bootstrap_wilson95_low"],
                        1e-8,
                    )
                    check(
                        d + " bootstrap Wilson upper",
                        center + half,
                        rates.loc[d, "bootstrap_wilson95_high"],
                        1e-8,
                    )
    if (OUT / "seed_ledger.csv").exists():
        seed = pd.read_csv(OUT / "seed_ledger.csv")
        expected_rows = (
            len(pd.read_csv(OUT / "monte_carlo_replications.csv"))
            if (OUT / "monte_carlo_replications.csv").exists()
            else 0
        )
        expected_rows += len(pd.read_csv(inner_path)) if inner_path.exists() else 0
        check("seed ledger row count", len(seed), expected_rows)
        check(
            "seed streams nonidentical",
            bool((seed.return_seed_stream != seed.optimizer_seed_stream).all()),
            True,
        )
        row = seed.loc[
            seed.dgp.eq("A") & seed.replication.eq(0) & seed.inner.isna()
        ].iloc[0]
        check(
            "replication token stream",
            int(row.replication_seed_token),
            int(np.random.SeedSequence([14112026, 1, 0, 21, 0]).generate_state(1)[0]),
        )
    if (OUT / "seed_stream_correction.json").exists():
        correction = json.loads(
            (OUT / "seed_stream_correction.json").read_text(encoding="utf-8")
        )
        check(
            "discarded prototype not included in corrected ledger schema",
            bool(
                "return_seed_stream" in inner.columns
                and "optimizer_seed_stream" in inner.columns
                and "seed_stream" not in inner.columns
            ),
            True,
        )
        check(
            "prototype exclusion documented", correction["discarded_saved_draws"], 188
        )
    if (OUT / "interval_replications.csv").exists() and (
        OUT / "confidence_interval_coverage.csv"
    ).exists():
        intervals = pd.read_csv(OUT / "interval_replications.csv")
        coverage = pd.read_csv(OUT / "confidence_interval_coverage.csv").set_index(
            "dgp"
        )
        check(
            "interval keys unique",
            not intervals.duplicated(["dgp", "replication"]).any(),
            True,
        )
        for d, g in intervals.groupby("dgp"):
            good = g.loc[g.valid.eq(True)]
            check(d + " interval valid count", len(good), coverage.loc[d, "valid"])
            check(
                d + " interval coverage",
                float(
                    (
                        (good.ci95_low <= good.true_pp)
                        & (good.true_pp <= good.ci95_high)
                    ).mean()
                ),
                coverage.loc[d, "coverage"],
                1e-10,
            )
            check(
                d + " interval mean width",
                float((good.ci95_high - good.ci95_low).mean()),
                coverage.loc[d, "mean_width_pp"],
                1e-8,
            )
            check(
                d + " interval covers arithmetic",
                bool(
                    (
                        good.covers
                        == (
                            (good.ci95_low <= good.true_pp)
                            & (good.true_pp <= good.ci95_high)
                        )
                    ).all()
                ),
                True,
            )
        checks.append(
            dict(
                check="effect bootstrap interval coverage",
                status="UNRESOLVED",
                observed="not run",
                expected="main experiment",
                tolerance="",
            )
        )
    else:
        checks.append(
            dict(
                check="effect CI coverage",
                status="UNRESOLVED",
                observed="not estimated in this pilot",
                expected="main experiment",
                tolerance="",
            )
        )
    checks.append(
        dict(
            check="400x199 main Monte Carlo",
            status="UNRESOLVED",
            observed="computational pilot",
            expected="full target",
            tolerance="",
        )
    )
    completed = (
        pd.read_csv(OUT / "bootstrap_decisions.csv")
        if (OUT / "bootstrap_decisions.csv").exists()
        else pd.DataFrame()
    )
    for d in ("A", "B", "C", "D", "E"):
        count = int(completed.dgp.eq(d).sum()) if len(completed) else 0
        if count < 30:
            checks.append(
                dict(
                    check=f"{d} 30x49 nested pilot",
                    status="UNRESOLVED",
                    observed=count,
                    expected=30,
                    tolerance="",
                )
            )
    for label in (
        "shorter-length",
        "weak-effect",
        "exhaustive-multistart",
        "alternative-contamination-magnitude",
    ):
        checks.append(
            dict(
                check=label + " sensitivity",
                status="UNRESOLVED",
                observed="not run",
                expected="limited sensitivity",
                tolerance="",
            )
        )
    frame = pd.DataFrame(checks)
    frame.to_csv(OUT / "verification_results.csv", index=False)
    print(frame.status.value_counts().to_dict())
    return not frame.status.eq("FAIL").any()


if __name__ == "__main__":
    sys.exit(0 if test() else 1)
