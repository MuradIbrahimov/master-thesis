"""Independently check Stage 15 outputs and summarize archived Monte Carlo results."""

import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
import statsmodels

from audit_forecasts import LOSSES, MARKETS, MASKS, OUT, ROOT, TABLES, save

MC = ROOT / "results/14_simulation"
MC_T = ROOT / "results/14c_heavy_tail"
OVX = ROOT / "results/stage11a_ovx"


def monte_carlo(check):
    rows = []
    pilot = pd.read_csv(MC / "interval_replications.csv")
    pilot_summary = pd.read_csv(MC / "confidence_interval_coverage.csv").set_index(
        "dgp"
    )
    for dgp, part in pilot.groupby("dgp"):
        if dgp not in pilot_summary.index:
            continue
        actual = part.loc[part.valid]
        ref = pilot_summary.loc[dgp]
        check(
            f"Stage 14 {dgp} pilot coverage",
            len(actual) == ref.valid
            and np.isclose(actual.covers.mean(), ref.coverage, atol=1e-10),
        )
    data = pd.read_csv(MC / "outer_replications_400.csv")
    cov = pd.read_csv(MC / "coverage_400.csv").set_index("dgp")
    bias = pd.read_csv(MC / "bias_rmse_400.csv").set_index("dgp")
    for dgp, part in data.groupby("dgp"):
        valid = part.loc[part.valid]
        interval = part.loc[part.interval_valid]
        error = valid.estimate_pp - valid.true_pp
        n, n_coverage = len(valid), len(interval)
        coverage = interval.covers.mean()
        rmse = np.sqrt(np.mean(error**2))
        check(
            f"Stage 14B {dgp} estimation and interval aggregates",
            part.replication.nunique() == len(part) == 400
            and n == bias.at[dgp, "estimated_valid"]
            and n_coverage == cov.at[dgp, "interval_valid"]
            and np.isclose(coverage, cov.at[dgp, "coverage"])
            and np.isclose(rmse, bias.at[dgp, "rmse_pp"])
            and np.isclose(error.mean(), bias.at[dgp, "mean_bias_pp"]),
        )
        for k in ("valid", "interval_valid"):
            check(f"Stage 14B {dgp} counts for {k}", part[k].notna().all())
        rows.append(
            dict(
                stage="14B",
                design=dgp,
                estimator="Gaussian M5",
                n=n,
                interval_n=n_coverage,
                true_effect_pp=valid.true_pp.iloc[0],
                bias_pp=error.mean(),
                rmse_pp=rmse,
                coverage=coverage,
                coverage_wilson95_low=cov.at[dgp, "wilson95_low"],
                coverage_wilson95_high=cov.at[dgp, "wilson95_high"],
            )
        )

    sims = pd.read_csv(MC_T / "student_t_estimator_validation.csv")
    ref = pd.read_csv(MC_T / "simulation_estimator_comparison.csv").set_index(
        "estimator"
    )
    b = data.loc[data.dgp.eq("B")].set_index("replication")
    g = sims.loc[sims.estimator.eq("gaussian_m5")].set_index("replication")
    check(
        "Stage 14C Gaussian comparator uses the same saved Stage 14B B replications",
        set(g.index) == set(range(100))
        and np.allclose(g.effect_pp, b.loc[g.index, "estimate_pp"]),
    )
    for estimator, group in sims.groupby("estimator"):
        valid = group.loc[group.valid]
        ci_n = valid.ci95_low.notna().sum()
        coverage = valid.coverage.mean()
        rmse = np.sqrt(np.mean(valid.effect_pp**2))
        check(
            f"Stage 14C {estimator} bias, RMSE and coverage",
            len(valid) == ci_n == 100
            and np.isclose(coverage, ref.at[estimator, "coverage"])
            and np.isclose(rmse, ref.at[estimator, "rmse_pp"])
            and np.isclose(valid.effect_pp.mean(), ref.at[estimator, "mean_bias_pp"]),
        )
        rows.append(
            dict(
                stage="14C",
                design="B, same 100 paths",
                estimator=estimator,
                n=len(valid),
                interval_n=ci_n,
                true_effect_pp=0.0,
                bias_pp=valid.effect_pp.mean(),
                rmse_pp=rmse,
                coverage=coverage,
                coverage_wilson95_low=ref.at[estimator, "coverage_wilson95_low"],
                coverage_wilson95_high=ref.at[estimator, "coverage_wilson95_high"],
            )
        )
    save("monte_carlo_estimation_summary", pd.DataFrame(rows))

    tests = []
    summary = pd.read_csv(MC_T / "student_t_null_bootstrap_summary.csv").set_index(
        "benchmark"
    )
    draws = pd.read_csv(MC_T / "student_t_null_bootstrap_draws.csv")
    for market, part in draws.groupby("benchmark"):
        r = summary.loc[market]
        valid = part.loc[part.valid]
        exceeds = valid.lr.ge(r.observed_lr).sum()
        value = (1 + exceeds) / (1 + len(valid))
        check(
            f"Stage 14C {market} empirical bootstrap p-value",
            len(valid) == r.valid == 99
            and r.exceedances == exceeds
            and np.isclose(value, r.add_one_p),
        )
        tests.append(
            dict(
                stage="14C oil",
                design=market,
                test="Student-t M4 null bootstrap",
                n=len(valid),
                exceedances_or_rejections=exceeds,
                value=value,
                observed_lr=r.observed_lr,
            )
        )
    stage10 = pd.read_csv(
        ROOT / "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv"
    ).iloc[0]
    p = (1 + stage10.exceedances) / (1 + stage10.valid)
    check(
        "Stage 10 Brent Gaussian model-conditional p-value",
        np.isclose(p, stage10.add_one_p),
    )
    tests.append(
        dict(
            stage="10 oil",
            design="Brent",
            test="Gaussian M4 null bootstrap",
            n=stage10.valid,
            exceedances_or_rejections=stage10.exceedances,
            value=p,
            observed_lr=stage10.observed_lr,
        )
    )
    check(
        "Stage 14C completed all 30 DGP B inner bootstrap tests",
        pd.read_csv(MC_T / "b_bootstrap_30_tests.csv").inner_valid.eq(49).sum() == 30,
    )
    calibration = pd.read_csv(MC_T / "bootstrap_calibration.csv")
    for r in calibration.itertuples():
        count = r.bootstrap_rejections
        if r.dgp == "B":
            count = pd.read_csv(MC_T / "b_bootstrap_30_tests.csv").reject_5pct.sum()
        else:
            r14 = pd.read_csv(MC / "rejection_rates.csv").set_index("dgp").loc[r.dgp]
            check(
                "Stage 14 pilot A test count",
                r14.bootstrap_complete == r.completed_outer,
            )
            count = r14.bootstrap_rejections
        check(
            f"Stage 14/14C {r.dgp} corrected bootstrap calibration",
            count == r.bootstrap_rejections
            and np.isclose(count / r.completed_outer, r.bootstrap_rate),
        )
        tests.append(
            dict(
                stage="14/14C calibration",
                design=r.dgp,
                test="Gaussian M4 null bootstrap",
                n=r.completed_outer,
                exceedances_or_rejections=count,
                value=r.bootstrap_rate,
                wilson95_low=r.wilson95_low,
                wilson95_high=r.wilson95_high,
                inner_valid_per_test=r.inner_valid_per_test,
            )
        )
    for r in pd.read_csv(MC_T / "chi_square_comparison.csv").itertuples():
        subset = data.loc[data.dgp.eq(r.dgp)]
        if r.scope == "same_30_outer":
            subset = subset.loc[subset.replication.lt(30)]
        count = subset.chi2_p.le(0.05).sum()
        check(
            f"Stage 14B {r.dgp} chi-squared {r.scope}",
            count == r.chi_square_rejections and len(subset) == r.n,
        )
        tests.append(
            dict(
                stage="14B calibration",
                design=r.dgp,
                test="Gaussian asymptotic LR, " + r.scope,
                n=r.n,
                exceedances_or_rejections=count,
                value=r.rejection_rate,
                wilson95_low=r.wilson95_low,
                wilson95_high=r.wilson95_high,
            )
        )
    save("monte_carlo_inference_summary", pd.DataFrame(tests))


def audit_outputs(check):
    source = pd.read_csv(
        OUT / "source_return_ledger.csv", parse_dates=["date", "previous_observed_date"]
    )
    audit = pd.read_csv(OUT / "data_audit.csv")
    output = pd.read_csv(OUT / "forecast_sensitivity.csv")
    for market, (_, _, stem, period) in MARKETS.items():
        ledger = source.loc[source.benchmark.eq(market)].set_index("date")
        valid = ledger.quote_to_quote_return_pct.notna()
        strict = ledger.strict_return_pct.notna()
        check(
            f"{market} raw finite returns use positive endpoints",
            ledger.loc[valid, ["price", "previous_observed_price"]].gt(0).all().all(),
        )
        check(
            f"{market} strict returns use adjacent source weekdays",
            ledger.loc[strict, ["price", "previous_source_weekday_price"]]
            .gt(0)
            .all()
            .all()
            and (
                (
                    ledger.index[strict] - ledger.loc[strict, "previous_observed_date"]
                ).dt.days
                <= 3
            ).all()
            and np.allclose(
                ledger.loc[strict, "strict_return_pct"],
                ledger.loc[strict, "quote_to_quote_return_pct"],
            ),
        )
        check(
            f"{market} source, modeled and unavailable counts reconcile",
            sum(
                audit.loc[
                    audit.benchmark.eq(market) & audit.convention.eq("quote_to_quote"),
                    "n",
                ]
            )
            == valid.sum()
            and sum(
                audit.loc[
                    audit.benchmark.eq(market) & audit.convention.eq("strict"), "n"
                ]
            )
            == strict.sum()
            and valid.sum() < len(ledger),
        )
        if market == "WTI":
            april = ledger.loc["2020-04-17":"2020-04-23"]
            check(
                "WTI negative quote and April restart",
                april.price.to_list() == [18.31, -36.98, 8.91, 13.64, 15.06]
                and april.strict_return_pct.isna().to_list()
                == [False, True, True, False, False]
                and np.isclose(
                    april.at[pd.Timestamp("2020-04-22"), "strict_return_pct"],
                    100 * np.log(13.64 / 8.91),
                ),
            )
        for stage, file, label in [
            ("original", TABLES / f"{stem}_forecasts.csv", period),
            ("stage11a_ovx", OVX / f"11a_{market.lower()}_forecasts.csv", "test"),
        ]:
            df = pd.read_csv(file).query("period == @label")
            subset = output.query(
                'benchmark == @market and panel == @stage and date_scope == "within_market"'
            )
            for scenario, limits in MASKS.items():
                retained = df if limits is None else df.loc[~df.date.between(*limits)]
                used = subset.query("scenario == @scenario").set_index("model")
                group = retained.groupby("model")
                check(
                    f"{market} {stage} {scenario} score, sample and rank verification",
                    used.index.equals(group.size().index)
                    and np.array_equal(used.n, group.size())
                    and all(
                        np.allclose(used[m], group[c].mean())
                        and used[m + "_rank"].equals(
                            group[c].mean().rank(method="min").astype(int)
                        )
                        for m, c in LOSSES.items()
                    ),
                )

    paths = pd.read_csv(OUT / "conditional_predictive_paths.csv")
    diagnostics = pd.read_csv(OUT / "conditional_diagnostics.csv")
    validation = paths.query(
        'period == "validation" and fit_window.str.startswith("archive")'
    )
    ref = pd.read_csv(MC_T / "validation_forecast_paths.csv")
    for (market, spec, family), subset in validation.groupby(
        ["benchmark", "spec", "family"]
    ):
        label = spec if family == "Gaussian" else spec + "-t"
        other = ref.query("benchmark == @market and model == @label")
        check(
            f"{market} {label} Stage 14C validation daily path replay",
            np.array_equal(subset.date, other.date)
            and np.allclose(subset.pit, other.pit)
            and np.allclose(subset.qlike, other.qlike)
            and np.allclose(subset.negative_log_score, other.negative_log_score),
        )
    check(
        "All Stage 15 predictive variances positive with PIT in [0,1]",
        paths.predicted_variance_pct2.gt(0).all() and paths.pit.between(0, 1).all(),
    )
    test_grid = paths.loc[paths.period.eq("exploratory_test")]
    test_output = pd.read_csv(OUT / "exploratory_density_test_sensitivity.csv")
    for market, group in test_grid.groupby("benchmark"):
        expected = source.query(
            'benchmark == @market and model_split == "test"'
        ).date.dt.strftime("%Y-%m-%d")
        by_model = group.groupby(["spec", "family"])
        check(
            f"{market} 2019-cutoff forecasts cover the exact original test target dates",
            len(by_model) == 4
            and all(np.array_equal(part.date, expected) for _, part in by_model),
        )
        for scenario, limits in MASKS.items():
            part = group if limits is None else group.loc[~group.date.between(*limits)]
            score = test_output.query(
                "benchmark == @market and scenario == @scenario"
            ).set_index("model")
            check(
                f"{market} 2019-cutoff {scenario} losses reaggregate from the daily path",
                all(
                    len(d) == score.at[s if f == "Gaussian" else s + "-t", "n"]
                    and all(
                        np.isclose(
                            d[c].mean(), score.at[s if f == "Gaussian" else s + "-t", m]
                        )
                        for m, c in LOSSES.items()
                    )
                    for (s, f), d in part.groupby(["spec", "family"])
                ),
            )
    hybrid = pd.read_csv(OUT / "regime_overlap_and_decomposition.csv")
    check(
        "Frozen-path components reconstruct total log score difference",
        np.allclose(
            hybrid.frozen_density_component + hybrid.fitted_regime_component,
            hybrid.student_minus_gaussian_log_score,
        ),
    )
    check(
        "Test-period diagnostic masks that break the time path omit serial statistics",
        diagnostics.loc[
            diagnostics.scenario.isin(["exclude_mar_may", "exclude_apr20_22"]),
            "pit_normal_squared_lb10_p",
        ]
        .isna()
        .all(),
    )
    fits = pd.read_csv(OUT / "conditional_fit.csv")
    check(
        "All modern multistart fits converged from at least one start",
        fits.loc[fits.attempted_starts.gt(0), "converged_starts"].gt(0).all(),
    )
    check("All test forecast fits end by 2019-12-31", fits.end.le("2019-12-31").all())
    control = pd.read_csv(OUT / "garch_control_validation.csv")
    check(
        "GARCH comparison uses original validation dates and observations in each market",
        control.groupby("benchmark").n.unique().map(list).to_dict()
        == {"Brent": [999], "WTI": [1000]},
    )


def run():
    checks = []

    def check(label, condition):
        checks.append(dict(check=label, status="PASS" if condition else "FAIL"))

    monte_carlo(check)
    audit_outputs(check)
    save("verification", pd.DataFrame(checks))
    failures = [row["check"] for row in checks if row["status"] == "FAIL"]
    if failures:
        raise AssertionError(failures)
    source_files = [
        Path("data/raw") / f"{series}.csv" for series, _, _, _ in MARKETS.values()
    ]
    source_files += [
        Path("data/processed") / filename for _, filename, _, _ in MARKETS.values()
    ]
    source_files += [
        p.relative_to(ROOT)
        for p in [
            TABLES / "05_forecasts.csv",
            TABLES / "06_wti_forecasts.csv",
            OVX / "11a_brent_forecasts.csv",
            OVX / "11a_wti_forecasts.csv",
            MC / "outer_replications_400.csv",
            MC_T / "student_t_estimator_validation.csv",
            MC_T / "student_t_model_parameters.csv",
            MC_T / "validation_forecast_paths.csv",
            MC_T / "student_t_null_bootstrap_draws.csv",
        ]
    ]
    metadata = dict(
        verified_checks=len(checks),
        latest_raw_quote="2026-10-27",
        original_final_scored_date="2026-10-26",
        test_reuse="exploratory, frozen parameter and date-mask comparisons",
        monte_carlo_rerun=False,
        block_bootstrap_draws=4000,
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
        ),
        source_sha256={
            p.as_posix(): hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in source_files
        },
    )
    (OUT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(checks)} verification checks passed.", flush=True)


if __name__ == "__main__":
    run()
