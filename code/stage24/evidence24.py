"""Trace the Stage 25 headline numbers to the verified study outputs."""

from functools import lru_cache

import pandas as pd

from baseline24 import ROOT
from scorecards24 import save


@lru_cache(maxsize=None)
def table(file):
    return pd.read_csv(ROOT / "results" / file, low_memory=False)


def register():
    records = []

    def add(
        id_,
        stage,
        file,
        selector,
        model,
        market,
        window,
        field,
        units,
        status,
        interpretation,
        n=None,
        interval=(),
        p=None,
        limitation="",
        scale=1,
    ):
        data = table(file)
        matched = data.query(selector)
        assert len(matched) == 1, (id_, file, selector, len(matched))
        row = matched.iloc[0]

        def get(key):
            return row[key] if isinstance(key, str) else key

        lo, hi = (
            (row[interval[0]] * scale, row[interval[1]] * scale)
            if interval
            else (None, None)
        )
        records.append(
            dict(
                id=id_,
                stage=stage,
                source="results/" + file,
                row=selector,
                model=model,
                market=market,
                sample=window,
                n=get(n),
                estimate=float(row[field]) * scale,
                units=units,
                ci_low=lo,
                ci_high=hi,
                p_value=get(p),
                reproduction=status,
                interpretation=interpretation,
                limitation=limitation,
            )
        )

    for label, alias in (("Low", "L"), ("High", "H")):
        add(
            "R01" + alias,
            "03",
            "tables/03_m1_regimes.csv",
            f"label == '{label}'",
            "Gaussian M1",
            "Brent",
            "2000-01-04 to 2015-12-31",
            "sd_pct",
            "return percentage points",
            "Fresh original notebook",
            f"{label} state conditional standard deviation",
            3699,
            limitation="Variance-ordered latent state",
        )
    for model, tag in (("M5", "G"), ("M5-t", "T")):
        add(
            "R02" + tag,
            "14C",
            "14c_heavy_tail/gpr_transition_contrasts.csv",
            f"benchmark == 'Brent' and model == '{model}'",
            model,
            "Brent",
            "2000-01-04 to 2015-12-31",
            "effect_pp",
            "percentage points",
            "Fresh Stage 24 empirical calculation",
            "P90 minus P10 high-state entry",
            3699,
            ("low_pp", "high_pp"),
            limitation="Reconstructed GPR vintage and model-dependent intervals",
        )
    add(
        "R03G",
        "10",
        "10_statistical_strengthening/10_lr_bootstrap_summary.csv",
        "valid == 2000",
        "Gaussian M4 versus M5",
        "Brent",
        "Original training through 2015",
        "observed_lr",
        "LR statistic",
        "Archived full result and fresh subset",
        "45 exceedances",
        "valid",
        p="add_one_p",
        limitation="Conditional fixed-predictor null. Interval in the source is for the simulated exceedance rate.",
    )
    add(
        "R03T",
        "14C",
        "14c_heavy_tail/student_t_null_bootstrap_summary.csv",
        "benchmark == 'Brent'",
        "Student-t M4 versus M5",
        "Brent",
        "Original training through 2015",
        "observed_lr",
        "LR statistic",
        "Fresh Stage 24 conditional replay",
        "46 exceedances",
        "valid",
        p="add_one_p",
        limitation="99-draw conditional pilot",
    )
    for model, tag in (
        ("gaussian_m5", "G"),
        ("t_estimated_df", "T"),
        ("t_fixed_true_df5", "O"),
    ):
        for index, field, units, interval in (
            ("E", "rmse_pp", "percentage points", ()),
            (
                "C",
                "coverage",
                "fraction",
                ("coverage_wilson95_low", "coverage_wilson95_high"),
            ),
        ):
            add(
                f"R04{tag}{index}",
                "14C",
                "14c_heavy_tail/simulation_estimator_comparison.csv",
                f"estimator == '{model}'",
                model,
                "Synthetic",
                "B, 100 paths of length 3699",
                field,
                units,
                "Paired reconstruction and fresh Student-t estimation",
                "Recovery under Student-t df 5 DGP",
                "interval_valid",
                interval,
                limitation="Known df is an oracle"
                if tag == "O"
                else "Fixed predictor sequences and DGP",
            )
    add(
        "R05",
        "14B",
        "14_simulation/coverage_400.csv",
        "dgp == 'B8'",
        "Gaussian M5",
        "Synthetic",
        "400 original B8 paths",
        "coverage",
        "fraction",
        "Archived all paths and covariance checks",
        "326 intervals cover in the 370 usable-interval cases",
        "interval_valid",
        ("wilson95_low", "wilson95_high"),
        limitation="Archived denominator omits 30 pilot intervals recovered in the paired comparison",
    )
    for market, code, model in (("Brent", "B", "MG0-T"), ("WTI", "W", "MG4-T")):
        add(
            "R06" + code,
            "16",
            "stage16/forecast_and_residual_diagnostics.csv",
            f"market == '{market}' and window == 'primary' and period == 'validation' and model == '{model}'",
            model,
            market,
            "2016–2019 validation",
            "qlike",
            "QLIKE",
            "Fresh Stage 21 grid, replayed reference",
            "Selected lowest numerical Stage 16 validation QLIKE",
            "n",
            limitation="Matched Student-t GARCH paired QLIKE intervals span zero",
        )
    add(
        "R07",
        "11A",
        "stage11a_ovx/11a_brent_H6_lr_bootstrap_summary.csv",
        "oil == 'brent'",
        "Gaussian M4_new versus M6_new",
        "Brent",
        "Matched OVX training through 2015",
        "observed_lr",
        "LR statistic",
        "Fresh empirical fits and all 2,000 conditional draws matched",
        "Incremental OVX conditional fit",
        "valid",
        p="add_one_p",
        limitation="Assumed quote timing and conditional null",
    )
    add(
        "R08",
        "19",
        "stage19/frequency_loss_intervals.csv",
        "market == 'Brent' and sample == 'production' and frequency == 'M' and restricted == 'MG-V-T' and extended == 'MG-VF-T' and split == 'later' and block == 3 and metric == 'qlike'",
        "Student-t MS-GARCH, VIX versus VIX plus production",
        "Brent",
        "2020–2026 monthly",
        "difference",
        "QLIKE delta",
        "Verified Stage 19",
        "Monthly production gain",
        "n",
        ("ci_low", "ci_high"),
        limitation="Retrospective production vintage and WTI interval crosses zero",
    )
    add(
        "R09",
        "20",
        "stage20/primary_conditional_tests.csv",
        "market == 'Brent' and kind == 'MG' and test == 'total'",
        "Student-t MG-VO versus MG-VOT",
        "Brent",
        "2008-03-17 to 2015-12-31",
        "observed_lr",
        "LR statistic",
        "Verified Stage 20",
        "Connectedness improves conditional training fit",
        "valid",
        p="holm_conditional_upper",
        limitation="999 valid conditional draws. Active bounds, frequent variance crossings.",
    )
    add(
        "R10",
        "20",
        "stage20/paired_loss_intervals.csv",
        "market == 'Brent' and sample == 'ovx' and restricted_model == 'S20-MG-VO-T' and extended_model == 'S20-MG-VOS-T' and split == 'later' and metric == 'QLIKE' and block_length == 20",
        "Student-t MS-GARCH, VIX and OVX plus total",
        "Brent",
        "2020–2026 later",
        "difference",
        "QLIKE delta",
        "Verified Stage 20",
        "Later loss rose after adding total",
        "n",
        ("ci_low", "ci_high"),
        limitation="Previously examined evaluation period",
    )
    for asset, tag, period in (
        ("XLE", "V", "validation"),
        ("XLE", "L", "later"),
        ("XLE NAV", "N", "later"),
    ):
        add(
            "R11" + tag,
            "22",
            "stage22/paired_loss_intervals.csv",
            f"asset == '{asset}' and profile == 'extended' and horizon == 5 and comparison == 'wti_vs_brent_har' and period == '{period}' and block == 60",
            "HAR with WTI versus HAR with Brent",
            asset,
            "2016–2019" if period == "validation" else "2020–2026",
            "qlike_delta",
            "QLIKE delta",
            "Matched path and archived bootstrap verification",
            "WTI gives lower point loss",
            "n",
            ("lo", "hi"),
            limitation="Exploratory paired contrast and asset-specific features",
        )
    add(
        "R12",
        "21",
        "stage21/tracking_error.csv",
        "comparison == 'XLE adjusted price vs XLE NAV' and split == 'all'",
        "Exact native intervals",
        "XLE",
        "2003-12-02 to 2026-10-26",
        "annualized_tracking_error_pct",
        "percent",
        "Verified Stage 21",
        "Annualized standard deviation of matched active simple returns",
        "n",
        limitation="Market price and issuer NAV differ",
    )
    for name, tag in (("Own GARCH", "O"), ("Oil regime", "R")):
        add(
            "R13" + tag,
            "21",
            "stage21/illustrative_allocation.csv",
            f"period == 'later' and cost_bps == 5 and rule == '{name}'",
            name,
            "XLE",
            "2020–2026",
            "max_drawdown_pct",
            "percent",
            "Verified Stage 21",
            "Simulated drawdown at five-basis-point costs",
            "n",
            limitation="Historical illustration under execution and cash assumptions",
        )
    add(
        "R14",
        "23",
        "stage23/principal_tests.csv",
        "asset == 'WTI' and test == 'news'",
        "Ridge F5 plus GPR variants, with versus without conflict",
        "WTI",
        "2016–2019",
        "estimate",
        "QLIKE delta",
        "Verified Stage 23",
        "Lower matched H5 validation loss",
        "n",
        ("lo", "hi"),
        "holm_p",
        "Later full-period interval spans zero",
    )
    add(
        "R15",
        "23",
        "stage23/event_regressions.csv",
        "asset == 'Brent' and case == 'inventory excluding 2020' and term == 'inventory'",
        "Adjusted event regression",
        "Brent",
        "2012–2019 eligible events",
        "coefficient",
        "log variance per million barrels",
        "Verified Stage 23",
        "First-print association outside 2020",
        "n",
        ("lo", "hi"),
        "p",
        "35-day calendar-time HAC; incomplete vintage coverage",
    )
    add(
        "R16",
        "23",
        "stage23/event_regressions.csv",
        "asset == 'WTI' and case == 'OPEC plus VIX and OVX' and term == 'information_instrument'",
        "OPEC instruments with prior regime, VIX and OVX",
        "WTI",
        "2010–2025 eligible events",
        "coefficient",
        "log variance per instrument unit",
        "Verified Stage 23",
        "Nominal H5 association",
        "n",
        ("lo", "hi"),
        "p",
        "Small sample and exploratory interval",
    )
    add(
        "R17",
        "24",
        "stage24/brent_ridge_extrapolation.csv",
        "group == 'F5 plus GPR variants and conflict'",
        "Ridge",
        "Brent",
        "2020–2026",
        "qlike",
        "QLIKE",
        "Fresh matched refit and prediction reconstruction",
        "Extrapolation failure with no floor activation",
        "n_later",
        limitation="215 training observations in 2015",
    )
    for year in (2000, 2020):
        for field, tag in (("World", "W"), ("US", "U"), ("Fixed OPEC basket", "O")):
            add(
                f"R18{year}{tag}",
                "18",
                "stage18/annual_extraction_figure.csv",
                f"year == {year}",
                "Annualized EIA production rates",
                field,
                str(year),
                field,
                "billion barrels",
                "Verified Stage 18",
                "Annual crude extraction including lease condensate",
                limitation="OPEC composition fixed to the October 2026 STEO definition",
            )
    add(
        "R19",
        "24",
        "stage24/matched_rankings.csv",
        "asset == 'Brent' and horizon == 5 and period == 'later' and category == 'validation-selected overall'",
        "Validation-selected Ridge F1 versus Student-t GARCH",
        "Brent",
        "2020–2026",
        "delta",
        "QLIKE delta",
        "Independent matched-loss recalculation",
        "Later loss comparison after validation selection",
        "n",
        ("lo", "hi"),
        limitation="Historical cohort and selection-conditional interval",
    )
    add(
        "R20",
        "22",
        "stage22/crisis_sensitivity.csv",
        "asset == 'XLE' and profile == 'extended' and horizon == 5 and comparison == 'wti_vs_brent_har' and period == 'later excluding 2020' and block == 60",
        "HAR with WTI versus HAR with Brent",
        "XLE",
        "2021–2026",
        "qlike_delta",
        "QLIKE delta",
        "Verified Stage 22",
        "Excluding-2020 sensitivity",
        "n",
        ("lo", "hi"),
        limitation="Historical sensitivity on an examined period",
    )
    for name, tag in (("Own GARCH", "O"), ("Oil regime", "R")):
        add(
            "R21" + tag,
            "21",
            "stage21/illustrative_allocation.csv",
            f"period == 'later' and cost_bps == 5 and rule == '{name}'",
            name,
            "XLE",
            "2020–2026",
            "annualized_volatility_pct",
            "percent",
            "Verified Stage 21",
            "Illustrative annualized volatility at five-basis-point costs",
            "n",
            limitation="Historical illustration under execution and cash assumptions",
        )
    add(
        "R22",
        "23",
        "stage23/paired_forecasts.csv",
        "asset == 'WTI' and horizon == 5 and case == 'news' and model == 'Ridge' and base == 'F5 plus GPR variants' and extended == 'F5 plus GPR variants and conflict' and period == 'later'",
        "Ridge F5 plus GPR variants, with versus without conflict",
        "WTI",
        "2020–2026",
        "delta",
        "QLIKE delta",
        "Verified Stage 23",
        "Validation news gain does not extend to the full later cohort",
        "n",
        ("lo", "hi"),
        limitation="Sparse concurrent training history",
    )
    for field, tag in (("worst_actual", "A"), ("worst_prediction", "P")):
        add(
            "R23" + tag,
            "24",
            "stage24/brent_ridge_extrapolation.csv",
            "group == 'F5 plus GPR variants and conflict'",
            "Ridge, extended by GPR variants and conflict",
            "Brent",
            "2020-04-17 target interval",
            field,
            "squared return percentage points",
            "Fresh matched refit and prediction reconstruction",
            "Worst paired outcome of the extrapolation failure",
            "n_train",
            limitation="215 training observations in 2015",
        )
    # Stage 26 matched evidence is an extension of the existing register.
    if (ROOT / "results/stage24/paired_estimator_differences.csv").is_file():
        add(
            "R26-B8G", "26", "stage24/paired_estimator_summary.csv",
            "dgp == 'B8' and estimator == 'Gaussian' and sample == 'estimator-specific'",
            "Gaussian M5", "Simulated Brent", "Stage 14B B8, 400 reused paths",
            "coverage", "fraction", "Fresh paired replay and recovered interval checks",
            "353 of 400 intervals cover, including 27 of the 30 recovered pilot intervals",
            "valid_ci", ("coverage_low", "coverage_high"),
            limitation="Conditional on the B8 simulation design",
        )
        for scenario in ("A", "B", "B8", "D", "E"):
            add(
                "R26-" + scenario, "26", "stage24/paired_estimator_differences.csv",
                f"dgp == '{scenario}' and estimator == 'Student-t estimated df'",
                "Estimated Student-t minus Gaussian", "Simulated Brent",
                f"Stage 14B {scenario}, 400 reused paths", "rmse_difference", "percentage points",
                "Fresh paired replay and independent path-identity audit",
                "Paired transition-effect RMSE difference", "paired_estimates", ("rmse_low", "rmse_high"),
                limitation="Conditional on the archived simulation design and the usable fitted pairs.",
            )
        add(
            "R26-XLE20", "26", "stage24/matched_rankings.csv",
            "asset == 'XLE' and horizon == 20 and period == 'validation' and category == 'harmonized overall'",
            "Gaussian MS-GARCH", "XLE", "2016–2019 common sample", "qlike", "QLIKE",
            "Fresh matched frozen fit and score recalculation", "Numerical H20 validation winner", "n",
            limitation="The adjusted comparison does not establish a validation improvement.",
        )
    return pd.DataFrame(records)


if __name__ == "__main__":
    save(register(), "evidence_register")
