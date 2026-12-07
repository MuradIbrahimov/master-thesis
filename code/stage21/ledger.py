"""Consolidate prior experiment lineage, sample evidence and replay outcomes."""

import json

import pandas as pd

from integrity import (
    AUTHORIZED,
    HEAD,
    LOCAL,
    ROOT,
    baseline,
    new_inputs,
    read,
    receipt,
    save,
    sha256,
)

BR = "data/processed/01_brent_complete_case.csv"
BM = "data/processed/01_brent_max.csv"
WT = "data/processed/01_wti_robustness.csv"
P = "data/stage17/processed/"
T = "results/tables/"

# An experiment is an analysis family with a distinct input, estimator or purpose.
EXPERIMENTS = [
    (
        "01",
        "Original preparation and alternate oil calendars",
        "notebooks/01_data_preparation.ipynb",
        "data/raw/DCOILBRENTEU.csv | data/raw/DCOILWTICO.csv | data/raw/data_gpr_daily_recent.xls | data/raw/VIXCLS.csv",
        "Native positive-endpoint percentage log returns; complete, max and WTI panels",
        "GPRD previous calendar day; VIX prior eligible observation",
        "No backfill; retain blank and nonpositive prices in audit",
        BR,
    ),
    (
        "02",
        "Original distribution, dependence and stationarity diagnostics",
        "notebooks/02_statistical_diagnostics.ipynb",
        BR,
        "Oil log returns and squared/absolute returns; ARCH, autocorrelation and stationarity",
        "No forecast features",
        "Observed-return order; train/full diagnostics",
        T + "02_split_descriptive.csv",
    ),
    (
        "03",
        "Single variance and Gaussian/t GARCH",
        "notebooks/03_baseline_models.ipynb | code/stage03_corrections.py",
        BR,
        "Percentage log returns, constant and GARCH innovations",
        "Historical returns only",
        "Training to 2015; corrected likelihood and coverage",
        T + "03_correction_garch_comparison.csv",
    ),
    (
        "03",
        "Two- and three-state Markov",
        "code/stage03_corrections.py | notebooks/03_baseline_models.ipynb",
        BR,
        "State-specific Gaussian means and variances",
        "Constant transitions",
        "Training to 2015; label by variance",
        T + "03_model_comparison.csv",
    ),
    (
        "04",
        "Gaussian GPR/VIX TVTP and percentile scenarios",
        "notebooks/04_time_varying_transitions.ipynb",
        BR,
        "Gaussian TVTP on percentage log returns",
        "Lagged GPRD and VIX, fitting-sample z scores and P10/P90",
        "Complete case; same fit window and state labelling",
        T + "04_model_comparison.csv",
    ),
    (
        "05",
        "Sequential Brent benchmark forecasts",
        "code/stage05_forecast.py::audit_data,forecast_block | notebooks/05_forecast_evaluation.ipynb",
        BR + " | " + BM,
        "Expected squared return, including state means",
        "Lagged GPRD and VIX, fit-specific scaling",
        "Through 2015 validation; through 2019 later. Historical observed-return filter.",
        T + "05_forecasts.csv",
    ),
    (
        "05",
        "Alternative training start, stress cuts and paired losses",
        "code/stage05_forecast.py | notebooks/05_forecast_evaluation.ipynb",
        BR,
        "QLIKE, MSE/MAE, block intervals on matched forecasts",
        "Refit from 2007; recompute scaler on training window",
        "Stress exclusions applied as score sensitivity",
        T + "05_2007_start_validation_forecasts.csv",
    ),
    (
        "06",
        "WTI replication",
        "code/stage06_robustness.py::prepared,training_scale | notebooks/06_robustness_analysis.ipynb",
        WT,
        "Percentage log returns; Gaussian TVTP and GARCH",
        "Same GPR/VIX definitions as original",
        "Remove two undefined April 2020 log returns; fit/evaluate chronologically",
        T + "06_wti_forecasts.csv",
    ),
    (
        "06",
        "Predictor lags, GPR transform and early sample",
        "code/stage06_robustness.py | notebooks/06_robustness_analysis.ipynb",
        BR + " | " + BM,
        "Observed oil log returns",
        "log1p GPR, five-day GPR, five-observation VIX, and earlier fitting dates",
        "Matched common dates; scaling on each fitting window",
        T + "06_alternative_lag_performance.csv",
    ),
    (
        "07",
        "AI, oil-specific and keyword GPR",
        "code/stage07_oil_specific_gpr.py::prepare_data,scaled | notebooks/07_oil_specific_gpr.ipynb",
        BR + " | data/raw/ai_gpr_data_daily.csv",
        "Markov forecast of squared Brent return",
        "Lagged retrospectively reconstructed GPR variants and VIX",
        "Uses matched alternative-index dates and training-only scaling",
        T + "07_forecasts.csv",
    ),
    (
        "08",
        "Research consolidation and hypothesis evidence",
        "thesis/08_research_evidence_matrix.md | thesis/08_stage07_appendix.md",
        T + "05_performance.csv | " + T + "07_validation_forecast_comparison.csv",
        "Interpretive stage based on prior results",
        "Inherits earlier models",
        "No new estimations",
        None,
    ),
    (
        "09",
        "Publication timing, same-day VIX and sensitivity paths",
        "code/stage09_final_audit.py | notebooks/09_final_econometric_audit.ipynb",
        BR + " | data/raw/VIXCLS.csv | data/raw/data_gpr_daily_recent.xls",
        "Forecast timing and return calendar checks",
        "Recovered VIX dates; prior-source exclusion; seven-day GPR proxy",
        "Historical revised GPR; stricter origin convention",
        T + "09_calendar_interval_ledger.csv",
    ),
    (
        "09",
        "Original nested-model empirical bootstrap",
        "code/stage09_final_audit.py | notebooks/09_final_econometric_audit.ipynb",
        BR + " | " + T + "05_fitted_parameters.csv",
        "Simulated Brent under restricted model",
        "Condition on archived training paths",
        "Original seeded bootstrap, attempts ledger and nested restart",
        T + "09_parametric_bootstrap_replications.csv",
    ),
    (
        "10",
        "Expanded nested-model bootstrap and three-state checks",
        "code/stage10_statistical_strengthening.py::load_bootstrap_basis",
        BR + " | " + T + "09_parametric_bootstrap_replications.csv",
        "Simulated LR, three-state Hessian/boundary checks and robustness",
        "Archived fixed predictors and deterministic streams",
        "Expanded LR draws and validation comparison",
        "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv",
    ),
    (
        "11A",
        "OVX regime and timing comparisons",
        "code/stage11a_ovx/analysis.py",
        BR + " | " + WT + " | results/stage11a_ovx/11a_ovx_fred_download.csv",
        "Brent/WTI squared-return forecasts and Gaussian TVTP",
        "VIX, OVX and GPR as-of timing, matched origins and fit-only scaling",
        "Trim to observed OVX coverage; matched controls",
        "results/stage11a_ovx/11a_brent_split_coverage.csv",
    ),
    (
        "11B",
        "Original GDELT stress models",
        "code/stage11b/build_targets.py | code/stage11b/train_forecast.py",
        "data/stage11b/brent_stress_targets.csv | data/stage11b/wti_stress_targets.csv | data/stage11b",
        "Forward stress classification using trailing coverage and split embargo",
        "Sampled GKG news and lagged market-risk indicators",
        "Archive holes, no filling missing news as zero",
        "results/11b/data_coverage.csv",
    ),
    (
        "11B1",
        "Corrected GDELT measurement and secondary analyses",
        "code/stage11b1/build_corrected_features.py | code/stage11b1/train.py",
        "data/stage11b1/brent_stress_targets.csv | data/stage11b1/wti_stress_targets.csv | data/stage11b1",
        "Corrected sampled denominator and stress classification",
        "Historical manifest availability; corrected conflict/threat rates",
        "Revised measurement; original outcomes kept separately",
        "results/11b1/source_coverage_ledger.csv",
    ),
    (
        "12",
        "Original four-market GFEVD and robustness",
        "code/stage12/prepare_data.py | code/stage12/connectedness.py::gfevd",
        "data/stage12/common_market_returns.csv | data/stage12/xle_adjusted_prices.csv",
        "Abs-return VAR(1); 252/H10 primary; shorter and longer horizons and squared proxy",
        "Matched intervals and row-normalized generalized FEVD",
        "Four-market calendar and spot/energy-equity snapshots",
        "results/12_connectedness/rolling_connectedness.csv",
    ),
    (
        "12",
        "Regime and gas/XLE stress forecast",
        "code/stage12/regimes.py | code/stage12/build_forecast_panel.py | code/stage12/forecast.py",
        "data/stage12/forecast_panel.csv | data/stage12/filtered_regime_probabilities.csv",
        "Five matched-observation average of gas/XLE squared returns converted to stress target",
        "Connectedness ≥7 days old; risk quotes ≥2 days; previous filtered oil posterior",
        "Training model features use in-sample fitted oil parameters; validation/later refit windows differ",
        "data/stage12/forecast_panel.csv",
    ),
    (
        "13",
        "OPEC announcement effects and feasibility",
        "code/stage13/build_panel.py | code/stage13/estimate.py | code/stage13/robustness.py | code/stage13/regime.py",
        "data/stage13/published_daily_events.csv | data/stage13/matched_event_panel.csv | data/stage13/forward_volatility.csv",
        "Return and realized future volatility around event windows",
        "Published instrument values, pre-event financial risk",
        "Rare shocks and finite event windows; reduced-form scope",
        "results/13_opec_shocks/event_market_coverage.csv",
    ),
    (
        "14",
        "Monte Carlo outer pilot and interval sampling",
        "code/stage14/simulate.py::basis,generate | code/stage14/intervals.py | code/stage14/bootstrap.py",
        BR + " | " + T + "05_fitted_parameters.csv",
        "Synthetic Gaussian/t switching and GARCH DGPs",
        "Archived standardized predictors; DGP-specific deterministic streams",
        "3,699-observation generated paths, DGP design stored",
        "results/14_simulation/monte_carlo_replications.csv",
    ),
    (
        "14B",
        "Outer extension and nested B/C bootstrap",
        "code/stage14/extend400.py | code/stage14/bootstrap_extension400.py",
        "archives/stage14-outer.zip | archives/stage14-bootstrap.zip | results/14_simulation/monte_carlo_replications.csv",
        "Transition-effect calibration and conditional LR",
        "Same seed mapping as outer pilot",
        "400 outer per five extended DGPs; B 30 complete, C one pilot",
        "results/14_simulation/outer_replications_400.csv",
    ),
    (
        "14C",
        "Heavy-tail Gaussian/t empirical and forecast comparison",
        "code/stage14c/oil_models.py::samples,execute",
        BR + " | " + WT,
        "Gaussian/t fixed variance Markov; entry/persistence; sequential expected squared returns",
        "Training-scale GPR and VIX",
        "Validation 2016–19",
        "results/14c_heavy_tail/validation_forecast_paths.csv",
    ),
    (
        "14C",
        "Heavy-tail simulation and t-null LR test",
        "code/stage14c/simulation_validation.py | code/stage14c/t_null_bootstrap.py",
        "archives/stage14c-simulation.zip | archives/stage14c-bootstrap.zip | results/14c_heavy_tail/student_t_model_parameters.csv",
        "Fixed/estimated t degrees of freedom and LR calibration",
        "Fixed training regressor paths and original seed maps",
        "100 simulated pairs; 198 empirical bootstrap attempts",
        "results/14c_heavy_tail/student_t_null_bootstrap_draws.csv",
    ),
    (
        "15",
        "Spot audit, disruption masks and conditional density",
        "code/stage15/audit_forecasts.py::panel,data_audit | code/stage15/conditional.py | code/stage15/garch_control.py",
        BR
        + " | "
        + WT
        + " | "
        + T
        + "05_forecasts.csv | results/14c_heavy_tail/validation_forecast_paths.csv",
        "Quote-to-quote/gap returns, distribution and GARCH checks, forecast diagnostics",
        "Archived predictor lags, fixed parameters on evaluation paths",
        "Exclusion masks used for scoring; alternate calendars documented",
        "results/stage15/forecast_sensitivity.csv",
    ),
    (
        "16",
        "Haas MS-GARCH, external reference and stability",
        "code/stage16/estimate.py::sample,design,fit_cell | code/stage16/compare.py | code/stage16/validate.py",
        BR + " | " + WT + " | archives/stage16-fits.zip",
        "Parallel GARCH states and standardized Student-t/Gaussian emissions",
        "Train-only GPR/VIX transition scaling",
        "Pre-2016 training; 2007/2019 fit sensitivities; Stage 15 cross-reference",
        "results/stage16/forecast_and_residual_diagnostics.csv",
    ),
    (
        "16",
        "MS-GARCH bootstrap, recovery and boundary sensitivity",
        "code/stage16/bootstrap.py | code/stage16/recovery.py | code/stage16/boundary_sensitivity.py",
        "archives/stage16-bootstrap.zip | results/stage16/model_parameters.csv",
        "Conditional simulation and reference-state recovery",
        "Archived standardized GPR/VIX paths",
        "1,680 archived attempts; separate pilot/main/effect records",
        "results/stage16/bootstrap_main_draws.csv",
    ),
    (
        "17",
        "Expanded market quotes, funds and futures rolls",
        "code/stage17/prepare_panels.py::add_markets,price_features,futures_pairs",
        P
        + "observations.csv | "
        + P
        + "wti_contracts.csv | "
        + P
        + "etf_action_audit.csv",
        "Percentage log return; NAV cash reinvestment and split adjustment; linked WTI returns",
        "Reported timing assumptions for quote data",
        "Native histories plus oil-spine joins; WTI spot and futures negative values kept",
        "results/stage17/data_inventory.csv",
    ),
    (
        "17",
        "Release timing, economic inventory and ML targets",
        "code/stage17/prepare_panels.py::weekly_first_prints,asof,targets_for,build_panels",
        P
        + "observations.csv | "
        + P
        + "economic_announcements.csv | "
        + P
        + "ml_predictors.csv | "
        + P
        + "ml_targets.csv",
        "As-of market and economic covariates; forward means of squared Brent/WTI returns",
        "Availability-date feature joins, first-print/revised fields kept distinct",
        "7/28/120-day D/W/M freshness, split-end embargo, oil-calendar gaps",
        "results/stage17/processed_checksums.csv",
    ),
    (
        "18",
        "Multi-market and fundamental correlation analysis",
        "code/stage18/analyze.py::market_inputs,match",
        P
        + "futures_products.csv | "
        + P
        + "energy_investment.csv | "
        + P
        + "wti_contracts.csv",
        "Signed/absolute/squared returns and native frequency relationships",
        "Same-end, exact-interval and origin-available predictor variants",
        "Oil-spine plots; native quote intervals on included dates",
        "results/stage18/sample_coverage.csv",
    ),
    (
        "18",
        "Rolling four- and six-market connectedness",
        "code/stage18/spillovers.py::estimate | code/stage12/connectedness.py::gfevd",
        P + "futures_products.csv | " + P + "energy_investment.csv",
        "Same-span absolute return VAR(1)/252/H10, alternative lookbacks and proxies",
        "Window-end description; Stage 20 adds availability lag",
        "Exact intervals, exclude unstable VARs",
        "results/stage18/spillover_timeseries.csv",
    ),
    (
        "19",
        "Economic-factor MS, MS-GARCH and crisis sensitivities",
        "code/stage19/design.py::histories,frame_for | code/stage19/fit_models.py | code/stage19/summarize.py",
        P
        + "futures_products.csv | "
        + P
        + "ml_predictors.csv | "
        + P
        + "observations.csv | "
        + P
        + "economic_announcements.csv",
        "Matched oil forecasts and transition effects for inventory, production and futures",
        "Origin-aligned Stage 17 releases; limited first-print vintages; training-only scaling",
        "2015 fixed parameters; 2016–19 validation; 2020–26 historical evaluation",
        "results/stage19/sample_coverage.csv",
    ),
    (
        "19",
        "Economic conditional LR and effects bootstrap",
        "code/stage19/bootstrap.py",
        "data/stage19/fits | results/stage19/bootstrap_draws.csv | results/stage19/bootstrap_effects.csv",
        "Fixed-path null simulations and effect uncertainty",
        "Prespecified six Student-t fixed-variance tests, fitted models and seed ledger",
        "1,194 retained LR draws; bounded transition-effect refits",
        "results/stage19/bootstrap_summary.csv",
    ),
    (
        "20",
        "Lagged connectedness and leave-target-out VAR",
        "code/stage20/prepare.py::generate,align,base_panels | code/stage20/audit.py",
        "results/stage18/spillover_timeseries.csv | data/stage20/connectedness_windows.csv",
        "Total/received, directional, leave-target-out target-specific VAR",
        "Max availability of all underlying quotes strictly before origin; 10-day age limit",
        "35,125 windows; same six-market dates for reduced VAR",
        "results/stage20/predictor_availability.csv",
    ),
    (
        "20",
        "Connectedness MS, MS-GARCH and crisis sensitivities",
        "code/stage20/fit.py::sample,fit_job | code/stage20/scorecards.py",
        "data/stage20/connectedness_predictors.csv | data/stage20/fits",
        "Sequential expected squared returns and transition probability",
        "VIX/OVX, connectedness and local volatility with training-only scaling",
        "Native origin dates, breaks, frozen through-2015 parameters",
        "results/stage20/sample_coverage.csv",
    ),
    (
        "20",
        "Conditional LR and bounded effect refits",
        "code/stage20/inference.py | code/stage20/refit.py | code/stage20/effect_recovery.py",
        "results/stage20/bootstrap_draws.csv | results/stage20/bootstrap_recovery_draws.csv | results/stage20/effect_recovery_draws.csv",
        "Fixed-path conditional likelihood and effects bootstrap",
        "Generated predictor endogeneity explicitly conditional",
        "Brent dynamic 999 draws, other primary 199 each",
        "results/stage20/primary_conditional_tests.csv",
    ),
]


def describe_samples(path):
    if not path or not (ROOT / path).is_file() or not path.endswith(".csv"):
        return "", 0
    header = pd.read_csv(ROOT / path, nrows=0).columns
    if "forecast_date" in header:
        date = "forecast_date"
    else:
        date = next(
            (
                name
                for name in ("date", "window_end", "first_target", "first")
                if name in header
            ),
            None,
        )
    split = next((name for name in ("split", "period") if name in header), None)
    if date and split:
        keys = [
            date,
            split,
            *[
                name
                for name in ("market", "model", "benchmark", "sample")
                if name in header
            ],
        ]
        table = pd.read_csv(ROOT / path, usecols=keys, low_memory=False)
        out = []
        for label, group in table.groupby(split):
            ds = pd.to_datetime(group[date], format="mixed", errors="coerce").dropna()
            if len(ds):
                out.append(
                    f"{label}: {ds.nunique()} distinct dates ({ds.min().date()}–{ds.max().date()}); {len(group)} rows"
                )
        return "; ".join(out), len(table)
    table = pd.read_csv(ROOT / path, low_memory=False)
    return (
        "Exact per-model counts and native dates are in the linked table or source fit/sample ledger.",
        len(table),
    )


def experiments(statuses):
    result = []
    files = receipt()["files"]
    for i, (
        stage,
        experiment,
        code,
        sources,
        target,
        predictors,
        timing,
        evidence,
    ) in enumerate(EXPERIMENTS, 1):
        samples, n = describe_samples(evidence)
        tags = statuses.get(stage, {})
        exact = {}
        for name in sources.split(" | "):
            if name in files:
                exact[name] = files[name]["sha256"]
            elif (AUTHORIZED / name).is_file():
                exact[name] = sha256(AUTHORIZED / name)
        result.append(
            dict(
                group="experiment",
                stage=stage,
                identifier=f"E{i:02d}",
                experiment=experiment,
                status=tags.get("status", "PARTIALLY VERIFIED"),
                paths=sources,
                source_code=code,
                source_sha256=json.dumps(exact, sort_keys=True),
                data_version=HEAD,
                target=target,
                predictors=predictors,
                timing_and_missing=timing,
                sample_counts_and_dates=samples,
                sample_evidence=evidence,
                n=n,
                evidence=tags.get(
                    "evidence",
                    "Source, stored artifacts and paths inspected. No full fresh rerun demonstrated.",
                ),
                replay_class=tags.get("class", "code and archived artifact inspection"),
            )
        )
    return result


def inventory():
    original = read("data_inventory", ROOT / "results/stage17")
    additions = {
        "brent": ("futures_products.csv", BR + " | " + BM),
        "wti": (
            "futures_products.csv",
            WT + " | data/processed/01_wti_price_return_audit.csv",
        ),
        "henry_hub": ("futures_products.csv", "data/stage12/common_market_returns.csv"),
        "vix": ("ml_predictors.csv", BR + " | " + WT),
        "ovx": ("ml_predictors.csv", "results/stage11a_ovx/11a_ovx_fred_download.csv"),
        "gpr_original": ("ml_predictors.csv", BR),
        "xle_adjusted_close": (
            "energy_investment.csv",
            "data/stage12/xle_adjusted_prices.csv",
        ),
        "xle_nav_total": ("energy_investment.csv", "etf_action_audit.csv"),
        "spy_nav_total": ("energy_investment.csv", "etf_action_audit.csv"),
        "xop_nav_total": ("energy_investment.csv", "etf_action_audit.csv"),
        "heating_oil_spot": (
            "futures_products.csv",
            "Native heating oil spot quotes, separate from linked distillate contracts",
        ),
        "diesel_spot": (
            "futures_products.csv",
            "Native ULSD spot quotes, separate from linked distillate contracts",
        ),
    }
    for row in original.itertuples():
        name = row.variable
        prepared, alternative = additions.get(
            name,
            (
                "wti_contracts.csv"
                if name in {"wti_front", "wti_second"}
                else "economic_fundamentals.csv"
                if row.frequency in {"M", "W"}
                else "ml_predictors.csv",
                "See archived case-specific input and Stage 17 metadata",
            ),
        )
        yield dict(
            group="authority",
            stage="17",
            experiment=name,
            status="VERIFIED",
            paths=P + "observations.csv | " + P + prepared,
            source_code="code/stage17/prepare_panels.py",
            snapshot=row.dataset,
            source_sha256=row.source_sha256,
            data_version=HEAD,
            target=row.units,
            predictors=row.transformations,
            timing_and_missing=f"{row.timing_rule}; {row.missing_treatment}; {row.vintage_availability}",
            sample_counts_and_dates=f"{row.first_observation} to {row.last_observation}",
            n=row.observed_count,
            evidence=f"Alternate use: {alternative}; {row.original_source_url}",
        )
    for stage, name, path, source, alternate in (
        (
            "12",
            "Original four-market index",
            "results/12_connectedness/rolling_connectedness.csv",
            "code/stage12/connectedness.py",
            "Historical intersection and original return calendar.",
        ),
        (
            "18",
            "Expanded six-market and matched four-market indices",
            "results/stage18/spillover_timeseries.csv",
            "code/stage18/spillovers.py",
            "Exact same intervals across members. More markets change the normalization.",
        ),
        (
            "20",
            "Forecast-origin connectedness",
            "data/stage20/connectedness_predictors.csv",
            "code/stage20/prepare.py",
            "Latest strictly origin-available window and five-market re-estimated leave-outs.",
        ),
        (
            "11B1",
            "GDELT corrected measurement",
            "data/stage11b1 | results/11b1/source_coverage_ledger.csv",
            "code/stage11b1/build_corrected_features.py",
            "Stage 11B retains initial indicator version; Stage 17 inherits corrected pulse rates.",
        ),
        (
            "13",
            "OPEC event instruments",
            "data/stage13/published_daily_events.csv",
            "code/stage13/inspect_source.py",
            "Archived, checksum-matched Jun25 publisher workbook. Jun23 remains a separate vintage.",
        ),
    ):
        yield dict(
            group="authority",
            stage=stage,
            experiment=name,
            status="VERIFIED",
            paths=path,
            source_code=source,
            source_sha256=receipt()["files"].get(path, {}).get("sha256"),
            data_version=HEAD,
            evidence=alternate,
        )


def layout_checks():
    events = read(
        "economic_announcements", parse_dates=["reference_date", "event_date"]
    )
    sample = events.loc[
        events.event.eq("EIA crude inventories")
        & events.reference_date.eq("2019-06-21")
    ]
    assert sample.event_date.dt.strftime("%Y-%m-%d").tolist() == [
        "2019-06-26",
        "2019-07-03",
    ]
    original = read(
        "observations", parse_dates=["observation_date", "original_release_date"]
    )
    first = original.loc[original.variable.eq("us_crude_stocks_first_print")]
    verified = first.loc[first.observation_date.eq("2019-06-21")]
    assert len(verified) == 1 and verified.original_release_date.iloc[
        0
    ] == pd.Timestamp("2019-06-26")
    assert not first.observation_date.eq("2019-06-28").any()
    yield dict(
        group="issue",
        stage="17",
        experiment="Repeated WPSR payload saved under July 3, 2019",
        status="CORRECTED",
        paths="data/stage17/raw/weekly/2019_06_26.csv | data/stage17/raw/weekly/2019_07_03.csv | data/stage17/processed/economic_announcements.csv",
        n=2,
        evidence="The announcement ledger has two entries for June 21. Preserve the earlier June 26 print and discard the duplicate for any event selection. The June 28 first print remains unavailable. The normalized series and Stage 19 histories select the first reference-week occurrence, so their inputs are already correct.",
    )


def main():
    count, missing = baseline()
    statuses = json.loads((LOCAL / "replay_status.json").read_bytes())
    ingest = read("input_checks", LOCAL).to_dict("records")
    checks = [
        *experiments(statuses),
        *inventory(),
        *ingest,
        *layout_checks(),
        dict(
            group="verification",
            stage="21A",
            experiment="Research baseline preservation",
            status="VERIFIED",
            n=count,
            evidence=f"Original workspace receipts, controlled inputs and HEAD {HEAD}; {len(missing)} controlled-input gaps.",
        ),
    ]
    for row in new_inputs():
        if row["status"] == "PARTIALLY VERIFIED":
            raise ValueError(f"Unresolved input discrepancy: {row}")
    checks.extend(statuses.get("additional", []))
    save(pd.DataFrame(checks), "audit_ledger")


if __name__ == "__main__":
    main()
