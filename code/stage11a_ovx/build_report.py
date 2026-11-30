"""Build the final Stage 11A report from saved new results only."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage11a_ovx"
REPORT = ROOT / "reports/stage11a_ovx"


def md(frame, precision=4):
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for x in row:
            if isinstance(x, (float, np.floating)):
                cells.append(f"{x:.{precision}f}" if np.isfinite(x) else "NA")
            else:
                cells.append(str(x))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read(name):
    return pd.read_csv(OUT / name)


def main():
    required = [
        OUT / f"11a_{oil}_{pair}_lr_bootstrap_summary.csv"
        for oil, pair in (
            ("brent", "H6"),
            ("brent", "H7"),
            ("wti", "H6"),
            ("wti", "H7"),
        )
    ]
    complete = all(
        p.exists() and (lambda r: r.valid >= r.target_valid)(pd.read_csv(p).iloc[0])
        for p in required
    )
    checklist = OUT / "11a_independent_verification_checklist.csv"
    failed = checklist.exists() and pd.read_csv(checklist).status.eq("FAIL").any()
    status = (
        "NOT READY; independent verification has a failed check"
        if failed
        else "CONDITIONAL PASS for the retrospective calculation"
        if complete
        else "IN PROGRESS; conditional LR bootstrap targets have not all completed"
    )
    lines = [
        "# Stage 11A: OVX feasibility, econometric comparison and independent verification",
        "",
        f"**Status: {status}; real-time GPR timing remains unresolved.** "
        "The Stage 11A extension uses a new matched sample and new fits. It preserves all Stage 01–10 files and the thesis document. "
        "Its hypotheses H6–H8 were introduced for this extension after the earlier thesis analysis; they are not presented as original prespecified hypotheses.",
        "",
        "## Feasibility and information timing",
        "",
        "[FRED OVXCLS](https://fred.stlouisfed.org/series/OVXCLS) is a CBOE crude-oil ETF option-implied volatility index, recorded as a daily close, beginning 2007-05-10. "
        "[FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) is a stock-market option-implied volatility index. "
        "Market quotes are selected from the pinned OVX CSV and existing VIX file if dated at least two calendar days before a target return, with a seven-day maximum age. "
        "This avoids using a same-day close but does not independently prove the precise historical intraday dissemination timestamp. "
        "The [official GPR source](https://www.matteoiacoviello.com/gpr.htm) says daily recent values are updated weekly and subject to revision; the seven-calendar-day revised-history lag is only a publication-delay proxy. "
        "All GPR-containing forecasts are historical pseudo-out-of-sample. The 2020–2026 evaluation is exploratory reuse of a period previously examined in Stages 05–10.",
        "",
        "The target is the log return between immediately previous observed positive oil prices, in percentage points. Irregular intervals are recorded and remain one model update. "
        "The broader Brent and WTI return ledgers were used; WTI 20–21 April 2020 remain undefined because of the nonpositive price endpoint, while 22 April is retained. Same-day VIX availability is never an inclusion criterion. "
        "All four Markov specifications have exact common dates within each oil and fitting/evaluation period. New AIC/BIC values are compared only within that matched Stage 11A sample, not against the older 2000-start Stage 04 fits. "
        "The first matched Brent and WTI dates are 2007-05-14 because the primary OVX quote lag excludes 10–11 May targets. "
        "Relative to the original Brent complete-case file, this construction recovers 8 training, 21 validation and 13 later dates after the OVX start; those dates had usable prior VIX quotes despite absent same-day VIX.",
        "",
    ]
    cover = []
    for oil in ("brent", "wti"):
        cov = read(f"11a_{oil}_split_coverage.csv")
        for row in cov.itertuples():
            cover.append(
                dict(
                    oil=oil,
                    split=row.split,
                    broad_valid_returns=row.broad_valid_returns,
                    matched=row.matched,
                    missing_ovx=row.missing_ovx,
                    missing_vix=row.missing_vix,
                    missing_gpr=row.missing_gpr,
                )
            )
    lines += [
        md(pd.DataFrame(cover).sort_values(["oil", "split"])),
        "",
        "Full annual coverage, source dates, assumed availability fields, exclusions and original-input hashes are in the Stage 11A result directory. "
        "The pinned OVX source CSV and retrieval metadata are preserved there. Original raw acquisition timestamps remain unknown.",
        "",
        "## Model fit, transition effects and numerical reliability",
        "",
        "All Markov models use two Gaussian states with switching means and variances. The transition logit gives the probability of destination-low conditional on the origin state. "
        "States were reordered by variance, and the destination × origin library tensor was checked against an origin-row direct-logit reconstruction. "
        "Each primary Markov fit used three seeded starts and retained the highest verified converged likelihood. "
        "Every saved primary start converged without a captured warning. The installed optimizer did not expose a usable iteration count in the saved return field; that field is blank, not assumed to be zero. "
        "Likelihood spread, covariance conditioning, standard errors, state occupancy and near-boundary transitions are in the linked diagnostics.",
        "",
    ]
    for oil in ("brent", "wti"):
        fit = read(f"11a_{oil}_model_fit.csv")
        f = fit.loc[
            fit.case.eq(f"{oil}_validation")
            & fit.model.isin(("M4_new", "M5_new", "M6_new", "M7_new")),
            [
                "model",
                "n",
                "llf",
                "aic",
                "bic",
                "successful_starts",
                "ll_spread",
                "min_transition",
                "high_filtered_occupancy",
            ],
        ]
        lines += [
            f"### {oil.upper() if oil == 'wti' else oil.title()} training fit",
            "",
            md(f, 5),
            "",
        ]
        scenario = read(f"11a_{oil}_transition_scenarios.csv")
        bounds = read("11a_bounded_scenario_intervals.csv")
        focus = scenario.loc[
            (
                (scenario.model.eq("M6_new") & scenario.predictor.eq("ovx"))
                | (scenario.model.eq("M7_new") & scenario.predictor.eq("gpr"))
            ),
            [
                "model",
                "predictor",
                "transition",
                "probability_p10",
                "probability_p90",
                "contrast_pp",
            ],
        ]
        focus = focus.merge(
            bounds.loc[
                bounds.oil.eq(oil),
                [
                    "model",
                    "predictor",
                    "transition",
                    "bounded_ci95_low_pp",
                    "bounded_ci95_high_pp",
                ],
            ],
            on=["model", "predictor", "transition"],
        )
        lines += [
            "OVX and GPR low-to-high and high-to-high p90−p10 contrasts, holding other predictors at fitting-sample medians (probability contrast in percentage points):",
            "",
            md(focus, 3),
            "",
        ]
    lines += [
        "The bounded intervals transform 10,000 draws from the fitted asymptotic covariance; they remain conditional model approximations. "
        "Brent OVX fits have transition probabilities as small as about 2×10⁻⁷ and a nontrivial near-boundary fraction. "
        "The high-state occupancy is not negligible and all reported covariance matrices are finite, but near-deterministic transitions make ordinary symmetric Wald interpretations fragile. "
        "VIX and OVX are correlated (Brent training r≈0.80; VIFs≈2.83–2.87), so the large OVX scenario contrast is conditional on holding VIX fixed and should not be interpreted as an isolated causal shock.",
        "",
    ]
    cov = read("11a_covariance_diagnostics.csv")
    cov = cov.loc[
        cov.case.str.endswith("validation") & cov.model.isin(("M6_new", "M7_new")),
        [
            "oil",
            "model",
            "covariance_min_eigen",
            "covariance_condition_number",
            "missing_standard_errors",
            "min_transition",
            "near_boundary_fraction",
            "min_state_occupancy",
        ],
    ]
    lines += [
        "Numerical conditioning for the OVX models at the training fits:",
        "",
        md(cov, 6),
        "",
    ]
    corrrows = []
    for oil in ("brent", "wti"):
        corr = pd.read_csv(OUT / f"11a_{oil}_predictor_correlations.csv", index_col=0)
        vif = pd.read_csv(OUT / f"11a_{oil}_vif.csv").set_index("predictor")
        corrrows.append(
            dict(
                oil=oil,
                vix_ovx_correlation=corr.loc["vix_lag", "ovx_lag"],
                vix_vif=vif.loc["vix", "vif"],
                ovx_vif=vif.loc["ovx", "vif"],
                gpr_vif=vif.loc["gpr", "vif"],
            )
        )
    lines += [
        "Matched-training predictor dependence:",
        "",
        md(pd.DataFrame(corrrows), 4),
        "",
    ]
    lines += [
        "## Nested likelihood inference",
        "",
        "LR statistics compare exactly matched training dates. The nominal chi-square values in the nested table are descriptive references. "
        "Primary inference is the conditional parametric bootstrap: simulate under the restricted fit on fixed historical predictor paths and refit both models with two starts each. "
        "Add-one p-values, Monte Carlo SEs, exact binomial intervals, every simulation, fit attempt, warning and runtime are saved. "
        "These results test conditional in-sample fit only; they are unadjusted for multiple comparisons.",
        "",
    ]
    lrrows = []
    for oil in ("brent", "wti"):
        for pair in ("H6", "H7", "OVX_beyond_GPR"):
            path = OUT / f"11a_{oil}_{pair}_lr_bootstrap_summary.csv"
            if path.exists():
                row = pd.read_csv(path).iloc[0]
                lrrows.append(
                    dict(
                        oil=oil,
                        pair=pair,
                        LR=row.observed_lr,
                        valid=int(row.valid),
                        target=int(row.target_valid),
                        exceedances=int(row.exceedances),
                        add_one_p=row.add_one_p,
                        MC_SE=row.mc_se,
                        binomial_CI_low=row.binomial_ci95_low,
                        binomial_CI_high=row.binomial_ci95_high,
                    )
                )
            else:
                nested = read(f"11a_{oil}_nested_lr.csv")
                hyp = "OVX beyond VIX and GPR" if pair == "OVX_beyond_GPR" else pair
                nr = nested.loc[
                    nested.case.eq(f"{oil}_validation") & nested.hypothesis.eq(hyp)
                ].iloc[0]
                lrrows.append(
                    dict(
                        oil=oil,
                        pair=pair,
                        LR=nr.lr,
                        valid=0,
                        target=0,
                        exceedances=np.nan,
                        add_one_p=np.nan,
                        MC_SE=np.nan,
                        binomial_CI_low=np.nan,
                        binomial_CI_high=np.nan,
                    )
                )
    lines += [md(pd.DataFrame(lrrows), 5), ""]
    if any(row["target"] > 0 and row["valid"] < row["target"] for row in lrrows):
        lines += [
            "**Bootstrap execution remains in progress.** Do not treat a partial p-value as final inferential evidence.",
            "",
        ]
    diag_path = OUT / "11a_bootstrap_optimizer_summary.csv"
    if diag_path.exists():
        diagnostic = pd.read_csv(diag_path)
        lines += [
            "Conditional-bootstrap optimizer diagnostics (summed fit runtime overlaps across workers):",
            "",
            md(
                diagnostic[
                    [
                        "oil",
                        "pair",
                        "replications",
                        "attempted_starts",
                        "valid_starts",
                        "failed_starts",
                        "warning_starts",
                        "maximum_successful_ll_spread",
                        "median_successful_ll_spread",
                    ]
                ],
                5,
            ),
            "",
        ]
    lines += [
        "## Chronological forecast evaluation",
        "",
        "Training-only estimates generate 2016–2019 one-step validation forecasts. Locked specifications were refit through 2019 and evaluated on 2020-01-01–2026-10-26 without later-period parameter estimation. "
        "Filtered states and prior GARCH residuals update sequentially after each forecast. QLIKE uses the predicted conditional **second moment**, not the variance alone, against squared returns. "
        "Predictive log scores use Gaussian, standardized Student-t or Gaussian-mixture densities as appropriate. Returns and predicted volatility are in percentage points; second moments are squared percentage points, MSE is in fourth-power percentage-point units, and negative log score is in nats.",
        "",
    ]
    for oil in ("brent", "wti"):
        perf = read(f"11a_{oil}_performance.csv")
        pairs = read(f"11a_{oil}_paired_qlike.csv")
        lines += [
            f"### {oil.upper() if oil == 'wti' else oil.title()} forecast scores",
            "",
            md(perf[["period", "model", "n", "qlike", "mse", "log_score"]], 5),
            "",
            "Paired QLIKE, left minus right; negative favors left. The ten-observation block is primary:",
            "",
            md(
                pairs.loc[
                    pairs.block_length.eq(10) & pairs.left.isin(("M6_new", "M7_new")),
                    [
                        "period",
                        "left",
                        "right",
                        "n",
                        "mean_qlike_left_minus_right",
                        "basic_ci95_low",
                        "basic_ci95_high",
                        "equal_tail_p",
                    ],
                ],
                5,
            ),
            "",
        ]
    lines += [
        "All paired models use the same dates. Five- and twenty-observation block results are saved separately. "
        "A numerical loss advantage with a zero-containing interval is not treated as established improvement. "
        "The 2020+ series was already inspected in earlier thesis stages and is not an independent new test for this post hoc OVX extension.",
        "",
    ]
    rob = read("11a_robustness_validation_performance.csv")
    rp = read("11a_robustness_paired_qlike.csv")
    lines += [
        "## Bounded robustness checks",
        "",
        "The Brent validation sensitivities were fixed to log(1+OVX), a 2010-start fitting window, combined longer market/GPR lags, and an exact-date primary-lag control. "
        "The same 2016–2019 dates are evaluated within each case; the combined longer-lag training sample loses one date, which the exact-date control isolates.",
        "",
        md(
            rob.loc[
                rob.model.isin(("M6_new", "M7_new")),
                ["case", "model", "n", "qlike", "log_score"],
            ],
            5,
        ),
        "",
        md(
            rp.loc[
                rp.left.eq("M7_new") & rp.right.eq("M6_new"),
                [
                    "case",
                    "n",
                    "mean_qlike_left_minus_right",
                    "basic_ci95_low",
                    "basic_ci95_high",
                    "equal_tail_p",
                ],
            ],
            5,
        ),
        "",
        "The longer-lag contrast reverses the primary sign on matched validation dates, even after the one-row sample difference is controlled. "
        "It is a sensitivity finding using revised GPR and several comparisons, not proof of a deployable or robust GPR forecast gain. "
        "The 2010-start case changes the economic training period as well as coverage; it must not replace the primary sample.",
        "",
    ]
    lines += [
        "## Extreme episodes and limitations",
        "",
        "The primary evaluation retains all extreme observations. Calendar 2020 and 2022 are fixed event windows; other years and an excluding-2020 aggregate are tabulated separately. "
        "For Brent, 2020 accounts for most of the exploratory M7−Gaussian-GARCH test QLIKE gap. "
        "The top 1% absolute-return share of the summed QLIKE is descriptive and depends on the return-unit normalization of QLIKE; it is not an invariant risk concentration measure. "
        "Event decomposition tables and year-by-year scores accompany the complete forecast ledger.",
        "",
    ]
    for oil in ("brent", "wti"):
        ex = read(f"11a_{oil}_excluding_2020_performance.csv")
        event = read(f"11a_{oil}_event_loss_contributions.csv")
        top = read(f"11a_{oil}_extreme_contributions.csv")
        lines += [
            f"### {oil.upper() if oil == 'wti' else oil.title()} event decomposition",
            "",
            "Excluding calendar 2020 (descriptive; primary full-period score above remains unchanged):",
            "",
            md(
                ex.loc[
                    ex.model.isin(("M6_new", "M7_new", "B1", "B1-t")),
                    ["model", "n", "qlike", "log_score"],
                ],
                5,
            ),
            "",
            "Subset contributions to the full mean paired QLIKE difference:",
            "",
            md(
                event.loc[
                    event.left.eq("M7_new") & event.right.isin(("M6_new", "B1")),
                    [
                        "left",
                        "right",
                        "event",
                        "n",
                        "subset_mean",
                        "contribution_to_full_mean",
                    ],
                ],
                5,
            ),
            "",
            "Top 1% absolute-return share of the summed QLIKE (unit-dependent descriptive statistic):",
            "",
            md(
                top.loc[
                    top.model.isin(("M6_new", "M7_new", "B1")),
                    [
                        "model",
                        "top_count",
                        "top_1pct_threshold_abs_return_pct",
                        "top_share_of_qlike_sum",
                    ],
                ],
                5,
            ),
            "",
        ]
    lines += [
        "## Scientific answers and stage decision",
        "",
        "1. **OVX incremental information (H6):** The new OVX-dependent model has materially higher matched-sample training likelihood than VIX-only in both oils and improves validation QLIKE; interpret with the conditional LR bootstrap, correlated predictors and boundary flags.",
        "2. **GPR after OVX and VIX (H7):** The primary new matched training LR is small and the primary GPR-entry probability intervals include zero. No reliable incremental conditional effect is established by the main specification.",
        "3. **Forecasting (H8):** M7 does not improve primary validation QLIKE over M6 for either oil. A longer-lag Brent sensitivity favors M7, but other cases and the revised-GPR timing caveat prevent a general gain claim.",
        "4. **Precision and stability:** Three-start main fits converge with small likelihood spreads and finite covariance estimates; some OVX transitions are near deterministic and scenario uncertainty is model conditional.",
        "5. **Brent versus WTI:** OVX improves the VIX-only validation score in both oils. GPR beyond OVX does not improve the primary validation score in either. Magnitudes and state patterns differ.",
        "6. **Timing:** The combined conservative lag changes the Brent M7−M6 ranking; exact-date control shows the change is due to lag values rather than one excluded training row. Historical GPR availability and intraday market timestamps remain unresolved.",
        "7. **Thesis integration:** OVX is a useful supplementary benchmark, preferably an appendix or tightly qualified extension. It does not overturn the central finding that revised GPR supplies no robust incremental forecasting benefit. The later period is exploratory reuse.",
        "",
        "**Decision:** Conditional methodological pass if the final bootstrap targets and independent checklist pass. A numerical verification FAIL would change this to **NOT READY**. "
        "Point-in-time GPR and precise market publication timing remain unresolved limitations rather than PASS checks.",
        "",
        "## Unresolved issues",
        "",
        "- No complete point-in-time GPR vintage or exact historical release timestamp was established; all GPR-based forecasts remain retrospective pseudo-out-of-sample.",
        "- Exact historical intraday VIX/OVX dissemination and oil-price quotation times were not reconstructed. The explicit two-calendar-day market lag is conservative but its timestamp assumption is not externally proven.",
        "- OVX starts in 2007, so the Stage 11A training sample excludes earlier years and changes the economic mix; shorter-window findings are sensitive to that choice.",
        "- Some Brent OVX transition probabilities are near boundaries, and conditional covariance intervals do not address Gaussian model misspecification or causal confounding.",
        "- The 2020+ series was previously examined; Stage 11A's later-period scores and many comparison p-values are exploratory and unadjusted for model/specification searches.",
        "- Optimizer iteration counts were unavailable in the saved statsmodels return field; starts, convergence, warnings, likelihood spreads and runtime are logged instead.",
        "",
        "## Reproducibility and files",
        "",
        "Run `analysis.py prepare`, `analysis.py main`, `analysis.py robustness`, `analysis.py postprocess`, `diagnostics.py`, the conditional `bootstrap.py` jobs, and finally `verify.py`. "
        "The [model specification](11a_model_specifications.md), [timing and feasibility note](11a_feasibility_and_timing.md), "
        "[independent checklist](11a_independent_verification.md), [original input hashes](../../results/stage11a_ovx/11a_original_input_hashes.csv), "
        "[OVX pin metadata](../../results/stage11a_ovx/11a_ovx_source_metadata.json), and all numerical CSVs are separate Stage 11A artifacts. "
        "No original data, model results, notebooks, thesis chapter or Google Doc was edited; no commit or push was made.",
    ]
    (REPORT / "11a_stage_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("Stage 11A report generated")


if __name__ == "__main__":
    main()
