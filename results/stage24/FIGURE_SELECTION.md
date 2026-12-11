# Proposed main-text tables and figures

This selection references the existing figures and evidence. Use the numerical register for exact values, units, sample cutoffs, uncertainty and provenance.

| Main text | Existing table, figure or numerical source |
|---|---|
| Data and chronological design | [Stage 17 data inventory](../stage17/data_inventory.csv), [Stage 21 reconciliation](../stage21/AUDIT.md), [Stage 22 matched dates](../stage22/sample_coverage.csv) |
| Return diagnostics and volatility clustering | [Return distributions](../figures/02_return_distributions.png), [original diagnostics](../tables/02_split_descriptive.csv) |
| Fitted states and competing volatility specifications | [Two-state probabilities](../figures/03_m1_probabilities.png), [two- and three-state likelihoods](../tables/03_model_comparison.csv), [state characteristics](../stage16/state_characteristics.csv) |
| GPR and VIX conditional associations | [Original scenarios](../tables/06_transition_scenarios.csv), [Gaussian and Student-t GPR intervals](../14c_heavy_tail/gpr_transition_contrasts.csv), [VIX contrasts](../14c_heavy_tail/vix_transition_contrasts.csv) |
| Monte Carlo and heavy-tail robustness | [Paired estimator recovery](../14c_heavy_tail/simulation_estimator_comparison.csv), [400-path coverage](../14_simulation/coverage_400.csv), [Student-t bootstrap](../14c_heavy_tail/student_t_null_bootstrap_summary.csv) |
| MS-GARCH and forecast performance | [Training likelihood and BIC](../stage16/primary_training_model_comparison.csv), [validation paired losses](../stage16/validation_paired_losses.csv), [Stage 16 figures](../figures/stage16/CAPTIONS.md) |
| Physical and cross-market context | [Historical crude extraction](../stage18/figures/05_crude_extraction.png), [matched market heatmap](../stage18/figures/01_market_heatmaps.png), [connectedness over time](../stage20/figures/01_connectedness_oil_volatility.png) |
| Incremental economic factors and connectedness | [Economic loss intervals](../stage19/figures/04_paired_forecasts.png), [connectedness LR and losses](../stage20/REPORT.md) |
| XLE practical results | [Oil-feature ablation](../stage21/figures/02_xle_oil_features.png), [paired XLE HAR comparisons](../stage22/paired_loss_intervals.csv), [tracking error](../stage21/tracking_error.csv) |
| Matched forecasting benchmark, horizons and learners | [Matched rankings](matched_rankings.csv), [horizon figure](../stage22/figures/01_benchmarks_horizons.png), [primary comparisons](../stage22/principal_tests.csv) |
| Announcements and geopolitical news | [Inventory and crisis figure](../stage23/figures/03_inventory.png), [forecast increments](../stage23/figures/07_forecast.png), [primary tests](../stage23/principal_tests.csv) |
| Scientific conclusions | [Hypothesis evidence](../../thesis/08_research_evidence_matrix.md), [numerical evidence register](evidence_register.csv) |

Retain optimizer starts, invalid bootstrap draws, Hessian and boundary details, model-label overlap, point-in-time timing assumptions, the separate OVX and GDELT studies, the OPEC instrument sensitivities, release coverage, and overlapping-event controls as appendices. Place disaggregated horizon and crisis grids, spread and petroleum-product scorecards, NAV and tracking details, and the trading-cost illustration alongside those appendices. Existing figures for these analyses remain indexed under each stage.

## Consolidated matched and simulation figures

The paired validation QLIKE chart displays the selected Student-t GARCH comparisons and their intervals. The switching-only QLIKE grid displays the additional Gaussian switching models, including the XLE H20 validation winner. The broader forecast grids show selected specifications such as Ridge F1. The full numerical ranking is in the score table. For the manuscript, the paired simulation differences and paired forecast intervals complement Tables 8 and 13. The historical fit versus forecast scatter and April 2020 Ridge panel document distinct forecast limitations. [Complete rankings](matched_rankings.csv) · [Paired loss intervals](harmonized_paired_losses.csv)

| Figure | PNG | SVG |
| --- | --- | --- |
| brent ridge april 2020 | [PNG](signoff_figures/brent_ridge_april_2020.png) | [SVG](signoff_figures/brent_ridge_april_2020.svg) |
| h5 forecast and loss | [PNG](signoff_figures/h5_forecast_and_loss.png) | [SVG](signoff_figures/h5_forecast_and_loss.svg) |
| historical fit vs forecast | [PNG](signoff_figures/historical_fit_vs_forecast.png) | [SVG](signoff_figures/historical_fit_vs_forecast.svg) |
| mae later | [PNG](signoff_figures/mae_later.png) | [SVG](signoff_figures/mae_later.svg) |
| mae validation | [PNG](signoff_figures/mae_validation.png) | [SVG](signoff_figures/mae_validation.svg) |
| paired qlike later | [PNG](signoff_figures/paired_qlike_later.png) | [SVG](signoff_figures/paired_qlike_later.svg) |
| paired qlike validation | [PNG](signoff_figures/paired_qlike_validation.png) | [SVG](signoff_figures/paired_qlike_validation.svg) |
| paired simulation differences | [PNG](signoff_figures/paired_simulation_differences.png) | [SVG](signoff_figures/paired_simulation_differences.svg) |
| paired simulation distributions | [PNG](signoff_figures/paired_simulation_distributions.png) | [SVG](signoff_figures/paired_simulation_distributions.svg) |
| paired simulation history and calibration | [PNG](signoff_figures/paired_simulation_history_and_calibration.png) | [SVG](signoff_figures/paired_simulation_history_and_calibration.svg) |
| paired simulation performance | [PNG](signoff_figures/paired_simulation_performance.png) | [SVG](signoff_figures/paired_simulation_performance.svg) |
| qlike later | [PNG](signoff_figures/qlike_later.png) | [SVG](signoff_figures/qlike_later.svg) |
| qlike validation | [PNG](signoff_figures/qlike_validation.png) | [SVG](signoff_figures/qlike_validation.svg) |
| rmse later | [PNG](signoff_figures/rmse_later.png) | [SVG](signoff_figures/rmse_later.svg) |
| rmse validation | [PNG](signoff_figures/rmse_validation.png) | [SVG](signoff_figures/rmse_validation.svg) |
| switching qlike later | [PNG](signoff_figures/switching_qlike_later.png) | [SVG](signoff_figures/switching_qlike_later.svg) |
| switching qlike validation | [PNG](signoff_figures/switching_qlike_validation.png) | [SVG](signoff_figures/switching_qlike_validation.svg) |

[Forecast figure sources](signoff_figures/figure_index.csv) · [Simulation figure sources](signoff_figures/simulation_figure_index.csv)
