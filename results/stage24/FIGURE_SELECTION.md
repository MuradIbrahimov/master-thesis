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
