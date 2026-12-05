# Stage 19 Economic fundamentals and oil-volatility regimes

The exploratory H6a–H6e comparisons extend the original H1–H5. The six prespecified Student-t fixed-variance Markov tests yielded Holm-adjusted p-values of **0.930–1.000**. First-print commercial inventory changes produced forecast gains in some fixed-variance comparisons during 2020. Those gains varied by model and did not carry over to validation with OVX or to the matched MS-GARCH comparisons. [Nested tests](nested_tests.csv) · [Bootstrap results](bootstrap_summary.csv) · [Forecast scores](forecast_comparison.csv)

## Samples and timing

| Economic sample | Brent training / validation / later | WTI training / validation / later |
|---|---:|---:|
| First-print commercial stocks | 1,005 / 1,020 / 219 | 990 / 1,001 / 216 |
| Long revised commercial stocks | 3,749 / 1,020 / 1,725 | 3,639 / 1,001 / 1,703 |
| US crude production YoY | 3,684 / 1,020 / 1,725 | 3,575 / 1,001 / 1,703 |
| WTI futures spread | 3,681 / 1,020 / 1,078 | 3,573 / 1,001 / 1,066 |

Training ended in 2015. The same parameters were used for sequential validation (2016–19) and the previously examined later evaluation (2020–October 26, 2026). Every comparison re-estimated or reused a restricted fit on the identical dates and forecast origins. First-print samples have 208 distinct WPSR releases in training and 208 in validation for each market. The later daily paths contain 217 Brent and 214 WTI observations in 2020, plus two 2026 observations per market. There are 41 complete post-release evaluation weeks in 2020. [Matched coverage](sample_coverage.csv) · [Release counts](predictor_release_counts.csv)

The information cutoff is the start date of the native quote-to-quote return, using Stage 17 availability dates and freshness limits. Inventory changes use the current and prior commercial-stock values reported in the same WPSR where available. Historical consensus data are absent. Revised inventory and production models are retrospective. Their longer-lag sensitivities address publication timing, and revised-value risk remains. Annual extraction totals provide context through Stage 18. The primary WTI spread is **second minus front** in USD/barrel. Positive values indicate contango and negative values backwardation. The percentage-spread sensitivity requires both settlements to be positive. Coverage ends April 5, 2024. [Timing checks](information_timing_checks.csv) · [Stage 17 inventory](../stage17/data_inventory.csv) · [Stage 18 extraction](../stage18/figures/05_crude_extraction.png)

Both families use state-specific means and separate logits for entry and high-state persistence. Models restart at a missing predictor or a break in the valid quote-return sequence. Within a segment, MS-GARCH updates both variance paths using every observed return. Each restart uses the Stage 16 reference variances and the stationary probability at that segment’s first transition matrix. The same resets apply to the paired benchmark. The futures training samples have 58 Brent and 62 WTI segments, and the 2007-start sensitivity assesses dependence on that earlier history. [Sample gaps](sample_gaps.csv) · [Model grid](model_specifications.csv) · [Haas, Mittnik and Paolella](https://doi.org/10.1093/jjfinec/nbh020)

## Transition estimates and incremental fit

| Primary Student-t test, adding the factor to VIX | Brent LR / p | WTI LR / p |
|---|---:|---:|
| Signed first-print stock change | 0.004 / 1.000 | 0.944 / 0.640 |
| US crude output YoY | 3.620 / 0.345 | 5.298 / 0.155 |
| WTI second-minus-front spread | 0.676 / 0.810 | 1.929 / 0.455 |

The six tests used the first 49 valid null simulations as pilots and 199 valid simulations per final test. Both models were refit with the predictor paths fixed. The smallest unadjusted p-value, WTI production at 0.155, had a Monte Carlo interval of [0.108, 0.207]. No comparison triggered the prespecified extension to 999 draws. Gaussian production LRs were 28.45 and 21.79 for Brent and WTI in the same fixed-variance comparisons. The fit gain was density-sensitive. The first-print Student-t MS-GARCH LRs were 15.59 and 7.39. Both fits had active bounds, and the primary bootstrap calibration applies to the fixed-variance Student-t family. [Bootstrap summary](bootstrap_summary.csv) · [Fit and boundary diagnostics](training_model_comparison.csv)

The first-print 10th percentile was a **4.407 million barrel withdrawal** in both markets. The 90th percentiles were builds of **6.333 million** for Brent and **6.180 million** for WTI. At those scenarios, the Student-t fixed-variance changes in high-state persistence were **+0.03 pp [−2.19, 4.20]** and **+0.84 pp [−4.81, 28.25]**. The first-print WTI MS-GARCH entry contrast was about **+99 pp**, with the inventory slope at its bound. Only 40 of 200 conditional refits were valid, and the interval is unavailable. Across 57 primary models requiring conditional effect resampling, 25 retained at least 49 draws and 15 reached 99. The remaining intervals are unavailable. The contrast table retains complements and flags sparse joint support. [Transition contrasts](transition_contrasts.csv) · [Conditional effect refits](bootstrap_effects.csv)

On the matched Brent production sample, the fixed-variance Student-t GPR persistence contrast fell from **+1.37 pp [0.14, 2.61]** to **+1.02 pp [−0.11, 2.15]** with production. WTI’s corresponding estimate rose from +4.92 to +7.21 pp, with intervals spanning zero on both sides. The WTI production-sample VIX estimate moved from +2.87 to +4.32 pp, also with intervals spanning zero. VIX and OVX correlations were 0.483–0.809 across the matched training samples. Some Student-t MS-GARCH reference-ordered states had crossing variance paths. For WTI production, the models trained from 2000 and 2007 agreed on only 6.2% of hard classifications on matched validation dates. [GPR/VIX contrasts](gpr_vix_robustness.csv) · [Predictor collinearity](predictor_collinearity.csv) · [Window agreement](window_agreement.csv)

## Forecast results and implications

Daily differences below are extended minus restricted QLIKE with Student-t emissions. Negative values favor the factor. The intervals use 4,000 paired moving-block draws and 20-observation blocks. The scorecard also reports MSE, RMSE, MAE, negative log score and PIT diagnostics. [Daily loss intervals](paired_loss_intervals.csv) · [Benchmark plot](figures/05_period_benchmarks.png) · [QLIKE reference](https://public.econ.duke.edu/~ap172/Patton_vol_proxies_JoE_2011.pdf)

| Comparison against matched VIX model | Brent difference [95% interval] | WTI difference [95% interval] |
|---|---:|---:|
| First-print stocks, fixed variance, validation | −0.001 [−0.002, −0.0003] | +0.016 [−0.005, 0.047] |
| First-print stocks, MS-GARCH, validation | +0.103 [0.027, 0.194] | +0.073 [0.016, 0.161] |
| US production, MS-GARCH, later | −0.010 [−0.018, −0.004] | +0.013 [−0.001, 0.013] |
| WTI spread, fixed variance, later | +0.815 [0.001, 2.440] | +0.494 [0.009, 0.502] |

- **Inventories.** In fixed-variance forecasts aggregated to the 41 complete 2020 weeks, first prints improved QLIKE by 0.806 for Brent and 1.713 for WTI. In MS-GARCH the changes were +0.329 and +0.041. Adding first prints to VIX and OVX increased later daily loss in both markets. The 458 first-print and revised changes on common reference weeks correlated 0.9989. On identical fixed-variance validation dates, revised-minus-first-print QLIKE was +0.00016 [−0.00096, 0.00138] for Brent and −0.00110 [−0.00244, −0.00006] for WTI, with 1,020 and 1,001 returns respectively. [Natural frequency](frequency_aligned_evaluation.csv) · [Vintage loss intervals](paired_loss_intervals.csv) · [Vintage comparison](figures/07_inventory_vintages.png)
- **Production.** Brent MS-GARCH’s later daily gain also appears at monthly frequency, −0.011 [−0.022, −0.003] over 81 months using a three-month block. WTI’s monthly change was +0.0003 with an interval spanning zero. The same Brent production term offered no clear validation benefit beyond VIX and OVX. [Monthly results](frequency_loss_intervals.csv) · [OVX comparisons](paired_loss_intervals.csv)
- **Futures.** Removing 2020 reduced the later fixed-variance QLIKE deterioration from +0.815 to +0.004 for Brent and from +0.494 to +0.008 for WTI. The WTI fixed-variance validation gain beyond VIX and OVX was about 0.0014 and its 20-observation interval barely excluded zero. [Crisis results](crisis_sensitivity.csv) · [OVX comparisons](paired_loss_intervals.csv)
- **Within-state dynamics.** Student-t MS-GARCH improved the later point QLIKE of the corresponding fixed-variance economic model in all eight primary market/sample comparisons. Gains over matched single-regime Student-t GARCH were smaller and model-dependent. For example, Brent first-print MS-GARCH had validation QLIKE 2.540 against 2.440 for GARCH and 2.436 for VIX-only MS-GARCH. [Forecast scores](forecast_comparison.csv)

For Stages 20–22, keep VIX, OVX and matched Student-t GARCH controls. Carry signed first-print inventories as a crisis sensitivity, and carry US output growth and the dollar WTI spread as limited candidates on their own timing-matched samples. The estimates are conditional associations from previously examined data. The first-print release archive and the public futures history constrain generalization.

## Verification and reproduction

Stage 17 and Stage 18 verification were replayed before estimation. All **18 Stage 19 checks passed**, covering 400 model cells, 504 nested comparisons and eight PNG/SVG figure pairs. The verifier recovered the one pre-2000 term-spread input directly from the raw settlements and resolved the WPSR differences at their original printed precision. It confirmed 1,630 pre-existing files byte for byte against the receipt for **d0866e504c98fbe03034ae6e0b863ea7320931d4**. Detailed daily forecasts and resumable numerical records are in the local Stage 19 data directory. [Verification](verification.csv) · [Figures](figure_index.csv) · [Reproduction](../../REPRODUCIBILITY.md#stage-19-economic-regime-models)
