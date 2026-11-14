# Stage 11A: OVX feasibility, econometric comparison and independent verification

**Status: CONDITIONAL PASS for the retrospective calculation; real-time GPR timing remains unresolved.** The Stage 11A extension uses a new matched sample and new fits. It preserves all Stage 01–10 files and the thesis document. Its hypotheses H6–H8 were introduced for this extension after the earlier thesis analysis; they are not presented as original prespecified hypotheses.

## Feasibility and information timing

[FRED OVXCLS](https://fred.stlouisfed.org/series/OVXCLS) is a CBOE crude-oil ETF option-implied volatility index, recorded as a daily close, beginning 2007-05-10. [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) is a stock-market option-implied volatility index. Market quotes are selected from the pinned OVX CSV and existing VIX file if dated at least two calendar days before a target return, with a seven-day maximum age. This avoids using a same-day close but does not independently prove the precise historical intraday dissemination timestamp. The [official GPR source](https://www.matteoiacoviello.com/gpr.htm) says daily recent values are updated weekly and subject to revision; the seven-calendar-day revised-history lag is only a publication-delay proxy. All GPR-containing forecasts are historical pseudo-out-of-sample. The 2020–2026 evaluation is exploratory reuse of a period previously examined in Stages 05–10.

The target is the log return between immediately previous observed positive oil prices, in percentage points. Irregular intervals are recorded and remain one model update. The broader Brent and WTI return ledgers were used; WTI 20–21 April 2020 remain undefined because of the nonpositive price endpoint, while 22 April is retained. Same-day VIX availability is never an inclusion criterion. All four Markov specifications have exact common dates within each oil and fitting/evaluation period. New AIC/BIC values are compared only within that matched Stage 11A sample, not against the older 2000-start Stage 04 fits. The first matched Brent and WTI dates are 2007-05-14 because the primary OVX quote lag excludes 10–11 May targets. Relative to the original Brent complete-case file, this construction recovers 8 training, 21 validation and 13 later dates after the OVX start; those dates had usable prior VIX quotes despite absent same-day VIX.

| oil | split | broad_valid_returns | matched | missing_ovx | missing_vix | missing_gpr |
| --- | --- | --- | --- | --- | --- | --- |
| brent | test | 1725 | 1725 | 0 | 0 | 0 |
| brent | train | 3750 | 2174 | 1576 | 0 | 0 |
| brent | validation | 1020 | 1020 | 0 | 0 | 0 |
| wti | test | 1703 | 1703 | 0 | 0 | 0 |
| wti | train | 3640 | 2122 | 1518 | 1 | 0 |
| wti | validation | 1001 | 1001 | 0 | 0 | 0 |

Full annual coverage, source dates, assumed availability fields, exclusions and original-input hashes are in the Stage 11A result directory. The pinned OVX source CSV and retrieval metadata are preserved there. Original raw acquisition timestamps remain unknown.

## Model fit, transition effects and numerical reliability

All Markov models use two Gaussian states with switching means and variances. The transition logit gives the probability of destination-low conditional on the origin state. States were reordered by variance, and the destination × origin library tensor was checked against an origin-row direct-logit reconstruction. Each primary Markov fit used three seeded starts and retained the highest verified converged likelihood. Every saved primary start converged without a captured warning. The installed optimizer did not expose a usable iteration count in the saved return field; that field is blank, not assumed to be zero. Likelihood spread, covariance conditioning, standard errors, state occupancy and near-boundary transitions are in the linked diagnostics.

### Brent training fit

| model | n | llf | aic | bic | successful_starts | ll_spread | min_transition | high_filtered_occupancy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M4_new | 2174 | -4446.95800 | 8909.91599 | 8955.39058 | 3 | 0.00002 | 0.00091 | 0.31207 |
| M5_new | 2174 | -4446.66065 | 8913.32130 | 8970.16455 | 3 | 0.00000 | 0.00068 | 0.33263 |
| M6_new | 2174 | -4402.06054 | 8824.12108 | 8880.96432 | 3 | 0.00014 | 0.00000 | 0.34034 |
| M7_new | 2174 | -4401.62652 | 8827.25304 | 8895.46493 | 3 | 0.00023 | 0.00000 | 0.33944 |

OVX and GPR low-to-high and high-to-high p90−p10 contrasts, holding other predictors at fitting-sample medians (probability contrast in percentage points):

| model | predictor | transition | probability_p10 | probability_p90 | contrast_pp | bounded_ci95_low_pp | bounded_ci95_high_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M6_new | ovx | low_to_high | 0.012 | 0.963 | 95.010 | 74.624 | 99.061 |
| M6_new | ovx | high_to_high | 0.161 | 0.582 | 42.114 | -1.973 | 70.462 |
| M7_new | gpr | low_to_high | 0.224 | 0.202 | -2.168 | -18.858 | 16.179 |
| M7_new | gpr | high_to_high | 0.348 | 0.256 | -9.115 | -32.132 | 15.280 |

### WTI training fit

| model | n | llf | aic | bic | successful_starts | ll_spread | min_transition | high_filtered_occupancy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M4_new | 2122 | -4562.68211 | 9141.36422 | 9186.64513 | 3 | 0.00000 | 0.00626 | 0.20365 |
| M5_new | 2122 | -4561.34041 | 9142.68083 | 9199.28197 | 3 | 0.00000 | 0.00047 | 0.20494 |
| M6_new | 2122 | -4526.86123 | 9073.72245 | 9130.32360 | 3 | 0.00007 | 0.00026 | 0.23877 |
| M7_new | 2122 | -4526.66606 | 9077.33212 | 9145.25350 | 3 | 0.00008 | 0.00028 | 0.24115 |

OVX and GPR low-to-high and high-to-high p90−p10 contrasts, holding other predictors at fitting-sample medians (probability contrast in percentage points):

| model | predictor | transition | probability_p10 | probability_p90 | contrast_pp | bounded_ci95_low_pp | bounded_ci95_high_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M6_new | ovx | low_to_high | 0.008 | 0.659 | 65.093 | 33.053 | 87.199 |
| M6_new | ovx | high_to_high | 0.033 | 0.840 | 80.626 | 28.849 | 94.977 |
| M7_new | gpr | low_to_high | 0.067 | 0.079 | 1.228 | -4.903 | 7.857 |
| M7_new | gpr | high_to_high | 0.261 | 0.166 | -9.560 | -38.001 | 16.177 |

The bounded intervals transform 10,000 draws from the fitted asymptotic covariance; they remain conditional model approximations. Brent OVX fits have transition probabilities as small as about 2×10⁻⁷ and a nontrivial near-boundary fraction. The high-state occupancy is not negligible and all reported covariance matrices are finite, but near-deterministic transitions make ordinary symmetric Wald interpretations fragile. VIX and OVX are correlated (Brent training r≈0.80; VIFs≈2.83–2.87), so the large OVX scenario contrast is conditional on holding VIX fixed and should not be interpreted as an isolated causal shock.

Numerical conditioning for the OVX models at the training fits:

| oil | model | covariance_min_eigen | covariance_condition_number | missing_standard_errors | min_transition | near_boundary_fraction | min_state_occupancy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brent | M6_new | 0.001368 | 388.256234 | 0 | 0.000000 | 0.009200 | 0.340344 |
| brent | M7_new | 0.001365 | 374.759920 | 0 | 0.000000 | 0.008395 | 0.339436 |
| wti | M6_new | 0.001694 | 885.481948 | 0 | 0.000264 | 0.000000 | 0.238772 |
| wti | M7_new | 0.001694 | 849.174110 | 0 | 0.000277 | 0.000000 | 0.241149 |

Matched-training predictor dependence:

| oil | vix_ovx_correlation | vix_vif | ovx_vif | gpr_vif |
| --- | --- | --- | --- | --- |
| brent | 0.8021 | 2.8705 | 2.8299 | 1.0259 |
| wti | 0.8089 | 2.9485 | 2.9111 | 1.0224 |

## Nested likelihood inference

LR statistics compare exactly matched training dates. The nominal chi-square values in the nested table are descriptive references. Primary inference is the conditional parametric bootstrap: simulate under the restricted fit on fixed historical predictor paths and refit both models with two starts each. Add-one p-values, Monte Carlo SEs, exact binomial intervals, every simulation, fit attempt, warning and runtime are saved. These results test conditional in-sample fit only; they are unadjusted for multiple comparisons.

| oil | pair | LR | valid | target | exceedances | add_one_p | MC_SE | binomial_CI_low | binomial_CI_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brent | H6 | 89.79491 | 2000 | 1999 | 0.00000 | 0.00050 | 0.00050 | 0.00000 | 0.00184 |
| brent | H7 | 0.86803 | 2052 | 1999 | 1370.00000 | 0.66780 | 0.01040 | 0.64679 | 0.68801 |
| brent | OVX_beyond_GPR | 90.06826 | 0 | 0 | NA | NA | NA | NA | NA |
| wti | H6 | 71.64177 | 2060 | 1999 | 0.00000 | 0.00049 | 0.00049 | 0.00000 | 0.00179 |
| wti | H7 | 0.39033 | 2020 | 1999 | 1715.00000 | 0.84908 | 0.00796 | 0.83264 | 0.86436 |
| wti | OVX_beyond_GPR | 69.34870 | 0 | 0 | NA | NA | NA | NA | NA |

Conditional-bootstrap optimizer diagnostics (summed fit runtime overlaps across workers):

| oil | pair | replications | attempted_starts | valid_starts | failed_starts | warning_starts | maximum_successful_ll_spread | median_successful_ll_spread |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brent | H6 | 2000 | 8000 | 8000 | 0 | 0 | 0.19585 | 0.00001 |
| brent | H7 | 2052 | 8208 | 8208 | 0 | 0 | 0.00035 | 0.00003 |
| wti | H6 | 2060 | 8240 | 8240 | 0 | 0 | 0.55122 | 0.00001 |
| wti | H7 | 2020 | 8080 | 8080 | 0 | 0 | 0.81191 | 0.00002 |

## Chronological forecast evaluation

Training-only estimates generate 2016–2019 one-step validation forecasts. Locked specifications were refit through 2019 and evaluated on 2020-01-01–2026-10-26 without later-period parameter estimation. Filtered states and prior GARCH residuals update sequentially after each forecast. QLIKE uses the predicted conditional **second moment**, not the variance alone, against squared returns. Predictive log scores use Gaussian, standardized Student-t or Gaussian-mixture densities as appropriate. Returns and predicted volatility are in percentage points; second moments are squared percentage points, MSE is in fourth-power percentage-point units, and negative log score is in nats.

### Brent forecast scores

| period | model | n | qlike | mse | log_score |
| --- | --- | --- | --- | --- | --- |
| test | B1 | 1725 | 2.92180 | 12647.60753 | 2.37988 |
| test | B1-t | 1725 | 2.92776 | 12663.67546 | 2.32872 |
| test | M4_new | 1725 | 3.48884 | 13346.55558 | 2.62729 |
| test | M5_new | 1725 | 3.47531 | 13345.58912 | 2.62554 |
| test | M6_new | 1725 | 3.34029 | 13321.38612 | 2.57064 |
| test | M7_new | 1725 | 3.35794 | 13323.55333 | 2.57483 |
| validation | B1 | 1020 | 2.43686 | 90.08497 | 2.13732 |
| validation | B1-t | 1020 | 2.43789 | 90.08734 | 2.12029 |
| validation | M4_new | 1020 | 2.49356 | 91.50042 | 2.15737 |
| validation | M5_new | 1020 | 2.48547 | 91.05233 | 2.15432 |
| validation | M6_new | 1020 | 2.42214 | 87.53735 | 2.13171 |
| validation | M7_new | 1020 | 2.42423 | 87.52774 | 2.13287 |

Paired QLIKE, left minus right; negative favors left. The ten-observation block is primary:

| period | left | right | n | mean_qlike_left_minus_right | basic_ci95_low | basic_ci95_high | equal_tail_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | M6_new | M4_new | 1020 | -0.07142 | -0.12851 | -0.01367 | 0.01166 |
| validation | M7_new | M6_new | 1020 | 0.00209 | -0.00319 | 0.00777 | 0.46351 |
| validation | M7_new | M5_new | 1020 | -0.06124 | -0.11842 | -0.00609 | 0.02566 |
| validation | M6_new | B1 | 1020 | -0.01472 | -0.06980 | 0.03455 | 0.58081 |
| validation | M6_new | B1-t | 1020 | -0.01575 | -0.07075 | 0.03441 | 0.55548 |
| validation | M7_new | B1 | 1020 | -0.01263 | -0.06857 | 0.03678 | 0.63479 |
| validation | M7_new | B1-t | 1020 | -0.01366 | -0.06914 | 0.03578 | 0.61013 |
| test | M6_new | M4_new | 1725 | -0.14855 | -0.24052 | -0.02029 | 0.02566 |
| test | M7_new | M6_new | 1725 | 0.01765 | 0.00019 | 0.03020 | 0.04765 |
| test | M7_new | M5_new | 1725 | -0.11737 | -0.21390 | 0.01597 | 0.08097 |
| test | M6_new | B1 | 1725 | 0.41849 | -0.30830 | 0.85627 | 0.21893 |
| test | M6_new | B1-t | 1725 | 0.41253 | -0.31360 | 0.84880 | 0.22359 |
| test | M7_new | B1 | 1725 | 0.43614 | -0.29070 | 0.87349 | 0.19893 |
| test | M7_new | B1-t | 1725 | 0.43018 | -0.29576 | 0.86887 | 0.20027 |

### WTI forecast scores

| period | model | n | qlike | mse | log_score |
| --- | --- | --- | --- | --- | --- |
| test | B1 | 1703 | 2.89257 | 4558.94336 | 2.36554 |
| test | B1-t | 1703 | 2.90390 | 4585.36670 | 2.33193 |
| test | M4_new | 1703 | 3.12216 | 5282.48679 | 2.46346 |
| test | M5_new | 1703 | 3.10555 | 5278.24596 | 2.45750 |
| test | M6_new | 1703 | 3.06728 | 5267.85429 | 2.45021 |
| test | M7_new | 1703 | 3.07021 | 5269.74984 | 2.45295 |
| validation | B1 | 1001 | 2.47477 | 136.19913 | 2.15635 |
| validation | B1-t | 1001 | 2.47596 | 136.48364 | 2.12230 |
| validation | M4_new | 1001 | 2.52536 | 139.91856 | 2.14102 |
| validation | M5_new | 1001 | 2.52353 | 138.64791 | 2.13918 |
| validation | M6_new | 1001 | 2.44484 | 132.63330 | 2.12172 |
| validation | M7_new | 1001 | 2.44783 | 132.98741 | 2.12236 |

Paired QLIKE, left minus right; negative favors left. The ten-observation block is primary:

| period | left | right | n | mean_qlike_left_minus_right | basic_ci95_low | basic_ci95_high | equal_tail_p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | M6_new | M4_new | 1001 | -0.08052 | -0.13599 | -0.01523 | 0.01633 |
| validation | M7_new | M6_new | 1001 | 0.00299 | 0.00079 | 0.00516 | 0.00766 |
| validation | M7_new | M5_new | 1001 | -0.07570 | -0.13122 | -0.00859 | 0.02899 |
| validation | M6_new | B1 | 1001 | -0.02993 | -0.08019 | 0.01570 | 0.22626 |
| validation | M6_new | B1-t | 1001 | -0.03112 | -0.08584 | 0.01660 | 0.22559 |
| validation | M7_new | B1 | 1001 | -0.02694 | -0.07714 | 0.01930 | 0.26958 |
| validation | M7_new | B1-t | 1001 | -0.02813 | -0.08309 | 0.02008 | 0.28224 |
| test | M6_new | M4_new | 1703 | -0.05487 | -0.10096 | -0.00095 | 0.04832 |
| test | M7_new | M6_new | 1703 | 0.00292 | -0.00466 | 0.01043 | 0.46485 |
| test | M7_new | M5_new | 1703 | -0.03534 | -0.07363 | 0.01288 | 0.12962 |
| test | M6_new | B1 | 1703 | 0.17471 | -0.10801 | 0.39283 | 0.21160 |
| test | M6_new | B1-t | 1703 | 0.16339 | -0.12016 | 0.38157 | 0.23825 |
| test | M7_new | B1 | 1703 | 0.17764 | -0.10559 | 0.39527 | 0.20360 |
| test | M7_new | B1-t | 1703 | 0.16631 | -0.11795 | 0.38275 | 0.23359 |

All paired models use the same dates. Five- and twenty-observation block results are saved separately. A numerical loss advantage with a zero-containing interval is not treated as established improvement. The 2020+ series was already inspected in earlier thesis stages and is not an independent new test for this post hoc OVX extension.

## Bounded robustness checks

The Brent validation sensitivities were fixed to log(1+OVX), a 2010-start fitting window, combined longer market/GPR lags, and an exact-date primary-lag control. The same 2016–2019 dates are evaluated within each case; the combined longer-lag training sample loses one date, which the exact-date control isolates.

| case | model | n | qlike | log_score |
| --- | --- | --- | --- | --- |
| log1p_ovx | M6_new | 1020 | 2.41841 | 2.13071 |
| log1p_ovx | M7_new | 1020 | 2.42102 | 2.13206 |
| train_2010_start | M6_new | 1020 | 2.50245 | 2.16064 |
| train_2010_start | M7_new | 1020 | 2.53306 | 2.16995 |
| conservative_lags | M6_new | 1020 | 2.41999 | 2.12983 |
| conservative_lags | M7_new | 1020 | 2.41051 | 2.12655 |
| primary_on_conservative_dates | M6_new | 1020 | 2.42199 | 2.13167 |
| primary_on_conservative_dates | M7_new | 1020 | 2.42418 | 2.13284 |

| case | n | mean_qlike_left_minus_right | basic_ci95_low | basic_ci95_high | equal_tail_p |
| --- | --- | --- | --- | --- | --- |
| log1p_ovx | 1020 | 0.00260 | -0.00336 | 0.00910 | 0.42086 |
| train_2010_start | 1020 | 0.03061 | 0.00919 | 0.04757 | 0.00633 |
| conservative_lags | 1020 | -0.00948 | -0.01566 | -0.00269 | 0.00966 |
| primary_on_conservative_dates | 1020 | 0.00219 | -0.00305 | 0.00786 | 0.44485 |

The longer-lag contrast reverses the primary sign on matched validation dates, even after the one-row sample difference is controlled. It is a sensitivity finding using revised GPR and several comparisons, not proof of a deployable or robust GPR forecast gain. The 2010-start case changes the economic training period as well as coverage; it must not replace the primary sample.

## Extreme episodes and limitations

The primary evaluation retains all extreme observations. Calendar 2020 and 2022 are fixed event windows; other years and an excluding-2020 aggregate are tabulated separately. For Brent, 2020 accounts for most of the exploratory M7−Gaussian-GARCH test QLIKE gap. The top 1% absolute-return share of the summed QLIKE is descriptive and depends on the return-unit normalization of QLIKE; it is not an invariant risk concentration measure. Event decomposition tables and year-by-year scores accompany the complete forecast ledger.

### Brent event decomposition

Excluding calendar 2020 (descriptive; primary full-period score above remains unchanged):

| model | n | qlike | log_score |
| --- | --- | --- | --- |
| B1 | 1470 | 2.71454 | 2.27603 |
| B1-t | 1470 | 2.71552 | 2.24334 |
| M6_new | 1470 | 2.71793 | 2.26088 |
| M7_new | 1470 | 2.74085 | 2.26636 |

Subset contributions to the full mean paired QLIKE difference:

| left | right | event | n | subset_mean | contribution_to_full_mean |
| --- | --- | --- | --- | --- | --- |
| M7_new | M6_new | 2020 | 255 | -0.01271 | -0.00188 |
| M7_new | M6_new | 2022 | 252 | 0.06220 | 0.00909 |
| M7_new | M6_new | other_years | 1218 | 0.01479 | 0.01045 |
| M7_new | B1 | 2020 | 255 | 2.79874 | 0.41373 |
| M7_new | B1 | 2022 | 252 | 0.06262 | 0.00915 |
| M7_new | B1 | other_years | 1218 | 0.01879 | 0.01327 |

Top 1% absolute-return share of the summed QLIKE (unit-dependent descriptive statistic):

| model | top_count | top_1pct_threshold_abs_return_pct | top_share_of_qlike_sum |
| --- | --- | --- | --- |
| B1 | 18 | 12.81573 | 0.05304 |
| M6_new | 18 | 12.81573 | 0.19136 |
| M7_new | 18 | 12.81573 | 0.19152 |

### WTI event decomposition

Excluding calendar 2020 (descriptive; primary full-period score above remains unchanged):

| model | n | qlike | log_score |
| --- | --- | --- | --- |
| B1 | 1453 | 2.72241 | 2.27994 |
| B1-t | 1453 | 2.72605 | 2.25950 |
| M6_new | 1453 | 2.68851 | 2.26255 |
| M7_new | 1453 | 2.69180 | 2.26573 |

Subset contributions to the full mean paired QLIKE difference:

| left | right | event | n | subset_mean | contribution_to_full_mean |
| --- | --- | --- | --- | --- | --- |
| M7_new | M6_new | 2020 | 250 | 0.00079 | 0.00012 |
| M7_new | M6_new | 2022 | 251 | -0.00126 | -0.00019 |
| M7_new | M6_new | other_years | 1202 | 0.00424 | 0.00299 |
| M7_new | B1 | 2020 | 250 | 1.38795 | 0.20375 |
| M7_new | B1 | 2022 | 251 | 0.01541 | 0.00227 |
| M7_new | B1 | other_years | 1202 | -0.04021 | -0.02838 |

Top 1% absolute-return share of the summed QLIKE (unit-dependent descriptive statistic):

| model | top_count | top_1pct_threshold_abs_return_pct | top_share_of_qlike_sum |
| --- | --- | --- | --- |
| B1 | 18 | 11.89060 | 0.04967 |
| M6_new | 18 | 11.89060 | 0.12293 |
| M7_new | 18 | 11.89060 | 0.12232 |

## Scientific answers and stage decision

1. **OVX incremental information (H6):** The new OVX-dependent model has materially higher matched-sample training likelihood than VIX-only in both oils and improves validation QLIKE; interpret with the conditional LR bootstrap, correlated predictors and boundary flags.
2. **GPR after OVX and VIX (H7):** The primary new matched training LR is small and the primary GPR-entry probability intervals include zero. No reliable incremental conditional effect is established by the main specification.
3. **Forecasting (H8):** M7 does not improve primary validation QLIKE over M6 for either oil. A longer-lag Brent sensitivity favors M7, but other cases and the revised-GPR timing caveat prevent a general gain claim.
4. **Precision and stability:** Three-start main fits converge with small likelihood spreads and finite covariance estimates; some OVX transitions are near deterministic and scenario uncertainty is model conditional.
5. **Brent versus WTI:** OVX improves the VIX-only validation score in both oils. GPR beyond OVX does not improve the primary validation score in either. Magnitudes and state patterns differ.
6. **Timing:** The combined conservative lag changes the Brent M7−M6 ranking; exact-date control shows the change is due to lag values rather than one excluded training row. Historical GPR availability and intraday market timestamps remain unresolved.
7. **Thesis integration:** OVX is a useful supplementary benchmark, preferably an appendix or tightly qualified extension. It does not overturn the central finding that revised GPR supplies no robust incremental forecasting benefit. The later period is exploratory reuse.

**Decision:** Conditional methodological pass if the final bootstrap targets and independent checklist pass. A numerical verification FAIL would change this to **NOT READY**. Point-in-time GPR and precise market publication timing remain unresolved limitations rather than PASS checks.

## Unresolved issues

- No complete point-in-time GPR vintage or exact historical release timestamp was established; all GPR-based forecasts remain retrospective pseudo-out-of-sample.
- Exact historical intraday VIX/OVX dissemination and oil-price quotation times were not reconstructed. The explicit two-calendar-day market lag is conservative but its timestamp assumption is not externally proven.
- OVX starts in 2007, so the Stage 11A training sample excludes earlier years and changes the economic mix; shorter-window findings are sensitive to that choice.
- Some Brent OVX transition probabilities are near boundaries, and conditional covariance intervals do not address Gaussian model misspecification or causal confounding.
- The 2020+ series was previously examined; Stage 11A's later-period scores and many comparison p-values are exploratory and unadjusted for model/specification searches.
- Optimizer iteration counts were unavailable in the saved statsmodels return field; starts, convergence, warnings, likelihood spreads and runtime are logged instead.

## Reproducibility and files

Run `analysis.py prepare`, `analysis.py main`, `analysis.py robustness`, `analysis.py postprocess`, `diagnostics.py`, the conditional `bootstrap.py` jobs, and finally `verify.py`. The [model specification](11a_model_specifications.md), [timing and feasibility note](11a_feasibility_and_timing.md), [independent checklist](11a_independent_verification.md), [original input hashes](../../results/stage11a_ovx/11a_original_input_hashes.csv), [OVX pin metadata](../../results/stage11a_ovx/11a_ovx_source_metadata.json), and all numerical CSVs are separate Stage 11A artifacts. No original data, model results, notebooks, thesis chapter or Google Doc was edited; no commit or push was made.
