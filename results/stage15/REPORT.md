# Stage 15 oil-market data and distribution audit

Volatility clustering survives the data checks. The original Brent Gaussian GARCH and WTI VIX-only Markov models retain their QLIKE leads in each April 2020 sensitivity comparison, but the WTI lead over the constant-transition Markov model largely disappears when March–May 2020 is removed. Student-t improves training density fit for both markets. Validation depends on the volatility specification and scoring objective. The evidence warrants weakening the Brent GPR-entry and VIX-persistence interpretations because they depend on the innovation distribution and the fitted regimes.

## 1. Price coverage and returns

The repository price snapshots end on **27 October 2026**. The original scored forecasts end on **26 October 2026**. The table uses consecutive observed quotes with positive endpoints, preserving the archived quote-to-quote convention. Blank weekdays include market closures and other unquoted dates. Every expected weekday has a source row. The strict count requires two positive quotes on adjacent source weekdays, with the ordinary Friday-to-Monday interval allowed. It leaves gaps across blank weekdays. The exclusions leave each retained return's original price endpoints intact. [Data audit](data_audit.csv), [price and return ledger](source_return_ledger.csv), [largest absolute returns](extreme_returns.csv), [runs of blank weekdays](missing_weekday_runs.csv).

| Oil | Period | Returns | Strict | Model rows | Blank prices | Skew | Excess kurtosis | Min / max return (%) | Absolute-return ACF(1) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Brent | 2000–2015 | 3,750 | 3,463 | 3,699 | 424 | −0.34 | 5.99 | −19.89 / +18.13 | 0.120 |
| Brent | 2016–2019 | 1,020 | 1,003 | 999 | 23 | +0.35 | 2.30 | −6.45 / +11.07 | 0.102 |
| Brent | 2020–2026 | 1,726 | 1,684 | 1,712 | 54 | −2.54 | 71.19 | −64.37 / +41.20 | 0.396 |
| WTI | 2000–2015 | 3,640 | 3,255 | 3,633 | 534 | −0.51 | 7.14 | −23.26 / +16.41 | 0.203 |
| WTI | 2016–2019 | 1,001 | 964 | 1,000 | 42 | +0.33 | 3.68 | −8.72 / +14.18 | 0.169 |
| WTI | 2020–2026 | 1,704 | 1,632 | 1,703 | 74 | +0.93 | 30.84 | −28.14 / +42.58 | 0.335 |

- ADF rejects a return unit root in all six cells (largest p = 9.42×10⁻¹¹). Level-stationarity KPSS does not reject in those cells (all p ≥ 0.10, the table's upper reporting bound). These tests use the observed-return index. They support a stationary mean approximation over the individual periods and leave the stability of the variance and regime parameters unresolved. The ten-lag squared-return Ljung–Box and ARCH-LM p-values are at most 6.34×10⁻²¹ and 9.77×10⁻¹¹, respectively. Absolute-return autocorrelation remains positive in all six strict-calendar samples. [Data audit](data_audit.csv)
- The longest valid quote intervals in 2000–2015 are 11 calendar days for Brent and eight for WTI. Early WTI skew falls in magnitude from −0.51 to −0.07 and excess kurtosis from 7.14 to 4.18 under the strict rule. For 2020–2026, excess kurtosis is 71.19/30.84 for Brent/WTI in the full quote sample, 15.79/23.27 without April 20–22, 4.48/4.27 without March–May and 4.76/4.51 without 2020. Heavy tails predate the price shock and remain after it is omitted. [Return moment sensitivity](return_moment_sensitivity.csv)
- EIA and FRED agree with the repository's **−$36.98 per barrel WTI spot price on April 20**. WTI was $18.31 on April 17, $8.91 on April 21 and $13.64 on April 22. The April 20 and 21 log returns are undefined. April 22 contributes **+42.58%**, calculated from $8.91 to $13.64. EIA also confirms the Brent prices of $17.36, $9.12 and $13.77 on April 20–22. They produce the last period's Brent extremes on April 21 and 22. [EIA WTI spot prices](https://www.eia.gov/dnav/pet/hist/rwtcd.htm), [FRED WTI series](https://fred.stlouisfed.org/data/DCOILWTICO), [EIA Brent spot prices](https://www.eia.gov/dnav/pet/hist/rbrted.htm), [April ledger](april_source_check.csv)

## 2. Forecast sensitivity to April 2020

The original Stage 05 Brent and Stage 06 WTI forecast paths were fitted through 2019 and reproduce the published losses. The exclusions only mask scores on the specified target dates. Forecasts after an exclusion still use the previously observed returns exactly as in the saved paths. QLIKE uses `log(m₂) + r²/m₂`, where `m₂` is the forecast conditional second moment and `r` is the percentage log return. MSE and MAE compare `m₂` with `r²`. NLL is mean negative log predictive density. All four losses are minimized. [All losses, ranks and changes](forecast_sensitivity.csv), [paired loss intervals](forecast_sensitivity_pairs.csv), [excluded dates](excluded_evaluation_dates.csv).

| Oil | Scored sample | n | QLIKE winner | Best Markov QLIKE | MSE winner and score | MAE winner and score | NLL winner and score |
|---|---|---:|---|---|---|---|---|
| Brent | Original | 1,712 | B1 2.9252 | M5 3.3356 | B1 12,750.01 | M1 13.493 | B1-t 2.3346 |
| Brent | Exclude Apr 20–22 | 1,709 | B1 2.8995 | M4 3.0496 | M4 1,771.74 | M1 10.020 | B1-t 2.3258 |
| Brent | Exclude Mar–May | 1,651 | B1 2.7558 | M1 2.7591 | M4 284.09 | M1 6.904 | M4 2.2678 |
| Brent | Exclude 2020 | 1,462 | B1 2.7162 | M1 2.7642 | B1 294.39 | M1 6.999 | B1-t 2.2460 |
| WTI | Original | 1,703 | M4 3.1031 | M4 3.1031 | M4 5,272.97 | M4 12.967 | M4 2.4513 |
| WTI | Exclude Apr 20–22 | 1,702 | M4 3.0428 | M4 3.0428 | M4 3,381.50 | M4 11.919 | M4 2.4214 |
| WTI | Exclude Mar–May | 1,642 | M4 2.7301 | M4 2.7301 | M1 255.80 | M1 7.077 | M4 2.2672 |
| WTI | Exclude 2020 | 1,453 | M4 2.7460 | M4 2.7460 | M1 276.32 | M4 7.136 | M4 2.2723 |

B1 is Gaussian GARCH(1,1), B1-t is Student-t GARCH(1,1), M1 has constant Markov transitions, M3 uses GPR, M4 uses VIX, and M5 uses GPR and VIX. The April dates account for **86.8%** of Brent M5's full-test squared-error sum and **35.9%** of WTI M4's. WTI's April exclusion removes one scored target, April 22. Brent's removes three. Scoring on the **1,673 shared dates** reproduces the original within-market QLIKE winners under all four masks. On the separate Stage 11A model set, Gaussian GARCH leads both markets on its original and April-excluded panels. VIX+OVX (M6_new) leads both without March–May and leads WTI without 2020. [Full forecast sensitivity](forecast_sensitivity.csv)

WTI M1 minus M4 QLIKE falls from **+0.0370** (95% interval [−0.0041, +0.0675]) to **+0.0017** [−0.0091, +0.0122] without March–May. Brent M1 minus M5 goes from **+0.0879** [−0.0488, +0.1784] to **−0.0139** [−0.0351, +0.0081]. All original-panel M4 versus M5 and M3 versus M5 QLIKE intervals include zero under every mask. These are exploratory, unadjusted basic intervals from 4,000 paired moving-block draws. Each ten-observation block is selected on the original date sequence before applying its mask. [Paired results](forecast_sensitivity_pairs.csv)

## 3. Conditional Gaussian and Student-t comparison

The two-state models have switching means and variances. Student-t has a common degrees-of-freedom parameter and is standardized so that the fitted state variance has the same meaning as in the Gaussian model. Training uses 2000–2015. Validation uses one-step predictions from the filtered state, with parameters and predictor scaling fixed at the training cutoff. Replaying all eight Stage 14C Markov paths reproduced date-level scores and PIT values. A six-start check returned the archived full-training likelihoods within 0.00001 log-likelihood units. [Fit statistics](conditional_fit.csv), [daily paths](conditional_predictive_paths.csv), [optimization starts](conditional_fit_attempts.csv).

| Oil and specification | Training BIC Gaussian / t | Estimated t df | Validation QLIKE Gaussian / t | Validation NLL Gaussian / t | Validation PIT KS distance Gaussian / t |
|---|---:|---:|---:|---:|---:|
| Brent M4 | 16,125.72 / 15,968.34 | 5.08 | 2.4420 / 2.4974 | 2.1310 / 2.1390 | 0.0308 / 0.0279 |
| Brent M5 | 16,133.34 / 15,982.77 | 5.06 | 2.4450 / 2.5030 | 2.1323 / 2.1405 | 0.0314 / 0.0265 |
| WTI M4 | 16,381.63 / 16,319.04 | 6.90 | 2.5206 / 2.4901 | 2.1474 / 2.1232 | 0.0481 / 0.0319 |
| WTI M5 | 16,395.06 / 16,333.30 | 7.04 | 2.5229 / 2.4941 | 2.1470 / 2.1242 | 0.0476 / 0.0328 |
| Brent GARCH | 15,920.36 / 15,746.26 | 6.30 | 2.4463 / 2.4486 | 2.1420 / 2.1243 | 0.0585 / 0.0332 |
| WTI GARCH | 16,337.85 / 16,074.42 | 6.58 | 2.4763 / 2.4744 | 2.1570 / 2.1208 | 0.0587 / 0.0396 |

- **Forecast scores.** Student-t lowers AIC and BIC in every full-training pair. On validation it lowers NLL for WTI Markov models and for GARCH in both oils. For M5, Student-t minus Gaussian NLL is **+0.0082** [−0.0127, +0.0302] in Brent and **−0.0228** [−0.0393, −0.0100] in WTI. For GARCH it is **−0.0176** [−0.0297, −0.0029] in Brent and **−0.0362** [−0.0583, −0.0080] in WTI. Brent Gaussian Markov has lower point QLIKE. WTI Student-t Markov has lower point QLIKE and higher MSE. The paired ten-observation QLIKE intervals include zero in all six comparisons. Both Markov conclusions persist on 995 shared validation dates. [Conditional diagnostics](conditional_diagnostics.csv), [paired Markov scores](validation_paired_scores.csv), [paired GARCH scores](garch_control_paired_scores.csv), [shared dates](common_date_validation_diagnostics.csv)
- **Calibration and remaining dependence.** Brent M5 Gaussian versus t registered 8/15 versus 6/11 lower/upper 1% tail hits in 999 targets, with about 10 expected per tail. At 5% the counts were 64/49 versus 66/56, with about 50 expected. WTI M5 recorded 10/9 versus 8/9 at 1%, and 48/39 versus 52/40 at 5%, on 1,000 targets. Student-t therefore improves some tail frequencies and still misses others. For M5, Ljung–Box p-values on squared normal-score PITs are **0.278 / 0.000375** in Brent and **0.0000283 / 0.0344** in WTI. Brent t improves marginal PIT uniformity and leaves substantially more serial dependence. WTI t improves both relative to Gaussian M5, with residual dependence still detectable at the 5% diagnostic threshold. In-sample PIT and nominal IID tail p-values are descriptive because parameters are estimated and temporal dependence can remain. [PIT and residual diagnostics](conditional_diagnostics.csv), [tail counts and intervals](predictive_tail_calibration.csv)
- **Different regimes explain part of the disagreement.** In Brent M5, high-state training SD falls from **3.67% to 2.57%**, while filtered high-state occupancy rises from **25.2% to 75.3%**. In WTI M5 the corresponding shifts are **4.83% to 3.55%** and **16.3% to 35.7%**. The validation high-state prediction correlation across distributions is **0.39** in Brent and **0.72** in WTI. Holding each prediction path, state means and variances fixed while switching only the emission shape gives an average M5 density contribution of **−0.0099** NLL in Brent and **−0.0102** in WTI. Switching the fitted regimes contributes **+0.0180** and **−0.0126**, respectively. The two averaged contributions sum to the observed NLL difference. This is a descriptive swap of conditional densities with the saved weights held fixed. [State overlap and decomposition](regime_overlap_and_decomposition.csv), [four combinations](frozen_regime_densities.csv)
- **Exploratory test extension.** New M4/M5 pairs estimated only through 2019 give Gaussian lower QLIKE in both oils in all four 2020–2026 masks. For M4 on the full period, Student-t reduces Brent NLL from **2.5531 to 2.3960** and WTI NLL from **2.4513 to 2.3779**. Without March–May, Brent NLL rises from **2.2678 to 2.2808** under Student-t. The WTI gain shrinks to **0.0024** NLL, from **2.2672 to 2.2647**. The original test years have already informed the research. [Exploratory test scores](exploratory_density_test_sensitivity.csv)

## 4. Transition effects and inference

The entries are percentage-point changes from predictor p10 to p90, with the other predictor at its median. Stability fits use the same raw scenario values for each market across 2000–2007, 2008–2015, 2016–2019 and 2000–2019. Each descriptive fit uses its own in-window scaling and likelihood, with archived parameters used as some optimizer starts. Intervals below are approximate Hessian/delta intervals from the archived Stage 14C estimates. [Stability and all transition directions](transition_effect_stability.csv), [archived GPR contrasts](../14c_heavy_tail/gpr_transition_contrasts.csv), [archived VIX contrasts](../14c_heavy_tail/vix_transition_contrasts.csv).

| M5 effect | Gaussian estimate [95% interval] | Student-t estimate [95% interval] |
|---|---:|---:|
| Brent GPR entry | +3.57 [+1.07, +6.07] | −0.71 [−4.75, +3.32] |
| Brent VIX persistence | +19.31 [+2.50, +36.11] | −0.03 [−0.64, +0.57] |
| WTI GPR entry | +1.25 [−0.54, +3.03] | +0.88 [−0.55, +2.31] |
| WTI VIX persistence | +21.05 [−0.09, +42.19] | +2.96 [−0.58, +6.51] |

Brent Gaussian M5 GPR entry ranges from **−5.05 to +7.60 pp** across the three disjoint windows, with each delta interval spanning zero. Brent Student-t M5 shifts the fitted VIX association toward entry. The full-training entry contrast is **+87.24 pp**, driven by predicted probabilities of **0.012%** and **87.25%** at the two endpoints. Its delta interval runs beyond the probability-difference bounds, its fit has a Hessian condition number near **48,600**, and the three disjoint-window estimates are **−0.17, +39.16 and +7.35 pp**. WTI M4 Gaussian VIX persistence is +21.34 pp [1.19, 41.50], versus +2.73 [−0.47, 5.92] under Student-t. The fitted VIX association is sensitive to which regime and transition the model identifies. GPR persistence intervals span zero in the full-training Markov fits. [Transition stability](transition_effect_stability.csv), [fit diagnostics](conditional_fit.csv).

### Existing Monte Carlo evidence

All numbers below come from completed ledgers. The simulated estimand is the GPR **entry** contrast. The results do not directly calibrate inference for the VIX contrasts.

| Experiment | Estimator and design | n | RMSE (pp) | Nominal 95% coverage |
|---|---|---:|---:|---:|
| 14B | Gaussian M5, Gaussian null A | 400 | 1.45 | 91.0% |
| 14B | Gaussian M5, Student-t df=5 null B | 400 | 2.82 | 85.75% |
| 14B | Gaussian M5, Student-t df=8 null B8 | 400 | 2.22 | 88.11% of 370 computable intervals |
| 14B | Gaussian M5, Gaussian nonzero effect D | 400 | 1.35 | 91.5% |
| 14B | Gaussian M5, 0.5% contamination E | 400 | 1.27 | 81.5% |
| 14C | Gaussian M5, same 100 B paths | 100 | 2.59 | 82% |
| 14C | Student-t M5, df estimated, same paths | 100 | 1.69 | 94% |
| 14C | Student-t M5, true df=5 given, same paths | 100 | 1.67 | 95% |

In Stage 14B, Gaussian bias under the t(5) null is just −0.007 pp, alongside an RMSE of 2.82 pp and undercoverage. Under the same 100 heavy-tailed paths, estimating t degrees of freedom reduces RMSE by **0.90 pp** (paired interval 0.49–1.31) and improves coverage by **12 pp** (paired interval 4–20). For a nominal 5% Gaussian-null bootstrap test, the corrected Stage 14/14C pilots reject **1/30** under A and **4/30** under B, with 49 inner draws each. The 400-path Gaussian chi-square LR reference rejects **7.50%** under A and **17.25%** under B. Stage 14's Student-t GARCH pilot has no true states or GPR effect and returns **6/30** chi-square rejections, with one completed bootstrap test. The empirical Brent Gaussian bootstrap p-value of **0.023** is conditional on the Gaussian null. Student-t null bootstrap p-values are **0.47** for Brent and **0.38** for WTI, each using 99 valid draws. These simulations support Student-t for estimation and inference under heavy-tailed Markov designs. Their calibration depends on the simulated data-generating process and the fixed historical predictor paths. [Recomputed estimation summary](monte_carlo_estimation_summary.csv), [recomputed inference summary](monte_carlo_inference_summary.csv), [Stage 14 pilot](../14_simulation/rejection_rates.csv), [paired simulation comparison](../14c_heavy_tail/simulation_estimator_comparison.csv).

## 5. Implications for the thesis

| Thesis claim | Stage 15 assessment |
|---|---|
| H1. Persistent volatility variation | Retain the finding. Both oils show clustering and fitted variance separation. Regime definitions, occupancies and transition probabilities vary by innovation distribution. The number and economic identity of latent states remain uncertain. |
| H2. GPR and entry or persistence | Revise the Brent result to a Gaussian-model association for entry. Its sign and precision depend on estimation choices. WTI entry and both markets' persistence remain uncertain. |
| H3. VIX and high-volatility transitions | Qualify the persistence claim. It is most visible in Gaussian fits. Student-t can give a different transition interpretation, with extreme and unstable estimates for Brent entry. |
| H4. Incremental GPR or VIX information | Incremental GPR forecasting value remains unestablished. Adding VIX to GPR helps some full-test point scores, with paired QLIKE intervals spanning zero and smaller differences outside the shock. |
| H5. Time-varying transition forecast gains | Retain the conclusion of no general gain. Point rankings depend on market, event window, competitors and loss. Gaussian forecasts often score better on variance loss and Student-t forecasts often score better on density loss, especially when large shocks are scored. |

The data provide few extreme observations for calibrating 1% tails. Symmetric emissions, unequal quote intervals, changing regimes and the historical GPR release-vintage gap limit interpretation. The chronological validation period was already used by the project, and every comparison on the previously examined 2020–2026 period is exploratory. The WTI log-return analysis cannot evaluate the price moves into or out of the nonpositive quote. The proposed revisions apply to interpretation. The thesis files have been left as they were. [Historical GPR timing audit](../tables/09_gpr_publication_timing.md), [verification ledger](verification.csv).

## Reproduction

Run the following from the repository root with Python 3.12 and the versions in [run metadata](run_metadata.json). The GARCH control used `arch 8.0.0` and the Markov likelihood used `numba 0.68.1`. The scripts read archived inputs and write under `results/stage15/`. The last script independently aggregates archived and new rows and checks the score rankings, regime decomposition, date treatment and Monte Carlo summaries.

```powershell
python code/stage15/audit_forecasts.py
python code/stage15/conditional.py
python code/stage15/garch_control.py
python code/stage15/verify.py
```
