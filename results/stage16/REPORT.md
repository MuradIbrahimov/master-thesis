# Stage 16 Markov-switching GARCH for Brent and WTI

Parallel GARCH dynamics improve the training fit of the existing Markov models and reduce dependence in their forecast errors. They also change the meaning of the fitted volatility regimes. Student-t gives the strongest Brent validation density forecasts. For WTI, Student-t and Gaussian MS-GARCH perform more similarly once transitions use VIX. Relative to ordinary Student-t GARCH, the best MS-GARCH point scores translate into modest validation gains with paired intervals spanning zero. Adding GPR to VIX does not improve validation forecasts reliably in either market.

## 1. Model and samples

The two-state specification uses the parallel volatility recursions of Haas, Mittnik and Paolella, with state-specific constant means. For each state \(j\), both recursions are updated every observation using previously observed returns, including when that state has low probability. Thus \(h_{j,t}\) is known conditional on parameters and observation history before scoring \(r_t\). This construction permits exact two-state filtering without summing over every past hidden-state sequence in the production likelihood. [Haas, Mittnik and Paolella (2004)](https://doi.org/10.1093/jjfinec/nbh020), [Ardia et al. (2019)](https://doi.org/10.18637/jss.v091.i04).

```text
h[j,t] = omega[j] + alpha[j] * (r[t-1] - mu[j])² + beta[j] * h[j,t-1]
r[t] | S[t] = j, prior observations ~ D(mu[j], variance = h[j,t])
P(S[t] = high | S[t-1] = i, x[t]) = logistic(a[i] + b[i] * x[t])
q[t] = filtered[t-1] @ P[t]
likelihood[t] = sum_j q[j,t] * density_j(r[t])
filtered[j,t] = q[j,t] * density_j(r[t]) / likelihood[t]
E[r[t]² | prior observations] = sum_j q[j,t] * (h[j,t] + mu[j]²)
```

MG0 has constant transitions, MG4 adds lagged VIX, and MG5 adds lagged GPR to VIX. `-G` denotes Gaussian innovations. `-T` uses a single estimated Student-t degrees-of-freedom parameter for both states, with scale `sqrt(h*(df−2)/df)` so `h` is the variance. The initial state weights are stationary for the first transition matrix, including in TVTP. This is an initialization convention for TVTP. Each variance starts at its single-equation reference value `omega/(1−alpha−beta)`. State labels are ordered by this reference value. Observed state-conditioned variances can differ from that reference and the instantaneous variance paths can cross. The state tables report all three concepts. The four-dimensional linear second-moment recursion additionally gives an implied conditional state variance for MG0 and for a frozen median-predictor scenario in MG4/MG5. The latter is a scenario calculation for a constant matrix, and does not establish stationarity for a changing predictor process. [State characteristics](state_characteristics.csv), [model fits](model_fits.csv).

The primary data are the original percentage log returns. Brent contributes **3,699 / 999 / 1,712** train, validation and exploratory test observations. WTI contributes **3,633 / 1,000 / 1,703**. Validation uses fits and population-SD predictor scales through December 2015. The exploratory 2020–26 October 2026 forecasts use separate fits and scaling through December 2019. The shorter 2007–2015 fits have **2,252 Brent / 2,206 WTI** observations and score the full, identical validation dates. The analysis keeps the archived quote intervals, including gaps, and filters in observation time. The WTI −$36.98 quote remains in the source-price sequence. April 20 and 21 have no defined log return, and the April 22 return uses $8.91 and $13.64. The lagged VIX is the last strictly prior nonmissing observation. GPR is the previous calendar day's reference value in a revised historical vintage. The validation is historical pseudo-out-of-sample. [Stage 15 source audit](../stage15/REPORT.md), [scaling](training_scaling.csv), [data verification and input hashes](run_manifest.json).

## 2. Numerical validation and estimation quality

The independent checks matched the likelihood and filter by enumerating every possible state path for the small Gaussian and Student-t fixtures. The one-state limit matched `arch` GARCH when initialized at the same variance, and the zero-GARCH limit matched `statsmodels` Markov switching. With zero slopes, both TVTP specifications reproduced MG0 exactly. Analytic scores agreed with finite differences to **3.6×10⁻⁹** or better. Changing the target return did not change its predictive state probability or volatility. A separate SciPy recursion verified the daily fitted paths, likelihood contributions and PIT values. [Standard validation](validation_standard.csv), [TVTP validation](validation_tvtp.csv), [empirical verification ledger](verification.csv).

The Gaussian and Student-t constant-transition fixtures agreed with **R 4.6.2 / MSGARCH 2.51** to **2.9×10⁻¹⁴** in log likelihood and **3.2×10⁻¹⁵** in state probabilities. This comparison uses zero means, the same parameters and the same scored observations. The R package conditions on its first value. A leading return of `sqrt(3)` and reference variances of 3 in both states align the initial variance of its first scored row, while leaving its initial state weights stationary. The package benchmark checks the overlapping constant-transition model. Custom switching means and TVTP are covered by the independent path enumeration and replay. In six separate known-parameter experiments, all fits were valid. Estimated first-transition probabilities ranged **0.086–0.142** against 0.109, persistence **0.885–0.952** against 0.917, and Student-t df **5.96–7.94** against 7. This checks approximate recovery in the selected designs without establishing general recovery or empirical identification. [R benchmark](msgarch_reference.csv), [recovery experiments](known_parameter_recovery.csv).

Fits used L-BFGS-B and an analytic gradient. A retained optimum required optimizer convergence, a maximum projected gradient per return of at most `8e-5`, finite likelihood, positive finite variance paths and valid probabilities. Each fit started from eight deterministic seeded grid points plus available nested or cross-family starts. Higher rejected solutions were rechecked with curvature-scaled restarts. For example, the first accepted Brent MG5-G solution fell below its MG4 null. The restarts improved its likelihood to **−7,856.94** and restored nesting. The complete ledger records the rejected solutions. Persistence was constrained to `alpha + beta ≤ 0.9995` and df to `[2.1, 202]`. Ten of the 12 primary fits have an active parameter bound or a weak Hessian. Brent MG4-G's Hessian condition number is about **3.27×10⁷**. Relaxing the persistence cap to 0.9999 changes the MG5 GPR-entry point estimates by at most **0.25 pp**. Forecast scoring and regime inference therefore have different validity requirements. [Optimization ledger](optimization_starts.csv), [model fits](model_fits.csv), [persistence-cap sensitivity](persistence_cap_sensitivity.csv).

## 3. Training fit and regime interpretation

| Model | Brent log likelihood | Brent BIC | WTI log likelihood | WTI BIC |
|---|---:|---:|---:|---:|
| B1 Gaussian GARCH | −7,943.75 | 15,920.36 | −8,152.53 | 16,337.85 |
| B1-t Student-t GARCH | −7,852.59 | **15,746.26** | −8,016.71 | **16,074.42** |
| M1 constant-transition Markov | −8,042.63 | 16,134.55 | −8,170.16 | 16,389.50 |
| M5 Gaussian Markov | −8,025.59 | 16,133.34 | −8,156.54 | 16,395.06 |
| M5-t Student-t Markov | −7,946.20 | 15,982.77 | −8,121.56 | 16,333.30 |
| MG0-G | −7,871.78 | 15,825.73 | −8,013.07 | 16,108.11 |
| MG0-T | −7,835.54 | 15,761.45 | −8,004.04 | 16,098.26 |
| MG4-G | −7,862.83 | 15,824.25 | −8,003.58 | 16,105.54 |
| MG4-T | −7,834.39 | 15,775.58 | −7,998.20 | 16,102.98 |
| MG5-G | −7,856.94 | 15,828.91 | −8,002.61 | 16,119.99 |
| MG5-T | −7,834.04 | 15,791.31 | −7,995.98 | 16,114.94 |

The six primary MS-GARCH models outperform the original Markov benchmarks on training likelihood and BIC within each market. Student-t lowers BIC in each matched MS-GARCH pair. Its estimated df is **7.27–7.41** in Brent and **6.87–15.40** in WTI. The WTI VIX models' higher df are consistent with within-state volatility and rare high-variance episodes accounting for some of the marginal tail thickness. B1-t has the lowest BIC across all models in both markets. AIC selects MG0-T in Brent and MG5-T in WTI. [Full training comparison](primary_training_model_comparison.csv).

| Model | Brent high-state occupancy | Brent variance crossing | WTI high-state occupancy | WTI variance crossing |
|---|---:|---:|---:|---:|
| MG0-G | 6.6% | 1.5% | 4.1% | 0.0% |
| MG0-T | 71.1% | 3.9% | 66.2% | 27.5% |
| MG5-G | 9.1% | 0.2% | 5.9% | 0.0% |
| MG5-T | 71.5% | 2.4% | 5.4% | 0.1% |

The Brent MG5-G and MG5-T high states have median-predictor stay probabilities of about **0.000063%** and **95.1%**. They describe very different return dynamics. For WTI, the high state is rare in both MG5 models, although WTI MG0-T has a frequently occupied state and the two conditional variances cross on 27.5% of days. The reference SD ordering alone cannot make these states economically comparable across models. Under the shorter window, predicted high-state classifications agree on **0.2%** of validation days for Brent MG5-G, **95.5%** for Brent MG5-T, **100%** for WTI MG5-G and **1.7%** for WTI MG5-T. High agreement can coexist with different probability levels. For example, the Brent MG5-T primary/short high-probability correlation is **−0.29** despite 95.5% agreement at the 0.5 threshold. MG0 common-mean fits are preferred by BIC under Gaussian emissions. Switching means are clearly favored for Brent MG0-T and are effectively tied for WTI MG0-T. Unexplained clustering gets smaller without yielding a stable common regime classification. [Regime overlap](regime_overlap.csv), [common-mean check](common_mean_sensitivity.csv), [state parameters](state_characteristics.csv).

## 4. Validation forecasts and adequacy

QLIKE is `log(m2) + r²/m2`, where `m2` is the predicted conditional second moment in squared return percentage points. MSE and MAE use `r²` as the volatility proxy. NLL is mean negative log predictive density for percentage returns. All losses are minimized. Predictive mixture PITs use state probabilities from before observing the target. Intervals for paired differences use 4,000 moving-block draws with block lengths 5, 10 and 20. The table reports point scores on the original dates within each market. [Losses and calibration](forecast_and_residual_diagnostics.csv), [paired intervals](validation_paired_losses.csv), [daily forecasts](forecast_paths.csv), [benchmark forecasts](benchmark_forecast_paths.csv).

| Model | Brent QLIKE | Brent NLL | WTI QLIKE | WTI NLL |
|---|---:|---:|---:|---:|
| B1 | 2.4463 | 2.1420 | 2.4763 | 2.1570 |
| B1-t | 2.4486 | 2.1243 | 2.4744 | 2.1208 |
| M1 | 2.4420 | 2.1327 | 2.5179 | 2.1419 |
| M4 | 2.4420 | 2.1310 | 2.5206 | 2.1474 |
| M5 | 2.4450 | 2.1323 | 2.5229 | 2.1470 |
| M4-t | 2.4974 | 2.1390 | 2.4901 | 2.1232 |
| M5-t | 2.5030 | 2.1405 | 2.4941 | 2.1242 |
| MG0-G | 2.4472 | 2.1337 | 2.4870 | 2.1268 |
| MG0-T | **2.4395** | **2.1182** | 2.4706 | **2.1194** |
| MG4-G | 2.4481 | 2.1334 | 2.4690 | 2.1249 |
| MG4-T | 2.4424 | 2.1193 | **2.4686** | 2.1222 |
| MG5-G | 2.4456 | 2.1337 | 2.4703 | 2.1250 |
| MG5-T | 2.4424 | 2.1195 | 2.4718 | 2.1219 |

- **Compared with ordinary Markov switching.** Brent MG5-T minus M5-t QLIKE is **−0.0606** with 10-observation interval [−0.1050, −0.0097]. WTI MG5-G minus M5 is **−0.0526** [−0.0942, −0.0129]. Gains against the better GARCH density baseline are smaller. Brent MG0-T minus B1-t is **−0.0092** [−0.0198, +0.0017] for QLIKE and **−0.0062** [−0.0122, +0.0007] for NLL. The corresponding WTI differences are **−0.0038** [−0.0149, +0.0078] and **−0.0014** [−0.0064, +0.0040]. The smallest validation MSE is 89.64 from Brent M4 and 135.03 from WTI MG4-T. MS-GARCH ranks first on MAE in both markets. [Paired scores](validation_paired_losses.csv), [all losses](forecast_and_residual_diagnostics.csv).
- **Gaussian adequacy and dependence.** Adding GARCH reduces diagnostic residual dependence compared with the ordinary Markov models, particularly for Brent Student-t and WTI Gaussian. For squared normal-score PITs, the Brent M5-t validation Ljung–Box p-value of **0.000375** rises to **0.418** for MG5-T. WTI M5's **0.0000283** rises to **0.066** for MG5-G. Gaussian calibration remains imperfect. WTI MG0-G/MG4-G/MG5-G marginal PIT KS p-values are **0.012/0.014/0.013**. WTI MG0-T gives **0.299**, and its VIX variants still give **0.031/0.044**. Brent MG0-G gives **0.044**, compared with **0.596** for MG0-T. These are descriptive diagnostics with fitted parameters and possible time dependence. Brent Student-t still shows squared standardized-residual dependence during training, including **p = 0.00033** for MG5-T. [Residual and PIT diagnostics](forecast_and_residual_diagnostics.csv).
- **Tail calibration.** In 999 Brent validation forecasts, MG5-G and MG5-T have lower/upper 1% counts of **13/17** and **10/14**. Their 5% counts are **62/55** and **56/56**. In 1,000 WTI targets, corresponding MG5 counts are **14/10** and **13/9** at 1%, and **64/46** and **62/46** at 5%. The nominal counts are about 10 and 50 per tail. Within-state GARCH absorbs serial volatility and improved tail behavior still depends on the innovation distribution. Student-t gives clear Brent density gains within MS-GARCH, with MG5-T minus MG5-G NLL **−0.0142** [−0.0228, −0.0048]. The WTI MG5 density difference is **−0.0031** [−0.0076, +0.0009]. Neither the tail sample size nor the calibration tests identify a uniquely correct density. [Tail counts and intervals](tail_calibration.csv).

## 5. GPR and VIX transition effects

Each contrast moves one predictor from its training 10th to 90th percentile with the other at its median. It is a percentage-point difference in a fitted transition probability. Exit is the complement of high-state persistence, so its contrast is the negative of persistence. The primary point effects show the effect of distribution and regime definition. [All transition scenarios and inference flags](transition_effects.csv).

| Market and primary model | GPR entry | GPR persistence | VIX entry | VIX persistence |
|---|---:|---:|---:|---:|
| Brent MG5-G | −4.85 | +0.01 | +4.62 | +0.11 |
| Brent MG5-T | +6.63 | −0.39 | −12.03 | +2.61 |
| WTI MG5-G | +0.66 | −4.89 | +1.02 | +50.55 |
| WTI MG5-T | +1.38 | −62.86 | +0.94 | +59.41 |

Hessian-based intervals are suppressed for the three primary MG5 models with active constraints. For WTI MG5-T the local transformed intervals are **[−0.02, +4.39] pp** for GPR entry, **[−86.72, +12.10]** for GPR persistence and **[−9.34, +88.34]** for VIX persistence. Large estimates have wide uncertainty. With the same raw predictor scenarios, shortening the window pushes Brent GPR entry to about **−100 pp** in each family and WTI Student-t to about **+100 pp**. These near-deterministic scenarios reflect boundary or occupancy problems, with changes in classification on the same validation dates. Across the two fitting windows, all 10-observation paired QLIKE and NLL intervals include zero. Stable forecast scores can coexist with unstable latent-state effects. [Window score differences](window_paired_losses.csv), [short-window effects](transition_effects.csv).

### Does GPR add information beyond VIX?

On primary training data, MG5 minus MG4 BIC is **+4.65, +15.73, +14.45 and +11.96** for Brent Gaussian, Brent Student-t, WTI Gaussian and WTI Student-t. AIC favors MG5 for Brent Gaussian and marginally for WTI Student-t. On validation the MG5 minus MG4 QLIKE differences are **−0.00245, +0.00004, +0.00130 and +0.00319**. Corresponding NLL differences are **+0.00034, +0.00025, +0.00013 and −0.00028**. All paired 95% intervals for these two losses span zero for block lengths 5, 10 and 20. [Nested fit measures](nested_fits.csv), [validation comparisons](validation_paired_losses.csv).

The conditional parametric LR bootstrap generates returns under each fitted MG4 null and retains the fixed historical predictors. Each draw re-estimates MG4 and MG5 under the same likelihood, parameter bounds, optimizer and numerical validity thresholds. Bootstrap refits use four seeded grid starts plus fitted or nested starts to limit runtime. A timing pilot used four draws per case and did not contribute to the inference. The fixed target was 199 valid draws per case, counted in seed order, with a cap of 249 attempts. Simulated draws from the fitted MG5 alternatives separately estimate conditional sampling variation of the contrasts. Those percentile ranges condition on the fitted model and the reference-variance ordering. Near a boundary or rare state, their nominal 95% coverage is unverified. [LR draws](bootstrap_main_draws.csv), [contrast draws](bootstrap_effects_draws.csv).

| Market and innovations | Observed LR | Exceedances / retained draws | Add-one p | 95% Monte Carlo interval for exceedance probability |
|---|---:|---:|---:|---:|
| Brent Gaussian | 11.779 | 1 / 199 | 0.010 | [0.001, 0.028] |
| Brent Student-t | 0.699 | 172 / 199 | 0.865 | [0.810, 0.905] |
| WTI Gaussian | 1.944 | 94 / 199 | 0.475 | [0.404, 0.542] |
| WTI Student-t | 4.436 | 43 / 199 | 0.220 | [0.165, 0.278] |

Each case produced 208 valid attempts and zero invalid attempts. The first 199 valid draws determine each p-value. The Brent Gaussian comparison gives model-conditional training evidence that adding the two GPR slopes improves the likelihood. Its fitted GPR entry contrast is negative. The Brent Student-t comparison gives little evidence of an incremental likelihood gain. The four p-values are unadjusted and conditional on their fitted nulls, and the result does not establish a stable directional effect or a validation forecasting benefit. [Bootstrap counts and Monte Carlo uncertainty](bootstrap_main_summary.csv).

| Fitted MG5 alternative | GPR entry conditional 95% percentile range (pp) | VIX persistence conditional 95% percentile range (pp) | Refits at a parameter bound |
|---|---:|---:|---:|
| Brent Gaussian | [−11.87, −0.34] | [−0.005, +31.39] | 80.9% |
| Brent Student-t | [−21.45, +51.24] | [−8.19, +14.92] | 62.3% |
| WTI Gaussian | [−1.36, +2.57] | [+5.80, +86.87] | 56.8% |
| WTI Student-t | [−0.24, +4.86] | [+0.13, +96.12] | 51.3% |

All four GPR persistence percentile ranges span zero. The WTI VIX persistence intervals under the fitted alternatives are positive and wide. The WTI Student-t local interval spans zero, and **40.7%** of its bootstrap refits meet the rare-state or weak-separation screen. This makes the sign of a common economic persistence effect less certain than the conditional percentile ranges suggest. The evidence is strongest for a model-specific association. [Conditional percentile ranges for all entry, persistence and exit effects](bootstrap_effects_summary.csv).

## 6. Exploratory crisis sensitivity

The test forecasts were fitted through 2019. Score masks leave the return history and state and GARCH filtering paths intact. Brent drops three scored observations and WTI drops one in the April 20–22 mask. [All models, ranks and four losses](test_sensitivity.csv).

| Test evaluation | Brent n | Brent QLIKE winner | Brent NLL winner | WTI n | WTI QLIKE winner | WTI NLL winner |
|---|---:|---|---|---:|---|---|
| Original | 1,712 | MG5-G 2.9229 | MG0-T 2.3214 | 1,703 | MG5-T 2.8722 | MG5-T 2.3267 |
| Exclude Apr 20–22 | 1,709 | MG5-G 2.8904 | MG0-T 2.3120 | 1,702 | MG5-T 2.8558 | MG5-T 2.3220 |
| Exclude Mar–May | 1,651 | MG5-G 2.7407 | MG0-T 2.2539 | 1,642 | MG4-T 2.7236 | MG0-T 2.2607 |
| Exclude all 2020 | 1,462 | MG5-G 2.6971 | MG5-G 2.2393 | 1,453 | MG4-T 2.7039 | MG4-T 2.2521 |

Brent MG5-G's QLIKE advantage over B1 is **0.0023** on the original panel and **0.0192** excluding 2020. Its original MSE falls from **12,720.12 to 1,893.44** when three April scores are removed. WTI MG5-T's full-period point lead over MG4-T reverses after omitting March–May. Its NLL lead over the constant-transition Student-t model is only **0.00010** even on the original test. These rankings add evidence about event concentration. All test comparisons reuse a period that already informed the project. [Test sensitivity](test_sensitivity.csv).

## 7. Thesis implications

| Original hypothesis | Stage 16 assessment |
|---|---|
| H1. Persistent volatility regimes | Retain volatility clustering and state-dependent volatility as empirical features. Qualify claims about the identity, occupancy and persistence of two specific regimes. |
| H2. GPR predicts state entry or persistence | Revise to conditional and specification-sensitive associations. Brent entry changes sign by distribution. WTI has a small primary entry effect and large window sensitivity. |
| H3. VIX informs transitions | Retain VIX as a candidate predictor. WTI shows useful variance prediction in some specifications and large fitted persistence effects. Magnitudes and regime interpretations vary, and forecast evidence is stronger than a uniform economic transition claim. |
| H4. GPR or VIX adds incremental information | The bootstrap finds incremental training evidence for Brent Gaussian MS-GARCH only. BIC favors VIX-only over VIX plus GPR in each primary comparison. Validation gains from adding GPR are inconclusive. |
| H5. Time variation generally improves forecasts | Retain the conclusion that gains are model- and loss-dependent. MS-GARCH improves some ordinary Markov benchmarks substantially. Gains over the Student-t GARCH baseline are much smaller. |

Stages 14B and 14C concerned the fixed-variance Markov model's GPR entry effect. The Gaussian estimator's RMSE was **1.45 pp** under the Gaussian null and **2.82 pp** under the t(5) null, with **85.75%** interval coverage in the latter. On the same 100 heavy-tailed paths, estimated Student-t improved RMSE from **2.59 to 1.69 pp** and coverage from **82% to 94%**. Those experiments were not rerun and do not calibrate MS-GARCH inference. [Stage 14B saved evidence](../14_simulation/bias_rmse_400.csv), [Stage 14C paired comparison](../14c_heavy_tail/simulation_estimator_comparison.csv).

Wang et al. report gains from allowing positive and negative changes in GPR to have asymmetric effects on WTI transition probabilities. The accessible publisher material confirms daily EIA WTI spot returns and the use of the Caldara–Iacoviello daily GPR index. The complete equations and settings could not be independently recovered here. Stage 16 uses a lagged GPR level, controls for VIX, compares both Brent and WTI, and scores squared spot returns with QLIKE alongside predictive density. Differences in predictor timing and transformation, state dynamics, sample periods, forecast targets and innovation distributions can all change the comparison. The validation result here addresses the incremental value of this particular GPR level in the specified models. [Wang et al. (2021)](https://doi.org/10.1016/j.irfa.2021.101756).

The main limitations are rare predictive tails, parameter and probability boundaries, sample-sensitive regime labels, irregular quote intervals, and the lack of confirmed point-in-time GPR vintages. Bootstrap results rely on simulations from the specified Gaussian or Student-t MG4/MG5 and fixed predictors. They do not establish causality or a universal return distribution. The thesis and presentation were preserved.

## Reproduction

Use Python and the package versions in the [manifest](run_manifest.json). For the external check, install R `MSGARCH` and put `Rscript` on `PATH` or pass its absolute executable path. Checkpoints permit resumption. Stage 16 scripts write only under `results/stage16/`.

```powershell
python code/stage16/validate.py --stage standard --rscript Rscript
python code/stage16/recovery.py
python code/stage16/estimate.py standard
python code/stage16/compare.py --standard
python code/stage16/validate.py --stage tvtp
python code/stage16/estimate.py tvtp
python code/stage16/estimate.py robustness
python code/stage16/estimate.py refine
python code/stage16/compare.py
python code/stage16/boundary_sensitivity.py
python code/stage16/bootstrap.py pilot --workers 8
python code/stage16/bootstrap.py main --workers 16
python code/stage16/bootstrap.py effects --workers 8
python code/stage16/verify.py
```
