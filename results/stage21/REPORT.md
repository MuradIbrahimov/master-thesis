# Stage 21B Practical market applications

WTI volatility and regime information produced the strongest selected XLE gains at the five-observation horizon. The one-observation gains were small and changed across periods, block lengths and the adjusted-close versus NAV target. Connectedness worsened later XLE forecasts, and neither oil-based allocation rule improved later volatility or drawdown relative to XLE’s own GARCH rule. [Integrity audit](AUDIT.md) · [Forecast scores](application_scores.csv) · [Figures](figure_index.csv)

## Samples and timing

| One-observation application | Training | Validation | Later |
|---|---:|---:|---:|
| XLE adjusted close | 1,494 | 1,005 | 1,712 |
| XLE NAV total return | 1,497 | 1,005 | 1,712 |
| XLE connectedness sample | 1,932 | 1,005 | 1,711 |
| WTI linked futures | 1,493 | 1,009 | 1,007 |
| Heating oil spot | 1,494 | 999 | 1,703 |
| ULSD spot | 1,495 | 999 | 1,703 |

The oil-feature sample starts January 6, 2010 and ends December 31, 2015 for estimation. Validation begins January 5, 2016 and ends December 31, 2019. The later historical period begins January 3, 2020 and ends October 26, 2026, with futures stopping April 5, 2024. The XLE connectedness sample trains from March 17, 2008. The 5- and 20-observation adjusted-close analyses use 1,490/1,001/1,708 and 1,475/986/1,693 training/validation/later observations. All pairs share the same origins, targets and usable dates. [Coverage](application_coverage.csv)

The application forecast origin is the target market’s preceding native quote. Own-market forecasts assume that quote and completed past own-market returns are observable at that origin. The public price snapshots do not establish intraday access for a specific historical trader. Oil, risk and connectedness inputs use dates strictly available before that origin, with age limits. The oil feature is the origin-predicted high-state probability or second moment from Student-t MS-GARCH with VIX/OVX. Training features come from six expanding annual folds with fit and scale estimated through the previous year. Evaluation features reuse the Stage 20 sequential benchmark frozen through 2015. The same fitting cutoff applies to application models. The 1-, 5- and 20-observation labels use Stage 17’s forward-target function because its existing output covers Brent and WTI only. Regression forecasts use information at the original origin, and target horizons cannot cross a split boundary.

The X0–X3 models are log-scale HAR-style regressions with a training-only retransformation factor. X0 uses XLE’s last squared return and 5- and 20-return means. X1 adds VIX/OVX, X2 adds either Brent or WTI volatility, and X3 adds the corresponding regime probability. Constant, trailing RMS, EWMA, Student-t GARCH, fixed-variance Markov and parallel MS-GARCH provide comparisons. The density scores apply to one-observation distributional models. Lower QLIKE is better. Intervals below are exploratory 95% paired moving-block intervals from 4,000 draws and 20-observation blocks. The scorecards also record MSE, RMSE, MAE and available negative log scores. [Comparisons](application_paired.csv) · [Fits](application_fits.csv)

## XLE forecasts and regimes

| Increment relative to the indicated baseline | Validation QLIKE change [95% interval] | Later QLIKE change [95% interval] |
|---|---:|---:|
| Brent volatility beyond VIX/OVX, 1 observation | +0.00005 [−0.00006, 0.00017] | −0.00001 [−0.00022, 0.00017] |
| WTI volatility beyond VIX/OVX, 1 observation | −0.00121 [−0.00560, 0.00332] | −0.00405 [−0.00967, 0.00115] |
| Brent regime beyond Brent volatility, 1 observation | −0.00047 [−0.00454, 0.00259] | −0.00231 [−0.00506, −0.00013] |
| WTI regime beyond WTI volatility, 1 observation | −0.00158 [−0.00601, 0.00200] | −0.00336 [−0.00721, −0.00008] |
| WTI versus Brent with volatility and regime, 5 observations | −0.01579 [−0.02597, −0.00521] | −0.03009 [−0.05218, −0.00988] |

At five observations, WTI volatility and the additional WTI regime term lowered later QLIKE by 0.00619 and 0.00699 in separate comparisons, with both intervals excluding zero at block length 20. At 20 observations, WTI’s regime increment was −0.00968 [−0.02386, −0.00094] later, while the validation interval spanned zero. At one observation, both later regime intervals include zero at block length 60. Excluding 2020 removed the Brent gain at block length 20 and retained the small WTI gain (−0.00373 [−0.00776, −0.00054]). The later one-observation NAV robustness instead favored the WTI volatility-only model and gave a +0.00679 [0.00203, 0.01270] penalty for adding its regime probability. [Oil-feature comparisons](xle_oil_features_figure.csv)

In the XLE transition models, the Brent probability’s fixed-variance persistence contrast was +93.35 percentage points [74.41, 100.00] between its training 10th and 90th percentiles. Yet the same extension increased later QLIKE by 0.386 [0.045, 0.971]. XLE MS-GARCH with WTI probability reduced later QLIKE by 0.020 [−0.038, −0.003] relative to its VIX/OVX match, with a validation interval spanning zero. Its estimated entry contrast was extreme (−91.59 pp), and active OVX/GARCH bounds left its uncertainty interval unavailable. Oil-regime and XLE-regime labels describe their own estimated state processes. [Transition contrasts](application_transition_effects.csv) · [Fit and occupancy diagnostics](application_fits.csv)

Six-market total, received spillovers into XLE, and re-estimated five-market connectedness excluding XLE all raised later loss by 0.060, 0.083 and 0.067 respectively, with 20-block intervals above zero. The validation point differences favored all three, with intervals spanning zero. Oil-feature training begins after the financial crisis. The longer connectedness sample gives fitted 2008–09 comparisons. The crisis ledger separates these fitted observations from sequential 2020, 2022 and non-crisis scores. [Connectedness](xle_connectedness_figure.csv) · [Period results](application_paired.csv)

## Futures, products and investment dispersion

- **WTI futures.** The lagged spot-volatility feature increased later QLIKE by 0.00468 [0.00092, 0.00694]. Spot regime probabilities reduced the point loss relative to the spot-augmented model and both intervals spanned zero. The signed second-minus-front spread offered no clear benefit. The linked settlement series preserves the April 2020 negative price and excludes the undefined log returns. Historical Brent futures remain unavailable. [Futures comparisons](futures_products_figure.csv)
- **Heating oil and ULSD.** WTI volatility alone gave later point improvements of 0.01483 and 0.00912, with intervals spanning zero. Brent’s regime term improved later heating oil relative to its own Brent-volatility comparator by 0.03541 [0.01195, 0.06356]. The Brent-volatility addition itself worsened later heating-oil loss by 0.04909. On ULSD the Brent regime increment was −0.00058 [−0.00107, −0.00012]. These are market- and comparator-specific gains. [Product comparisons](futures_products_figure.csv)
- **Tracking error.** On exact paired intervals, the annualized standard deviation of active simple returns was **2.92%** for XLE adjusted market price versus XLE NAV, **15.91%** for XOP NAV versus XLE NAV, and **20.91%** for XLE NAV versus SPY NAV. Counts were 5,759, 5,122 and 5,764. Annualization uses √252. The latter two comparisons measure dispersion between separate exposures with different benchmarks. [Tracking error](tracking_error.csv)

## Illustrative allocation

The comparison uses adjusted close-to-close returns, zero cash yield, a 10% annual volatility target, and XLE weights between zero and one. The volatility-based rules use the forecast from the previous observation to set exposure before the next execution close. Each comparison starts one observation into the common evaluation window. Turnover is measured from the pretrade weight after market drift, including initial funding. Historical adjusted prices approximate total returns. The exercise models costs and timing without claiming executable fills.

| Later period, 5 bp per unit traded, 1,711 observations | Annualized return | Annualized volatility | Max drawdown |
|---|---:|---:|---:|
| Buy and hold | 17.73% | 33.55% | −60.61% |
| 50% XLE | 10.01% | 16.77% | −36.07% |
| Own GARCH | 5.83% | 10.68% | −21.32% |
| Brent volatility | 4.81% | 10.87% | −25.32% |
| Brent volatility and regime | 4.84% | 10.79% | −25.12% |

The oil terms slightly lowered later volatility and drawdown relative to the oil-volatility-only rule, while both oil rules had higher turnover and lower return than own GARCH. The sensitivity table reports 0, 5, 10 and 25 basis points, plus active-return tracking error and turnover. [Allocation results](illustrative_allocation.csv)

## Stage 22 reuse

Use the approved Stage 17 targets, reference calendars and input versions. For XLE and the supplementary assets, reuse the existing Stage 17 utilities through the Stage 21 view. Use the existing GARCH and regime benchmark forecasts when their parameter and information dates precede the target. For chronological oil features, reuse the expanding-fold and frozen evaluation outputs in `data/stage21/chronological_oil_features.csv` with `origin`, `available` and `parameter_fit_end`. The fitted application paths and sequential evaluations are labelled separately. The six figure pairs and aggregate data are in the repository. Detailed daily paths and the source manifest stay local. [Application verification](application_verification.csv) · [Reproduction guide](../../REPRODUCIBILITY.md#stage-21-integrity-and-practical-applications)
