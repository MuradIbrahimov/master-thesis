# Stage 16 thesis figure captions

All figures use the archived Stage 15 and Stage 16 CSVs. The data and uncertainty intervals are available in the source tables listed in the [verification ledger](verification.csv). Model codes follow the thesis. B1 and B1-t are single-regime Gaussian and Student-t GARCH. M1 uses constant Markov transitions, M3 uses GPR, M4 uses VIX and M5 uses both predictors. The suffix `-t` identifies Student-t ordinary Markov models. MG0, MG4 and MG5 use within-state GARCH with constant, VIX-only and VIX-plus-GPR transitions. Their suffixes `-G` and `-T` identify Gaussian and Student-t innovations.

## Figure 1. Conditional volatility and filtered high-state probabilities

One-step conditional volatility and filtered high-state probabilities for the Brent and WTI MG5 models. Volatility is the square root of the predictive mixture variance, in return percentage points. Filtered probabilities incorporate the return on the plotted date. Each model orders its states by reference variance, so the high-state labels refer to different estimated regimes across fits. Lines are drawn separately for the 2016–2019 validation forecasts and the exploratory forecasts from 2020 through 26 October 2026. Their parameters were fitted through 2015 and 2019, respectively. The shaded band marks calendar year 2020, and the WTI lines break across the undefined log returns on 20–21 April.

[PNG](01_volatility_and_filtered_regimes.png) · [SVG](01_volatility_and_filtered_regimes.svg) · [Stage 16 forecast paths](../../stage16/forecast_paths.csv)

## Figure 2. One-step validation forecast scores by model

Mean one-step losses for ordinary GARCH, ordinary Markov and MS-GARCH models on the 2016–2019 validation dates. The matched evaluation samples contain 999 Brent and 1,000 WTI returns. QLIKE, mean absolute error (MAE) and mean squared error (MSE) compare the predicted second moment with the squared percentage log return. The negative log score evaluates the predictive return density. Smaller values indicate better scores. Horizontal scales vary across panels to show differences within each market and loss.

[PNG](02_validation_forecast_scores.png) · [SVG](02_validation_forecast_scores.svg) · [Stage 16 validation scores](../../stage16/forecast_and_residual_diagnostics.csv)

## Figure 3. Paired validation loss differences

Mean date-matched loss differences on the 2016–2019 validation sample, shown as the first model's loss minus the second model's. Negative values favor the first model. Lines show basic 95% intervals calculated with 4,000 moving-block draws of length 10 observations. The plots include QLIKE, negative log score, MAE and MSE and all 15 archived primary comparison pairs per market. The intervals are pointwise and unadjusted for multiple comparisons. The archived 5- and 20-observation block results are available in the source table.

[PNG](03_paired_validation_loss_differences.png) · [SVG](03_paired_validation_loss_differences.svg) · [Stage 16 paired comparisons](../../stage16/validation_paired_losses.csv)

## Figure 4. Conditional distributions and PIT calibration

Daily Gaussian and Student-t MG5 predictive mixtures on the validation dates are centered by their own forecast mean, scaled by their own forecast standard deviation and averaged across dates. The density panel uses a logarithmic vertical scale. The probability integral transform (PIT) calibration panel plots the empirical PIT CDF minus the uniform CDF. It also shows the corresponding archived Stage 15 ordinary Markov M5 fits in lighter lines. Tail points give the observed lower and upper exceedance rates at each nominal threshold, which is marked by a vertical tick. The reference sample contains 999 Brent and 1,000 WTI targets. Uniformity and exceedance plots describe marginal calibration across dates.

[PNG](04_conditional_distributions_and_pit.png) · [SVG](04_conditional_distributions_and_pit.svg) · [Stage 15 predictive paths](../../stage15/conditional_predictive_paths.csv) · [Stage 16 predictive tail calibration](../../stage16/tail_calibration.csv)

## Figure 5. Forecast loss sensitivity to scoring exclusions in 2020

Exploratory test losses for selected model comparisons from 2020 through 26 October 2026. The four evaluation sets include all defined targets, omit 20–22 April 2020, omit March–May 2020 or omit all of 2020. The retained target count appears beneath each label. The exclusions only change which losses are averaged. The archived forecast paths, filtering histories and return endpoints are preserved. Brent has three scored targets on 20–22 April, and WTI has one. The MSE panel uses a logarithmic scale to accommodate the range in squared errors.

[PNG](05_crisis_forecast_sensitivity.png) · [SVG](05_crisis_forecast_sensitivity.svg) · [Stage 16 test sensitivity](../../stage16/test_sensitivity.csv) · [Stage 15 sensitivity](../../stage15/forecast_sensitivity.csv)

## Figure 6. GPR and VIX contrasts in MS-GARCH transition probabilities

Model-implied percentage-point changes in MG5 transition probabilities when GPR or VIX moves from its training 10th to 90th percentile and the other predictor stays at its training median. The transition directions are entry into high volatility, persistence in high volatility and exit from high volatility. Exit is the complement of persistence. Horizontal segments show the 2.5th to 97.5th percentiles of 199 retained parametric bootstrap refits generated under each fitted MG5, conditional on its distribution and fixed predictors. These ranges describe uncertainty under the fitted model and its state ordering. Their coverage near parameter boundaries and with rare states is uncertain.

[PNG](06_transition_effects_and_bootstrap_ranges.png) · [SVG](06_transition_effects_and_bootstrap_ranges.svg) · [Stage 16 fitted contrasts](../../stage16/transition_effects.csv) · [Stage 16 conditional bootstrap ranges](../../stage16/bootstrap_effects_summary.csv)

## Reproduction and verification

Run from the repository root with Python 3.12, Matplotlib 3.11.2, NumPy 2.5.4, pandas 3.0.1, SciPy 1.18.1 and Pillow 13.0.0.

```powershell
python code/stage16/plot_figures.py
```

The script checks the points, lines and intervals supplied to Matplotlib, reproduces validation loss and bootstrap summaries from archived daily rows, and verifies output dimensions and formats. The PNGs are exported at 600 dpi and the SVG text is editable. The ledger records each test, tolerance and CSV source hash.
