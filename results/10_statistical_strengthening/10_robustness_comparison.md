# Stage 10 consolidated robustness comparison

All transition entries are p90−p10 **percentage-point** contrasts with 95% delta-method intervals. Positive QLIKE differences mean M5 has higher loss than M4. Each M4/M5 score pair uses identical validation dates *within its row*. The original 999-date and expanded 1,020-date scores must not be compared across rows as matched losses. Values are recovered from saved Stage 05/06/09 tables, not newly estimated in Stage 10.

| Specification | Oil; train n | GPR entry M3 | VIX stay M4 | GPR entry M5 | VIX stay M5 | Validation n; M4 / M5 QLIKE | M5−M4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary Brent | Brent; 3,699 | +2.98 [CI unavailable] | +22.46 [CI unavailable] | +3.57 [+1.07, +6.06] | +19.30 [+2.50, +36.09] | 999; 2.4420 / 2.4450 | +0.0030 |
| WTI benchmark | WTI; 3,633 | +1.75 [+0.27, +3.23] | +21.34 [+1.19, +41.50] | +1.25 [-0.54, +3.03] | +21.05 [-0.09, +42.19] | 1,000; 2.5206 / 2.5229 | +0.0024 |
| Brent 2007 start | Brent; 2,252 | -0.08 [-4.56, +4.41] | +21.59 [-7.65, +50.83] | +0.98 [-7.21, +9.17] | +20.61 [-8.27, +49.48] | 999; 2.5027 / 2.5021 | -0.0006 |
| GPR five-calendar-day lag | Brent; 3,699 | +2.80 [+0.97, +4.62] | +22.46 [CI unavailable] | +4.05 [+1.23, +6.87] | +22.85 [+3.49, +42.22] | 999; 2.4420 / 2.4443 | +0.0023 |
| GPR seven-calendar-day lag | Brent; 3,699 | — | +22.46 [CI unavailable] | +4.31 [+1.43, +7.20] | +23.44 [+3.44, +43.45] | 999; 2.4420 / 2.4452 | +0.0031 |
| Log(1+GPR) | Brent; 3,699 | — | +22.46 [CI unavailable] | +5.98 [+2.42, +9.53] | +18.06 [+2.24, +33.88] | 999; 2.4420 / 2.4453 | +0.0033 |
| VIX previous quote, original dates | Brent; 3,750 | — | +23.14 [+3.34, +42.93] | +3.35 [+0.80, +5.90] | +20.81 [+3.72, +37.90] | 999; 2.4420 / 2.4441 | +0.0021 |
| VIX previous quote, expanded dates | Brent; 3,750 | — | +23.14 [+3.34, +42.93] | +3.35 [+0.80, +5.90] | +20.81 [+3.72, +37.90] | 1,020; 2.4368 / 2.4388 | +0.0020 |
| Calendar-gap exposure | Brent; 3,699 | — | +24.10 [+1.41, +46.79] | +3.33 [+1.08, +5.59] | +19.96 [+2.61, +37.31] | 999; 2.4517 / 2.4505 | -0.0012 |
| VIX five-observation lag | Brent; 3,699 | — | +18.19 [+3.21, +33.18] | +3.77 [+1.55, +5.98] | +14.62 [+2.39, +26.85] | 999; 2.4414 / 2.4456 | +0.0042 |

Additional directly saved M1/M3 validation QLIKE values: primary Brent M1/M3 = 2.4420/2.4478; WTI = 2.5179/2.5201; 2007-start Brent = 2.4463/2.4468. Other available M1/M3 values appear in the CSV, with unestimated combinations left blank.

**Reading the evidence.** An interval excluding zero describes a conditional transition association in that fitted model. A smaller validation QLIKE is a numerical forecast advantage. Neither alone establishes a statistically reliable forecasting gain; matched ten-observation-block paired intervals for every row are in `10_robustness_paired_validation.csv`, with block-length checks for primary pairs in `10_block_length_sensitivity.csv`. GPR values are revised historical data, including the five- and seven-calendar-day variants; these are not verified real-time predictors.

The primary Brent M5 GPR and VIX intervals exclude zero, but the WTI M5 and 2007-start intervals cross zero. Alternative lag and log transformations retain positive conditional Brent associations; percentile shifts across transformations are not equivalent absolute shocks. The 2007 start changes historical economic conditions as well as early-price coverage. The calendar-gap sensitivity changes the return distribution, not the observation-step state clock. M5 validation QLIKE is higher than M4 in the primary, WTI, alternative timing, transformed-GPR and restored-VIX rows. The tiny 2007-start and gap-exposure numerical gains require their own paired intervals; all ten supplementary ten-block intervals include zero. No row establishes a robust M5 forecasting advantage beyond M4.

**Source tables:** `results/tables/06_transition_scenarios.csv`, `06_effect_comparison.csv` (original M3/M4 point contrasts, intervals unavailable), `06_alternative_lag_performance.csv`, `06_early_sample_performance.csv`, `06_gpr_transform_performance.csv`, `06_wti_forecast_performance.csv`, `09_sensitivity_transition_contrasts.csv`, `09_vix_lag_only_validation_performance.csv`, `09_gpr_7day_proxy_validation_performance.csv`, `09_gap_exposure_validation_performance.csv`, and `05_performance.csv`. The exact per-row source key and underlying numerical fields are in the CSV.
