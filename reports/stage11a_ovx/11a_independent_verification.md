# Independent Stage 11A verification

| check | status | evidence |
| --- | --- | --- |
| Zero original-file changes | PASS | Hashes unchanged |
| brent: matched sample | PASS | 4919 dates are exactly ledger-matched; no duplicate date |
| brent: observation and predictor dates | PASS | Previous oil price and market quotes precede target; market quotes at least two calendar days old; GPR source date t-7 |
| brent: historical GPR release proof | UNRESOLVED | Revised GPR date is not a verified publication timestamp or point-in-time vintage |
| brent: intraday market publication proof | UNRESOLVED | Exact historical OVX/VIX dissemination timestamps and oil quote cutoff were not established; conservative two-calendar-day lag used |
| brent: predictor source values | PASS | Every lagged VIX, OVX and GPR value matches its dated source row |
| brent: smoothed-state exclusion | PASS | No smoothed-state reference in forecasting implementation; verifier reconstructs from filtered posterior |
| brent: finite predictive values | PASS | Every saved variance and second moment is finite and positive; all QLIKE and log scores finite |
| brent validation: training-only scaling | PASS | All three means and SDs use 2174 fitting rows ending 2015-12-31 |
| brent validation: identical forecast dates | PASS | Six models on 1020 exact dates |
| brent validation: Markov likelihood and orientation | PASS | Maximum saved-parameter LL error 3.66e-09; origin-row transitions normalized, state 0 lower variance |
| brent validation: sequential filtering | PASS | Max predicted probability error 2.5e-12; second-moment error 3.97e-11; QLIKE error 1.69e-10 |
| brent validation: GARCH recursion | PASS | Both Gaussian and standardized Student-t variance paths reproduce with prior residual and h only |
| brent validation: losses and pair matching | PASS | QLIKE, MSE, log-score means and all saved paired differences independently recompute |
| brent validation: block-bootstrap intervals | PASS | All saved 5/10/20-length paired basic intervals and equal-tail p-values reproduce from seeds |
| brent: transition contrasts | PASS | All 16 percentile contrasts recompute from saved parameters and training quantiles |
| brent test: training-only scaling | PASS | All three means and SDs use 3194 fitting rows ending 2019-12-31 |
| brent test: identical forecast dates | PASS | Six models on 1725 exact dates |
| brent test: Markov likelihood and orientation | PASS | Maximum saved-parameter LL error 4.66e-09; origin-row transitions normalized, state 0 lower variance |
| brent test: sequential filtering | PASS | Max predicted probability error 2.82e-12; second-moment error 6.43e-11; QLIKE error 9.62e-10 |
| brent test: GARCH recursion | PASS | Both Gaussian and standardized Student-t variance paths reproduce with prior residual and h only |
| brent test: losses and pair matching | PASS | QLIKE, MSE, log-score means and all saved paired differences independently recompute |
| brent test: block-bootstrap intervals | PASS | All saved 5/10/20-length paired basic intervals and equal-tail p-values reproduce from seeds |
| wti: matched sample | PASS | 4826 dates are exactly ledger-matched; no duplicate date |
| WTI nonpositive-price handling | PASS | 20 and 21 April 2020 undefined; 22 April retained |
| wti: observation and predictor dates | PASS | Previous oil price and market quotes precede target; market quotes at least two calendar days old; GPR source date t-7 |
| wti: historical GPR release proof | UNRESOLVED | Revised GPR date is not a verified publication timestamp or point-in-time vintage |
| wti: intraday market publication proof | UNRESOLVED | Exact historical OVX/VIX dissemination timestamps and oil quote cutoff were not established; conservative two-calendar-day lag used |
| wti: predictor source values | PASS | Every lagged VIX, OVX and GPR value matches its dated source row |
| wti: smoothed-state exclusion | PASS | No smoothed-state reference in forecasting implementation; verifier reconstructs from filtered posterior |
| wti: finite predictive values | PASS | Every saved variance and second moment is finite and positive; all QLIKE and log scores finite |
| wti validation: training-only scaling | PASS | All three means and SDs use 2122 fitting rows ending 2015-12-31 |
| wti validation: identical forecast dates | PASS | Six models on 1001 exact dates |
| wti validation: Markov likelihood and orientation | PASS | Maximum saved-parameter LL error 3.76e-09; origin-row transitions normalized, state 0 lower variance |
| wti validation: sequential filtering | PASS | Max predicted probability error 3.81e-12; second-moment error 1.04e-10; QLIKE error 1.99e-10 |
| wti validation: GARCH recursion | PASS | Both Gaussian and standardized Student-t variance paths reproduce with prior residual and h only |
| wti validation: losses and pair matching | PASS | QLIKE, MSE, log-score means and all saved paired differences independently recompute |
| wti validation: block-bootstrap intervals | PASS | All saved 5/10/20-length paired basic intervals and equal-tail p-values reproduce from seeds |
| wti: transition contrasts | PASS | All 16 percentile contrasts recompute from saved parameters and training quantiles |
| wti test: training-only scaling | PASS | All three means and SDs use 3123 fitting rows ending 2019-12-31 |
| wti test: identical forecast dates | PASS | Six models on 1703 exact dates |
| wti test: Markov likelihood and orientation | PASS | Maximum saved-parameter LL error 4.62e-09; origin-row transitions normalized, state 0 lower variance |
| wti test: sequential filtering | PASS | Max predicted probability error 4.46e-12; second-moment error 1.02e-10; QLIKE error 3.83e-10 |
| wti test: GARCH recursion | PASS | Both Gaussian and standardized Student-t variance paths reproduce with prior residual and h only |
| wti test: losses and pair matching | PASS | QLIKE, MSE, log-score means and all saved paired differences independently recompute |
| wti test: block-bootstrap intervals | PASS | All saved 5/10/20-length paired basic intervals and equal-tail p-values reproduce from seeds |
| robustness log1p_ovx: dates and losses | PASS | Six models on 1020 identical validation dates; fitting/scaling ends before evaluation; paired means match |
| robustness train_2010_start: dates and losses | PASS | Six models on 1020 identical validation dates; fitting/scaling ends before evaluation; paired means match |
| robustness conservative_lags: dates and losses | PASS | Six models on 1020 identical validation dates; fitting/scaling ends before evaluation; paired means match |
| robustness primary_on_conservative_dates: dates and losses | PASS | Six models on 1020 identical validation dates; fitting/scaling ends before evaluation; paired means match |
| brent H6: parametric bootstrap arithmetic | PASS | 2000 valid of 2000 attempts; 0 exceedances |
| brent H6: bootstrap target | PASS | 2000 valid; target 1999 |
| brent H6: saved seed mapping | PASS | Unique replication ids and deterministic seed components |
| brent H6: first-draw replay | PASS | Independent seeded simulation and four refits: max LL discrepancy 4.55384e-09 |
| brent H7: parametric bootstrap arithmetic | PASS | 2052 valid of 2052 attempts; 1370 exceedances |
| brent H7: bootstrap target | PASS | 2052 valid; target 1999 |
| brent H7: saved seed mapping | PASS | Unique replication ids and deterministic seed components |
| brent H7: first-draw replay | PASS | Independent seeded simulation and four refits: max LL discrepancy 2.97496e-09 |
| brent OVX_beyond_GPR: parametric bootstrap | UNRESOLVED | No completed replication file |
| wti H6: parametric bootstrap arithmetic | PASS | 2060 valid of 2060 attempts; 0 exceedances |
| wti H6: bootstrap target | PASS | 2060 valid; target 1999 |
| wti H6: saved seed mapping | PASS | Unique replication ids and deterministic seed components |
| wti H6: first-draw replay | PASS | Independent seeded simulation and four refits: max LL discrepancy 3.41061e-09 |
| wti H7: parametric bootstrap arithmetic | PASS | 2020 valid of 2020 attempts; 1715 exceedances |
| wti H7: bootstrap target | PASS | 2020 valid; target 1999 |
| wti H7: saved seed mapping | PASS | Unique replication ids and deterministic seed components |
| wti H7: first-draw replay | PASS | Independent seeded simulation and four refits: max LL discrepancy 4.17731e-09 |
| wti OVX_beyond_GPR: parametric bootstrap | UNRESOLVED | No completed replication file |

GPR point-in-time publication remains UNRESOLVED; no real-time inference is claimed. Saved-seed mapping checks are not a fresh stochastic refit of every bootstrap draw.
