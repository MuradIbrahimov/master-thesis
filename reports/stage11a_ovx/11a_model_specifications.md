# Stage 11A model and evaluation specifications

Stage 11A is a new exploratory extension. Its H6–H8 labels were supplied for this extension and are not presented as hypotheses documented before Stages 01–10. Original M4 and M5 estimates remain archived; `M4_new` and `M5_new` are new estimates on the OVX-matched sample.

For oil return \(r_t=100\log(P_t/P_{t^-})\), where \(t^-\) is the immediately preceding **observed** price date and both prices are positive, the two-state observation equation is

\[
 r_t\mid S_t=s\sim N(\mu_s,\sigma_s^2),\qquad s\in\{0,1\}.
\]

The states are reordered after estimation so state 0 has lower variance. For origin state \(i\), the destination-low probability is

\[
 \Pr(S_t=0\mid S_{t-1}=i,X_t)=\operatorname{logit}^{-1}
 (a_i+b_{V,i}V_t+b_{O,i}O_t+b_{G,i}G_t).
\]

Only included covariates appear in each specification: `M4_new` uses VIX; `M5_new` VIX and GPR; `M6_new` VIX and OVX; `M7_new` all three. Every predictor is standardized with its corresponding fitting-window mean and population standard deviation. The `statsmodels` transition tensor is destination × origin × time; Stage 11A transposes it to origin rows before state propagation or economic interpretation. Raw coefficient signs refer to destination-low probability. Probability contrasts use model-implied p90 versus p10 scenarios, holding other predictors at training medians.

The primary matched sample requires all three predictors even for models that use fewer, ensuring identical dates in `M4_new`–`M7_new` within each oil. Training uses the first available matched OVX return through 2015-12-31. Validation is 2016–2019. Later evaluation is 2020-01-01–2026-10-26. Validation parameters and scales use training only. Later-evaluation parameters and scales use matched training plus validation through 2019-12-31; no 2020+ return enters estimation or scaling. Because the 2020+ period was examined in Stages 05–10, the Stage 11A later evaluation is exploratory reuse, not a fresh independent test.

Market quotes are FRED/CBOE **daily closes**, and their exact historical dissemination timestamps relative to oil quotes were not verified. The primary construction uses the latest quote dated at least two calendar days before the target and at most seven calendar days old. Its next-calendar-day midnight UTC availability field is an explicit assumption. The primary GPR predictor is the revised daily-recent index dated seven calendar days before the return. Historical GPR release vintages are unavailable, so this lag does not establish a real-time information set. Long oil-price gaps remain one observed-return model step and are recorded in the ledger.

For forecasts, \(q_t=\pi_{t-1\mid t-1}P_t\) is computed from the previous **filtered** distribution. The Gaussian mixture mean is \(q_t\mu\), its second moment is \(q_t(\sigma^2+\mu^2)\), and variance is second moment minus squared mean. The model saves its predictive density and QLIKE \(\log(m_{2,t})+r_t^2/m_{2,t}\). The observed return enters only the subsequent Bayes update. GARCH benchmarks use the previous residual and variance; Student-t log score uses its unit-variance standardized density.

H6 is the nested `M6_new` versus `M4_new` conditional transition comparison. H7, the primary extension association test, is `M7_new` versus `M6_new`. H8 is the paired chronological `M7_new` minus `M6_new` forecast-loss comparison. `M7_new` versus `M5_new` measures OVX beyond VIX and GPR. The model-conditional LR bootstrap simulates under the restricted model on fixed historical covariate paths and refits both models, with all attempts retained. The primary paired loss uses ten-observation circular blocks with 3,000 draws, with lengths five and twenty as sensitivity checks. P-values and intervals are unadjusted for the set of comparisons. Bootstrap intervals are not causal or real-time evidence.

Bounded transition-contrast intervals are percentiles from 10,000 draws of the saved fit's asymptotic parameter covariance, transformed through the logistic probability function. They are conditional approximations, particularly fragile near a probability boundary. Delta-method intervals are also saved without truncation to document their limitations.

Predeclared validation robustness cases are: `log1p_ovx`, a 2010-start fitting window on the same validation dates, and combined conservative lags (market quote at least five calendar days old, maximum age ten; GPR t−14). The additional exact-date `primary_on_conservative_dates` control isolates the single changed training date in the lag case. The shorter window changes historical conditions as well as coverage. No sensitivity is substituted for the primary analysis after viewing later-period results.
