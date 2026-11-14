# Stage 11A timing and coverage

FRED OVXCLS and repository VIXCLS are daily close index observations. Their exact historical publication timestamps and oil-price intraday timestamps are not established. For return date t, the primary design selects the latest nonmissing market quote dated no later than t−2 calendar days, capped at seven calendar days of age. This is an explicit prior-quote selection, not interpolation or an unnoticed forward fill. The assumed next-calendar-day 00:00 UTC availability is conservative bookkeeping, not a verified FRED vintage. Forecast cutoff is 00:00 UTC on t.

Daily recent GPR is the repository's revised historical workbook. The primary value is dated t−7 calendar days. No complete point-in-time vintage or exact publication timestamp was established; the seven-day delay is a proxy and cannot prove real-time availability. Thus every GPR-containing forecast is historical pseudo-out-of-sample.

The target is a return between immediately consecutive observed positive oil prices, with its calendar and weekday interval recorded. A long gap remains one Markov/GARCH observation step. Same-day market index presence is never required for inclusion. All four Markov models share the same complete VIX/OVX/GPR dates within an oil experiment. The test period ends at 2026-10-26 to preserve the original dataset horizon.
