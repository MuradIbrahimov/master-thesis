# Stage 25 notation and methods reference

Use observation indices on each market's native quote calendar. An index step can span more than one calendar day, and timing assumptions are recorded separately.

| Symbol | Meaning |
|---|---|
| Pₜ, rₜ | Native positive price and percentage log return rₜ = 100 log(Pₜ/Pₜ₋₁). Both endpoints must be positive. Portfolio tracking uses simple returns. |
| Sₜ | Unobserved volatility state. Fixed-variance models order labels by variance. Haas models order them by the single-equation reference variance. |
| Qₜ(i,j) | Probability of state j given previous state i and origin information. Rows are origins and columns destinations. |
| xₜ | Origin-available predictors. Include an intercept in model design and fit scaling on the permitted estimation window. |
| qⱼₜ, fⱼₜ, sⱼₜ | Predicted probability given observations through t−1, filtered probability given observations through t, and smoothed probability given the full path through T. Forecasts use prediction and sequential filtering. |
| μⱼ, hⱼₜ | State-specific conditional mean and variance in return percentage points and squared return percentage points. State standard deviation is the square root of hⱼₜ. |
| mₜ, vₜ, Mₜ | Mixture mean, variance and second moment. The mean is the q-weighted state mean. The second moment is the q-weighted sum of state variances and squared means. Subtract the squared mixture mean from Mₜ for vₜ. |
| ωⱼ, αⱼ, βⱼ | Parallel Haas GARCH intercept, lagged squared state-centered return coefficient and lagged state variance coefficient. The reference variance is ωⱼ/(1−αⱼ−βⱼ) when the denominator is positive. |
| ν | Student-t degrees of freedom. Multiply a standard Student-t draw by the square root of (ν−2)/ν to obtain unit variance. The fixed-ν synthetic comparison uses the true df of five for B and eight for B8 in the expanded comparison. |
| H, Yₜₕ, Ŷₜₕ | Horizon, outcome and origin forecast. Yₜₕ averages the next H squared returns, with a native-calendar split embargo. |
| L(y,ŷ) | QLIKE equals log(ŷ) + y/ŷ, with positive ŷ. Preserve absolute paired loss differences. Density models additionally report negative log predictive density. |

The Hamilton update multiplies the preceding filtered row vector by Qₜ. The likelihood contribution is the sum of the predicted weights times their state densities. Normalize those products to obtain the filtered probabilities. The original statsmodels storage uses destination-by-origin orientation and logits for transitions to its baseline state. Stage 16 and later models parameterize each origin's probability of entering or staying in the high state. Convert both to probability matrices and align the state labels before comparing signs. [Original time-varying transition notebook](../../notebooks/04_time_varying_transitions.ipynb) · [Haas kernel](../../code/stage16/model.py)

Stage 22 propagates the joint expectations of each GARCH variance path times the indicator for each market state. The conditional squared innovation for variance path j, given state k, is the state-k variance plus (μₖ−μⱼ)². Sum the diagonal of the joint expectations, add state-weighted squared means, and average the moments across the horizon. VIX and OVX stay fixed at origin values inside the horizon. Subsequent realized returns update later origins only. [Implementation](../../code/stage22/benchmarks.py) · [Independent checks](verification.csv)

FEVD entries use a receiving market row and a shock-origin column. The normalized shares sum to one per row. Multiply by 100/N before summing off-diagonal entries for total connectedness. Off-diagonal row and column sums give received and transmitted spillovers. Net equals transmitted minus received. Leave-target-out connectedness re-estimates the VAR with the target excluded from the variables on the original common-interval calendar. [Stage 20 methods](../stage20/REPORT.md)

Stage 22 uses inverse hyperbolic sine features and fit-only scaling. Ridge uses an exponential link and a penalty on slopes. XGBoost's main objective operates on the log second moment in units of average training volatility. Recurrent models output positive second moments via softplus. The evaluation uses matched native targets and reports QLIKE, absolute and squared errors, with explicit denominator checks for MAPE. [Model implementations](../../code/stage22/learn.py) · [Metrics and bootstrap](../../code/stage22/score22.py)

## Methodology references for the manuscript

- Hamilton (1989) for Markov-switching likelihood and filtering and Filardo (1994) for covariate-dependent transition probabilities. [Hamilton](https://doi.org/10.2307/1912559) · [Filardo](https://doi.org/10.1080/07350015.1994.10524545)
- Engle (1982), Bollerslev (1986), and Engle and Bollerslev (1986) for conditional variance dynamics and Student-t conditional densities. [ARCH](https://doi.org/10.2307/1912773) · [GARCH](https://doi.org/10.1016/0304-4076%2886%2990063-1) · [Conditional tails and persistence](https://doi.org/10.1080/07474938608800095)
- Haas, Mittnik and Paolella (2004) for parallel GARCH paths and Ardia et al. (2019) for the external software reference. [Haas et al.](https://doi.org/10.1093/jjfinec/nbh020) · [MSGARCH](https://doi.org/10.18637/jss.v091.i04)
- Patton (2011) for volatility loss with an imperfect proxy. Künsch (1989) for block resampling of dependent series. Stage-specific documentation supplies the paired, parametric and HAC protocols. [Patton](https://www.sciencedirect.com/science/article/pii/S030440761000076X) · [Künsch](https://doi.org/10.1214/aos/1176347265) · [Stage 23 design](../stage23/design.json)
- Pesaran and Shin (1998) for generalized impulse responses and Diebold and Yılmaz (2012) for directional connectedness. [Generalized responses](https://doi.org/10.1016/S0165-1765%2897%2900214-0) · [Directional spillovers](https://doi.org/10.1016/j.ijforecast.2011.02.006)
- Caldara and Iacoviello (2022) for GPR. Source-specific metadata identify alternative GPR and eight-window news series. [GPR](https://doi.org/10.1257/aer.20191823) · [Data inventory](../stage17/data_inventory.csv)
- Corsi (2009) for HAR-style multi-frequency volatility history, Chen and Guestrin (2016) for tree boosting, Elman (1990) for recurrent networks and Hochreiter and Schmidhuber (1997) for LSTM. [HAR](https://doi.org/10.1093/jjfinec/nbp001) · [XGBoost](https://doi.org/10.1145/2939672.2939785) · [RNN](https://doi.org/10.1207/s15516709cog1402_1) · [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735)
- MacKinlay (1997) for event-window design. Stage 13 provides the publisher source and definitions of the OPEC instruments. [Event studies](https://www.bu.edu/econ/files/2011/01/MacKinlay-1996-Event-Studies-in-Economics-and-Finance.pdf) · [Stage 13 instrument sources](../13_opec_shocks/source_inventory.csv)
