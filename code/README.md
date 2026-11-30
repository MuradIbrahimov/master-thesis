# Analysis code

| Role | Entry points |
|---|---|
| Data preparation | [Original preparation notebook](../notebooks/01_data_preparation.ipynb), [Brent forecast input audit](stage05_forecast.py), [Stage 15 source replay](stage15/audit_forecasts.py) |
| Econometric models | [Student-t Markov kernel](stage14c/student_t_markov.py), [MS-GARCH kernel](stage16/model.py), [external R benchmark](stage16/msgarch_reference.R) |
| Estimation and forecasting | [Baseline correction](stage03_corrections.py), [Brent and WTI forecasts](stage05_forecast.py), [WTI robustness](stage06_robustness.py), [Student-t fits](stage14c/oil_models.py), [MS-GARCH optimizer](stage16/estimate.py) and [forecast comparison](stage16/compare.py) |
| Monte Carlo and bootstrap | [Stage 10 expansions](stage10_statistical_strengthening.py), [Stage 14 outer simulation](stage14/simulate.py), [Stage 14B extension](stage14/extend400.py), [Stage 14C comparison](stage14c/simulation_validation.py), [Stage 14C null bootstrap](stage14c/t_null_bootstrap.py), [Stage 16 bootstrap](stage16/bootstrap.py) |
| Independent verification | [Original econometric verification](independent_econometric_verification.py), [Stage 14B](stage14/verify400.py), [Stage 14C](stage14c/verify.py), [Stage 15](stage15/verify.py), [Stage 16 gate](stage16/validate.py) and [Stage 16 replay](stage16/verify.py) |
| Figures | [Stage 16 figures and checks](stage16/plot_figures.py), [earlier notebooks](../notebooks/), [final figures](../results/figures/) |
| Supplementary analyses | [OVX, GDELT, connectedness and OPEC](../docs/SUPPLEMENTARY.md) |

Use the [reproduction guide](../REPRODUCIBILITY.md) for execution order, required data, multiprocessing and archive restoration. Stage paths provide stable links for the manuscript and archived verification records.
