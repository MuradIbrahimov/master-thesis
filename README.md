# Crude Oil Volatility Regimes and Time-Varying Transition Probabilities

**The Predictive Roles of Geopolitical Risk and Financial-Market Uncertainty**

Murad Ibrahimov · Master's thesis · Kaunas University of Technology

The study examines whether geopolitical risk (GPR) and financial-market uncertainty (VIX) help explain transitions between crude-oil volatility regimes and improve one-step forecasts for Brent and WTI.

## Findings

- Moving GPR from its training 10th to 90th percentile changes the original Brent Markov entry probability by **+3.566 percentage points** under Gaussian innovations and **−0.711 points** under Student-t innovations. The expanded Gaussian and Student-t conditional bootstrap p-values are **0.0230** and **0.470**. The sensitivity to the innovation distribution limits directional inference. [Transition contrasts](results/14c_heavy_tail/gpr_transition_contrasts.csv) · [Gaussian bootstrap](results/10_statistical_strengthening/10_lr_bootstrap_comparison.csv) · [Student-t bootstrap](results/14c_heavy_tail/student_t_null_bootstrap_summary.csv)
- On 100 paired heavy-tailed simulation paths, the Gaussian and estimated Student-t models have RMSEs of **2.587** and **1.689** percentage points and interval coverage of **82%** and **94%**. [Simulation results](results/14c_heavy_tail/simulation_estimator_comparison.csv)
- Student-t MS-GARCH yields the lowest validation QLIKE in each market, **2.4395** for Brent and **2.4686** for WTI. Brent's best MS-GARCH model lowers MAE by **0.1901** against Student-t GARCH. Paired QLIKE intervals against Student-t GARCH span zero. Adding GPR to VIX gives no reliable validation forecast gain. [Stage 16 results](results/stage16/REPORT.md) · [Forecast scores](results/stage16/forecast_and_residual_diagnostics.csv) · [Paired loss differences](results/stage16/validation_paired_losses.csv)

## Models and samples

The comparisons include Gaussian and Student-t GARCH(1,1), Markov-switching means and variances, and two-state MS-GARCH with parallel state-specific GARCH recursions. Transition logits use constant probabilities, lagged VIX or lagged VIX with GPR. The original Markov analysis also evaluates GPR alone.

The primary daily percentage log-return samples start on 4 January 2000 and end on 26 October 2026. Training runs through 2015, validation covers 2016–2019, and the 2020–2026 evaluation is exploratory. The primary panel contains 6,410 Brent and 6,336 WTI returns. Oil prices come from EIA via FRED, VIX from CBOE via FRED, and recent daily GPR from Caldara and Iacoviello. Supplementary analyses add Oil GPR, OVX, GDELT, Henry Hub, XLE and oil supply news shocks. [Sample ledger](data/processed/01_sample_summary.csv) · [Data sources and rights](DATA_AVAILABILITY.md) · [Supplementary research](docs/SUPPLEMENTARY.md)

Historical GPR publication vintages remain unverified. Parameter boundaries, weak identification and sample-sensitive regimes constrain interpretation. The later evaluation reuses explored dates. The exact specification and results of Wang et al. could not be independently replicated. [Evidence matrix](thesis/08_research_evidence_matrix.md) · [Stage 16 limitations](results/stage16/REPORT.md)

## Repository

| Path | Contents |
|---|---|
| [notebooks/](notebooks/) and [data/](data/) | Executed preparation and original empirical notebooks, archived source snapshots and analysis panels |
| [code/](code/) | Estimation, forecasting, simulation, bootstrap, independent verification and figure generation |
| [results/](results/) and [archives/](archives/) | Numerical evidence, figures and checksummed checkpoint archives |
| [docs/](docs/) and [tools/](tools/) | Audit, path mapping and cross-platform reproduction commands |

Start with the [Stage 16 tables and results](results/stage16/REPORT.md) and [publication figures](results/figures/stage16/CAPTIONS.md).

## Reproduction

Install the pinned environment in Python 3.12. The research logs record 3.12.14, and the guide also describes the tested Python 3.12.10 replay environment. [Environment and R benchmark](REPRODUCIBILITY.md)

```text
python -m pip install -r requirements.txt
python tools/reproduce.py smoke
python tools/reproduce.py figures --workspace ../thesis-figures
python tools/reproduce.py verify --inputs ../authorized-snapshots
```

Archived verification requires the authorized VIX snapshot and Git LFS data. Full estimation requires R with MSGARCH and separate workspace storage. Full simulation requires multicore computation. The Stage 14 pilot measured approximately 20–27 worker-seconds per inner draw, and the achieved study contains thousands of draws. The guide distinguishes the executed designs and the unexecuted 400 × 199 design. [Commands and measured runtime](REPRODUCIBILITY.md)

## Citation and permissions

Cite Ibrahimov, Murad, *Crude Oil Volatility Regimes and Time-Varying Transition Probabilities: The Predictive Roles of Geopolitical Risk and Financial-Market Uncertainty*, Kaunas University of Technology, and record the commit used. [Citation metadata](CITATION.cff) · [Code and data rights](LICENSING.md) · [Research provenance](docs/RESEARCH_PROVENANCE.md)
