# Crude Oil Volatility Regimes and Time-Varying Transition Probabilities

Murad Ibrahimov, master's thesis, Kaunas University of Technology

This study tests whether geopolitical risk (GPR) and financial-market uncertainty (VIX) help explain transitions between crude-oil volatility regimes and improve one-step forecasts for Brent and WTI.

The analysis compares Gaussian and Student-t GARCH(1,1), Markov-switching means and variances, and two-state MS-GARCH with parallel state-specific GARCH recursions. The transition models use constant probabilities, lagged VIX or lagged VIX with GPR. The original Markov analysis also tests GPR alone.

Daily percentage log returns span 4 January 2000 to 26 October 2026. Training ends in 2015, validation covers 2016–2019, and evaluation for 2020–2026 is exploratory. The primary panels contain 6,410 Brent and 6,336 WTI returns. Oil prices come from EIA via FRED, VIX from CBOE via FRED, and daily GPR from Caldara and Iacoviello. [Samples](data/processed/01_sample_summary.csv) · [Data sources and access](DATA_AVAILABILITY.md)

## Results

- Moving GPR from its training 10th to 90th percentile changes the original Brent high-volatility entry probability by +3.566 percentage points under Gaussian innovations and −0.711 points under Student-t innovations. The conditional bootstrap p-values are 0.0230 and 0.470. Directional inference depends on the innovation distribution. [Transition contrasts](results/14c_heavy_tail/gpr_transition_contrasts.csv) · [Gaussian bootstrap](results/10_statistical_strengthening/10_lr_bootstrap_comparison.csv) · [Student-t bootstrap](results/14c_heavy_tail/student_t_null_bootstrap_summary.csv)
- On 100 paired heavy-tailed simulation paths, Gaussian and estimated Student-t models have RMSEs of 2.587 and 1.689 percentage points and interval coverage of 82% and 94%. [Simulation results](results/14c_heavy_tail/simulation_estimator_comparison.csv)
- Student-t MS-GARCH has the lowest validation QLIKE in each market, 2.4395 for Brent and 2.4686 for WTI. Paired QLIKE intervals against ordinary Student-t GARCH span zero. Adding GPR to VIX gives no reliable validation gain. [Forecast results](results/stage16/REPORT.md) · [Publication figures](results/figures/stage16/CAPTIONS.md)

Historical GPR publication vintages remain unverified. Weak identification, parameter boundaries and sample-sensitive regimes constrain interpretation. The later evaluation reuses explored dates. The exact Wang et al. specification and results could not be independently replicated. [Evidence matrix](thesis/08_research_evidence_matrix.md)

The expanded stages cover economic fundamentals, cross-market spillovers, XLE and petroleum products, matched learning benchmarks, and economic announcements and geopolitical news. Stage 24 consolidates the comparable scores and records fresh and archived reproduction evidence. [Final computational audit](results/stage24/REPORT.md) · [Evidence register](results/stage24/evidence_register.csv)

Stage 25 integrates the expanded evidence into the thesis supervisor review copy. The review record documents manuscript changes, source checks, layout verification and remaining sign-off items. [Thesis manuscript](thesis/25_thesis_supervisor_review.docx) · [Review record](thesis/25_manuscript_review.md)

## Reproduction

Use Python 3.12. Archived verification requires Git LFS and an authorized VIX snapshot. Fresh estimation also uses R with MSGARCH. [Setup and full commands](REPRODUCIBILITY.md) · [Verification record](docs/VERIFICATION.md)

```text
python -m pip install -r requirements.txt
python tools/reproduce.py smoke
python tools/reproduce.py verify --inputs ../authorized-snapshots
python tools/reproduce.py figures --workspace ../thesis-figures
```

The [notebooks](notebooks/) cover the original analysis. [Code](code/) and [results](results/) contain the extensions and numerical evidence. Follow the [supplementary research index](docs/SUPPLEMENTARY.md) for OVX, GDELT, connectedness and OPEC analyses.

## Citation and permissions

Cite Ibrahimov, Murad, *Crude Oil Volatility Regimes and Time-Varying Transition Probabilities: The Predictive Roles of Geopolitical Risk and Financial-Market Uncertainty*, Kaunas University of Technology. Record the repository commit used and check the applicable redistribution terms. [Citation metadata](CITATION.cff) · [Licensing](LICENSING.md) · [Research provenance](docs/RESEARCH_PROVENANCE.md)
