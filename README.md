# Crude oil volatility regimes and transition probabilities

This repository contains the KTU master's thesis notebooks, source data, analysis code, numerical results, simulation checkpoints, and verification outputs. The empirical chapters and evidence matrix are in `thesis/`.

## Repository layout

- `notebooks/`: Stages 01–07, including executed analyses.
- `code/`: Independent audits and later-stage reproducible calculations.
- `data/raw/`, `data/processed/`, `data/stage*/`: Original sources, prepared samples, and archived inputs.
- `results/tables/`, `results/figures/`, `results/stage*/`, `results/14_simulation/`, `results/14c_heavy_tail/`: Model outputs, forecast paths, simulation draws, and checks.
- `reports/`: Working review and audit material that is not duplicated in a bundle.

The repository tracks the large GDELT archive snapshots and the original `masterfilelist.txt` through Git LFS. After cloning, run `git lfs pull` before reproducing the GDELT analyses. The included raw snapshots and saved checkpoints are the evidence for the reported calculations. Review ZIPs and generated copies of their contents are excluded from Git because their underlying files are present here.

Stage-specific commands and assumptions are recorded in the stage README files, scripts, notebooks, and run metadata. In particular, `code/stage14c/verify.py` checks the heavy-tail Markov calculations, while `code/stage14/verify400.py` checks the Stage 14B coverage study. These checks do not replace the historical publication-vintage limitation of the revised GPR series.

## Data attribution

The archived GDELT Event and Mentions data and `masterfilelist.txt` come from [The GDELT Project](https://www.gdeltproject.org/). GDELT permits redistribution with a citation and link to its website. Other sources and transformations are identified in the data preparation notebook and stage-specific metadata.
