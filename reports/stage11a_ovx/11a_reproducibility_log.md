# Stage 11A reproducibility and audit log

## Boundary

Baseline Git commit: `b2addcd63fa353052ceaac71f93e6fd983ffbbdf`. The new work is confined to `code/stage11a_ovx/`, `results/stage11a_ovx/` and `reports/stage11a_ovx/`. No old file or thesis Google Doc is intentionally written. The original-file SHA-256 ledger is `results/stage11a_ovx/11a_original_input_hashes.csv`; the independent verifier compares it against the current files. No commit or GitHub push is part of this stage.

The Stage 10 expanded M4-null result was located at `results/10_statistical_strengthening/10_lr_bootstrap_summary.csv` and checked against its 2,000-replication ledger: 45 exceedances, add-one p = 46/2001 = 0.02299. This is a source-file check, not a new Stage 10 stochastic reproduction. Stage 11A does not replace that historical result.

## Sources and pinning

- OVX: `https://fred.stlouisfed.org/graph/fredgraph.csv?id=OVXCLS`; pinned bytes at `results/stage11a_ovx/11a_ovx_fred_download.csv`, SHA-256 and retrieval time in `11a_ovx_source_metadata.json`. The original series begins 2007-05-10. The pinned file extends beyond the original oil-data horizon; Stage 11A caps all targets at 2026-10-26.
- VIX, Brent, WTI and daily-recent GPR: existing repository raw and processed sources. Their hashes were recorded before Stage 11A calculations. Their original acquisition dates could not be established from the repository.
- FRED series descriptions call OVX and VIX daily close index values. Exact historical intraday quote and FRED publication timestamps were not independently reconstructed. The source-date/assumed-availability ledger makes the chosen conservative lag explicit. GPR is a revised historical series; no complete point-in-time publication vintage is claimed.

## Execution order

In a Python environment containing NumPy, pandas, SciPy, statsmodels, arch and xlrd, run from the repository root:

```text
python code/stage11a_ovx/analysis.py prepare
python code/stage11a_ovx/analysis.py main
python code/stage11a_ovx/analysis.py robustness
python code/stage11a_ovx/analysis.py postprocess
python code/stage11a_ovx/diagnostics.py
python code/stage11a_ovx/bootstrap.py brent H6 --target 1999 --workers 10 --batch 50
python code/stage11a_ovx/bootstrap.py brent H7 --target 1999 --workers 12 --batch 60
python code/stage11a_ovx/bootstrap.py wti H7 --target 1999 --workers 8 --batch 40
python code/stage11a_ovx/bootstrap.py wti H7 --target 1999 --workers 18 --batch 90
python code/stage11a_ovx/bootstrap.py wti H6 --target 1999 --workers 12 --batch 60
python code/stage11a_ovx/bootstrap_diagnostics.py
python code/stage11a_ovx/verify.py
python code/stage11a_ovx/build_report.py
```

The WTI H7 run was checkpointed after 840 valid simulations and resumed with 18 workers when the Brent H6 run released capacity. The in-flight batch at interruption was discarded before it was saved, then regenerated from the same replication IDs; the final ledger has unique contiguous IDs. The bootstrap program resumes from its saved replication and attempt ledgers. Its deterministic seed is `SeedSequence([1112027, oil_id, pair_id, replication_id])`. Primary Markov starts use 41, 67 and 103, with `em_iter=6`, `search_reps=4`, `search_iter=6`, and `maxiter=300`. Each bootstrap refit uses two starts, `em_iter=0`, `search_reps=0`, `maxiter=180`; all successes, failures, warnings and elapsed times are logged. The saved bootstrap target is at least 1,999 valid simulations for each listed primary run. Other model comparisons have a nominal chi-square reference only unless a separate conditional bootstrap is performed and labelled as such.

The paired circular block calculation uses 3,000 resamples per comparison and block lengths 5, 10 and 20, with 10 primary. Seed components are `SeedSequence([1112026, oil_id, period_id, block_length])`. Basic intervals and centered equal-tail p-values are produced from the same resamples. Bounded scenario intervals use 10,000 asymptotic covariance draws with `SeedSequence([1112030, oil_id, model_id])`. Those are conditional approximations, especially near probability boundaries.

## Numerical limitations

The original estimation attempt ledgers record each seed, convergence status, likelihood, captured warning, runtime and likelihood spread. The statsmodels optimizer return used in this environment did not expose an iteration count through the queried `mle_retvals['iterations']` field; entries are blank and must not be read as zero iterations. GARCH benchmark persistence and near-boundary transition probabilities are disclosed in the model-fit and covariance diagnostic tables. The matched training start in 2007 also changes the historical economic mix relative to the 2000-start thesis models.

The independent verifier reconstructs the saved Markov and GARCH forecast paths, transition scenarios, QLIKE, log scores, paired differences and block intervals using separate code. It checks raw source values, date alignment, all original hashes and bootstrap arithmetic. Historical GPR publication and exact market intraday timestamp proofs are explicitly `UNRESOLVED`; any numerical `FAIL` makes the extension `NOT READY`.
