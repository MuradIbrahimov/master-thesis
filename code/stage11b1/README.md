# Stage 11B.1 reproducibility

Inputs: archived Stage 11B data and forecasts, Brent/WTI processed returns, VIX, Stage 11A OVX, Python 3.12 with NumPy, pandas and SciPy, and public GDELT 2.0 Event/Mentions ZIP files. The saved manifest is `data/stage11b1/masterfilelist.txt`, tracked with Git LFS; its source is `https://data.gdeltproject.org/gdeltv2/masterfilelist.txt`. Use `git lfs pull` after cloning to restore the exact saved manifest. GDELT data are from [The GDELT Project](https://www.gdeltproject.org/).

Provision the authorized VIX and OVX snapshots before rebuilding the panels. [Data availability](../../DATA_AVAILABILITY.md)

Run from the repository root.

```powershell
python code/stage11b1/manifest_audit.py
python code/stage11b1/acquire_months.py --workers 28
python code/stage11b1/retry_listed_missing.py
python code/stage11b1/compare_measurement.py
python code/stage11b1/mention_duplication.py
python code/stage11b1/acquire_complement.py --workers 20
python code/stage11b1/historical_coverage.py
python code/stage11b1/build_corrected_features.py
python code/stage11b1/train.py
python code/stage11b1/evaluate.py
python code/stage11b1/secondary.py
python code/stage11b1/conditional.py
python code/stage11b1/compare_baseline.py
python code/stage11b1/verify.py
```

All new data and outputs are in `data/stage11b1/` and `results/11b1/`. Year and month download checkpoints are reused on reruns. Eight fixed 15-minute windows per day are sampled for the historical model series; it is not a complete daily GDELT count.

Principal outputs: `data/stage11b1/corrected_news_features.csv`, `results/11b1/source_coverage_ledger.csv`, `results/11b1/historical_source_coverage.csv`, `results/11b1/full_vs_sampled_measurement.csv`, `results/11b1/classification_annotation.csv`, `results/11b1/timestamp_audit.csv`, `results/11b1/model_predictions.csv`, `results/11b1/model_performance.csv`, `results/11b1/paired_comparisons.csv`, `results/11b1/conditional_sensitivity.csv`, and `results/11b1/verification_results.csv`.
