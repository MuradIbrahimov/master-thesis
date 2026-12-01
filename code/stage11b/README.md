# Stage 11B

## Inputs

- Python 3.12; NumPy, pandas, SciPy.
- Existing `data/processed/01_brent_max.csv`, `data/processed/01_wti_price_return_audit.csv`, `data/raw/VIXCLS.csv`, and `results/stage11a_ovx/11a_ovx_fred_download.csv`.
- Public GDELT 2.0 Event and Mentions ZIP files at `https://data.gdeltproject.org/gdeltv2/`; CAMEO lookup at `data/stage11b/CAMEO.eventcodes.txt`.
- Free disk space for the selected four-window-per-day archive extract.

Fetch the pinned GDELT artifacts with `git lfs pull` and provision the authorized VIX and OVX snapshots before rebuilding the panels. [Data availability](../../DATA_AVAILABILITY.md)

## Commands

Run from the repository root:

```powershell
python code/stage11b/download_gdelt.py pilot --workers 8
python code/stage11b/download_gdelt.py full --workers 24
python code/stage11b/build_features.py
python code/stage11b/build_targets.py
python code/stage11b/train_forecast.py
python code/stage11b/evaluate.py
python code/stage11b/robustness.py
python code/stage11b/verify.py
```

## Outputs

- `data/stage11b/pilot/`, `data/stage11b/pilot_raw/`, `data/stage11b/sampled_archive/`
- `data/stage11b/daily_news_features.csv`, `data/stage11b/*_stress_targets.csv`, `data/stage11b/*_model_panel.csv`, `data/stage11b/classification_rules.json`, `data/stage11b/CAMEO.eventcodes.txt`
- `results/11b/data_coverage.csv`, `results/11b/news_feature_summary.csv`, `results/11b/timestamp_audit.csv`, `results/11b/classification_validation.csv`
- `results/11b/model_predictions.csv`, `results/11b/model_performance.csv`, `results/11b/paired_comparisons.csv`, `results/11b/robustness_results.csv`, `results/11b/placebo_results.csv`, `results/11b/verification_results.csv`, `results/11b/run_metadata.json`
- `results/11b/model_fit_log.csv`, `results/11b/hyperparameter_selection.csv`, `results/11b/decision_thresholds.csv`, `results/11b/individual_losses.csv`, `results/11b/robustness_predictions.csv`
