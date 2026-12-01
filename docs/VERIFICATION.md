# Numerical verification

The baseline and the cleanup were replayed in separate work directories. The artifact manifest checks numerical results, 5,285 checkpoint files and nine historical snapshots. Seven checksum-matched controlled inputs were supplied locally. For all eight notebooks, the check compares executable cells, order, execution counts and stored outputs against the original Git blobs. [Artifact manifest](baseline-artifacts.csv) · [Archives](archives.csv) · [Data availability](../DATA_AVAILABILITY.md)

## Archived verification suites

| Suite | Cleanup replay | Baseline comparison |
|---|---:|---|
| Original independent econometric verification | 221 passed | Same 221 claims. |
| Stage 14 pilot | 246 passed, 10 unresolved | Same counts. |
| Stage 14B outer study | 91 passed, 1 unresolved | Same counts and all 1,850 additional fitted covariance checks passed. Historical pilot covariance matrices were unavailable. |
| Stage 14B checkpoint inspection | 1,421 saved extension draws passed | B has 30 complete tests including the original pilot. C has one original complete pilot test. |
| Stage 14C | 278 passed | Same checks. |
| Stage 15 | 81 passed | Same 81 numerical checks. |
| Stage 16 | 385 passed, 2 unresolved | Same counts. Historical GPR vintages and exact replication of Wang et al. remain unresolved. |
| Stage 16 figures | 314 passed | Same checks. |
| Stage 11A OVX | 62 passed, 6 unresolved | A fresh Windows baseline checkout initially failed the historical source hash due to checkout line endings. The cleanup replay uses the original Git code bytes. |
| Stage 11B GDELT | 13 passed, 3 unresolved | Independent numerical checks passed. The cleanup replay uses a separate Git index for the original worktree-change check. |
| Stage 11B1 corrected GDELT | 15 passed, 3 unresolved | Same counts. |
| Stage 12 connectedness | 305 passed | Same checks. |
| Stage 13 OPEC | 45 passed | The baseline checkout initially failed the publisher README hash due to line endings. The cleanup replay supplies the checksum-matched source bytes. |

The full Stage 14B verifier expects summary files for an unexecuted C extension. Checkpoint inspection and Stage 14C verification cover the saved extension evidence.

## Headline quantities

| Quantity | Verified at archived precision |
|---|---:|
| Brent Gaussian GPR entry effect | +3.56599260381 pp |
| Brent Student-t GPR entry effect | −0.711486221223 pp |
| Gaussian expanded original-model add-one p | 0.0229885057471 |
| Student-t original-model add-one p | 0.470 |
| Gaussian paired Monte Carlo RMSE and coverage | 2.58744527721 pp, 82% |
| Student-t paired Monte Carlo RMSE and coverage | 1.68871672234 pp, 94% |
| Best Brent validation QLIKE (MG0-T) | 2.439465671094 |
| Best WTI validation QLIKE (MG4-T) | 2.468564163472 |
| Brent MG0-T minus B1-t validation MAE | −0.1900733889924 |
| Valid Stage 16 empirical fits | 36 |

The headline checker reads the archived CSVs and checks rounding at the stated precision. Archived comparisons validate the checksums for the other original numerical tables and figures as well. [Headline checker](../tools/check_headlines.py) · [Final report](../results/stage16/REPORT.md)

## Fresh runs and outstanding checks

The fresh Windows virtual environment passed `pip check`, the smoke fixtures and the archived replay. The comparison command regenerated 18 Stage 16 CSVs from the original fitted cells. They matched the archive after normalizing checkout line endings. The figure command regenerated six full-size raster plots and six manuscript exports with pixel-identical RGB content, plus six identical SVGs. [Commands](../REPRODUCIBILITY.md)

The checkpoint-free `estimate` command completed in a separate Python 3.12.14 environment using NumPy 2.3.5, R 4.6.2 and CRAN MSGARCH 2.51. All 36 MS-GARCH fits were valid. Their reported likelihoods and all 200 forecast-diagnostic rows' QLIKE, MAE and log scores matched at archived precision. The four Stage 14C empirical GPR contrasts also matched. All six external R checks passed with maximum differences of `2.84e-14` in log likelihood and `3.11e-15` in state probabilities. The smoke fixtures also passed in a separate NumPy 2.5.4 configuration.

The Stage 14C Monte Carlo regenerated all 100 fixed-df and estimated-df Student-t checkpoint pairs against the archived Gaussian comparisons. Its replicate ledger and aggregate RMSE and coverage tables matched the archived text. The 198-attempt conditional empirical bootstrap rerun reproduced its summary, including Brent's 46 exceedances and p = 0.470. Smaller checkpoint-free runs reproduced the first 40 Stage 10 LR draws, exercised Stage 14's outer and nested paths, and matched the 16-draw Stage 16 pilot apart from timing fields.

The Stage 12 and 13 regeneration commands finished with 305 and 45 passing checks. The archived Stage 11B1 and Stage 12 review-bundle verifiers also passed separately from the protected checkout. Re-executing the seven original notebooks regenerated 19 earlier figure PNGs. After the Stage 05 seed fix, both affected notebooks finished again. Their fresh forecast tables differed from the archived QLIKE values by up to `2.76e-5` for Stage 05 Brent and `7.14e-6` for Stage 06 WTI. The QLIKE winners by period matched, and the archived tables and thesis numbers remain unchanged. [Random-start reproducibility issue](STATSMODELS_RANDOM_STARTS.md)

The complete fresh Monte Carlo and bootstrap runs for Stages 09, 10, 14 and 16 and fresh OVX and GDELT regeneration remain pending. GitHub Actions was checked locally. Public deposit requires licensing and manuscript review. [Research provenance](RESEARCH_PROVENANCE.md) · [Licensing](../LICENSING.md)
