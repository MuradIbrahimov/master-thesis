# Reproducing the thesis

Run commands from the repository root with Python 3.12. Install Git LFS for archival verification and GDELT. Full verification checks original notebook and report blobs in Git. For a shallow clone, fetch the history with `git fetch --unshallow`.

```text
python -m venv .venv
```

Activate the environment before installing dependencies. Windows PowerShell uses `.venv\Scripts\Activate.ps1`. Linux and macOS shells use `source .venv/bin/activate`. If PowerShell activation is restricted, use `.venv\Scripts\python.exe` in place of `python`.

```text
python -m pip install -r requirements.txt
python -m pip check
git lfs pull
```

The Windows replay uses Python 3.12.10. Stage 16 estimation used Python 3.12.14 and the pinned dependencies. For an exact version comparison, use the stage manifest. Stage 14C used NumPy 2.5.4. [Stage 16 environment](results/stage16/run_manifest.json) · [Stage 14C environment](results/14c_heavy_tail/run_metadata.json)

Use conda-forge to install the recorded interpreter on Windows.

```text
conda create --name oil-thesis --channel conda-forge python=3.12.14 pip
conda activate oil-thesis
python -m pip install -r requirements.txt
python -m pip check
```

## R reference environment

The constant-transition benchmark used R 4.6.2 and MSGARCH 2.51. Install and run MSGARCH with the same R build.

```text
Rscript -e "install.packages('MSGARCH', repos='https://cloud.r-project.org'); stopifnot(packageVersion('MSGARCH') == '2.51')"
```

If needed, install 2.51 and its build dependencies from the CRAN archive. For a separate Conda R environment on Windows, add its runtime libraries to `PATH` and pass the full `Rscript.exe` path to the driver. [R releases](https://cran.r-project.org/) · [MSGARCH](https://cran.r-project.org/package=MSGARCH) · [Reference output](results/stage16/msgarch_reference.csv)

## Commands

Set `--inputs` to an authorized directory with the original relative paths. Model estimation and original-data replay require VIX. Supplementary analysis also uses OVX, XLE or OPEC snapshots. [Data availability](DATA_AVAILABILITY.md)

| Mode | Command and scope |
|---|---|
| Smoke | `python tools/reproduce.py smoke` exercises the Stage 16 synthetic TVTP gate and Stage 14C estimator fixture. It runs in a temporary directory. |
| Archive integrity | `python tools/research_artifacts.py verify` checks archived files, retained numerical artifacts and notebook execution records. `python tools/check_headlines.py` checks published values and counts against CSVs. |
| Archived numerical replay | `python tools/reproduce.py verify --inputs ../authorized-snapshots --workers 8` verifies archived files, restores checkpoints and runs the scientific suites. Add `--workspace ../thesis-verify` to retain the replay outputs. |
| Publication figures | `python tools/reproduce.py figures --workspace ../thesis-figures` regenerates the six Stage 16 figures in PNG and SVG, their half-scale `docs_ready` manuscript PNGs, and the source-value checks. |
| Stage 16 tables | `python tools/reproduce.py tables --workspace ../thesis-tables` restores the 36 original fitted cells and regenerates comparison tables and forecast paths. Other archived tables are verified by hash and the applicable stage's verifier. |
| Original empirical notebooks | `python tools/reproduce.py original --inputs ../authorized-snapshots --workspace ../thesis-original` executes the Stage 01–07 notebooks in order in the given workspace. |
| Original econometric audit | `python tools/reproduce.py original-audit --inputs ../authorized-snapshots --workspace ../thesis-original-audit` runs the Stage 09 notebook, including the original parametric bootstrap experiments. |
| Empirical extensions | `python tools/reproduce.py estimate --inputs ../authorized-snapshots --workspace ../thesis-estimate --rscript /path/to/Rscript` reruns Stages 14C, 15 and 16 on the archived input panels and original baseline comparisons. The Stage 16 fit directory starts empty. |
| Monte Carlo and bootstrap | `python tools/reproduce.py monte-carlo --inputs ../authorized-snapshots --workspace ../thesis-simulation --rscript /path/to/Rscript --workers 8` starts the estimator, simulation and bootstrap checkpoints and resume ledgers afresh. It uses archived prior-stage calibration tables, the deterministic random streams, and the achieved run sizes. |
| Full extension reproduction | `python tools/reproduce.py full --inputs ../authorized-snapshots --workspace ../thesis-full --rscript /path/to/Rscript --workers 8` runs the empirical extensions, achieved Monte Carlo and bootstrap experiments, numerical verification and publication figures. The original notebook pipeline and supplementary analyses have separate commands above and below. |
| Supplementary replay | `python tools/reproduce.py supplementary-verify --inputs ../authorized-snapshots --stage 12` reruns the published verifier against the frozen supplementary artifacts. Select `11a_ovx`, `11b`, `11b1`, `12` or `13`. |
| Supplementary regeneration | `python tools/reproduce.py supplementary --inputs ../authorized-snapshots --stage 13 --workspace ../thesis-opec` executes the stage's analysis from pinned inputs. Some earlier measurement and bootstrap steps are documented within the stage code and logs. [Supplementary research](docs/SUPPLEMENTARY.md) |

Use an empty external run directory. The driver copies pinned inputs and restores historical line endings where needed. To resume an interrupted stage, rerun its last logged command in that directory with the same interpreter and settings.

## Restoring archive paths and running direct scripts

```text
python tools/research_artifacts.py restore
python code/stage14c/verify.py
python code/stage16/verify.py
```

Run direct scripts in a disposable checkout when they write verification ledgers. The restore command refuses to overwrite a different existing file. Pass one or more group names from [the archive index](docs/archives.csv) for a partial restore. The [path map](docs/path-map.csv) records the disposition of each removed or reorganized path.

The Stage 14B full verifier expects 30 completed outer tests each for B and C. The achieved design includes 30 for B and one for the original C pilot. The archived replay inspects saved checkpoints and runs the Stage 14C checks for B. The proposed 400 × 199 nested design remains unexecuted. [Stage 14B metadata](results/14_simulation/run_metadata_400.json) · [Stage 14C metadata](results/14c_heavy_tail/run_metadata.json)

## Computational requirements

The Stage 14 pilot recorded roughly 23–31 seconds per outer fit pair and 20–27 seconds per inner draw, depending on the data-generating process. The 400 × 199 proposal was projected at roughly 36–51 idealized 12-worker hours **per DGP**. The achieved design includes 1,850 additional outer checkpoints, 1,421 Stage 14B extension draws, 198 Stage 14C Student-t empirical bootstrap attempts and 1,680 Stage 16 bootstrap checkpoints. The achieved end-to-end wall time will depend on hardware, worker count and optimizer convergence. [Archived pilot timing](results/14_simulation/pilot_runtime.csv) · [Archive inventory](docs/archives.csv)

Allow disk space for Git objects, roughly 1.1 GB of LFS content, a separate work copy and the numerical environment. Archived verification and figure rendering have lower computational cost than optimization or bootstrap reruns. See the [verification report](docs/VERIFICATION.md) for completed and pending checks.

## Stage 17 data preparation

Use the existing pinned Python environment. Stage 17 writes its snapshots and panels under the ignored `data/stage17/` directory and its coverage and check ledgers under `results/stage17/`. Pass the same authorized-input directory to both commands that take `--authorized`. The inputs are the pinned VIX, OVX and XLE files listed in [Data availability](DATA_AVAILABILITY.md).

```powershell
python code/stage17/collect_data.py
python code/stage17/prepare_panels.py --authorized ../master_thesis_authorized_evidence
python code/stage17/verify_data.py --rebuild --authorized ../master_thesis_authorized_evidence
```

Keep the raw snapshots and `data/stage17/raw/manifest.json` together for an exact replay. The collector reuses verified snapshots and can retry unavailable downloads with `--retry-unavailable`. Live downloads can contain revisions, and provider access can change. Coverage and remaining acquisition gaps are listed in the [Stage 17 report](results/stage17/REPORT.md).

## Stage 18 correlations and figures

Prepare the pinned Stage 17 inputs first. The Stage 18 scripts use the existing environment, the Stage 12 connectedness code and the saved Stage 5/6, 15 and 16 paths. Earlier outputs are read in place. Daily aligned inputs and plot sources that expose controlled observations stay in the ignored `data/stage18/` directory.

```powershell
python code/stage18/analyze.py
python code/stage18/spillovers.py
python code/stage18/plot.py
python code/stage18/verify.py
```

The [Stage 18 report](results/stage18/REPORT.md) includes the matching rules, timing assumptions and date limits. The [figure index](results/stage18/figure_index.csv) records the source tables and file checksums.

## Stage 19 economic regime models

Use the pinned Stage 17 panels and the repository Python environment. Stage 19 reuses the Stage 16 likelihood and score. Detailed daily forecast paths, effect draws and restartable fits are written under the ignored `data/stage19/` directory.

```powershell
python code/stage19/design.py
python code/stage19/verify.py --gate
python code/stage19/fit_models.py fixed --workers 10
python code/stage19/fit_models.py garch --workers 8
python code/stage19/bootstrap.py lr --workers 8
python code/stage19/summarize.py
python code/stage19/bootstrap.py effect --workers 16
python code/stage19/summarize.py
python code/stage19/plot.py
python code/stage19/verify.py
```

The first summary identifies fits that require conditional effect intervals. The second summary includes those results and regenerates the same matched forecast paths. Bootstrap draws are resumable. Read the [Stage 19 report](results/stage19/REPORT.md) for the estimation samples, diagnostics and interpretation.

## Stage 20 Cross-market connectedness

Use the pinned Stage 17 inputs and the reproduced Stage 18 and Stage 19 local artifacts. On a fresh checkout with those inputs, run the receipt command before Stage 20 preparation. An existing prework receipt is reused. The second optimizer pass revisits MS-GARCH simulation seeds after the short-run fits, keeping both records.

```text
python code/stage18/verify.py
python code/stage19/verify.py
python code/stage20/audit.py --initialize-replay-receipt
python code/stage20/prepare.py
python code/stage20/fit.py
python code/stage20/inference.py both
python code/stage20/refit.py
python code/stage20/effect_recovery.py
python code/stage20/scorecards.py
python code/stage20/plot.py
python code/stage20/audit.py
```

In the ignored `data/stage20/` directory, `connectedness_predictors.csv` has one row per market and native quote return. Join using `market`, `date` (target end) and `origin` (target start). The primary predictor `s` is six-market total connectedness. The directional fields are `received`, `transmitted`, `net`, `received_xle` and `received_commodities`. The external index is `external`. Each index carries its window dates, availability, age, eligibility date and numerical diagnostics. `connectedness_windows.csv` includes the unsliced window ledgers and failed windows. `forecasts.csv` has one row per evaluated model and matched interval. Use `state_prior` for the origin probability, `state_filtered` only after observing that row’s realized return, and `second_moment` for the sequential squared-return target. `output_type` and `parameter_fit_end` identify fitted training paths versus chronological evaluation. The [Stage 20 report](results/stage20/REPORT.md) describes the expanding-window protocol for future model-based training features and gives the timing and identification limits.

## Stage 21 Integrity and practical applications

Use pinned, already available inputs. Run historical publication verifiers and estimation only in separate workspaces, using the existing reproduction modes above. Stage 21A records the baseline and reconciles the stored inputs. Its companion replay uses the already generated scratch directories to compare archived with fresh results. Keep those replay workspaces outside the checkout. The collected evidence and current limitations are recorded in the [integrity audit](results/stage21/AUDIT.md) and its [machine-readable ledger](results/stage21/audit_ledger.csv).

```text
python code/stage21/integrity.py
python code/stage21/replays.py
python code/stage21/ledger.py
python code/stage21/features.py
python code/stage21/applications.py
python code/stage21/figures.py
python code/stage21/verify_applications.py
```

The applications read the native Stage 17 observation ledger, the dedicated linked contract table and Stage 20 forecast and connectedness ledgers. In the ignored `data/stage21/` directory, `chronological_oil_features.csv` registers the oil model, origin, availability and parameter cutoff for reuse. `application_paths.csv` distinguishes historical fitted rows from sequential evaluation, and stores the squared-return horizon and its end date. `application_inputs.json` records authority hashes. [Application report](results/stage21/REPORT.md)

## Stage 22 Machine learning and econometric forecasts

Use the already verified Stage 17, 20 and 21 inputs. The pinned Windows replay uses the CPU PyTorch wheel, XGBoost and one CPU thread per model. The learning jobs are independent across market, sample profile and horizon. They record reproducible fingerprints and write fitted weights and native-date forecasts under the ignored `data/stage22/` directory. Input feature matrices and recurrent sequences are assembled in memory.

```text
python -m pip install torch==2.10.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python code/stage22/receipt22.py
python code/stage21/verify_applications.py
python code/stage22/design22.py
python code/stage22/experiment.py main --workers 10
python code/stage22/experiment.py secondary --workers 10
python code/stage22/score22.py
python code/stage22/figures22.py
python code/stage22/verify22.py
```

Stage 22 uses the Stage 21 audit preservation workflow. The receipt command captures prior Git and local research bytes if no receipt exists. The local receipt identifies the baseline commit, working-tree status and retained file hashes. The committed [input provenance](results/stage22/input_provenance.csv) records the analysis input hashes. The [report](results/stage22/REPORT.md) documents the common sequence warm-up, purged folds, matched benchmarks, exact multistep moment recursion and paired forecast comparisons.

## Stage 23 Economic announcements and geopolitical news

The Stage 23 runners work offline with the original workspace artifacts and pinned authorized evidence. They use Stage 17 observations and targets, Stage 13 instruments, Stage 19 inventory comparisons, Stage 20 regime and connectedness paths, Stage 21 chronological features and Stage 22 benchmark fits. Keep the existing stage artifacts and the authorized evidence directory next to the repository. The original Stage 23 preservation receipt is local at `data/stage23/prework.json`. The first command captures the receipt when starting from baseline `8512b218de9fd010b3f9f7f34af50b559c979255`. Keep that receipt for a replay of the completed stage.

Run from the repository root in the verified Python environment.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python code/stage23/inputs23.py
python code/stage23/replay_news.py
python code/stage23/events23.py
python code/stage23/forecasts23.py
python code/stage23/transitions23.py
python code/stage23/figures23.py
python code/stage23/verify23.py
```

The GDELT replay uses temporary files from existing sampled archives. Detailed new forecast paths and the preservation receipt stay local. The aggregate research tables, figures, design and verification are in [Stage 23 results](results/stage23/REPORT.md).

## Stage 24 Final computational audit

Stage 24 preserves the Stage 23 baseline and reuses the locally retained archives, the Stage 17–23 analysis inputs and the seven pinned snapshots documented under Data Availability. Capture the local baseline receipt from commit fdeed2a2ce3449e8c25dff40872be4e8ed45b548 before edits. The receipt is kept in data/stage24/baseline.json.

The offline replay runner uses an isolated directory next to the repository. Set THESIS_REPLAY_WORKSPACE to another external directory if needed. THESIS_REPLAY_PYTHON identifies the documented Python 3.12.14 executable. THESIS_MSGARCH_R_HOME identifies the local Windows Conda R 4.6.2 runtime with MSGARCH 2.51. THESIS_STAGE14C_NUMPY may point to the separately installed Stage 14C NumPy 2.5.4 package directory. The default names match this checkout's recorded environments. Authorized snapshots stay in the sibling master_thesis_authorized_evidence directory.

```powershell
python code/stage24/baseline24.py
python code/stage24/replay24.py gdelt
python code/stage24/replay24.py heavy_tail --workers 4
python code/stage24/replay24.py ovx
python code/stage24/replay24.py ovx_bootstrap --workers 2
python code/stage24/replay24.py expanded --workers 7
python code/stage24/replay24.py pilot --workers 4
python code/stage24/replay24.py extension --workers 5
python code/stage24/replay24.py nested --workers 4
python code/stage24/replay24.py haas --workers 4
python code/stage24/scorecards24.py
python code/stage24/evidence24.py
python code/stage24/verification24.py
```

The runner writes stage-local attempt logs and checkpoints. Repeating the same command resumes the original estimators' checkpoints. Keep the work directory while runs are incomplete. Long independent families can execute in parallel with worker counts sized to the machine. The verification command checks stored and fresh results and updates the existing experiment ledger. After one full verification, pass --refresh to verification24.py to record fresh checkpoint counts without replaying the completed numerical checks. See the [final audit](results/stage24/REPORT.md) for reproduction coverage and [results sources](results/stage24/evidence_register.csv) for the numerical references. Public checkout smoke checks cover the synthetic fixtures and archived headline calculations. Full data replay uses authorized and Stage 17–23 local artifacts.

## Harmonized forecast and paired simulation checks

Run the forecast commands in the existing Stage 22 Python environment and use the Stage 14C pinned NumPy runtime for the paired simulation. These commands reuse the original data and saved forecasts. Use writable paths outside the tracked data and results. Model checkpoints are resumable. Each new paired fit is keyed by scenario, replication and regenerated path hash. Keep the existing Stage 24 replay directory for the recovered Gaussian state probabilities.

```powershell
python code/stage24/matched_switching26.py --out data/stage24/signoff/switching --workers 3
python code/stage24/forecast26.py --out data/stage24/signoff/forecast-final --additions data/stage24/signoff/switching
python code/stage24/figures26.py --scores data/stage24/signoff/forecast-final --out data/stage24/signoff/figures-final
$env:PYTHONPATH = (Resolve-Path .venv-reproduction/stage14c-numpy).Path
& ../master_thesis_python31214/python.exe code/stage24/paired26.py --work data/stage24/signoff/paired-checkpoints --workers 8
& ../master_thesis_python31214/python.exe code/stage24/verify26.py --work data/stage24/signoff
Remove-Item Env:PYTHONPATH
python code/stage24/simulation_fig26.py --results data/stage24/signoff/paired-checkpoints --out data/stage24/signoff/figures-final
```

Set the numerical-library thread counts to one per replay worker. The forecast and simulation figure source indexes identify the generated and pinned CSV sources. Keep locally generated detailed forecasts and Monte Carlo checkpoints outside Git, as with the existing Stage 22 paths.
