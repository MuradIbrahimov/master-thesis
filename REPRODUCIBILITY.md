# Reproducing the thesis

Run commands from the repository root. Start a virtual environment using Python 3.12 and use its Python for all commands. Install Git LFS for complete verification and for the GDELT analyses.

```text
python -m venv .venv
```

Activate the environment before installing dependencies. Windows PowerShell uses `.venv\Scripts\Activate.ps1`. Linux and macOS shells use `source .venv/bin/activate`. If PowerShell activation is restricted, use `.venv\Scripts\python.exe` in place of `python`.

```text
python -m pip install -r requirements.txt
python -m pip check
git lfs pull
```

The Stage 16 manifest records Python **3.12.14**, NumPy **2.3.5**, pandas **3.0.1**, SciPy **1.18.1**, Numba **0.68.1**, statsmodels **0.15.0**, arch **8.0.0**, and xlrd **2.0.2**. The Windows replay environment uses Python **3.12.10**, the last 3.12 release with a python.org binary installer, with the same listed packages. The lock also records the installed plotting, notebook, spreadsheet and analysis dependencies. Some earlier runs record NumPy **2.5.4**, including Stage 14C. Their recorded versions remain in the historical manifests. For an exact software-version comparison, use a separate environment with the logged version. [Stage 16 environment](results/stage16/run_manifest.json) · [Stage 14C environment](results/14c_heavy_tail/run_metadata.json) · [Python 3.12.14 source release](https://www.python.org/downloads/release/python-31214/)

Conda-forge provides the recorded interpreter version as an isolated Windows build.

```text
conda create --name oil-thesis --channel conda-forge python=3.12.14 pip
conda activate oil-thesis
python -m pip install -r requirements.txt
python -m pip check
```

## R reference environment

Install R **4.6.2** and MSGARCH **2.51** for the independently implemented constant-transition benchmark. CRAN lists the package and its dependencies. Install the CRAN package using the relevant R executable and check its version.

```text
Rscript -e "install.packages('MSGARCH', repos='https://cloud.r-project.org'); stopifnot(packageVersion('MSGARCH') == '2.51')"
```

If the current CRAN release changes, install 2.51 from the archive and set up its documented build dependencies first. Use the same R build for both installation and benchmark execution. The archived ledger records R 4.6.2 and MSGARCH 2.51. [R releases](https://cran.r-project.org/) · [MSGARCH](https://cran.r-project.org/package=MSGARCH) · [Reference output](results/stage16/msgarch_reference.csv)

The Windows audit installed R 4.6.2 in an isolated conda-forge environment and loaded the official CRAN MSGARCH 2.51 binary. If R is in a separate Conda environment, keep its runtime libraries on the executable search path and pass its `Rscript.exe` to the driver. [Conda-forge R builds](https://anaconda.org/conda-forge/r-base/files)

## Commands

Set `--inputs` to an authorized directory with the original relative paths. Model estimation and original-data replay require VIX. Supplementary analysis also uses OVX, XLE or OPEC snapshots. [Data availability](DATA_AVAILABILITY.md)

| Mode | Command and scope |
|---|---|
| Smoke | `python tools/reproduce.py smoke` exercises the Stage 16 synthetic TVTP gate and Stage 14C estimator fixture. It runs in a temporary directory. |
| Archive integrity | `python tools/research_artifacts.py verify` validates archive SHA-256, member hashes and exact membership, plus retained inputs, notebooks and results. Fetch the LFS objects first. `python tools/check_headlines.py` independently checks the published numbers and counts in CSV. |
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

Use an empty external run directory for generated files. The driver keeps the published checkout intact and allows an explicit run-specific worker count. Long-running stage commands expose their own checkpoint-based resume interfaces. After an interruption, inspect the last logged command and resume it in the existing run directory using the same interpreter and settings. The driver copies the archived input bytes into the work directory, including historical newline conventions where the archive recorded them.

## Restoring archive paths and running direct scripts

```text
python tools/research_artifacts.py restore
python code/stage14c/verify.py
python code/stage16/verify.py
```

Run direct scripts in a disposable checkout when they write verification ledgers. The restore command refuses to overwrite a different existing file. Pass one or more group names from [the archive index](docs/archives.csv) for a partial restore. The [path map](docs/path-map.csv) records the disposition of each removed or reorganized path.

The Stage 14B full B/C extension verifier expects 30 completed outer tests in both B and C. The archived research completed B and preserved C's original pilot only. The archived replay runs the Stage 14B checkpoint inspection and the Stage 14C checks for completed B. The unexecuted 400 × 199 nested design is described in the original run metadata. [Stage 14B metadata](results/14_simulation/run_metadata_400.json) · [Stage 14C metadata](results/14c_heavy_tail/run_metadata.json)

## Computational requirements

The Stage 14 pilot recorded roughly 23–31 seconds per outer fit pair and 20–27 seconds per inner draw, depending on the data-generating process. The 400 × 199 proposal was projected at roughly 36–51 idealized 12-worker hours **per DGP**. The achieved design includes 1,850 additional outer checkpoints, 1,421 Stage 14B extension draws, 198 Stage 14C Student-t empirical bootstrap attempts and 1,680 Stage 16 bootstrap checkpoints. The achieved end-to-end wall time will depend on hardware, worker count and optimizer convergence. [Archived pilot timing](results/14_simulation/pilot_runtime.csv) · [Archive inventory](docs/archives.csv)

Allow disk space for Git objects, roughly 1.1 GB of LFS content, a separate work copy and the numerical environment. Archived verification and figure rendering have lower computational cost than optimization or bootstrap reruns. See the [verification report](docs/VERIFICATION.md) for completed and pending checks.
