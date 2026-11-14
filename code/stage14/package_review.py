"""Package only the runnable Stage 14 numerical review essentials."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"results/14_simulation/stage14_review.zip"
FILES=[
    "data/processed/01_brent_complete_case.csv",
    "data/stage14/contamination_events.csv",
    "results/tables/03_correction_garch_t_parameters.csv",
    "results/tables/04_training_scaling.csv",
    "results/tables/05_fitted_parameters.csv",
    "results/tables/09_m4_m5_likelihood_ratio.csv",
    "results/tables/09_parametric_bootstrap_summary.csv",
    "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv",
    "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv",
    "code/stage10_statistical_strengthening.py",
    "code/stage14/simulate.py",
    "code/stage14/bootstrap.py",
    "code/stage14/intervals.py",
    "code/stage14/summarize.py",
    "code/stage14/verify.py",
    "results/14_simulation/simulation_design.json",
    "results/14_simulation/seed_stream_correction.json",
    "results/14_simulation/calibration_parameters.csv",
    "results/14_simulation/simulator_validation.csv",
    "results/14_simulation/pilot_runtime.csv",
    "results/14_simulation/pilot_memory_snapshot.csv",
    "results/14_simulation/seed_ledger.csv",
    "results/14_simulation/monte_carlo_replications.csv",
    "results/14_simulation/bootstrap_test_results.csv",
    "results/14_simulation/bootstrap_decisions.csv",
    "results/14_simulation/rejection_rates.csv",
    "results/14_simulation/transition_effect_bias.csv",
    "results/14_simulation/interval_replications.csv",
    "results/14_simulation/confidence_interval_coverage.csv",
    "results/14_simulation/power_results.csv",
    "results/14_simulation/misspecification_results.csv",
    "results/14_simulation/optimizer_diagnostics.csv",
    "results/14_simulation/sensitivity_results.csv",
    "results/14_simulation/verification_results.csv",
    "results/14_simulation/run_metadata.json",
]

def main():
    missing=[p for p in FILES if not (ROOT/p).is_file()]
    if missing:raise FileNotFoundError(missing)
    metadata=json.loads((ROOT/"results/14_simulation/run_metadata.json").read_text(encoding="utf-8"))
    guide=("STAGE 14 REVIEW - COMPUTATIONAL PILOT\n\n"
           f"Outer: {metadata['outer_valid']}/{metadata['outer_attempted']} valid. "
           f"Inner: {metadata['inner_valid']}/{metadata['inner_attempted']} valid. "
           f"Complete 49-draw bootstrap decisions: {metadata['bootstrap_complete_outer']}.\n"
           "The main 400 outer x 199 inner design was not completed. Do not use this "
           "pilot for final size/power claims.\n\n"
           "Start with simulation_design.json, rejection_rates.csv, "
           "transition_effect_bias.csv, confidence_interval_coverage.csv, "
           "pilot_runtime.csv and verification_results.csv.\n"
           "bootstrap_decisions.csv contains only completed 49-valid-draw "
           "conditional M4-null tests. Chi-square counts are secondary.\n"
           "All source paths are retained. From the extracted root run:\n"
           "  python code/stage14/verify.py\n"
           "Requires NumPy, pandas, SciPy and statsmodels.\n")
    with ZipFile(DEST,"w",compression=ZIP_DEFLATED,compresslevel=8) as archive:
        archive.writestr("README.txt",guide)
        records=[]
        for name in FILES:
            blob=(ROOT/name).read_bytes()
            archive.writestr(name,blob)
            records.append((name,len(blob),hashlib.sha256(blob).hexdigest()))
        buffer=io.StringIO();writer=csv.writer(buffer)
        writer.writerow(["path","bytes","sha256"]);writer.writerows(records)
        archive.writestr("SHA256SUMS.csv",buffer.getvalue())
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        with tempfile.TemporaryDirectory(prefix="stage14_review_check_") as directory:
            archive.extractall(directory)
            check=subprocess.run([sys.executable,"code/stage14/verify.py"],cwd=directory,
                                 check=True,text=True,capture_output=True)
            print(check.stdout.strip())
    print(f"{DEST}: {len(FILES)} selected files, {DEST.stat().st_size:,} ZIP bytes")

if __name__=="__main__":main()
