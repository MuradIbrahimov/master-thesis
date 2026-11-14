"""Compact, self-contained Stage 14B numerical review ZIP."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"results/14_simulation/stage14b_review.zip"
FILES=[
    "data/processed/01_brent_complete_case.csv",
    "results/tables/03_correction_garch_t_parameters.csv",
    "results/tables/04_training_scaling.csv",
    "results/tables/05_fitted_parameters.csv",
    "results/tables/09_m4_m5_likelihood_ratio.csv",
    "results/10_statistical_strengthening/10_lr_bootstrap_summary.csv",
    "results/10_statistical_strengthening/10_lr_bootstrap_replications.csv",
    "results/14_simulation/simulation_design.json",
    "results/14_simulation/simulation_design_400.json",
    "results/14_simulation/calibration_parameters.csv",
    "results/14_simulation/monte_carlo_replications.csv",
    "results/14_simulation/interval_replications.csv",
    "results/14_simulation/bootstrap_decisions.csv",
    "results/14_simulation/bootstrap_test_results.csv",
    "results/14_simulation/outer_replications_400.csv",
    "results/14_simulation/fitted_parameters_400.csv",
    "results/14_simulation/coverage_400.csv",
    "results/14_simulation/bias_rmse_400.csv",
    "results/14_simulation/dgp_comparisons.csv",
    "results/14_simulation/boundary_diagnostics.csv",
    "results/14_simulation/boundary_summary_400.csv",
    "results/14_simulation/covariance_diagnostics.csv",
    "results/14_simulation/covariance_summary_400.csv",
    "results/14_simulation/verification_400.csv",
    "results/14_simulation/verification_400_replications.csv",
    "results/14_simulation/run_metadata_400.json",
    "results/14_simulation/bootstrap_extension_checkpoint_manifest.csv",
    "results/14_simulation/bootstrap_extension_progress_400.json",
    "code/stage10_statistical_strengthening.py",
    "code/stage14/simulate.py",
    "code/stage14/extend400.py",
    "code/stage14/recover_checkpoint_parameters.py",
    "code/stage14/summarize400.py",
    "code/stage14/verify400.py",
    "code/stage14/bootstrap.py",
    "code/stage14/bootstrap_extension400.py",
    "code/stage14/partial_bootstrap_manifest400.py",
]
OPTIONAL=[
    "results/14_simulation/bootstrap_extension_draws.csv",
    "results/14_simulation/bootstrap_extension_results.csv",
    "results/14_simulation/bootstrap_extension_summary.csv",
    "results/14_simulation/bootstrap_extension_verification.csv",
    "code/stage14/bootstrap_extension400.py",
    "code/stage14/verify_bootstrap_extension400.py",
]

def main():
    checkpoint_files=[str(p.relative_to(ROOT)).replace("\\","/") for p in
                      sorted((ROOT/"results/14_simulation/bootstrap_extension_checkpoints").glob("*.json"))]
    outer_param_files=[str(p.relative_to(ROOT)).replace("\\","/") for p in
                       sorted((ROOT/"results/14_simulation/bootstrap_extension_outer_params").glob("*.json"))]
    selected=list(dict.fromkeys(FILES+[p for p in OPTIONAL if (ROOT/p).is_file()]
                                +checkpoint_files+outer_param_files))
    missing=[p for p in FILES if not (ROOT/p).is_file()]
    if missing:raise FileNotFoundError(missing)
    metadata=json.loads((ROOT/"results/14_simulation/run_metadata_400.json").read_text(encoding="utf-8"))
    guide=("STAGE 14B NUMERICAL REVIEW\n\n"
           "This is an exploratory extension made after the Stage 14 pilot was inspected.\n"
           f"Status: {metadata['status']}; completed outer counts: {metadata['completed_counts']}.\n"
           "The first 30 replications per DGP are imported, unchanged, from the Stage 14 pilot.\n"
           "Detailed pilot covariance matrices and transition coefficients were not saved;\n"
           "their corresponding diagnostic rows are marked unavailable.\n"
           "B8 is a separate sensitivity: 400 outer estimates but only 370\n"
           "delta intervals, because its 30 pilot intervals were not computed.\n"
           "The 400-by-199 nested likelihood-ratio bootstrap was not run. The Stage 14\n"
           "pilot bootstrap remains a separate experiment.\n\n"
           "The B/C 30-by-49 extension is incomplete. See the saved checkpoint\n"
           "files, manifest and progress JSON; no partial rejection rates are\n"
           "reported. The original B/C pilot draws remain separate.\n\n"
           "Review coverage_400.csv, bias_rmse_400.csv and dgp_comparisons.csv first.\n"
           "outer_replications_400.csv holds every completed effect and interval.\n"
           "fitted_parameters_400.csv permits independent reconstruction for new fits.\n"
           "boundary_diagnostics.csv and covariance_diagnostics.csv retain warnings.\n"
           "verification_400.csv records passed, failed and unresolved checks.\n"
           "From the extracted root, run: python code/stage14/verify400.py --max-reps 31\n"
           "For full covariance verification, omit --max-reps; this takes longer.\n")
    with ZipFile(DEST,"w",compression=ZIP_DEFLATED,compresslevel=8) as archive:
        archive.writestr("README.txt",guide)
        records=[]
        for name in selected:
            blob=(ROOT/name).read_bytes()
            archive.writestr(name,blob)
            records.append((name,len(blob),hashlib.sha256(blob).hexdigest()))
        buffer=io.StringIO();writer=csv.writer(buffer)
        writer.writerow(["path","bytes","sha256"]);writer.writerows(records)
        archive.writestr("SHA256SUMS.csv",buffer.getvalue())
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        with tempfile.TemporaryDirectory(prefix="stage14b_review_check_") as directory:
            archive.extractall(directory)
            result=subprocess.run([sys.executable,"code/stage14/verify400.py","--max-reps","31","--workers","2"],
                                  cwd=directory,text=True,capture_output=True,check=True)
            print(result.stdout.strip())
            if "results/14_simulation/bootstrap_extension_results.csv" in selected:
                extra=subprocess.run([sys.executable,"code/stage14/verify_bootstrap_extension400.py"],
                                     cwd=directory,text=True,capture_output=True,check=True)
                print(extra.stdout.strip())
            partial=subprocess.run([sys.executable,"code/stage14/partial_bootstrap_manifest400.py"],
                                   cwd=directory,text=True,capture_output=True,check=True)
            assert '"checkpoint_verification": "PASS"' in partial.stdout
    print(f"{DEST}: {len(selected)} selected files, {DEST.stat().st_size:,} bytes")

if __name__=="__main__":main()
