"""Create a compact, independently checkable Stage 13 review ZIP."""
from __future__ import annotations

import csv
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[2]
DEST=ROOT/"results/13_opec_shocks/13_stage13_review.zip"
FILES=[
    "data/stage13/OPECshocks_shared_Jun25.xlsx",
    "data/stage13/OPECshocks_shared_Jun23.xlsx",
    "data/stage13/README.md",
    "data/stage13/published_daily_events.csv",
    "data/stage13/matched_event_panel.csv",
    "data/stage13/forward_volatility.csv",
    "data/processed/01_brent_max.csv",
    "data/processed/01_wti_price_return_audit.csv",
    "data/stage12/filtered_regime_probabilities.csv",
    "results/13_opec_shocks/run_metadata.json",
    "results/13_opec_shocks/source_inventory.csv",
    "results/13_opec_shocks/shock_data_dictionary.csv",
    "results/13_opec_shocks/event_coverage.csv",
    "results/13_opec_shocks/sample_feasibility.csv",
    "results/13_opec_shocks/precision_assessment.csv",
    "results/13_opec_shocks/local_projection_estimates.csv",
    "results/13_opec_shocks/coefficient_contrasts.csv",
    "results/13_opec_shocks/benchmark_comparisons.csv",
    "results/13_opec_shocks/robustness_results.csv",
    "results/13_opec_shocks/influence_diagnostics.csv",
    "results/13_opec_shocks/pre_event_regime_probabilities.csv",
    "results/13_opec_shocks/regime_interaction_feasibility.csv",
    "results/13_opec_shocks/iv_feasibility.json",
    "results/13_opec_shocks/bootstrap_replications.csv",
    "results/13_opec_shocks/verification_results.csv",
    "results/13_opec_shocks/13_primary_coefficients.svg",
    "code/stage13/build_panel.py",
    "code/stage13/estimate.py",
    "code/stage13/robustness.py",
    "code/stage13/verify.py",
]
README="""STAGE 13 NUMERICAL REVIEW — START HERE

This bundle contains only the core publisher data, matched event/outcome data,
principal numerical tables, selected method code and the verification script.
The paths match the repository layout. It omits intermediary workbook-column
ledgers, plots other than the single coefficient overview, and auxiliary
working files.

Review order:
1. results/13_opec_shocks/run_metadata.json and shock_data_dictionary.csv
   for source conventions, native units, exact-date rule and limitations.
2. local_projection_estimates.csv and coefficient_contrasts.csv for the six
   primary Brent/WTI horizon regressions. These are reduced-form associations,
   not structural or causal effects. Bootstrap columns use 1,500 event-block
   replications, also included for audit.
3. sample_feasibility.csv, regime_interaction_feasibility.csv and
   iv_feasibility.json for the recorded non-estimation gates.
4. robustness_results.csv and influence_diagnostics.csv for the fixed
   sensitivities, including an explicitly separate first-later-session map.
5. matched_event_panel.csv and forward_volatility.csv for dates, controls,
   published instruments and target windows. The original publisher workbooks
   and saved prior-stage returns/state path permit a source check.

From the extracted bundle root, run:
  python code/stage13/verify.py
Requires NumPy, pandas, SciPy and openpyxl. The independent checker recreates
45 source, timing, return-window, OLS/HC3 and bootstrap checks. It writes
verification_results.csv in the extracted copy. SHA256SUMS.csv lists every
included file and its content hash.
"""

def main():
    missing=[name for name in FILES if not (ROOT/name).is_file()]
    if missing:raise FileNotFoundError(missing)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    with ZipFile(DEST,"w",compression=ZIP_DEFLATED,compresslevel=8) as archive:
        archive.writestr("README.txt",README)
        for name in FILES:
            blob=(ROOT/name).read_bytes()
            archive.writestr(name,blob)
            records.append((name,len(blob),hashlib.sha256(blob).hexdigest()))
        output=io.StringIO();writer=csv.writer(output)
        writer.writerow(["path","bytes","sha256"]);writer.writerows(records)
        archive.writestr("SHA256SUMS.csv",output.getvalue())
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==len(FILES)+2
        with tempfile.TemporaryDirectory(prefix="stage13_review_check_") as directory:
            archive.extractall(directory)
            check=subprocess.run([sys.executable,"code/stage13/verify.py"],cwd=directory,
                                 check=True,capture_output=True,text=True)
            print(check.stdout.strip())
    print(f"{DEST}: {len(FILES)} selected files; {DEST.stat().st_size:,} ZIP bytes")

if __name__=="__main__":main()
