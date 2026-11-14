"""Build a compact, self-checking Stage 12 results review ZIP."""
from __future__ import annotations

import csv
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/12_connectedness/12_stage12_review.zip"
FILES = [
    "results/12_connectedness/run_metadata.json",
    "results/12_connectedness/model_performance.csv",
    "results/12_connectedness/paired_comparisons.csv",
    "results/12_connectedness/robustness_results.csv",
    "results/12_connectedness/verification_results.csv",
    "results/12_connectedness/source_metadata.json",
    "results/12_connectedness/data_coverage.csv",
    "results/12_connectedness/rolling_connectedness.csv",
    "results/12_connectedness/directional_connectedness.csv",
    "results/12_connectedness/regime_connectedness.csv",
    "results/12_connectedness/regime_adjustment.csv",
    "results/12_connectedness/var_failures.csv",
    "results/12_connectedness/model_predictions.csv",
    "results/12_connectedness/model_fit_log.csv",
    "results/12_connectedness/hyperparameter_selection.csv",
    "results/12_connectedness/event_performance.csv",
    "data/stage12/common_market_returns.csv",
    "data/stage12/forecast_panel.csv",
    "data/stage12/stress_targets.csv",
    "code/stage12/prepare_data.py",
    "code/stage12/connectedness.py",
    "code/stage12/regimes.py",
    "code/stage12/build_forecast_panel.py",
    "code/stage12/forecast.py",
    "code/stage12/evaluate.py",
    "code/stage12/robustness.py",
    "code/stage12/verify_review_bundle.py",
]

README = """STAGE 12 RESULTS REVIEW — START HERE

This ZIP is for checking the Stage 12 numerical results, not for rerunning
downloads or the full original-source pipeline. It contains 27 selected source
files in their original project-relative paths, plus this guide and hashes.

Suggested review order:
1. run_metadata.json: data periods, model design, limitations.
2. model_performance.csv and paired_comparisons.csv: main validation and
   exploratory later forecast evidence. Negative loss differences favor the
   left-hand model. The 2020-onward period is reused exploratory evidence.
3. robustness_results.csv: windows, horizons, proxy, WTI state, 2010 start.
4. rolling_connectedness.csv and directional_connectedness.csv: TCI and
   spillover paths; regime_connectedness.csv and regime_adjustment.csv:
   descriptive state comparison and observable-control adjustment.
5. forecast_panel.csv, model_predictions.csv and model_fit_log.csv: dated
   features, targets, probabilities, scaling and fit history.
6. verification_results.csv and var_failures.csv: passed checks and six
   recorded unstable squared-proxy VAR windows.

To recalculate the arithmetic checks from the extracted bundle root, run:
  python code/stage12/verify_review_bundle.py
Requires Python with NumPy, pandas and SciPy. The checker verifies sample,
connectedness identities, forecast timing, saved-fit probabilities, scores,
40 seeded block-bootstrap intervals, regime groups and primary robustness
rows. It does not re-estimate models or fetch raw prices.

The ZIP excludes raw Brent/WTI/VIX/OVX/EIA/Yahoo source downloads, full
alternative forecast paths, and large intermediate ledgers. Their provenance
and hashes remain documented in the main repository. SHA256SUMS.csv covers
every included source file.
"""


def main():
    missing = [name for name in FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    records = []
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=8) as archive:
        archive.writestr("README.txt", README)
        for name in FILES:
            data = (ROOT / name).read_bytes()
            archive.writestr(name, data)
            records.append((name, len(data), hashlib.sha256(data).hexdigest()))
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["path", "bytes", "sha256"])
        writer.writerows(records)
        archive.writestr("SHA256SUMS.csv", output.getvalue())
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(FILES) + 2
        with tempfile.TemporaryDirectory(prefix="stage12_review_check_") as temporary:
            archive.extractall(temporary)
            check = subprocess.run([sys.executable, "code/stage12/verify_review_bundle.py"],
                                   cwd=temporary, check=True, capture_output=True, text=True)
            print(check.stdout.strip())
    print(f"{DEST}: {len(FILES)} selected files, {DEST.stat().st_size:,} ZIP bytes")


if __name__ == "__main__": main()
