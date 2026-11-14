"""Create a small, self-contained Stage 11B.1 numerical review bundle."""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "results/11b1/11b1_review_bundle.zip"

FILES = [
    "results/11b1/model_performance.csv",
    "results/11b1/paired_comparisons.csv",
    "results/11b1/model_predictions.csv",
    "results/11b1/model_fit_log.csv",
    "results/11b1/timestamp_audit.csv",
    "results/11b1/verification_results.csv",
    "results/11b1/run_metadata.json",
    "results/11b1/representative_month_summary.csv",
    "results/11b1/full_vs_sampled_measurement.csv",
    "results/11b1/historical_source_coverage.csv",
    "results/11b1/manifest_audit.json",
    "results/11b1/classification_annotation.csv",
    "data/stage11b1/corrected_news_features.csv",
    "data/stage11b1/brent_model_panel.csv",
    "data/stage11b1/wti_model_panel.csv",
    "data/stage11b1/brent_stress_targets.csv",
    "data/stage11b1/wti_stress_targets.csv",
    "results/11b1/conditional_sensitivity.csv",
    "results/11b1/secondary_performance.csv",
    "results/11b1/baseline_matched_comparison.csv",
    "code/stage11b1/manifest_audit.py",
    "code/stage11b1/compare_measurement.py",
    "code/stage11b1/build_corrected_features.py",
    "code/stage11b1/train.py",
    "code/stage11b1/evaluate.py",
    "code/stage11b1/verify_review_bundle.py",
    "code/stage11b/train_forecast.py",
]

README = """Stage 11B.1 numerical review bundle

Start with results/11b1/model_performance.csv, paired_comparisons.csv,
verification_results.csv and run_metadata.json. model_predictions.csv and
model_fit_log.csv permit per-date probability and loss checks. The two model
panels supply the matched features and targets; code/stage11b1/verify_review_bundle.py
recalculates the reported primary paths and scores. The annotation file has
blank human ground-truth fields. N2/N3 were not fitted without those labels.

The ZIP omits the 129 MB official GDELT masterfilelist, multi-GB
Event/Mentions extracts, and other large archived inputs. It is for checking
the primary numerical results, not full raw-source re-extraction. Run
`python code/stage11b1/verify_review_bundle.py` from the extracted root
with NumPy, pandas and SciPy installed. Original paths are preserved.
SHA256SUMS.csv lists hashes of every included file.
"""


def main():
    missing = [name for name in FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    checks = []
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=7) as archive:
        archive.writestr("README.txt", README)
        for name in FILES:
            path = ROOT / name
            content = path.read_bytes()
            archive.writestr(name, content)
            checks.append((name, len(content), hashlib.sha256(content).hexdigest()))
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["path", "bytes", "sha256"])
        writer.writerows(checks)
        archive.writestr("SHA256SUMS.csv", output.getvalue())
    with ZipFile(DEST) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(FILES) + 2
    print(f"{DEST}: {len(FILES)} source files; {DEST.stat().st_size:,} zip bytes")


if __name__ == "__main__":
    main()
