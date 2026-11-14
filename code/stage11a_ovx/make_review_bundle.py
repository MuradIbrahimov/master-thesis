"""Curate a single uploadable Stage 11A review folder and ZIP.

New Stage 11A artifacts and a few unmodified earlier audit summaries are
copied. Incomplete bootstrap ledgers are omitted until their saved valid
replication target is reached.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import zipfile
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
RESULT=ROOT/"results/stage11a_ovx"
REPORT=ROOT/"reports/stage11a_ovx"
BUNDLE=REPORT/"review_bundle"
BUNDLE.mkdir(parents=True,exist_ok=True)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selected={
        "read_first/11a_stage_report.md":REPORT/"11a_stage_report.md",
        "read_first/11a_independent_verification.md":REPORT/"11a_independent_verification.md",
        "read_first/11a_model_specifications.md":REPORT/"11a_model_specifications.md",
        "read_first/11a_feasibility_and_timing.md":REPORT/"11a_feasibility_and_timing.md",
        "read_first/11a_reproducibility_log.md":REPORT/"11a_reproducibility_log.md",
        "background/independent_econometric_audit.md":ROOT/"results/independent_econometric_audit.md",
        "background/10_statistical_strengthening_report.md":ROOT/"results/10_statistical_strengthening/10_statistical_strengthening_report.md",
        "background/10_lr_bootstrap_summary.csv":ROOT/"results/10_statistical_strengthening/10_lr_bootstrap_summary.csv",
        "data_and_provenance/11a_baseline.json":RESULT/"11a_baseline.json",
        "data_and_provenance/11a_ovx_source_metadata.json":RESULT/"11a_ovx_source_metadata.json",
        "data_and_provenance/11a_original_input_hashes.csv":RESULT/"11a_original_input_hashes.csv",
        "data_and_provenance/11a_ovx_fred_download.csv":RESULT/"11a_ovx_fred_download.csv",
        "data_and_provenance/DCOILBRENTEU.csv":ROOT/"data/raw/DCOILBRENTEU.csv",
        "data_and_provenance/DCOILWTICO.csv":ROOT/"data/raw/DCOILWTICO.csv",
        "data_and_provenance/VIXCLS.csv":ROOT/"data/raw/VIXCLS.csv",
        "data_and_provenance/data_gpr_daily_recent.xls":ROOT/"data/raw/data_gpr_daily_recent.xls",
        "data_and_provenance/01_wti_price_return_audit.csv":ROOT/"data/processed/01_wti_price_return_audit.csv",
        "tables/11a_covariance_diagnostics.csv":RESULT/"11a_covariance_diagnostics.csv",
        "tables/11a_bounded_scenario_intervals.csv":RESULT/"11a_bounded_scenario_intervals.csv",
        "tables/11a_robustness_validation_performance.csv":RESULT/"11a_robustness_validation_performance.csv",
        "tables/11a_robustness_paired_qlike.csv":RESULT/"11a_robustness_paired_qlike.csv",
        "tables/11a_robustness_model_fit.csv":RESULT/"11a_robustness_model_fit.csv",
        "tables/11a_robustness_parameters.csv":RESULT/"11a_robustness_parameters.csv",
        "tables/11a_robustness_scaling.csv":RESULT/"11a_robustness_scaling.csv",
        "tables/11a_robustness_transition_scenarios.csv":RESULT/"11a_robustness_transition_scenarios.csv",
        "tables/11a_independent_verification_checklist.csv":RESULT/"11a_independent_verification_checklist.csv",
        "code/analysis.py":ROOT/"code/stage11a_ovx/analysis.py",
        "code/bootstrap.py":ROOT/"code/stage11a_ovx/bootstrap.py",
        "code/verify.py":ROOT/"code/stage11a_ovx/verify.py",
        "code/diagnostics.py":ROOT/"code/stage11a_ovx/diagnostics.py",
        "code/build_report.py":ROOT/"code/stage11a_ovx/build_report.py",
        "code/bootstrap_diagnostics.py":ROOT/"code/stage11a_ovx/bootstrap_diagnostics.py",
    }
    for oil in ("brent","wti"):
        for suffix in ("return_predictor_ledger","predictor_correlations","vif"):
            name=f"11a_{oil}_{suffix}.csv"
            selected[f"data_and_provenance/{name}"]=RESULT/name
        for suffix in ("matched_sample","split_coverage","annual_coverage","model_fit",
                       "fit_attempts","parameters","regimes","scaling",
                       "transition_scenarios","performance","paired_qlike","forecasts",
                       "yearly_performance","event_loss_contributions",
                       "extreme_contributions","excluding_2020_performance","nested_lr"):
            name=f"11a_{oil}_{suffix}.csv"
            selected[f"{('data_and_provenance' if suffix=='matched_sample' else 'tables')}/{name}"]=RESULT/name
    for case in ("conservative_lags","log1p_ovx","primary_on_conservative_dates","train_2010_start"):
        name=f"11a_{case}_validation_forecasts.csv"
        selected[f"tables/{name}"]=RESULT/name
    missing_bootstrap=[]
    for oil in ("brent","wti"):
        for pair in ("H6","H7"):
            base=f"11a_{oil}_{pair}_lr_bootstrap"
            summary=RESULT/f"{base}_summary.csv"
            if not summary.exists():
                missing_bootstrap.append(f"{oil} {pair}: no summary yet")
                continue
            row=pd.read_csv(summary).iloc[0]
            if row.valid<row.target_valid:
                missing_bootstrap.append(f"{oil} {pair}: {int(row.valid)}/{int(row.target_valid)} valid")
                continue
            selected[f"bootstrap/{base}_summary.csv"]=summary
            selected[f"bootstrap/{base}_replications.csv"]=RESULT/f"{base}_replications.csv"
            selected[f"bootstrap/{base}_fit_attempts.csv"]=RESULT/f"{base}_fit_attempts.csv"
    if not missing_bootstrap:
        selected["bootstrap/11a_bootstrap_optimizer_summary.csv"]=RESULT/"11a_bootstrap_optimizer_summary.csv"
    checklist=RESULT/"11a_independent_verification_checklist.csv"
    verification=pd.read_csv(checklist) if checklist.exists() else None
    verification_failed=(verification is not None and verification.status.eq("FAIL").any())
    required_checks={f"{oil} {pair}: bootstrap target" for oil in ("brent","wti") for pair in ("H6","H7")}
    verified_targets=(verification is not None and
                      all((verification.loc[verification.check.eq(name),"status"]=="PASS").any()
                          for name in required_checks))
    manifest=[]
    for relative,source in selected.items():
        if not source.exists():
            raise FileNotFoundError(source)
        dest=BUNDLE/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
        manifest.append(dict(path=relative,bytes=dest.stat().st_size,sha256=sha(dest)))
    status=("VERIFICATION FAILED - DO NOT SHARE AS FINAL" if verification_failed else
            "READY TO SHARE" if not missing_bootstrap and verified_targets else
            "IN PROGRESS - DO NOT SHARE AS FINAL")
    readme=(f"# Stage 11A independent review packet\n\n**Status: {status}.**\n\n"
            "Start with `read_first/11a_stage_report.md`, then the independent verification report and model specification. "
            "The `tables/` directory contains matched performance, parameters, transition scenarios, uncertainty and numerical diagnostics. "
            "The `data_and_provenance/` directory contains the pinned OVX source, the four original inputs, hashes, the WTI return audit, and matched oil samples. "
            "The `bootstrap/` directory contains only completed conditional LR experiments, including every simulation and optimizer start. "
            "The `code/` directory supplies the analysis and independent verifier; it does not include the whole thesis repository.\n\n"
            "The `background/` directory holds two earlier audit reports and a Stage 10 bootstrap summary for historical context; these were copied without modification.\n\n"
            "This packet is sufficient to inspect reported Stage 11A tables and to audit source-date alignment and saved forecast paths. "
            "The supplied analysis scripts retain the repository path layout and depend on a few earlier processed and audit files; this is a review packet rather than a standalone rerun of the entire thesis. "
            "Some relative links inside copied reports point to their original repository locations; find the same file names in this packet's folders. "
            "No Stage 01–10 result is overwritten or represented as newly estimated.\n\n")
    if missing_bootstrap:
        readme+="Pending conditional bootstrap runs:\n\n"+"\n".join(f"- {x}" for x in missing_bootstrap)+"\n"
    (BUNDLE/"README.md").write_text(readme,encoding="utf-8")
    manifest.append(dict(path="README.md",bytes=(BUNDLE/"README.md").stat().st_size,sha256=sha(BUNDLE/"README.md")))
    review_prompt=("# Suggested independent review request\n\n"
        "Please independently audit the attached Stage 11A OVX research packet. Start with the stage report, "
        "model specifications and independent verification checklist. Recalculate from the supplied CSVs "
        "where possible: matched sample sizes and dates; predictor source-date lags and scaling; Markov "
        "likelihood and transition orientation; one-step forecasts and QLIKE; paired block-bootstrap intervals; "
        "and conditional LR-bootstrap p-values, Monte Carlo error and valid-draw counts. "
        "Check the conclusions against the tables for both Brent and WTI and report any numerical discrepancy, "
        "information leakage, unstable estimate or overstated claim. Keep the 2016-2019 validation distinct "
        "from exploratory reuse of 2020 onward. Treat historical GPR values as revised, with point-in-time "
        "availability unverified. Compare AIC/BIC only within exactly matched Stage 11A samples, and distinguish "
        "in-sample LR evidence from forecast performance. Identify what cannot be fully rerun from this compact packet. "
        "Do not change the data or fit new specifications merely to favor a result.\n")
    (BUNDLE/"REVIEW_PROMPT.md").write_text(review_prompt,encoding="utf-8")
    manifest.append(dict(path="REVIEW_PROMPT.md",bytes=(BUNDLE/"REVIEW_PROMPT.md").stat().st_size,sha256=sha(BUNDLE/"REVIEW_PROMPT.md")))
    with (BUNDLE/"MANIFEST.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=["path","bytes","sha256"])
        writer.writeheader();writer.writerows(manifest)
    archive=REPORT/"11a_review_bundle.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in sorted(BUNDLE.rglob("*")):
            if file.is_file():z.write(file,file.relative_to(BUNDLE))
    print(status, len(manifest), "files; ZIP", archive.stat().st_size, "bytes")


if __name__=="__main__":main()
