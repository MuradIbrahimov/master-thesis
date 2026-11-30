"""Record the software, inputs and diagnostics for a Stage 14C run."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import scipy
import statsmodels

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/14c_heavy_tail"

INPUTS = [
    "data/processed/01_brent_complete_case.csv",
    "data/processed/01_wti_robustness.csv",
    "results/tables/03_correction_garch_t_parameters.csv",
    "results/tables/05_fitted_parameters.csv",
    "results/tables/06_brent_wti_coefficients.csv",
    "results/tables/09_m4_m5_likelihood_ratio.csv",
    "results/14_simulation/simulation_design.json",
    "results/14_simulation/calibration_parameters.csv",
    "results/14_simulation/monte_carlo_replications.csv",
    "results/14_simulation/outer_replications_400.csv",
    "results/14_simulation/bootstrap_test_results.csv",
    "results/14_simulation/bootstrap_decisions.csv",
]


def checksum(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def metadata():
    sim = pd.read_csv(OUT / "student_t_estimator_validation.csv")
    oil = pd.read_csv(OUT / "gaussian_vs_student_t.csv")
    bootstrap = pd.read_csv(OUT / "student_t_null_bootstrap_summary.csv")
    verify = pd.read_csv(OUT / "verification_results.csv")
    attempts = pd.read_csv(OUT / "estimation_attempts.csv")
    sim_attempts = []
    for path in sorted((OUT / "simulation_checkpoints").glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            sim_attempts.extend(row.get("attempts", []))
    bp = pd.read_csv(OUT / "bootstrap_calibration.csv")
    data = dict(
        status="complete_verified"
        if not verify.status.eq("FAIL").any()
        else "verification_failed",
        exploratory_after_stage14b=True,
        prior_thesis_stages_01_to_13_edited=False,
        stage14b_b_checkpoint_continuation="13 missing B/29 inner draws added; completed draws retained",
        simulation_dgp="B standardized Student-t Markov df=5 null; fixed original 3699-day predictor paths",
        simulation_replication_ids="0..99 from original Stage 14 seed mapping",
        simulation_estimator_variants=[
            "Gaussian M5 saved Stage 14B",
            "Student-t M5 fixed true df=5 oracle",
            "Student-t M5 estimated common df",
        ],
        simulation_counts=sim.groupby("estimator").size().to_dict(),
        simulation_invalid_covariance=sim.loc[sim.estimator.ne("gaussian_m5")]
        .groupby("estimator")
        .covariance_valid.apply(lambda s: int((~s.astype(bool)).sum()))
        .to_dict(),
        simulation_optimizer_failed_starts=sum(
            not a["converged"] for a in sim_attempts
        ),
        simulation_optimizer_warnings=sum(bool(a["warnings"]) for a in sim_attempts),
        oil_fit_counts=oil.groupby("benchmark").training_n.first().to_dict(),
        oil_training_only_scaling=True,
        forecast_evaluation="2016-2019 validation only; filtered one-step states, fixed training parameters",
        gpr_historical_revisions="historical pseudo-out-of-sample; point-in-time GPR vintages unavailable",
        oil_estimator_failed_starts=int((~attempts.converged.astype(bool)).sum()),
        oil_estimator_warnings=int(
            attempts.warnings.fillna("").astype(str).ne("").sum()
        ),
        oil_student_t_null_bootstrap_draws=bootstrap.set_index("benchmark")
        .valid.astype(int)
        .to_dict(),
        original_b_bootstrap_30=bp.set_index("dgp")
        .bootstrap_rejections.astype(int)
        .to_dict(),
        chi_square_test_not_used_for_student_t_nested_inference=True,
        verification=verify.status.value_counts().to_dict(),
        software=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__,
            numba=numba.__version__,
        ),
        random_seeds=dict(
            stage14_return_base=14112026,
            stage14c_sim_optimizer_base=14112026,
            student_t_null_bootstrap="SeedSequence([14112026,14,3,benchmark_code,draw,31])",
        ),
        input_sha256={p: checksum(p) for p in INPUTS},
    )
    (OUT / "run_metadata.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8"
    )
    return data


if __name__ == "__main__":
    metadata()
